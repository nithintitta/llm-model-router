#!/usr/bin/env python3
"""
llm-model-router: OpenAI-compatible router with a vision->reasoning chain.

Routing:
  - Text-only turn  -> text backend (e.g. DeepSeek): tools, reasoning.
  - Turn with image -> chain:
      stage 1: vision model analyzes the image -> textual analysis
      stage 2: text backend receives the analysis + original task (+tools)
               and produces the final answer.

This lets a text-only model (which cannot process images) act on images by
having a vision model first convert them to text.

All endpoints/backends are configured via environment variables (see .env.example).
"""

import gzip
import json
import logging
import os

from aiohttp import ClientSession, ClientTimeout, web

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("llm-modal-router")

UPSTREAM_TIMEOUT = ClientTimeout(
    total=int(os.environ.get("UPSTREAM_TIMEOUT_S", "1200")),
    connect=30, sock_connect=30,
    sock_read=int(os.environ.get("UPSTREAM_TIMEOUT_S", "1200")))

MAX_BODY = int(os.environ.get("ROUTER_MAX_BODY_MB", "100")) * 1024 * 1024

HOST = os.environ.get("ROUTER_HOST", "0.0.0.0")
PORT = int(os.environ.get("ROUTER_PORT", "8640"))
API_KEY = os.environ.get("ROUTER_API_KEY", "")

TEXT_BASE = os.environ.get("TEXT_BASE_URL", "")
TEXT_MODEL = os.environ.get("TEXT_MODEL", "your-text-model")
VISION_BASE = os.environ.get("VISION_BASE_URL", "")
VISION_MODEL = os.environ.get("VISION_MODEL", "your-vision-model")
VISION_NUM_CTX = int(os.environ.get("VISION_NUM_CTX", "32768"))
VISION_MAX_ANALYSIS_TOKENS = int(os.environ.get("VISION_MAX_ANALYSIS_TOKENS", "1500"))

VISION_PROMPT = os.environ.get(
    "VISION_PROMPT",
    ("You are a vision-analysis engine. Analyze the attached image thoroughly so a "
     "reasoning LLM can act on it. Transcribe ALL visible text verbatim and describe "
     "layout, objects and content in detail. If the user asks a question about the "
     "image, gather the exact information needed to answer it. Do not speculate "
     "beyond what is visible."))

_IMAGE_TYPES = ("image_url", "input_image")


def _require_config():
    missing = [k for k in ("TEXT_BASE_URL", "VISION_BASE_URL")
               if not os.environ.get(k)]
    if missing:
        raise SystemExit(
            f"set env: {', '.join(missing)} (see .env.example) before starting")


def _trailing_user_messages(payload):
    """Consecutive user messages at the end of the conversation (the current turn).
    Clients like GitHub Copilot send a pasted image and the typed text as two
    separate user messages, so both belong to the current turn."""
    msgs = payload.get("messages", [])
    out = []
    for msg in reversed(msgs):
        if msg.get("role") != "user":
            break
        out.append(msg)
    out.reverse()
    return out


def _current_turn_has_image(payload) -> bool:
    for msg in _trailing_user_messages(payload):
        content = msg.get("content")
        if isinstance(content, str) and "data:image/" in content:
            return True
        if isinstance(content, list):
            if any(isinstance(p, dict) and p.get("type") in _IMAGE_TYPES
                   for p in content):
                return True
    return False


def _split_content(content):
    """Split a message's content into (image_parts, text_parts). Handles both a
    list of parts and a plain string."""
    if isinstance(content, str):
        return [], [{"type": "text", "text": content}]
    images, texts = [], []
    for part in content or []:
        if not isinstance(part, dict):
            continue
        if part.get("type") in _IMAGE_TYPES:
            images.append(part)
        elif part.get("type") == "text":
            texts.append(part)
    return images, texts


def _strip_all_images(payload):
    """Remove image parts from every message so a text-only backend never
    receives a raw image (it would reject it as 'not a multimodal model')."""
    p = dict(payload)
    for msg in p.get("messages", []):
        content = msg.get("content")
        if isinstance(content, list):
            kept = [x for x in content
                    if not (isinstance(x, dict) and x.get("type") in _IMAGE_TYPES)]
            if len(kept) != len(content) and not any(
                    isinstance(x, dict) and x.get("type") == "text" for x in kept):
                kept.append({"type": "text",
                             "text": "[image(s) removed: text-only backend]"})
            msg["content"] = kept
        elif isinstance(content, str) and "data:image/" in content:
            msg["content"] = "[image(s) removed: text-only backend]"
    return p


def _apply_analysis(payload, analysis):
    """Prepare the text-backend payload: strip images and inject the vision
    analysis as a system message so the text model can reason about it."""
    p = _strip_all_images(dict(payload))
    p.pop("options", None)
    p["model"] = TEXT_MODEL
    msgs = p.get("messages", [])
    note = {
        "role": "system",
        "content": ("A vision model analyzed the user's image(s). The raw image is "
                    "NOT available to you; use this analysis to answer.\n"
                    f"--- VISION ANALYSIS ---\n{analysis}\n--- END ANALYSIS ---"),
    }
    idx = 0
    while idx < len(msgs) and msgs[idx].get("role") == "system":
        idx += 1
    msgs.insert(idx, note)
    return p


async def _read_json(request):
    """Read, decompress and parse the request body."""
    try:
        raw = await request.read()
    except Exception as exc:
        return None, f"could not read request body: {exc}"
    if request.headers.get("Content-Encoding", "").lower() == "gzip":
        try:
            raw = gzip.decompress(raw)
        except Exception as exc:
            return None, f"gzip decode failed: {exc}"
    try:
        return json.loads(raw.decode("utf-8")), None
    except Exception as exc:
        return None, f"invalid JSON body: {exc}"


async def _post(upstream, base_url, path, payload, *, stream=False):
    headers = {"Content-Type": "application/json"}
    if stream:
        headers["Accept"] = "text/event-stream"
    return await upstream.post(f"{base_url}/{path}", json=payload, headers=headers)


async def _vision_analysis(payload, upstream):
    """Stage 1: send the current turn's images to the vision model; return text."""
    images, text_parts = [], []
    for msg in _trailing_user_messages(payload):
        imgs, texts = _split_content(msg.get("content"))
        images.extend(imgs)
        text_parts.extend(t.get("text", "") for t in texts)
    task_text = "\n".join(x for x in text_parts if x).strip() or "(no text task)"
    if not images:
        raise RuntimeError("no image in current turn")

    vp = {
        "model": VISION_MODEL,
        "messages": [
            {"role": "system", "content": VISION_PROMPT},
            {"role": "user", "content": [
                {"type": "text",
                 "text": f"User's task: {task_text}\nAnalyze all {len(images)} images."},
                *images,
            ]},
        ],
        "options": {"num_ctx": VISION_NUM_CTX},
        "max_tokens": VISION_MAX_ANALYSIS_TOKENS,
    }
    log.info("chain stage1: vision analysis (model=%s, images=%d)",
             VISION_MODEL, len(images))
    resp = await _post(upstream, VISION_BASE, "chat/completions", vp)
    data = await resp.json()
    if resp.status != 200 or "choices" not in data:
        raise RuntimeError(f"vision stage failed {resp.status}: {data.get('error')}")
    return (data["choices"][0]["message"].get("content") or "").strip()


async def _relay(upstream, request, base_url, payload):
    """Forward a final payload upstream, preserving stream/non-stream shape."""
    stream = bool(payload.get("stream"))
    resp = await _post(upstream, base_url, "chat/completions", payload, stream=stream)
    if stream:
        r = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            status=resp.status)
        await r.prepare(request)
        async for chunk in resp.content.iter_any():
            await r.write(chunk)
        await r.write_eof()
        return r
    body = await resp.read()
    return web.Response(status=resp.status, body=body,
                        headers={"Content-Type": resp.headers.get(
                            "Content-Type", "application/json")})


async def _handle_chat_completions(request):
    payload, err = await _read_json(request)
    if err:
        return web.json_response({"error": {"message": err}}, status=400)

    upstream = request.app["upstream"]

    if not _current_turn_has_image(payload):
        # text-only: forward to the text backend, images stripped defensively
        p = _strip_all_images(dict(payload))
        p["model"] = TEXT_MODEL
        return await _relay(upstream, request, TEXT_BASE, p)

    # vision chain
    try:
        analysis = await _vision_analysis(payload, upstream)
    except Exception as exc:  # noqa: BLE001
        log.error("chain stage1 failed: %r", exc)
        # degrade: send the image straight to the vision model
        p = dict(payload)
        p["model"] = VISION_MODEL
        p.setdefault("options", {})["num_ctx"] = VISION_NUM_CTX
        for k in ("tools", "tool_choice", "parallel_tool_calls"):
            p.pop(k, None)
        return await _relay(upstream, request, VISION_BASE, p)

    ds = _apply_analysis(payload, analysis)
    log.info("chain stage2: text reasoning (analysis=%d chars, tools=%s)",
             len(analysis), bool(ds.get("tools")))
    return await _relay(upstream, request, TEXT_BASE, ds)


async def _handle_responses(request):
    payload, err = _read_json(request)
    if err:
        return web.json_response({"error": {"message": err}}, status=400)
    inp = payload.get("input", [])
    if isinstance(inp, str):
        inp = [{"role": "user", "content": inp}]
    if isinstance(inp, list):
        payload["messages"] = [m for m in inp if isinstance(m, dict)]
    return await _handle_chat_completions(request)


async def _handle_models(request):
    # Advertise a known-multimodal alias so clients (e.g. GitHub Copilot) that
    # only enable image paste for known multimodal ids will send real image bytes.
    aliases = ["gpt-4o", "gpt-4o-mini", "gpt-4-vision-preview"]
    models = [
        {"id": TEXT_MODEL, "object": "model", "owned_by": "router:text"},
        {"id": VISION_MODEL, "object": "model", "owned_by": "router:vision"},
    ]
    for a in aliases:
        models.append({"id": a, "object": "model", "owned_by": "router:vision"})
    return web.json_response({"object": "list", "data": models})


async def _handle_health(request):
    return web.json_response({"status": "ok", "text": TEXT_MODEL, "vision": VISION_MODEL})


@web.middleware
async def _auth_middleware(request, handler):
    if API_KEY and request.path != "/health":
        if request.headers.get("Authorization") != f"Bearer {API_KEY}":
            return web.json_response({"error": {"message": "unauthorized"}}, status=401)
    return await handler(request)


async def _on_startup(app):
    app["upstream"] = ClientSession(timeout=UPSTREAM_TIMEOUT)


async def _on_cleanup(app):
    await app["upstream"].close()


def build_app():
    app = web.Application(middlewares=[_auth_middleware], client_max_size=MAX_BODY)
    app.router.add_get("/v1/models", _handle_models)
    app.router.add_post("/v1/chat/completions", _handle_chat_completions)
    app.router.add_post("/v1/responses", _handle_responses)
    app.router.add_get("/health", _handle_health)
    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    return app


if __name__ == "__main__":
    _require_config()
    print(f"llm-modal-router: text={TEXT_MODEL} vision={VISION_MODEL} "
          f"listening on {HOST}:{PORT}")
    web.run_app(build_app(), host=HOST, port=PORT, print=None)
