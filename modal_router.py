#!/usr/bin/env python3
"""
Content-aware OpenAI-compatible multimodal router, with key + usage management.

Routing:
  - Text-only turn                     -> DeepSeek (text / tools / reasoning)
  - Turn with an image                 -> VISION CHAIN:
        stage 1: qwen2.5vl analyzes the image -> textual analysis
        stage 2: DeepSeek receives the analysis + original task (+tools)
                 and produces the final answer.

Management (activated when DATABASE_URL is set):
  - API keys stored (hashed) in Postgres `api_keys` table; bearer auth resolves
    against the DB instead of a single shared key. The legacy ROUTER_API_KEY is
    seeded as a tracked key on first boot so existing clients keep working.
  - Token usage recorded per request in the `usage` table; aggregated by
    hour/day/month/year via the admin API.
  - GET  /admin     -> management UI (static HTML; data endpoints require admin key)
  - GET  /admin/api/keys                 list keys
  - POST /admin/api/keys                 create key (returns plaintext once)
  - PATCH/DELETE /admin/api/keys/{id}    edit / revoke
  - GET  /admin/api/usage?bucket=&key_id=&from=&to=  aggregated usage

Endpoints:
  GET  /v1/models
  POST /v1/chat/completions   (stream + non-stream passthrough)
  POST /v1/responses          (best-effort; chaining limited)
  GET  /health

Env overrides (all optional):
  ROUTER_HOST/PORT/API_KEY
  ADMIN_API_KEY                          gates /admin* endpoints
  DATABASE_URL                           postgres://user:pass@host:5432/db (activates management)
  TEXT_BASE_URL / TEXT_MODEL            default DeepSeek vLLM
  VISION_BASE_URL / VISION_MODEL        default Ollama qwen2.5vl:32k
  VISION_NUM_CTX                        default 32768
  VISION_MAX_ANALYSIS_TOKENS            default 1500
  LOG_REQ_SHAPES                        '1'/'true' logs per-request message shapes (default off)
"""

import gzip
import hashlib
import base64
import json
import logging
import hmac
import os
import secrets
import datetime
import time

from aiohttp import ClientSession, ClientTimeout, web

try:
    import asyncpg
except ImportError:  # pragma: no cover - management disabled without it
    asyncpg = None

log = logging.getLogger("modal-router")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")

UPSTREAM_TIMEOUT = ClientTimeout(total=1200, connect=30,
                                 sock_connect=30, sock_read=1200)

MAX_BODY = int(os.environ.get("ROUTER_MAX_BODY_MB", "100")) * 1024 * 1024

HOST = os.environ.get("ROUTER_HOST", "127.0.0.1")
PORT = int(os.environ.get("ROUTER_PORT", "8640"))
API_KEY = os.environ.get("ROUTER_API_KEY", "")
ADMIN_API_KEY = os.environ.get("ADMIN_API_KEY", "")
ADMIN_USER = os.environ.get("ADMIN_USER", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")
DATABASE_URL = os.environ.get("DATABASE_URL", "")

TEXT_BASE = os.environ.get("TEXT_BASE_URL", "")
TEXT_MODEL = os.environ.get("TEXT_MODEL", "your-text-model")
VISION_BASE = os.environ.get("VISION_BASE_URL", "")
VISION_MODEL = os.environ.get("VISION_MODEL", "your-vision-model")
VISION_NUM_CTX = int(os.environ.get("VISION_NUM_CTX", "32768"))
VISION_MAX_ANALYSIS_TOKENS = int(os.environ.get("VISION_MAX_ANALYSIS_TOKENS", "1500"))
# Log per-request message shapes (roles/content-types + routing decision) for
# debugging. Off by default to keep logs quiet in production.
LOG_REQ_SHAPES = os.environ.get("LOG_REQ_SHAPES", "").lower() in ("1", "true", "yes")

_IMAGE_TYPES = ("image_url", "input_image")

# Instruction given to the vision model so it produces an analysis DeepSeek can
# reason over (DeepSeek never sees the raw image).
VISION_PROMPT = os.environ.get(
    "VISION_PROMPT",
    ("You are a vision-analysis engine. Analyze the attached image thoroughly so "
     "a reasoning LLM can act on it. Transcribe ALL visible text verbatim "
     "(labels, code, numbers, titles, UI elements) and describe layout, objects, "
     "and content in detail. If the user asks a question about the image, gather "
     "the exact information needed to answer it. Be precise and exhaustive; do "
     "not speculate beyond what is visible.")
)


# ---------------------------------------------------------------- key hashing
def hash_key(plain: str) -> str:
    """SHA-256 of a presented/issued API key. Only the hash is stored."""
    return hashlib.sha256(plain.encode()).hexdigest()


def _json_default(o):
    if isinstance(o, (datetime.datetime, datetime.date, datetime.time)):
        return o.isoformat()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def _jresp(data, status=200):
    """web.json_response that serializes datetimes to ISO strings."""
    return web.json_response(data, status=status,
                             dumps=lambda d: json.dumps(d, default=_json_default))


# -------------------------------------------------------------- admin sessions
_SESSION_TTL = 8 * 3600  # seconds


def _session_secret() -> bytes:
    if not ADMIN_PASSWORD:
        return b""
    return hashlib.sha256(("llm-router-session:" + ADMIN_PASSWORD).encode()).digest()


def _new_session(user: str) -> str:
    payload = base64.urlsafe_b64encode(
        json.dumps({"u": user, "e": int(time.time()) + _SESSION_TTL}).encode()).decode()
    sig = hmac.new(_session_secret(), payload.encode(), hashlib.sha256).hexdigest()
    return payload + "." + sig


def _valid_session(token):
    """Return the username if the signed cookie is valid and unexpired, else None."""
    if not token or not ADMIN_PASSWORD:
        return None
    try:
        payload, sig = token.rsplit(".", 1)
        expected = hmac.new(_session_secret(), payload.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        data = json.loads(base64.urlsafe_b64decode(payload.encode()))
        if data.get("e", 0) < time.time():
            return None
        return data.get("u")
    except Exception:
        return None


# ------------------------------------------------------------------ DB layer
_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
    id          SERIAL PRIMARY KEY,
    key_hash    TEXT UNIQUE NOT NULL,
    label       TEXT NOT NULL DEFAULT '',
    enabled     BOOLEAN NOT NULL DEFAULT TRUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_used_at TIMESTAMPTZ,
    expires_at  TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS usage (
    id               BIGSERIAL PRIMARY KEY,
    key_id           INTEGER REFERENCES api_keys(id) ON DELETE CASCADE,
    model            TEXT,
    prompt_tokens    INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens     INTEGER NOT NULL DEFAULT 0,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_usage_key_time ON usage (key_id, created_at);
CREATE TABLE IF NOT EXISTS backends (
    id          SERIAL PRIMARY KEY,
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN ('text','vision')),
    base_url    TEXT NOT NULL,
    model       TEXT NOT NULL,
    enabled     BOOLEAN NOT NULL DEFAULT TRUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

_BUCKETS = {
    "hour": "YYYY-MM-DD HH24:00",
    "day":  "YYYY-MM-DD",
    "month": "YYYY-MM",
    "year": "YYYY",
}


async def _ensure_schema(pool):
    await pool.execute(_SCHEMA)
    if API_KEY:
        await pool.execute(
            "INSERT INTO api_keys (key_hash, label) VALUES ($1, 'dev-shared') "
            "ON CONFLICT (key_hash) DO NOTHING", hash_key(API_KEY))


async def _init_pool(app: web.Application):
    if DATABASE_URL:
        if asyncpg is None:
            log.warning("DATABASE_URL set but asyncpg not installed; management disabled")
            app["pool"] = None
            return
        try:
            pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=4)
            await _ensure_schema(pool)
            await _seed_env_backends(pool)
            app["pool"] = pool
            log.info("management DB connected (%s)", DATABASE_URL.split("@")[-1].split("/")[-1])
        except Exception as exc:
            app["pool"] = None
            log.error("DB init failed (%r); continuing without management", exc)


async def _close_pool(app: web.Application):
    pool = app.get("pool")
    if pool:
        await pool.close()


async def _lookup_key(app, plain: str):
    """Return key_id for an enabled, non-expired key; None if invalid."""
    pool = app.get("pool")
    if not pool:
        return None
    try:
        row = await pool.fetchrow(
            "UPDATE api_keys SET last_used_at = now() "
            "WHERE key_hash = $1 AND enabled "
            "  AND (expires_at IS NULL OR expires_at > now()) "
            "RETURNING id", hash_key(plain))
        return row["id"] if row else None
    except Exception as exc:
        log.error("key lookup failed: %r", exc)
        return None


async def _record_usage(app, key_id, model, usage):
    pool = app.get("pool")
    if not pool:
        return
    try:
        await pool.execute(
            "INSERT INTO usage (key_id, model, prompt_tokens, completion_tokens, total_tokens) "
            "VALUES ($1, $2, $3, $4, $5)",
            key_id, model,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            int(usage.get("total_tokens") or 0))
    except Exception as exc:
        log.warning("usage record failed: %r", exc)


def _usage_cb(app, key_id, model):
    def cb(usage):
        return _record_usage(app, key_id, model, usage)
    return cb


# -------------------------------------------------------------- backend config
def _load_env_backends() -> dict:
    """Fallback backends from env (used when no DB, or DB backend unset)."""
    return {"text": (TEXT_BASE, TEXT_MODEL), "vision": (VISION_BASE, VISION_MODEL)}


def _active_backend(app, kind: str):
    """Return (base_url, model) for a role, preferring a UI-configured enabled
    backend from the DB cache, falling back to env defaults."""
    cached = app.get("backends", {}).get(kind)
    if cached:
        return cached
    return _load_env_backends()[kind]


async def _refresh_backends(app):
    """Reload enabled backends from the DB into the in-memory cache."""
    app["backends"] = {"text": None, "vision": None}
    pool = app.get("pool")
    if not pool:
        return
    try:
        rows = await pool.fetch(
            "SELECT kind, base_url, model FROM backends WHERE enabled ORDER BY id")
        for r in rows:
            if app["backends"][r["kind"]] is None:
                app["backends"][r["kind"]] = (r["base_url"], r["model"])
        log.info("backends: text=%s vision=%s",
                 app["backends"]["text"], app["backends"]["vision"])
    except Exception as exc:
        log.warning("refresh backends failed: %r", exc)


_ENV_BACKEND_NAMES = {"text": "Text (env default)", "vision": "Vision (env default)"}


async def _seed_env_backends(pool):
    """Make the env-configured backends visible/enabled in the UI whenever no
    backend of that kind is enabled (routing falls back to env in that case).
    Leaves user-enabled backends alone."""
    for kind, (base, model) in _load_env_backends().items():
        if not base:
            continue
        try:
            if await pool.fetchval(
                    "SELECT EXISTS(SELECT 1 FROM backends WHERE kind=$1 AND enabled)", kind):
                continue  # a user/higher-priority backend is already active
            # re-enable/refresh the env-default row if present, else insert it
            updated = await pool.execute(
                "UPDATE backends SET enabled=TRUE, base_url=$2, model=$3 "
                "WHERE kind=$1 AND name=$4",
                kind, base, model, _ENV_BACKEND_NAMES[kind])
            if updated == "UPDATE 0":
                await pool.execute(
                    "INSERT INTO backends (name, kind, base_url, model, enabled) "
                    "VALUES ($1, $2, $3, $4, TRUE)",
                    _ENV_BACKEND_NAMES[kind], kind, base, model)
                log.info("seeded %s backend from env: %s @ %s", kind, model, base)
        except Exception as exc:
            log.warning("seed %s backend failed: %r", kind, exc)


# ------------------------------------------------------------------ routing
def _trailing_user_messages(payload: dict):
    """The consecutive run of user messages at the end of the conversation.
    Copilot represents a 'pasted image + typed question' as two user messages
    (image-only, then text), so the current turn is this trailing run."""
    msgs = payload.get("messages", [])
    out = []
    for msg in reversed(msgs):
        if msg.get("role") != "user":
            break
        out.append(msg)
    out.reverse()
    return out


def _message_has_image(msg) -> bool:
    content = msg.get("content")
    if isinstance(content, str):
        return "data:image/" in content
    if isinstance(content, list):
        return any(isinstance(p, dict) and p.get("type") in _IMAGE_TYPES
                   for p in content)
    return False


def _contains_image(payload: dict) -> bool:
    """True if the CURRENT turn (trailing run of user messages) carries an image."""
    return any(_message_has_image(m) for m in _trailing_user_messages(payload))


def _last_image_message(payload: dict):
    """The last message that contains an image (used as a fallback target for the
    vision stage when the current turn only has text)."""
    for msg in reversed(payload.get("messages", [])):
        if _message_has_image(msg):
            return msg
    return None


def _split_content(content):
    """Return (image_parts, text_parts) from a message content."""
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


async def _read_json(request: web.Request):
    try:
        raw = await request.read()
    except Exception as exc:
        log.error("read body failed: %r", exc)
        return None, f"could not read request body: {exc}"
    if request.headers.get("Content-Encoding", "").lower() == "gzip":
        try:
            raw = gzip.decompress(raw)
        except Exception as exc:
            return None, f"gzip decode failed: {exc}"
    try:
        return json.loads(raw.decode("utf-8")), None
    except Exception as exc:
        log.error("json parse failed (%d bytes): %r", len(raw), exc)
        return None, f"invalid JSON body: {exc}"


async def _post(upstream, base_url, path, payload, *, stream=False):
    target = f"{base_url}/{path}"
    headers = {"Content-Type": "application/json"}
    if stream:
        headers["Accept"] = "text/event-stream"
    try:
        return await upstream.post(target, json=payload, headers=headers)
    except Exception as exc:
        log.error("upstream post failed: %r", exc)
        raise


async def _vision_analysis(payload: dict, upstream, vbase: str, vmodel: str) -> str:
    """Stage 1: send images to the vision model; return text analysis.
    Uses the current turn's images, or the last image-bearing message as a
    fallback (covers clients that place the image outside the trailing user run)."""
    images, text_parts = [], []
    for m in _trailing_user_messages(payload):
        imgs, texts = _split_content(m.get("content"))
        images.extend(imgs)
        text_parts.extend(t.get("text", "") for t in texts)
    if not images:
        fallback = _last_image_message(payload)
        if fallback:
            imgs, texts = _split_content(fallback.get("content"))
            images.extend(imgs)
            text_parts.extend(t.get("text", "") for t in texts)
    task_text = "\n".join(x for x in text_parts if x).strip() or "(no text task)"
    if not images:
        raise RuntimeError("no image found in conversation")

    vp = {
        "model": vmodel,
        "messages": [
            {"role": "system", "content": VISION_PROMPT},
            {"role": "user", "content": [
                {"type": "text",
                 "text": (f"User's task (use as context when analyzing): {task_text}\n"
                          f"Analyze ALL {len(images)} attached image(s)."),
                 },
                *images,
            ]},
        ],
        "options": {"num_ctx": VISION_NUM_CTX},
        "max_tokens": VISION_MAX_ANALYSIS_TOKENS,
    }
    log.info("chain stage1: qwen vision analysis (model=%s, images=%d)", vmodel, len(images))
    resp = await _post(upstream, vbase, "chat/completions", vp)
    data = await resp.json()
    if resp.status != 200 or "choices" not in data:
        raise RuntimeError(f"vision stage failed {resp.status}: "
                           f"{data.get('error') or data}")
    return (data["choices"][0]["message"].get("content") or "").strip()


def _strip_all_images(payload: dict, placeholder: str = "[image attached]") -> dict:
    """Remove image parts from EVERY message so a text-only backend (DeepSeek)
    never receives a raw image (it would 400 'not a multimodal model').
    Handles both list image-parts and string data-URI contents. The placeholder
    text must NOT imply the image is unreadable (DeepSeek echoes it)."""
    p = dict(payload)
    for msg in p.get("messages", []):
        content = msg.get("content")
        if isinstance(content, list):
            kept = [x for x in content
                    if not (isinstance(x, dict) and x.get("type") in _IMAGE_TYPES)]
            if len(kept) != len(content):
                if not any(isinstance(x, dict) and x.get("type") == "text"
                           for x in kept):
                    kept.append({"type": "text", "text": placeholder})
                msg["content"] = kept
        elif isinstance(content, str) and "data:image/" in content:
            msg["content"] = placeholder
    return p


def _apply_analysis(payload: dict, analysis: str, tmodel: str) -> dict:
    """Stage 2 prep: strip ALL images (DeepSeek is text-only), inject the qwen
    analysis for DeepSeek to reason over. The stripped-image placeholder points
    DeepSeek at the analysis instead of implying the image is unreadable."""
    p = _strip_all_images(
        dict(payload),
        placeholder="[image content is described in the VISION ANALYSIS message above]")
    p.pop("options", None)
    p["model"] = tmodel
    msgs = p.get("messages", [])
    note = {
        "role": "system",
        "content": ("A vision model analyzed the user's image(s). The raw image is "
                    "NOT available to you; use this analysis to answer the task.\n"
                    f"--- VISION ANALYSIS ---\n{analysis}\n--- END ANALYSIS ---"),
    }
    idx = 0
    while idx < len(msgs) and msgs[idx].get("role") == "system":
        idx += 1
    msgs.insert(idx, note)
    return p


async def _match_usage_from_body(body: bytes, cb):
    try:
        d = json.loads(body)
        if d.get("usage"):
            await cb(d["usage"])
    except Exception:
        pass


async def _relay(upstream, request, base_url, payload, on_usage=None):
    """Forward a (final) payload to an upstream, preserving stream/non-stream.
    When on_usage is provided, capture usage from the response (streams rely on
    the caller injecting stream_options.include_usage for the final chunk)."""
    stream = bool(payload.get("stream"))
    resp = await _post(upstream, base_url, "chat/completions", payload, stream=stream)

    if stream:
        r = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            status=resp.status)
        await r.prepare(request)
        buf = b""
        async for chunk in resp.content.iter_any():
            if on_usage:
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if line.startswith(b"data:"):
                        tail = line[5:].strip()
                        if tail == b"[DONE]":
                            continue
                        try:
                            obj = json.loads(tail)
                            if obj.get("usage"):
                                await on_usage(obj["usage"])
                        except Exception:
                            pass
            await r.write(chunk)
        await r.write_eof()
        return r

    body = await resp.read()
    if on_usage and resp.status == 200:
        await _match_usage_from_body(body, on_usage)
    headers = {"Content-Type": resp.headers.get("Content-Type", "application/json")}
    return web.Response(status=resp.status, body=body, headers=headers)


def _enable_stream_usage(payload: dict) -> dict:
    p = dict(payload)
    if p.get("stream"):
        so = p.setdefault("stream_options", {})
        if not isinstance(so, dict):
            so = {}
            p["stream_options"] = so
        so["include_usage"] = True
    return p


async def _handle_chat_completions(request: web.Request) -> web.Response:
    payload, err = await _read_json(request)
    if err:
        return web.json_response({"error": {"message": err}}, status=400)

    # --- diagnostic: log message shapes so image placement is visible ---
    # Gated by LOG_REQ_SHAPES (default off) to keep prod logs quiet.
    if LOG_REQ_SHAPES:
        try:
            shapes, roles = [], []
            for m in payload.get("messages", []):
                c = m.get("content")
                roles.append(str(m.get("role")))
                if isinstance(c, str):
                    shapes.append("IMGstr" if "data:image/" in c else "str")
                elif isinstance(c, list):
                    shapes.append(",".join(sorted({p.get("type", "?")
                                                    for p in c if isinstance(p, dict)})))
                else:
                    shapes.append("?")
            log.info("REQ roles=%s shapes=%s contains_image=%s",
                     roles, shapes, _contains_image(payload))
        except Exception as exc:  # noqa: BLE001
            log.warning("REQ debug log failed: %r", exc)

    key_id = request.get("key_id")
    upstream = request.app["upstream"]
    text_base, text_model = _active_backend(request.app, "text")
    vision_base, vision_model = _active_backend(request.app, "vision")

    # Chain only when the CURRENT turn (trailing user messages) carries an image.
    if not _contains_image(payload):
        p = _enable_stream_usage(_strip_all_images(dict(payload)))
        p["model"] = text_model
        log.info("route: text -> %s msgs=%s", text_model, len(p.get("messages", [])))
        return await _relay(upstream, request, text_base, p,
                            on_usage=_usage_cb(request.app, key_id, text_model))

    # VISION CHAIN: qwen analysis -> text backend reasoning + final answer
    try:
        analysis = await _vision_analysis(payload, upstream, vision_base, vision_model)
    except Exception as exc:
        log.error("chain stage1 failed: %r", exc)
        # degrade: send image straight to the vision model as the final response
        p = _enable_stream_usage(dict(payload))
        p["model"] = vision_model
        p.setdefault("options", {})["num_ctx"] = VISION_NUM_CTX
        for k in ("tools", "tool_choice", "parallel_tool_calls"):
            p.pop(k, None)
        log.info("chain stage1 failed -> fallback direct-vision (%s)", vision_model)
        return await _relay(upstream, request, vision_base, p,
                            on_usage=_usage_cb(request.app, key_id, vision_model))

    ds = _enable_stream_usage(_apply_analysis(payload, analysis, text_model))
    log.info("chain stage2: %s reasoning (analysis=%d chars) msgs=%s tools=%s",
             text_model, len(analysis), len(ds.get("messages", [])), bool(ds.get("tools")))
    return await _relay(upstream, request, text_base, ds,
                        on_usage=_usage_cb(request.app, key_id, text_model))


async def _handle_responses(request: web.Request) -> web.Response:
    """Best-effort /v1/responses: convert the input to messages and chain like
    chat completions when images are present."""
    payload, err = await _read_json(request)
    if err:
        return web.json_response({"error": {"message": err}}, status=400)
    inp = payload.get("input", [])
    if isinstance(inp, str):
        inp = [{"role": "user", "content": inp}]
    messages = list(inp) if isinstance(inp, list) else []
    messages = [m for m in messages if isinstance(m, dict)]
    if "messages" not in payload:
        payload["messages"] = messages
    return await _handle_chat_completions(request)


async def _handle_models(request: web.Request) -> web.Response:
    aliases = ["gpt-4o", "gpt-4o-mini", "gpt-4-vision-preview"]
    _, text_model = _active_backend(request.app, "text")
    _, vision_model = _active_backend(request.app, "vision")
    models = [
        {"id": text_model, "object": "model", "owned_by": "router:text"},
        {"id": vision_model, "object": "model", "owned_by": "router:vision"},
    ]
    for a in aliases:
        models.append({"id": a, "object": "model", "owned_by": "router:vision"})
    return web.json_response({"object": "list", "data": models})


async def _handle_health(request: web.Request) -> web.Response:
    _, text_model = _active_backend(request.app, "text")
    _, vision_model = _active_backend(request.app, "vision")
    return web.json_response({"status": "ok", "text": text_model,
                              "vision": vision_model,
                              "management": bool(request.app.get("pool"))})


async def _handle_favicon(request: web.Request) -> web.Response:
    return web.Response(status=204)


# ------------------------------------------------------------ admin endpoints
def _pool_required(request):
    pool = request.app.get("pool")
    if not pool:
        return None, web.json_response({"error": "management db unavailable"}, status=503)
    return pool, None


async def _admin_login(request: web.Request) -> web.Response:
    if not ADMIN_PASSWORD:
        return web.json_response({"error": "login disabled (ADMIN_PASSWORD unset)"}, status=403)
    body, err = await _read_json(request)
    if err:
        return web.json_response({"error": {"message": err}}, status=400)
    body = body or {}
    username = str(body.get("username", "") or "")
    password = str(body.get("password", "") or "")
    user_ok = hmac.compare_digest(username, ADMIN_USER or "admin")
    pass_ok = ADMIN_PASSWORD and secrets.compare_digest(password, ADMIN_PASSWORD)
    if not (user_ok and pass_ok):
        return web.json_response({"error": "invalid credentials"}, status=401)
    token = _new_session(username)
    resp = web.json_response({"ok": True, "user": username})
    resp.set_cookie("router_session", token, httponly=True, samesite="Strict",
                    path="/", max_age=_SESSION_TTL,
                    secure=(request.scheme == "https"))
    return resp


async def _admin_logout(request: web.Request) -> web.Response:
    resp = web.json_response({"ok": True})
    resp.del_cookie("router_session", path="/")
    return resp


async def _handle_admin(request: web.Request) -> web.Response:
    try:
        with open("/app/admin.html", encoding="utf-8") as f:
            html = f.read()
    except Exception:
        html = "<h1>Admin UI</h1><p>admin.html not found in container.</p>"
    return web.Response(text=html, content_type="text/html")


async def _admin_list_keys(request: web.Request) -> web.Response:
    pool, err = _pool_required(request)
    if err:
        return err
    rows = await pool.fetch(
        "SELECT id, label, enabled, created_at, last_used_at, expires_at, "
        "       left(key_hash, 8) AS key_prefix "
        "FROM api_keys ORDER BY id")
    return _jresp([dict(r) for r in rows])


async def _admin_create_key(request: web.Request) -> web.Response:
    pool, err = _pool_required(request)
    if err:
        return err
    body, rerr = await _read_json(request)
    if rerr:
        return web.json_response({"error": {"message": rerr}}, status=400)
    label = (body or {}).get("label", "") or ""
    expires_at = (body or {}).get("expires_at")  # ISO string or null
    plain = "sk-" + secrets.token_urlsafe(32)
    try:
        row = await pool.fetchrow(
            "INSERT INTO api_keys (key_hash, label, expires_at) "
            "VALUES ($1, $2, $3) RETURNING id",
            hash_key(plain), label, expires_at)
    except Exception as exc:
        return web.json_response({"error": {"message": str(exc)}}, status=400)
    return web.json_response({"id": row["id"], "label": label, "key": plain})


async def _admin_patch_key(request: web.Request) -> web.Response:
    pool, err = _pool_required(request)
    if err:
        return err
    try:
        kid = int(request.match_info["id"])
    except (ValueError, KeyError):
        return web.json_response({"error": "bad id"}, status=400)
    body, rerr = await _read_json(request)
    if rerr:
        return web.json_response({"error": {"message": rerr}}, status=400)
    body = body or {}
    sets, args = [], []
    if "enabled" in body:
        args.append(bool(body["enabled"])); sets.append("enabled=$%d" % len(args))
    if "label" in body:
        args.append(str(body["label"])); sets.append("label=$%d" % len(args))
    if "expires_at" in body:
        args.append(body["expires_at"]); sets.append("expires_at=$%d" % len(args))
    if not sets:
        return web.json_response({"error": "nothing to update"}, status=400)
    args.append(kid)
    try:
        await pool.execute("UPDATE api_keys SET " + ", ".join(sets) +
                           " WHERE id=$%d" % len(args), *args)
    except Exception as exc:
        return web.json_response({"error": {"message": str(exc)}}, status=400)
    return web.json_response({"ok": True, "id": kid})


async def _admin_delete_key(request: web.Request) -> web.Response:
    pool, err = _pool_required(request)
    if err:
        return err
    try:
        kid = int(request.match_info["id"])
    except (ValueError, KeyError):
        return web.json_response({"error": "bad id"}, status=400)
    await pool.execute("DELETE FROM api_keys WHERE id=$1", kid)
    return web.json_response({"ok": True, "id": kid})


async def _admin_usage(request: web.Request) -> web.Response:
    pool, err = _pool_required(request)
    if err:
        return err
    bucket = request.query.get("bucket", "day")
    if bucket not in _BUCKETS:
        return web.json_response({"error": "bucket must be one of " +
                                  ", ".join(_BUCKETS)}, status=400)
    conds, args = [], []
    kid = request.query.get("key_id", "all")
    if kid.isdigit():
        args.append(int(kid)); conds.append("u.key_id=$%d" % len(args))
    frm = request.query.get("from")
    if frm:
        args.append(frm); conds.append("u.created_at >= $%d::timestamptz" % len(args))
    to = request.query.get("to")
    if to:
        args.append(to); conds.append("u.created_at <= $%d::timestamptz" % len(args))
    where = ("WHERE " + " AND ".join(conds)) if conds else ""
    fmt = _BUCKETS[bucket]
    q = (f"SELECT to_char(u.created_at, '{fmt}') AS bucket, "
         f"       COALESCE(k.label, '(deleted)') AS label, "
         f"       COUNT(*) AS requests, "
         f"       COALESCE(SUM(u.prompt_tokens),0) AS prompt_tokens, "
         f"       COALESCE(SUM(u.completion_tokens),0) AS completion_tokens, "
         f"       COALESCE(SUM(u.total_tokens),0) AS total_tokens "
         f"FROM usage u LEFT JOIN api_keys k ON k.id = u.key_id {where} "
         "GROUP BY 1, 2 ORDER BY 1")
    try:
        rows = await pool.fetch(q, *args)
    except Exception as exc:
        return web.json_response({"error": {"message": str(exc)}}, status=400)
    return _jresp([dict(r) for r in rows])


# ----------------------------------------------------------- backend endpoints
async def _admin_list_backends(request: web.Request) -> web.Response:
    pool, err = _pool_required(request)
    if err:
        return err
    rows = await pool.fetch("SELECT id, name, kind, base_url, model, enabled, "
                            "created_at FROM backends ORDER BY kind, id")
    return _jresp([dict(r) for r in rows])


async def _admin_create_backend(request: web.Request) -> web.Response:
    pool, err = _pool_required(request)
    if err:
        return err
    body, rerr = await _read_json(request)
    if rerr:
        return web.json_response({"error": {"message": rerr}}, status=400)
    body = body or {}
    name = (body.get("name") or "").strip()
    kind = (body.get("kind") or "").strip()
    base_url = (body.get("base_url") or "").strip().rstrip("/")
    model = (body.get("model") or "").strip()
    enabled = bool(body.get("enabled", True))
    if not (name and kind in ("text", "vision") and base_url and model):
        return web.json_response(
            {"error": "name, kind(text|vision), base_url, model are required"}, status=400)
    try:
        row = await pool.fetchrow(
            "INSERT INTO backends (name, kind, base_url, model, enabled) "
            "VALUES ($1,$2,$3,$4,$5) RETURNING id", name, kind, base_url, model, enabled)
    except Exception as exc:
        return web.json_response({"error": {"message": str(exc)}}, status=400)
    if enabled:
        # "add = make active": disable any other enabled backend of the same kind
        await pool.execute("UPDATE backends SET enabled=FALSE "
                           "WHERE kind=$1 AND id <> $2", kind, row["id"])
    await _refresh_backends(request.app)
    return _jresp({"id": row["id"], "name": name, "kind": kind,
                   "base_url": base_url, "model": model, "enabled": enabled})


async def _admin_patch_backend(request: web.Request) -> web.Response:
    pool, err = _pool_required(request)
    if err:
        return err
    try:
        bid = int(request.match_info["id"])
    except (ValueError, KeyError):
        return web.json_response({"error": "bad id"}, status=400)
    body, rerr = await _read_json(request)
    if rerr:
        return web.json_response({"error": {"message": rerr}}, status=400)
    body = body or {}
    sets, args = [], []
    for key, col in (("name", "name"), ("kind", "kind"), ("base_url", "base_url"),
                     ("model", "model"), ("enabled", "enabled")):
        if key in body:
            v = body[key]
            if key == "base_url" and isinstance(v, str):
                v = v.strip().rstrip("/")
            args.append(v); sets.append(f"{col}=${len(args)}")
    if not sets:
        return web.json_response({"error": "nothing to update"}, status=400)
    args.append(bid)
    try:
        await pool.execute("UPDATE backends SET " + ", ".join(sets) +
                           " WHERE id=$%d" % len(args), *args)
    except Exception as exc:
        return web.json_response({"error": {"message": str(exc)}}, status=400)
    if body.get("enabled") is True:
        # enabling one makes it the sole active backend of its kind
        kind_val = await pool.fetchval("SELECT kind FROM backends WHERE id=$1", bid)
        if kind_val:
            await pool.execute("UPDATE backends SET enabled=FALSE "
                               "WHERE kind=$1 AND id <> $2", kind_val, bid)
    await _refresh_backends(request.app)
    return _jresp({"ok": True, "id": bid})


async def _admin_delete_backend(request: web.Request) -> web.Response:
    pool, err = _pool_required(request)
    if err:
        return err
    try:
        bid = int(request.match_info["id"])
    except (ValueError, KeyError):
        return web.json_response({"error": "bad id"}, status=400)
    await pool.execute("DELETE FROM backends WHERE id=$1", bid)
    await _refresh_backends(request.app)
    return _jresp({"ok": True, "id": bid})


# ------------------------------------------------------------------- middleware
@web.middleware
async def _auth_middleware(request: web.Request, handler):
    if request.path == "/health":
        return await handler(request)

    auth = request.headers.get("Authorization", "")
    bearer = auth[7:] if auth.startswith("Bearer ") else ""

    # Public endpoints: /admin UI shell + favicon (no auth).
    if request.path in ("/admin", "/favicon.ico"):
        return await handler(request)
    if request.path.startswith("/admin/api"):
        # login/logout are how you authenticate; no pre-auth required.
        if request.path in ("/admin/api/login", "/admin/api/logout"):
            return await handler(request)
        # username/password session (signed cookie) OR legacy admin API key
        if _valid_session(request.cookies.get("router_session")):
            return await handler(request)
        if ADMIN_API_KEY and secrets.compare_digest(bearer, ADMIN_API_KEY):
            return await handler(request)
        return web.json_response({"error": {"message": "unauthorized"}}, status=401)

    # end-user inference auth
    if DATABASE_URL:
        if not bearer:
            return web.json_response({"error": {"message": "unauthorized"}}, status=401)
        key_id = await _lookup_key(request.app, bearer)
        if key_id is None:
            return web.json_response({"error": {"message": "unauthorized"}}, status=401)
        request["key_id"] = key_id
        return await handler(request)

    # legacy single-key mode (no management DB configured)
    if API_KEY and secrets.compare_digest(bearer, API_KEY):
        request["key_id"] = None
        return await handler(request)
    return web.json_response({"error": {"message": "unauthorized"}}, status=401)


# ---------------------------------------------------------------------- app
async def _on_startup(app: web.Application):
    app["upstream"] = ClientSession(timeout=UPSTREAM_TIMEOUT)
    app["pool"] = None
    app["backends"] = {"text": None, "vision": None}
    await _init_pool(app)
    await _refresh_backends(app)


async def _on_cleanup(app: web.Application):
    await app["upstream"].close()
    await _close_pool(app)


def _require_config():
    missing = [k for k in ("TEXT_BASE_URL", "VISION_BASE_URL")
               if not os.environ.get(k)]
    if missing:
        raise SystemExit(
            "set env: " + ", ".join(missing) + " (see .env.example) before starting")


def build_app() -> web.Application:
    app = web.Application(middlewares=[_auth_middleware], client_max_size=MAX_BODY)
    app.router.add_get("/v1/models", _handle_models)
    app.router.add_post("/v1/chat/completions", _handle_chat_completions)
    app.router.add_post("/v1/responses", _handle_responses)
    app.router.add_get("/health", _handle_health)
    app.router.add_get("/favicon.ico", _handle_favicon)

    app.router.add_get("/admin", _handle_admin)
    app.router.add_post("/admin/api/login", _admin_login)
    app.router.add_post("/admin/api/logout", _admin_logout)
    app.router.add_get("/admin/api/keys", _admin_list_keys)
    app.router.add_post("/admin/api/keys", _admin_create_key)
    app.router.add_patch("/admin/api/keys/{id}", _admin_patch_key)
    app.router.add_delete("/admin/api/keys/{id}", _admin_delete_key)
    app.router.add_get("/admin/api/usage", _admin_usage)
    app.router.add_get("/admin/api/backends", _admin_list_backends)
    app.router.add_post("/admin/api/backends", _admin_create_backend)
    app.router.add_patch("/admin/api/backends/{id}", _admin_patch_backend)
    app.router.add_delete("/admin/api/backends/{id}", _admin_delete_backend)

    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    return app


if __name__ == "__main__":
    _require_config()
    print(f"modal router: text={TEXT_MODEL} vision={VISION_MODEL} "
          f"management={'on' if DATABASE_URL else 'off'} "
          f"listening on {HOST}:{PORT}")
    web.run_app(build_app(), host=HOST, port=PORT, print=None)
