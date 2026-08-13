# Ollama on Kubernetes (k3s/k8s)

Two ways to run Ollama: **single replica** (simplest) or **scaled to N replicas**
(concurrent requests spread across nodes). Both expose the same `ollama-service`
that the router uses as its vision backend.

> Example vision model used throughout this project: `qwen2.5vl` (a vision LLM).
> Pull it (or any vision model) after deploying.

---

## Option A — Single replica

One pod (optionally pinned to one node) with a ReadWriteOnce volume.

```bash
# 1. edit pvc-single.yaml -> set your storage class
kubectl apply -f namespace.yaml -f pvc-single.yaml
kubectl apply -f deployment-single.yaml
kubectl apply -f service.yaml

# 2. wait for ready
kubectl -n ollama rollout status deploy/ollama

# 3. pull the vision model into the pod's store
kubectl -n ollama exec deploy/ollama -- ollama pull qwen2.5vl:7b
```

The router `VISION_MODEL` example then uses `qwen2.5vl:7b`.

---

## Option B — Scaled to 3 replicas

Three pods, one per node, all sharing a **ReadWriteMany** model store. Upload the
models once; every pod serves from the same store.

### 1. Create an RWX volume + seed it
Your storage class must provide `ReadWriteMany` (NFS, CephFS, Longhorn, ...).

```bash
kubectl apply -f namespace.yaml
kubectl apply -f pvc-scaled.yaml            # RWX, 120Gi
```

If you already run a single Ollama (its RWO volume has your models), **seed** the
RWX volume once with a copy pod, then delete it:

```bash
kubectl apply -f - <<'EOF'
apiVersion: v1
kind: Pod
metadata:
  name: ollama-seed
  namespace: ollama
spec:
  restartPolicy: Never
  containers:
    - name: seed
      image: busybox
      command: ["/bin/sh","-c","cp -a /old/. /new/"]
      volumeMounts:
        - { name: old, mountPath: /old, readOnly: true }
        - { name: new, mountPath: /new }
  volumes:
    - { name: old, persistentVolumeClaim: { claimName: ollama-model-cache, readOnly: true } }
    - { name: new, persistentVolumeClaim: { claimName: ollama-model-cache-rwx } }
EOF
kubectl -n ollama wait --for=jsonpath='{.status.phase}'=Succeeded pod/ollama-seed
kubectl -n ollama delete pod ollama-seed
```

If the RWX volume is empty (fresh), pull models once through any pod in step 3.

### 2. Deploy 3 replicas + service
```bash
kubectl apply -f deployment-scaled.yaml     # replicas 3, RWX, anti-affinity
kubectl apply -f service.yaml
kubectl -n ollama rollout status deploy/ollama   # waits for 3/3 on 3 nodes
```

### 3. Pull models into the shared store (once)
```bash
kubectl -n ollama exec deploy/ollama -- ollama pull qwen2.5vl:7b
# optionally a 32k-context tag for large image/context jobs:
kubectl -n ollama exec deploy/ollama -- ollama pull qwen2.5vl:32k
```

### 4. (Recommended) VS Code-style large-context vision tag
Some clients send very large context (e.g. question + history + image). Raise the
context by creating a tag with a bigger `num_ctx`:

```bash
kubectl -n ollama exec deploy/ollama -- ollama create qwen2.5vl:32k -f - <<'EOF'
FROM qwen2.5vl:7b
PARAMETER num_ctx 32768
EOF
```

---

## GOTCHA: model-name mismatch in an init container
If your deployment template has an **init container** that checks `ollama list | grep
<some-model>` and pulls if absent, a scaled rollout can trigger a large re-download
on **every** replica if the exact model name is not present. Two ways around it:

- Don't add such an init container; pull models explicitly (as above).
- Or pre-create the expected name as a cheap alias so the check passes:
  ```bash
  kubectl -n ollama exec deploy/ollama -- ollama cp qwen3.6 qwen3.6-35b-a3b
  ```

---

## Verify
```bash
# all pods one-per-node
kubectl -n ollama get pods -o wide

# the service answers (in cluster) or your LB (outside):
kubectl -n ollama get svc ollama-service
curl http://<VIP-or-svc>:11434/api/tags     # should list your models
```

## Router wiring
Point `VISION_BASE_URL` + `VISION_MODEL` in `.env` at Ollama:

```
VISION_BASE_URL=http://ollama-service.ollama.svc.cluster.local:11434/v1   # k8s
VISION_MODEL=qwen2.5vl:32k
```
