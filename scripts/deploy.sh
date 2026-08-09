#!/usr/bin/env bash
# Deploy llm-modal-router to Kubernetes (k3s/k8s).
set -euo pipefail
cd "$(dirname "$0")/.."

echo ">> applying manifests (namespace/configmaps/deployment/service)"
kubectl apply -f manifests/namespace.yaml
kubectl apply -f manifests/configmap-script.yaml
kubectl apply -f manifests/configmap-config.yaml
# secret.yaml must exist (created from secret.example.yaml + your own token)
if [ ! -f manifests/secret.yaml ]; then
  echo "ERROR: manifests/secret.yaml not found."
  echo "  cp manifests/secret.example.yaml manifests/secret.yaml"
  echo "  and set ROUTER_API_KEY to a strong base64 token, then re-run."
  exit 1
fi
kubectl apply -f manifests/secret.yaml
kubectl apply -f manifests/deployment.yaml
kubectl apply -f manifests/service.yaml

echo ">> waiting for rollout"
kubectl rollout status deploy/llm-modal-router -n llm-modal-router --timeout=300s

echo ">> status"
kubectl get pods,svc -n llm-modal-router
