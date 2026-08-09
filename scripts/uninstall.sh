#!/usr/bin/env bash
# Remove llm-modal-router (namespace + all resources).
set -euo pipefail
kubectl delete namespace llm-modal-router --wait=false
echo "done"
