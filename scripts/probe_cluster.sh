#!/usr/bin/env bash
# Namespace-scoped only; the account cannot list cluster-wide resources.
set -u
NS="${1:-safia-bokreta}"
echo "== pvc =="; kubectl get pvc -n "$NS"
echo "== pods (images, gpu) =="
kubectl get pods -n "$NS" -o custom-columns='NAME:.metadata.name,IMAGE:.spec.containers[*].image,GPU:.spec.containers[*].resources.limits.nvidia\.com/gpu' | head -20
echo "== services =="; kubectl get svc -n "$NS"
echo "== quota =="; kubectl get resourcequota -n "$NS" 2>/dev/null
echo "== kfp env =="; env | grep -iE 'kfp|ml-pipeline|minio|aws|s3' | sed 's/=.*KEY.*/=***/' 
echo "== docker =="; command -v docker || echo "no docker"
echo "== disk =="; df -h "$HOME" | tail -1
