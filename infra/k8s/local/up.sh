#!/bin/bash
# Start the local cluster and put DriftGuard on it. Safe to run again.
set -e
cd "$(dirname "$0")"
name=driftguard-k8s
k() { docker exec -i $name kubectl "$@"; }

docker build --network host -q -t driftguard-k3s . > /dev/null
if [ -z "$(docker ps -q -f name=^$name$)" ]; then
  docker rm -f $name > /dev/null 2>&1 || true
  docker run -d --name $name --hostname node --privileged --network none \
    --tmpfs /run --tmpfs /var/run -v $name:/var/lib/rancher/k3s driftguard-k3s > /dev/null
fi
echo "Waiting for the cluster..."
until k get node node 2> /dev/null | grep -q " Ready"; do sleep 2; done
until k -n kube-system get deployment coredns > /dev/null 2>&1; do sleep 2; done
# DNS answers on the machine's own address, because service addresses do not work here.
k -n kube-system patch deployment coredns --type merge \
  -p '{"spec":{"strategy":{"type":"Recreate","rollingUpdate":null},"template":{"spec":{"hostNetwork":true}}}}'

echo "Copying images into the cluster..."
for image in postgres:17-alpine redis:8-alpine driftguard-demo-app:latest; do
  docker save $image | docker exec -i $name ctr -n k8s.io images import - > /dev/null
done
echo "Starting DriftGuard (the first start trains a small model)..."
docker cp -q .. $name:/tmp/k8s
k apply -k /tmp/k8s
k -n driftguard wait --for=condition=complete job/setup --timeout=900s
k -n driftguard rollout status deployment/api --timeout=300s
k -n kube-system rollout status deployment/traefik deployment/metrics-server --timeout=300s
k -n driftguard get pods,hpa
