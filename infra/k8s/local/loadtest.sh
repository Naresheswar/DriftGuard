#!/bin/bash
# Send 150 payments a second for 8 minutes and watch the number of copies. One copy is killed
# halfway through each part, to see whether anyone notices.
cd "$(dirname "$0")"
k() { docker exec -i driftguard-k8s kubectl -n driftguard "$@"; }
k delete job loadtest --ignore-not-found > /dev/null
k apply -f - < ../loadtest.yaml > /dev/null
start=$(date +%s)
killed=0
while true; do
  seconds=$(($(date +%s) - start))
  echo "$seconds s  copies: $(k get deployment api -o jsonpath='{.status.readyReplicas} ready of {.status.replicas}')  cpu: $(k get hpa api -o jsonpath='{.status.currentMetrics[0].resource.current.averageUtilization}')% of the request"
  if [ $((seconds / 180)) -gt $killed ] && [ $killed -lt 2 ]; then
    killed=$((killed + 1))
    victim=$(k get pods -l app=api --field-selector status.phase=Running -o name | head -1)
    echo "  killing $victim"
    k delete "$victim" --grace-period=0 --force > /dev/null 2>&1
  fi
  state=$(k get job loadtest -o jsonpath='{.status.conditions[?(@.status=="True")].type}')
  case "$state" in *Complete*|*Failed*) break ;; esac
  sleep 15
done
k logs job/loadtest | tail -12
