#!/bin/sh
# This container has no network of its own (`--network none`), so it cannot affect the computer.
# Three things a normal cluster gets from kernel parts that are missing here:
#  - pods are joined to the node by direct links (the `ptp` plugin) instead of a bridge
#  - without kube-proxy, service addresses do not work. The two that Kubernetes itself needs, its
#    API and DNS, are given to this machine directly
#  - everything else reaches pods by name ("headless" services) or through the ingress, which
#    talks to pods without using service addresses
set -e
ip link set lo up
ip link add node0 type veth peer name node1
ip addr add 10.99.0.1/24 dev node0
ip link set node0 up
ip link set node1 up
ip route add default via 10.99.0.2 dev node0
ip addr add 10.43.0.1/32 dev lo
ip addr add 10.43.0.10/32 dev lo
mkdir -p /etc/cni/net.d /var/lib/rancher/k3s/server/manifests
cp /local/ptp.conflist /etc/cni/net.d/10-direct.conflist
mkdir -p /var/lib/rancher/k3s/agent/images
cp -n /local/images/* /var/lib/rancher/k3s/agent/images/
cp /local/entry.yaml /var/lib/rancher/k3s/server/manifests/
exec k3s server --node-ip 10.99.0.1 --https-listen-port 443 \
  --flannel-backend none --disable-network-policy --disable-kube-proxy --disable servicelb \
  --kube-apiserver-arg enable-aggregator-routing=true \
  --write-kubeconfig-mode 644
