# A whole small Kubernetes in one container, for a WSL kernel without bridge networking.
FROM alpine:3.22 AS tools
ARG CNI=v1.10.0
RUN apk add --no-cache curl && cd /tmp \
 && base=https://github.com/containernetworking/plugins/releases/download/$CNI \
 && curl -fsSLO $base/cni-plugins-linux-amd64-$CNI.tgz \
 && curl -fsSLO $base/cni-plugins-linux-amd64-$CNI.tgz.sha256 \
 && sha256sum -c cni-plugins-linux-amd64-$CNI.tgz.sha256 \
 && mkdir /cni && tar -xzf cni-plugins-linux-amd64-$CNI.tgz -C /cni ./ptp ./host-local ./loopback

# The cluster has no internet, so its own images come along.
RUN cd /tmp && base=https://github.com/k3s-io/k3s/releases/download/v1.37.4%2Bk3s1 \
 && curl -fsSLO $base/k3s-airgap-images-amd64.tar.zst && curl -fsSLO $base/sha256sum-amd64.txt \
 && grep airgap-images-amd64.tar.zst sha256sum-amd64.txt | sha256sum -c \
 && mkdir /images && mv k3s-airgap-images-amd64.tar.zst /images/

FROM rancher/k3s:v1.37.4-k3s1
COPY --from=tools /cni /opt/cni/bin
COPY --from=tools /images /local/images
COPY start.sh ptp.conflist entry.yaml /local/
ENTRYPOINT ["/bin/sh", "/local/start.sh"]
