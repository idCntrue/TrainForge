#!/usr/bin/env bash
# Server bootstrap for TrainForge on Debian 12 (2 vCPU / 800 MB / 40 GB).
# Idempotent: safe to re-run.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

echo "== apt update =="
apt-get update -qq
apt-get install -y -qq ca-certificates curl gnupg openssl jq >/dev/null

echo "== docker official repo =="
install -m 0755 -d /etc/apt/keyrings
if [ ! -f /etc/apt/keyrings/docker.asc ]; then
  curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc
fi
chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
  >/etc/apt/sources.list.d/docker.list
apt-get update -qq
apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin >/dev/null

echo "== versions =="
docker --version
docker compose version

echo "== swap -> 4G =="
CUR=$(swapon --show=SIZE --noheadings --bytes 2>/dev/null | head -1 | tr -dc '0-9' || true)
if [ "${CUR:-0}" -lt 3800000000 ]; then
  swapoff /swapfile 2>/dev/null || true
  rm -f /swapfile
  if ! fallocate -l 4G /swapfile 2>/dev/null; then
    dd if=/dev/zero of=/swapfile bs=1M count=4096 status=none
  fi
  chmod 600 /swapfile
  mkswap /swapfile >/dev/null
  swapon /swapfile
fi
grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >>/etc/fstab
sysctl -w vm.swappiness=10 >/dev/null
grep -q '^vm.swappiness' /etc/sysctl.conf || echo 'vm.swappiness=10' >>/etc/sysctl.conf

echo "== docker log limits =="
mkdir -p /etc/docker
cat >/etc/docker/daemon.json <<'EOF'
{
  "log-driver": "json-file",
  "log-opts": { "max-size": "50m", "max-file": "3" }
}
EOF
systemctl enable docker >/dev/null 2>&1 || true
systemctl restart docker
sleep 2

echo "== directories =="
mkdir -p /srv/yolo-factory/data /srv/yolo-factory/models /srv/yolo-factory/tls /opt/yolo_model_factory

echo "== summary =="
docker info --format '{{.ServerVersion}} storage={{.Driver}} root={{.DockerRootDir}}'
free -m
df -h /
