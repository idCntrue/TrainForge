#!/usr/bin/env bash
# Extract the deployment package, write the server .env, and issue the TLS cert.
# Must run before the containers start: the web entrypoint exits when
# TLS_ENABLED=1 and the certificate files are missing.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

DOMAIN="${DOMAIN:-188-239-20-49.sslip.io}"
ARCHIVE="${ARCHIVE:-/tmp/trainforge-deploy.tar.gz}"

echo "== extract $ARCHIVE =="
test -f "$ARCHIVE"
mkdir -p /opt
rm -rf /opt/yolo_model_factory.old
if [ -d /opt/yolo_model_factory ]; then mv /opt/yolo_model_factory /opt/yolo_model_factory.old; fi
tar -xzf "$ARCHIVE" -C /opt
cd /opt/yolo_model_factory
[ -f configs/system.docker.yaml ]
[ -f docker/web-entrypoint.sh ]
echo "extracted: $(find . -type f | wc -l) files"

echo "== .env =="
cat >.env <<'EOF'
# TrainForge on Tencent Lighthouse: 2 vCPU / 800 MB RAM / 40 GB disk, Debian 12.
DATA_DIR=/srv/yolo-factory/data
MODEL_DIR=/srv/yolo-factory/models
WEB_PORT=80
WEB_TLS_PORT=443
IMAGE_TAG=tf-2026-11-18

CORS_ALLOWED_ORIGINS=

# 800 MB host: leave roughly 100 MB for the kernel, dockerd and nginx.
API_MEMORY_LIMIT=700m
API_CPU_LIMIT=2
API_SHM_SIZE=128m
API_PIDS_LIMIT=160

CPU_TRAINING_THREADS=1
CPU_DETECT_MAX_BATCH=1
CPU_SEGMENT_MAX_BATCH=1
CPU_TRAINING_MAX_IMAGE_SIZE=320
GPU_DETECT_MAX_BATCH=1
GPU_SEGMENT_MAX_BATCH=1
GPU_TRAINING_MAX_IMAGE_SIZE=320
GPU_ALLOWED_DEVICES=

# Gateway still accepts 20 GiB, the app stops at 4 GiB so one upload cannot fill the disk.
YOLO_FACTORY_MAX_UPLOAD_BYTES=4294967296
MODEL_GATE_TIMEOUT_SECONDS=600
DATABASE_BACKUP_RETENTION=7
HEALTH_GPU_PROBE_TIMEOUT_SECONDS=1
TRAINING_MIN_FREE_DISK_GB=8
TRAINING_MIN_FREE_DISK_PERCENT=10

TLS_ENABLED=1
TLS_DIR=/srv/yolo-factory/tls
EOF
chmod 600 .env

echo "== certbot =="
apt-get install -y -qq certbot >/dev/null
if [ ! -d "/etc/letsencrypt/live/$DOMAIN" ]; then
  certbot certonly --standalone --non-interactive --agree-tos \
    --register-unsafely-without-email -d "$DOMAIN" 2>&1 | tail -15
fi
install -m 600 "/etc/letsencrypt/live/$DOMAIN/fullchain.pem" /srv/yolo-factory/tls/fullchain.pem
install -m 600 "/etc/letsencrypt/live/$DOMAIN/privkey.pem" /srv/yolo-factory/tls/privkey.pem

mkdir -p /etc/letsencrypt/renewal-hooks/deploy
cat >/etc/letsencrypt/renewal-hooks/deploy/trainforge.sh <<HOOK
#!/bin/sh
set -e
install -m 600 /etc/letsencrypt/live/$DOMAIN/fullchain.pem /srv/yolo-factory/tls/fullchain.pem
install -m 600 /etc/letsencrypt/live/$DOMAIN/privkey.pem /srv/yolo-factory/tls/privkey.pem
cd /opt/yolo_model_factory && docker compose restart web
HOOK
chmod +x /etc/letsencrypt/renewal-hooks/deploy/trainforge.sh

echo "== cert summary =="
openssl x509 -in /srv/yolo-factory/tls/fullchain.pem -noout -subject -dates
ls -l /srv/yolo-factory/tls
