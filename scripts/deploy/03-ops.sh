#!/usr/bin/env bash
# Daily SQLite backup, disk alerts, certificate renewal check.
# Idempotent: re-running replaces the scripts and dedupes the crontab lines.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

echo "== install cron =="
dpkg -s cron >/dev/null 2>&1 || apt-get install -y -qq cron >/dev/null
systemctl enable --now cron >/dev/null 2>&1 || true

echo "== backup script =="
cat >/usr/local/bin/trainforge-backup.sh <<'SH'
#!/bin/sh
set -eu
cd /opt/yolo_model_factory
docker compose exec -T api python3.10 - <<'PY'
import datetime, pathlib, sqlite3
src = sqlite3.connect('/data/registry/factory.db')
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
target = pathlib.Path('/data/registry/backups') / f'factory.{stamp}.db'
target.parent.mkdir(parents=True, exist_ok=True)
dst = sqlite3.connect(target)
src.backup(dst)
dst.close(); src.close()
print(target)
PY
ls -1t /srv/yolo-factory/data/registry/backups/factory.*.db 2>/dev/null | tail -n +15 | xargs -r rm -f
SH
chmod +x /usr/local/bin/trainforge-backup.sh

echo "== disk check script =="
cat >/usr/local/bin/trainforge-disk-check.sh <<'SH'
#!/bin/sh
used=$(df --output=pcent / | tail -1 | tr -dc '0-9')
if [ "${used:-0}" -ge 80 ]; then
  logger -t trainforge "WARNING: root filesystem ${used}% used"
fi
exit 0
SH
chmod +x /usr/local/bin/trainforge-disk-check.sh

echo "== cert check script =="
cat >/usr/local/bin/trainforge-cert-check.sh <<'SH'
#!/bin/sh
# A silently expired certificate makes the site unreachable for everyone.
cert=/srv/yolo-factory/tls/fullchain.pem
[ -f "$cert" ] || { logger -t trainforge "ERROR: certificate missing"; exit 1; }
if ! openssl x509 -in "$cert" -noout -checkend 604800 >/dev/null 2>&1; then
  logger -t trainforge "ERROR: TLS certificate expires within 7 days"
  certbot renew --quiet || logger -t trainforge "ERROR: certbot renew failed"
  exit 1
fi
exit 0
SH
chmod +x /usr/local/bin/trainforge-cert-check.sh

echo "== crontab =="
CRON_TMP=$(mktemp)
crontab -l 2>/dev/null | grep -vE 'trainforge-(backup|disk-check|cert-check)\.sh' >"$CRON_TMP" || true
cat >>"$CRON_TMP" <<'CRON'
20 3 * * * /usr/local/bin/trainforge-backup.sh >> /var/log/trainforge-backup.log 2>&1
0 * * * * /usr/local/bin/trainforge-disk-check.sh
0 6 * * * /usr/local/bin/trainforge-cert-check.sh
CRON
crontab "$CRON_TMP"
rm -f "$CRON_TMP"
crontab -l

echo "== timers =="
systemctl list-timers --all 2>/dev/null | grep -i certbot || echo "no certbot timer (renewal falls back to the daily cron check)"
