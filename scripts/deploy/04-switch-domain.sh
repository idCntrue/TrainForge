#!/bin/sh
# Point TrainForge at a domain and give it a certificate that renews itself.
#
# Usage: 04-switch-domain.sh <domain>
#
# Issues through the nginx webroot instead of `certbot --standalone`, so the
# site keeps answering while the CA validates: the web container owns port 80
# and standalone would need it back, which only worked during first bootstrap.
#
# Idempotent: re-running with the same domain just re-checks and reinstalls.
set -eu

DOMAIN=${1:?usage: 04-switch-domain.sh <domain>}
APP_DIR=${APP_DIR:-/opt/yolo_model_factory}
DATA_ROOT=${DATA_ROOT:-/srv/yolo-factory}
TLS_DIR=${TLS_DIR:-$DATA_ROOT/tls}
WEBROOT=${CERTBOT_WEBROOT:-$DATA_ROOT/certbot-webroot}
HOOK=/etc/letsencrypt/renewal-hooks/deploy/trainforge.sh
ENV_FILE="$APP_DIR/.env"

log() { printf '\n== %s\n' "$*"; }

case "$DOMAIN" in
  *[!a-zA-Z0-9.-]*) echo "not a domain: $DOMAIN" >&2; exit 2 ;;
esac

log "resolving $DOMAIN"
PUBLIC_IP=$(curl -fsS --max-time 10 https://api.ipify.org || true)
RESOLVED=$(getent hosts "$DOMAIN" | awk '{print $1}' | head -n 1 || true)
echo "public=$PUBLIC_IP resolved=${RESOLVED:-<none>}"
if [ -z "$RESOLVED" ]; then
  echo "$DOMAIN does not resolve yet; add an A record first" >&2
  exit 1
fi
if [ -n "$PUBLIC_IP" ] && [ "$RESOLVED" != "$PUBLIC_IP" ]; then
  echo "WARNING: $DOMAIN points at $RESOLVED, this host is $PUBLIC_IP" >&2
  echo "HTTP-01 validation will fail until the A record is fixed" >&2
  exit 1
fi

log "preparing webroot"
mkdir -p "$WEBROOT/.well-known/acme-challenge"
chmod 755 "$WEBROOT" "$WEBROOT/.well-known" "$WEBROOT/.well-known/acme-challenge"

log "recording $DOMAIN in $ENV_FILE"
touch "$ENV_FILE"
if grep -q '^DOMAIN=' "$ENV_FILE"; then
  sed -i "s|^DOMAIN=.*|DOMAIN=$DOMAIN|" "$ENV_FILE"
else
  echo "DOMAIN=$DOMAIN" >> "$ENV_FILE"
fi
if grep -q '^CERTBOT_WEBROOT=' "$ENV_FILE"; then
  sed -i "s|^CERTBOT_WEBROOT=.*|CERTBOT_WEBROOT=$WEBROOT|" "$ENV_FILE"
else
  echo "CERTBOT_WEBROOT=$WEBROOT" >> "$ENV_FILE"
fi

log "applying compose config (web keeps running; no rebuild)"
cd "$APP_DIR"
docker compose up -d --no-build web

log "issuing certificate for $DOMAIN via webroot"
if [ -d "/etc/letsencrypt/live/$DOMAIN" ]; then
  certbot certonly --webroot -w "$WEBROOT" -d "$DOMAIN" --cert-name "$DOMAIN" \
    --non-interactive --agree-tos --register-unsafely-without-email --force-renewal
else
  certbot certonly --webroot -w "$WEBROOT" -d "$DOMAIN" --cert-name "$DOMAIN" \
    --non-interactive --agree-tos --register-unsafely-without-email
fi

log "installing certificate"
install -m 600 "/etc/letsencrypt/live/$DOMAIN/fullchain.pem" "$TLS_DIR/fullchain.pem"
install -m 600 "/etc/letsencrypt/live/$DOMAIN/privkey.pem" "$TLS_DIR/privkey.pem"

log "writing renewal hook"
mkdir -p "$(dirname "$HOOK")"
cat > "$HOOK" <<'HOOK_EOF'
#!/bin/sh
# Installed by 04-switch-domain.sh: certbot renews the lineage, this copies the
# new files into the directory the web container mounts, then reloads nginx.
set -eu
APP_DIR=${APP_DIR:-/opt/yolo_model_factory}
TLS_DIR=${TLS_DIR:-/srv/yolo-factory/tls}
DOMAIN=$(sed -n 's/^DOMAIN=//p' "$APP_DIR/.env" 2>/dev/null | tail -n 1 || true)
if [ -n "${DOMAIN:-}" ] && [ -d "/etc/letsencrypt/live/$DOMAIN" ]; then
  LIVE="/etc/letsencrypt/live/$DOMAIN"
else
  LIVE=$(ls -d /etc/letsencrypt/live/*/ 2>/dev/null | head -n 1)
fi
[ -n "${LIVE:-}" ] || { echo "no letsencrypt lineage found" >&2; exit 1; }
install -m 600 "$LIVE/fullchain.pem" "$TLS_DIR/fullchain.pem"
install -m 600 "$LIVE/privkey.pem" "$TLS_DIR/privkey.pem"
cd "$APP_DIR"
docker compose exec -T web nginx -s reload || docker compose restart web
HOOK_EOF
chmod 755 "$HOOK"

log "reloading nginx with the new certificate"
docker compose exec -T web nginx -s reload

log "verifying"
curl -fsS --max-time 10 --resolve "$DOMAIN:443:127.0.0.1" "https://$DOMAIN/api/health" && echo
echo "certificate for $DOMAIN installed in $TLS_DIR"
