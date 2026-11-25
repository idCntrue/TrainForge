#!/bin/sh
set -eu

# TLS is opt-in: set TLS_ENABLED=1 and mount fullchain.pem/privkey.pem into
# /etc/nginx/tls. Without it the container keeps the plain-HTTP config so
# existing single-host installs keep working after an upgrade.
if [ "${TLS_ENABLED:-0}" = "1" ]; then
  TLS_CERT_PATH=${TLS_CERT_PATH:-/etc/nginx/tls/fullchain.pem}
  TLS_KEY_PATH=${TLS_KEY_PATH:-/etc/nginx/tls/privkey.pem}
  if [ ! -f "$TLS_CERT_PATH" ] || [ ! -f "$TLS_KEY_PATH" ]; then
    echo "TLS_ENABLED=1 but certificate files are missing:" >&2
    echo "  cert: $TLS_CERT_PATH" >&2
    echo "  key:  $TLS_KEY_PATH" >&2
    exit 1
  fi
  cp /etc/nginx/templates/tls.conf /etc/nginx/conf.d/default.conf
  # The template hardcodes the mount path; honour a customised path instead of
  # validating it above and then ignoring it.
  if [ "$TLS_CERT_PATH" != "/etc/nginx/tls/fullchain.pem" ]; then
    sed -i "s|/etc/nginx/tls/fullchain.pem|$TLS_CERT_PATH|g" /etc/nginx/conf.d/default.conf
  fi
  if [ "$TLS_KEY_PATH" != "/etc/nginx/tls/privkey.pem" ]; then
    sed -i "s|/etc/nginx/tls/privkey.pem|$TLS_KEY_PATH|g" /etc/nginx/conf.d/default.conf
  fi
  echo "TrainForge web: HTTPS enabled (cert $TLS_CERT_PATH)"
else
  cp /etc/nginx/templates/http.conf /etc/nginx/conf.d/default.conf
  echo "TrainForge web: plain HTTP (set TLS_ENABLED=1 to terminate TLS here)"
fi

exec nginx -g 'daemon off;'
