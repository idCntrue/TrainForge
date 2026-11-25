# Web image built from a frontend bundle that was produced elsewhere.
#
# The canonical build is docker/web.Dockerfile, which runs npm ci + vite build
# inside the image. On the 800 MB deployment host that build competes with the
# running api container for RAM and can drop the SSH session, so the deploy
# path builds the bundle on a dev machine instead.
#
# Expected build context (a directory WITHOUT the repo's .dockerignore, because
# that file excludes frontend/dist):
#   <ctx>/Dockerfile              <- this file
#   <ctx>/html/                   <- contents of frontend/dist
#   <ctx>/nginx.conf              <- docker/nginx.conf
#   <ctx>/nginx.tls.conf          <- docker/nginx.tls.conf
#   <ctx>/web-entrypoint.sh       <- docker/web-entrypoint.sh
#
# Build:
#   docker build -t yolo-model-factory-web:$TAG <ctx>
FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/templates/http.conf
COPY nginx.tls.conf /etc/nginx/templates/tls.conf
COPY web-entrypoint.sh /usr/local/bin/web-entrypoint.sh
RUN chmod +x /usr/local/bin/web-entrypoint.sh
COPY html /usr/share/nginx/html

EXPOSE 80 443
ENTRYPOINT ["/usr/local/bin/web-entrypoint.sh"]
HEALTHCHECK --interval=20s --timeout=3s --start-period=10s --retries=3 \
  CMD wget -q -O /dev/null http://127.0.0.1/healthz || exit 1
