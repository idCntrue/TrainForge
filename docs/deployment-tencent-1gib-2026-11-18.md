# TrainForge 部署到腾讯云轻量（2 核 / 1 GiB / 40 GB，新加坡）

日期：2026-11-18
服务器：Debian 12，公网 IP `188.239.20.49`，私有 IP `172.31.8.25`，流量包 1024 GB，峰值带宽 30 Mbit/s。

## 0. 结论

| 项 | 判断 |
|---|---|
| 多人登录、上传数据集、标注、审核 | 可以 |
| 服务器上训练 | 不做。2 核 1 GiB 无 GPU，训练放本地 |
| SAM 自动分割 / 模型推理 / 模型门禁 | 不做。内存不够，会 OOM |
| 视频上传后抽帧 | 不推荐。抽帧吃 CPU/内存，建议本地抽好再传图片 |
| 必须做的三件事 | 4 GB swap、容器内存上限、HTTPS |

依据：
- 本机实测 API 空载 RSS ≈ **186 MB**（Windows，Python 3.10，仅健康检查，未打开页面、未跑推理）——这是当前唯一实测数字，服务器上的实际占用需上线后用 `docker stats` 复核。
- 依赖里 `ultralytics` / `torch` / `cv2` 都是延迟导入，API 启动不加载模型，所以空载能压到 1 GiB 以内；一旦触发 SAM 或推理就会把内存打满。

## 1. 目标架构

```
公网 80/443
   └─ web 容器（nginx，TLS 终结，反向代理 /api）
        └─ api 容器（uvicorn，1 worker）
             ├─ SQLite  /srv/yolo-factory/data/registry/factory.db
             └─ 数据    /srv/yolo-factory/data/{frame-batches,dataset-releases,...}
```

- 单机 Docker Compose，两个容器，与仓库现有 `compose.yaml` 一致。
- 数据全部落在 `/srv/yolo-factory/data`，更新代码不动数据。
- 本地训练通过 `scripts/sync-cloud-data.ps1` 把 DB + 数据目录同步到 `D:\YOLO_DATA`。

## 2. 这台服务器的 `.env`

复制 `.env.docker.example` 后按下面取值：

```dotenv
DATA_DIR=/srv/yolo-factory/data
MODEL_DIR=/srv/yolo-factory/models
WEB_PORT=80
WEB_TLS_PORT=443
IMAGE_TAG=tf-2026-11-18

# 1 GiB 宿主机的硬限制：给系统、Docker 守护进程和 nginx 留出约 300 MB
API_MEMORY_LIMIT=700m
API_CPU_LIMIT=2
API_SHM_SIZE=128m
API_PIDS_LIMIT=160

CORS_ALLOWED_ORIGINS=

# 40 GB 系统盘，网关仍按 20 GiB 放行，但应用层限制在 4 GiB，防止一次上传打满磁盘
YOLO_FACTORY_MAX_UPLOAD_BYTES=4294967296

CPU_TRAINING_THREADS=1
CPU_DETECT_MAX_BATCH=1
CPU_SEGMENT_MAX_BATCH=1
CPU_TRAINING_MAX_IMAGE_SIZE=320
GPU_ALLOWED_DEVICES=

MODEL_GATE_TIMEOUT_SECONDS=600
DATABASE_BACKUP_RETENTION=7
HEALTH_GPU_PROBE_TIMEOUT_SECONDS=1
TRAINING_MIN_FREE_DISK_GB=8
TRAINING_MIN_FREE_DISK_PERCENT=10

# TLS：证书放在宿主机目录，由 compose 只读挂载进 web 容器
TLS_ENABLED=1
TLS_DIR=/srv/yolo-factory/tls
```

注意事项：
- `API_MEMORY_LIMIT` 以下不要再压，Python + cv2 空载就到 180 MB 左右，压到 512m 后一次大图标注就可能被 OOM 杀掉。
- `YOLO_FACTORY_MAX_UPLOAD_BYTES` 只是应用层限制；nginx 仍是 20g。真正打满磁盘前，靠容量监控（第 7 节）。
- 不需要训练，所以 `CPU_TRAINING_*` / `GPU_*` 只是为了满足配置校验，取最小值。

## 3. 首次部署步骤

### 3.1 服务器初始化（root）

```bash
apt-get update
apt-get install -y ca-certificates curl git openssl

# Docker 官方源（Debian 12 = bookworm）
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
  > /etc/apt/sources.list.d/docker.list
apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

### 3.2 swap（1 GiB 内存必须做）

```bash
fallocate -l 4G /swapfile
chmod 600 /swapfile
mkswap /swapfile
swapon /swapfile
grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
sysctl -w vm.swappiness=10
grep -q '^vm.swappiness' /etc/sysctl.conf || echo 'vm.swappiness=10' >> /etc/sysctl.conf
free -h   # 确认 Swap 4.0Gi
```

### 3.3 Docker 日志上限（40 GB 盘，必须限制）

```bash
cat >/etc/docker/daemon.json <<'EOF'
{
  "log-driver": "json-file",
  "log-opts": { "max-size": "50m", "max-file": "3" }
}
EOF
systemctl restart docker
```

### 3.4 目录

```bash
mkdir -p /srv/yolo-factory/data /srv/yolo-factory/models /srv/yolo-factory/tls
```

### 3.5 代码上传

本机（Windows）：

```powershell
cd "C:\Users\chenNuo\Desktop\YOLO识别\yolo_model_factory"
powershell -ExecutionPolicy Bypass -File .\scripts\package-deploy.ps1 -OutputPath "$env:TEMP\trainforge-deploy.tar.gz"
scp "$env:TEMP\trainforge-deploy.tar.gz" root@188.239.20.49:/tmp/
```

不要在服务器上 `git clone`：当前工作区有大量未提交改动（认证系统、P0/P1 修复），远端仓库落后。打包脚本会把工作区内容打成 tar.gz，并排除 `.env`、数据库、模型、`node_modules`、`dist`。

服务器：

```bash
tar -xzf /tmp/trainforge-deploy.tar.gz -C /opt
cd /opt/yolo_model_factory
cp .env.docker.example .env
# 按第 2 节编辑 .env
chmod 600 .env
```

### 3.6 HTTPS 证书（必须先于容器启动）

`web` 容器启动时如果 `TLS_ENABLED=1` 而证书不存在，entrypoint 会直接退出。所以先发证书。

有域名（推荐）：

1. 域名 A 记录指向 `188.239.20.49`（新加坡节点不需要备案）。
2. 安装并申请证书（此时 80 端口空闲）：

```bash
apt-get install -y certbot
certbot certonly --standalone -d train.example.com --agree-tos -m you@example.com --non-interactive
```

没有域名（临时方案）：用 sslip.io 的公共通配 DNS，主机名填 `188-239-20-49.sslip.io`，其余步骤相同。这是第三方 DNS 服务，能用但不是长期方案；拿到正式域名后换发证书即可。

复制证书并设置续期钩子：

```bash
DOMAIN=train.example.com   # 或 188-239-20-49.sslip.io
install -m 600 /etc/letsencrypt/live/$DOMAIN/fullchain.pem /srv/yolo-factory/tls/fullchain.pem
install -m 600 /etc/letsencrypt/live/$DOMAIN/privkey.pem   /srv/yolo-factory/tls/privkey.pem

mkdir -p /etc/letsencrypt/renewal-hooks/deploy
cat >/etc/letsencrypt/renewal-hooks/deploy/trainforge.sh <<EOF
#!/bin/sh
set -e
install -m 600 /etc/letsencrypt/live/$DOMAIN/fullchain.pem /srv/yolo-factory/tls/fullchain.pem
install -m 600 /etc/letsencrypt/live/$DOMAIN/privkey.pem   /srv/yolo-factory/tls/privkey.pem
cd /opt/yolo_model_factory && docker compose restart web
EOF
chmod +x /etc/letsencrypt/renewal-hooks/deploy/trainforge.sh
```

说明：仓库里的 TLS 配置读取的是容器内固定路径 `/etc/nginx/tls/*.pem`，我们通过 `TLS_DIR` 挂载到该路径，所以不要改 `TLS_CERT_PATH`（改了反而会启动失败，属于已知 P1-5）。

### 3.7 构建与启动

```bash
cd /opt/yolo_model_factory
docker compose config --quiet
docker compose build
docker compose up -d
docker compose ps
```

2 核 1 GiB 上构建会比较慢（未实测，20 分钟以上属正常）。如果构建过程中 node/pip 被 OOM 杀掉，退路是：在本机 Docker Desktop 构建同样 tag 的镜像，`docker save` 后 `scp` 上传，服务器 `docker load`，再用 `docker compose up -d --no-build`。

### 3.8 验收

```bash
curl -fsS https://$DOMAIN/api/health
curl -s -o /dev/null -w '%{http_code}\n' http://$DOMAIN/api/health   # 期望 308
docker stats --no-stream                                            # api 常驻内存
free -h
df -h /
```

- 浏览器打开 `https://$DOMAIN`，登录页正常、证书为绿色。
- 上传 50–100 张图片，进标注页画一个框，保存，刷新后仍在。

### 3.9 初始管理员（由你在终端执行，密码不经过聊天）

新库首次启动会自动创建 `admin/admin123`。在开放公网 80/443 之前，先在服务器上改掉：

```bash
cd /opt/yolo_model_factory
docker compose exec api yolo-factory auth reset-password \
  --system /app/configs/system.docker.yaml --username admin
# 按提示输入两次新密码
```

然后登录，在「用户管理」里给每个人建独立账号。系统是单会话：同一账号在第二处登录会把第一处踢下线，所以不要共用账号。

### 3.10 上线前加固

- 腾讯云控制台防火墙：只放行 22、80、443。
- 本机公钥写入服务器，之后关闭密码登录：

```powershell
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh root@188.239.20.49 "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 700 ~/.ssh && chmod 600 ~/.ssh/authorized_keys"
```

```bash
# 服务器上确认公钥登录成功后
sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config
systemctl restart ssh
```

- 可选：安装 fail2ban 限制 SSH 爆破（约 30 MB 内存）。
- API 文档默认关闭（`/docs` 404），保持关闭。
- 如果直接以 root 登录，先 `apt-get install -y sudo`：本地同步脚本内部用的是 `sudo docker compose exec`，没有 sudo 会失败。

## 4. 本地训练流程

服务器只负责采集和标注，训练全部在本地。

1. 服务器上：在「数据集版本」里发布一个 release（会生成 `dataset-releases/<task>/dataset-v<version>/`，内含 `data.yaml`、`train|val|test/images|labels`、`checksums.sha256`）。
2. 本机同步（脚本会自动在线备份 SQLite、拉取 `frame-batches` / `dataset-releases` / `task-configs`、把 `/data` 路径迁移到 `D:\YOLO_DATA`、重启本地 UI）：

```powershell
cd "C:\Users\chenNuo\Desktop\YOLO识别\yolo_model_factory"
.\scripts\sync-cloud-data.ps1 -RemoteHost root@188.239.20.49 -LocalDataRoot D:\YOLO_DATA
```

3. 训练二选一：
   - 用本地 UI 创建训练任务（本地有 GPU 时）。
   - 直接 ultralytics：

```powershell
yolo detect train model=yolo11n.pt `
  data="D:\YOLO_DATA\dataset-releases\<task>\dataset-v<version>\data.yaml" `
  imgsz=640 epochs=100 batch=16 device=0
```

4. 训练产物留在本地。不建议把 `.pt` 传回服务器做门禁/推理——那会触发 torch/SAM 加载，1 GiB 内存扛不住。

说明：只拉 `factory.db` 是不够的，训练需要图片和标签；release 目录才是训练输入。同步脚本已经把两样都处理了。

## 5. 容量与并发（估算，未实测）

- 40 GB 系统盘：系统 + Docker 引擎约 3–4 GB，两个镜像约 4–6 GB，构建缓存 2–3 GB（构建完可 `docker builder prune -af`），实际可用于数据约 **25–30 GB**。
- 按 2 MB/张估算约 1.2–1.5 万张；如果传的是 20 MB 大图，只有约 1500 张。真实占用以 `du -sh /srv/yolo-factory/data/*` 为准。
- 并发标注建议 ≤3 人；不要同时传大 ZIP。
- 30 Mbit/s 峰值：1 GB 上传约 5 分钟，10 GB 约 45–60 分钟（理论值，实际受链路影响）。流量包 1024 GB/月，上传不计入出方向流量，下载 release 才算。

## 6. 明确不要在这台服务器上做的事

| 操作 | 后果 |
|---|---|
| 点 SAM 自动分割 | 加载 torch + SAM2，内存峰值超过 1 GiB，容器被 OOM 杀 |
| 跑模型推理 / 模型门禁 | 同上 |
| 发起训练 | 无 GPU，CPU 训练会拖满核并触发磁盘/内存保底拒绝 |
| 上传长视频后抽帧 | ffmpeg + cv2 解码占内存和 CPU，建议本地抽帧后传图片 |
| 一次上传接近 4 GiB 的 ZIP | 磁盘剩余空间可能低于安全线，SQLite 写入失败风险 |

## 7. 运维

### 7.1 每日数据库备份

```bash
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
( crontab -l 2>/dev/null; echo '20 3 * * * /usr/local/bin/trainforge-backup.sh >> /var/log/trainforge-backup.log 2>&1' ) | crontab -
```

### 7.2 磁盘监控

```bash
cat >/usr/local/bin/trainforge-disk-check.sh <<'SH'
#!/bin/sh
used=$(df --output=pcent / | tail -1 | tr -dc '0-9')
[ "$used" -ge 80 ] && logger -t trainforge "WARNING: root filesystem ${used}% used"
exit 0
SH
chmod +x /usr/local/bin/trainforge-disk-check.sh
( crontab -l 2>/dev/null; echo '0 * * * * /usr/local/bin/trainforge-disk-check.sh' ) | crontab -
```

磁盘到 80% 时：先同步到本地再删除服务器上的旧 frame-batches / dataset-releases，不要直接删 `/srv/yolo-factory/data/registry`。

### 7.3 更新

本机打包后：

```powershell
scp "$env:TEMP\trainforge-deploy.tar.gz" root@188.239.20.49:/tmp/
```

服务器：

```bash
sh /opt/yolo_model_factory/docker/update-from-package.sh /tmp/trainforge-deploy.tar.gz
```

注意：更新脚本内部的健康检查在 TLS 模式下只看到 80 端口的 308，会把 TLS 故障判为成功（已知 P1-3）。首次上线前建议一并修正，否则每次更新后需要手动 `curl -fsS https://$DOMAIN/api/health` 复核。

## 8. 实际部署结果（2026-11-18 实测）

> 本节数字全部来自这台服务器当天的实测，替换前文标注「未实测」的估算值。

| 项 | 实测值 |
|---|---|
| 访问地址 | https://188-239-20-49.sslip.io （Let's Encrypt，有效期至 2027-02-16，certbot.timer 自动续）|
| 宿主机内存 | `free -m` total **800 MB**（不是 1 GiB），swap 4 GB |
| API 常驻内存 | `docker stats` **239.1 MiB / 700 MiB 上限** |
| Web 常驻内存 | **7.8 MiB** |
| 镜像大小 | api **3.58 GB**、web **76.8 MB**；`docker system df` 合计 3.66 GB |
| 磁盘 | 系统盘 40 GB，部署完成后用 12 GB、剩 **26 GB**（已 `docker builder prune -af`）|
| 构建耗时 | api + web 全量 **23 分 36 秒**（2 核），web 增量重建 < 1 分钟 |
| 公网校验 | `/api/health` 200；`http://` → 308 跳 https；证书校验 `ssl_verify_result=0`；`/assets/*.js` 200 且 MIME 正确；SPA 深链 `/annotation` 200 |
| 鉴权 | 登录 200（super_admin），匿名 `/api/auth/me`、`/api/tasks` 均 401 |

### 部署过程中实际遇到的问题

| 问题 | 原因 | 处理 |
|---|---|---|
| 首次 `npm run build` 失败：`Reached heap limit` | Node 按宿主机 800 MB 物理内存自动把 V8 堆压到约 400 MB，`tsc -b` 撑不住 | `web.Dockerfile` 构建阶段加 `ENV NODE_OPTIONS=--max-old-space-size=1536`，靠 4 GB swap 兜底；这是**必改项**，不改在同类小内存机上必然失败 |
| 本地 Git Bash 上传/执行路径被改写 | MSYS 把 `/tmp/x.sh` 转成 `C:/Users/.../Temp/x.sh` | 部署命令统一加 `MSYS_NO_PATHCONV=1` |
| SFTP 子系统间歇性 `ENOENT` | 就上面那条路径改写的真实原因，不是网络 | 改用 exec 通道 + `base64 -d` 上传并校验 sha256（`scripts/deploy/remote.py`）|
| 容器日志含 emoji 导致本地输出中断 | Windows 控制台 GBK 编码 | 输出流强制 utf-8 + `errors=replace` |

### 初始管理员

首次启动自动创建 `admin/admin123`，**已在开放访问后 3 分钟内改掉**；随后迁移本地数据库时又随库覆盖了一次，最终密码见第 10.6 节重新生成的那一次：

- 新密码由服务器本地 `generate_temporary_password()` 生成，写入 `/root/yolo-admin-password.txt`（`chmod 600`），不经过聊天。
- 读取方式：腾讯云控制台「远程登录」执行 `cat /root/yolo-admin-password.txt`。
- 首次登录后请在「用户管理」里自行改密码，并给每个使用者建独立账号（系统单会话，同账号二次登录会踢掉前一个）。

## 9. 已知需要先修的 P1

| 项 | 与本次部署的关系 |
|---|---|
| P1-3 健康检查假阳性 | **已修**。`docker/deploy.sh` 现在按 `TLS_ENABLED` 选探测地址：TLS 模式下探测 `https://127.0.0.1:$WEB_TLS_PORT/api/health`（`--insecure` 只因 127.0.0.1 不在证书里），不再被 80 端口的 308 骗过 |
| P1-4 跳转丢端口 | 使用 80/443 标准端口时不受影响 |
| P1-5 TLS_CERT_PATH 不生效 | **已修**。`docker/web-entrypoint.sh` 在拷贝 TLS 模板后按 `TLS_CERT_PATH`/`TLS_KEY_PATH` 重写证书路径 |
| P1-6 多事务导入半写入 | 磁盘写满时可能留下幽灵批次，靠 7.2 监控规避 |
| P1-7 训练与 SAM 抢 GPU | 服务器不训练，无影响 |

改动后的 `tests/unit/test_docker_assets.py` 13 项全通过。

## 10. 把本地历史数据搬上服务器（2026-11-18 实测）

部署时服务器是全新空库，本地 `D:\YOLO_DATA` 的数据需要单独迁移。**`scripts/sync-cloud-data.ps1` 只有「云端→本地」一个方向，不能反向使用。**

### 10.1 先量体积，别一次性全传

本地实测 8.57 GB / 54,390 个文件，链路（上海→新加坡）实测 **0.9 MB/s**。全量约 2.5 小时，按需拆分：

| 目录 | 大小 | 结论 |
|---|---|---|
| registry | 44.5 MB | 必须 |
| frame-batches | 764 MB | 必须（标注底图）|
| dataset-releases | 1.06 GB | 建议（网页浏览训练输入）|
| annotation-exports | 1.92 GB | 可选（可重新导出）|
| training-runs 2.84 GB / model-versions 356 MB / inference-runs 333 MB / dvc-cache 258 MB / imports 211 MB / imported-models 161 MB | ≈4.2 GB | 只补数据库**实际引用**的文件 |

本次实际搬运：frame-batches + dataset-releases + 数据库引用但缺失的 634 个文件（583 MB），合计约 2.4 GB。

### 10.2 数据库必须用 SQLite 在线备份，不能直接拷文件

本地 API 运行时 `factory.db-wal` 一直在写，直接 `scp factory.db` 会拿到不一致快照：

```powershell
python -I scripts/deploy/snapshot-db.py "D:/YOLO_DATA/registry/factory.db" ".deploy-staging/factory.db"
# 输出 integrity=ok 且各表行数符合预期后再上传
```

### 10.3 断点续传：先比对服务器已有文件

`tar | ssh` 断线后只能重来。`scripts/deploy/plan-upload.py` 先取服务器文件清单（路径+大小），只生成缺失或被截断的文件名列表，再 `tar -T` 补传：

```powershell
python -I scripts/deploy/plan-upload.py "D:/YOLO_DATA" "/srv/yolo-factory/data" "frame-batches" ".deploy-staging/frame-batches.txt"
cd /d/YOLO_DATA && tar -cf - -T "...\.deploy-staging\frame-batches.txt" | ssh root@188.239.20.49 "tar -xf - -C /srv/yolo-factory/data"
```

注意：在 Git Bash 里调用这两个脚本必须带 `MSYS_NO_PATHCONV=1`，否则 `/srv/...` 会被改写成 `D:/Git/srv/...`。

### 10.4 换库与路径迁移

```bash
cd /opt/yolo_model_factory
docker compose stop api
cp /srv/yolo-factory/data/registry/factory.db /srv/yolo-factory/data/registry/factory.bootstrap-<日期>.db
rm -f /srv/yolo-factory/data/registry/factory.db-wal /srv/yolo-factory/data/registry/factory.db-shm
mv /srv/yolo-factory/data/registry/factory.db.new /srv/yolo-factory/data/registry/factory.db
docker compose start api
# 先 dry-run 看报告，updated_values 合理、missing_paths 只有本地也不存在的孤儿记录，再加 --apply
docker compose exec -T api yolo-factory migrate-storage-paths \
  --database /data/registry/factory.db --old-root 'D:\YOLO_DATA' --new-root /data
docker compose exec -T api yolo-factory migrate-storage-paths \
  --database /data/registry/factory.db --old-root 'D:\YOLO_DATA' --new-root /data --apply
```

本次 dry-run 报告：`updated_values=5784`、`external_paths=0`、`missing_paths=643`；补齐引用文件后重跑降到 **9**（这三类都是中文文件名乱码、本地也已不存在的孤儿记录）。

### 10.5 验收

| 检查 | 结果 |
|---|---|
| 表行数 | tasks 2、annotation_images 1477、annotation_shapes 3635、frame_assets 3650、dataset_releases 4、video_collections 3、model_versions 4、training_runs 7、inference_runs 46、users 2 —— 与本地一致 |
| 图片实体 | `frame_assets.storage_key` 指向的文件在容器内 `Path.exists()` = True |
| 接口 | 登录 200；`/api/annotation-images/<id>/content` 200（95,465 字节）；`/api/tasks` 200；`/api/dataset-releases` 200 |
| 磁盘 | 迁移后 40 GB 用 17 GB，剩 21 GB |

**注意两种存储键并存**：老记录是相对路径（`frame-batches/...`，相对 storage_root 解析），迁移后是绝对路径（`/data/frame-batches/...`）。`serve_frame_content` 用 `root / path`，`pathlib` 遇到绝对路径会直接替换基线，两种都能解析，不需要二次修复。

### 10.6 换库后管理员密码

本地库里 `admin` 的密码随库一起上来，覆盖服务器上那个临时密码。换库后重新生成并写回文件（不经过聊天）：

```bash
docker compose exec -T api python -c "
from yolo_factory.auth.passwords import generate_temporary_password
from yolo_factory.auth.service import AuthService
from yolo_factory.config.loader import load_system_config
from yolo_factory.registry.database import create_registry
import pathlib
root = load_system_config(pathlib.Path('/app/configs/system.docker.yaml')).storage_root
pw = generate_temporary_password(20)
AuthService(create_registry(root/'registry'/'factory.db')).reset_password_via_cli('admin', pw)
pathlib.Path('/data/staging/admin-password.txt').write_text(pw, encoding='utf-8')
"
mv /srv/yolo-factory/data/staging/admin-password.txt /root/yolo-admin-password.txt
chmod 600 /root/yolo-admin-password.txt
```

## 11. 证书自动续期（2026-11-18 实测）

第一次签发用的是 `certbot --standalone`，**这在新部署上是错的**：web 容器占着 80 端口，60 天后自动续期必然失败，而失败是静默的。

已改为 webroot 方式：

| 项 | 当前值 |
|---|---|
| 验证方式 | `authenticator = webroot`，`webroot_path = /srv/yolo-factory/certbot-webroot` |
| nginx | `docker/nginx.tls.conf` 的 80 端口加了 `location ^~ /.well-known/acme-challenge/ { root /var/www/certbot; }`，**位于 308 重定向之前** |
| 挂载 | `compose.yaml` web 服务挂载 `${CERTBOT_WEBROOT}:/var/www/certbot:ro` |
| 续期演练 | `certbot renew --dry-run` 通过（日志 `all simulated renewals succeeded`），续期期间站点不中断 |
| 续期钩子 | `/etc/letsencrypt/renewal-hooks/deploy/trainforge.sh`：按 `.env` 的 `DOMAIN` 找到 lineage，`install -m 600` 到 `/srv/yolo-factory/tls`，再 `nginx -s reload` |
| 定时器 | `certbot.timer` enabled + active |

### 换正式域名

```bash
/opt/yolo_model_factory/scripts/deploy/04-switch-domain.sh train.example.com
```

脚本会先校验 DNS 是否指向本机、准备 webroot、发证书、装证书、重写续期钩子、reload nginx 并自检 `/api/health`。不需要停容器，也不需要重建镜像。

### nginx 配置改为挂载

`compose.yaml` 的 web 服务把 `docker/nginx.conf`、`docker/nginx.tls.conf` 挂到 `/etc/nginx/templates`，改配置不再触发前端重新构建（这台 2 核机器上全量构建要 20 分钟以上）。镜像里仍保留同一份文件，作为没有挂载时的兜底。
