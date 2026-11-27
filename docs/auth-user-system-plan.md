# TrainForge 用户体系设计方案（登录门禁 + 超管用户管理 + 单会话）

- 版本：v1.1（2026-11-18）——已按双 token、TLS、首登改密默认值同步实现，验收结果见第 11 节
- 适用代码：TrainForge 0.2.6-rc.1，`src/yolo_factory` 当前工作区
- 结论先行：后端强制鉴权 + 平台自建账号 + 全局唯一超管 + 账号单会话（新登录挤掉旧会话）。工作量约 4 人天。

---

## 0. 一句话范围

只做**身份认证**（谁在用），不做**业务权限**（能改什么）。除超管用户管理外，所有登录用户对 91 个业务接口拥有同等权限。

### 明确不做

- 注册页、找回密码邮件、短信、第三方登录、2FA。
- 细粒度 RBAC（数据集/模型级权限）。
- 多租户隔离。

### 必须做（否则等于没做）

- 鉴权由 FastAPI 全局依赖强制，**不能只在前端藏入口**。
- 密码只存哈希，会话只存令牌哈希。
- 用户管理接口后端校验超管身份，前端隐藏只是体验优化。
- 登录、失败、踢下线、用户增删改、改密全部进审计日志。

---

## 1. 关键决策

| # | 决策 | 取值 | 说明 |
|---|---|---|---|
| D1 | 账号来源 | 平台自建 | 不接公司 SSO；`users` 表即身份源 |
| D2 | 超管 | 全局唯一，用户名 `admin`，初始密码 `admin123` | DB 层用部分唯一索引保证"唯一"，不靠应用约定 |
| D3 | 首次登录强制改密 | 管理员创建/重置的账号**始终强制改密**；种子超管由 `AUTH_FORCE_PASSWORD_CHANGE` 控制，默认关闭（以便 `admin/admin123` 按约定直接可用） | `admin123` 是公开信息，公网部署必须设 `AUTH_FORCE_PASSWORD_CHANGE=1` 或部署后立刻改密 |
| D4 | 会话模型 | 账号单会话：新登录使该账号其余会话立即失效 | 对应"一个账号同时只在一个 IP 上" |
| D5 | IP 语义 | 按**账号**限单会话，不按 IP 限单账号 | "一个 IP 只能登一个号"在 NAT/办公网下会把同事互相踢下线，不建议 |
| D6 | 令牌载体 | HttpOnly Cookie（服务端会话表） | 不用 JWT/localStorage：可立即吊销、可审计、不怕 XSS 取 token |
| D7 | 密码算法 | `scrypt`（N=16384, r=8, p=1，16B 盐），标准库实现 | 零新依赖；哈希串自带参数，日后可升 cost 或换 argon2 |
| D8 | 会话时长 | 双 token：access 30 分钟（滑动续期）+ refresh 7 天（轮换）+ 绝对 30 天 | access 被盗只有 30 分钟窗口；页面开着就一直在用，不会因为看训练曲线掉线 |
| D9 | 用户删除 | 软删除（`deleted_at`），用户名永久占用 | 审计与历史 `created_by` 不悬空 |
| D10 | 文档站 | 生产关闭 `/docs`、`/redoc`、`/openapi.json` | `ENABLE_API_DOCS=1` 才开 |

### 与"大厂规范"的两处主动偏差（需知悉）

1. **默认口令 `admin123`**：所有安全基线（等保、ISO 27001、常见代码扫描）都会判为高危。缓解：首次登录强制改密 + 登录限速 + 审计 + 部署文档红字提示。若部署到公网，必须在部署脚本里强制要求 `YOLO_FACTORY_ADMIN_PASSWORD`，不允许默认值。
2. **全局唯一超管、无第二管理员**：单点。口令丢失或账号被锁时只能靠服务器 CLI 恢复（本方案已提供 `auth reset-password` / `auth unlock` 破窗命令）。

---

## 2. 数据模型

新表由 `Base.metadata.create_all(engine)` 自动创建（`registry/database.py:43`），现有库升级**不需要**手写迁移；注意 `create_all` 只建缺失的表，不改已有表，本方案正好只新增表。

### 2.1 users

| 字段 | 类型 | 约束 |
|---|---|---|
| id | TEXT | PK，uuid4 hex |
| username | TEXT | NOT NULL，3–32 位 `[A-Za-z0-9._-]`，创建后不可改 |
| password_hash | TEXT | NOT NULL，格式 `scrypt$16384$8$1$<salt_b64>$<hash_b64>` |
| display_name | TEXT | NOT NULL |
| role | TEXT | `super_admin` / `member` |
| status | TEXT | `active` / `disabled` |
| must_change_password | INTEGER | 0/1 |
| failed_login_count | INTEGER | 连续失败次数，成功登录清零 |
| locked_until | DATETIME | 可空，应用级锁定 |
| last_login_at / last_login_ip | DATETIME / TEXT | 可空 |
| password_changed_at | DATETIME | 可空 |
| created_by | TEXT | 可空，操作者 user_id |
| deleted_at | DATETIME | 可空，软删除 |
| created_at / updated_at | DATETIME | NOT NULL |

索引：

```sql
CREATE UNIQUE INDEX uq_users_single_super_admin ON users(role) WHERE role = 'super_admin';
CREATE UNIQUE INDEX uq_users_username_lower   ON users(lower(username));
```

第二条让 `Admin` 与 `admin` 视为同一账号，防止伪装。SQLAlchemy 写法：`Index("...", func.lower(User.username), unique=True)`、`Index("...", "role", unique=True, sqlite_where=text("role = 'super_admin'"))`。

> 全局唯一超管是 DB 约束，不是代码判断。任何后续插入第二个 `super_admin` 会直接 `IntegrityError`。

### 2.2 user_sessions

| 字段 | 类型 | 说明 |
|---|---|---|
| id | TEXT PK | uuid4 hex |
| user_id | TEXT | FK users.id ON DELETE CASCADE，索引 |
| token_hash | TEXT | PK 级唯一，`sha256(raw_token)` hex |
| ip | TEXT | 登录时客户端 IP |
| user_agent | TEXT | 截断 255 字符 |
| created_at | DATETIME | NOT NULL |
| last_seen_at | DATETIME | NOT NULL |
| expires_at | DATETIME | NOT NULL |
| revoked_at | DATETIME | 可空 |
| revoked_reason | TEXT | `logout` / `replaced_by_login` / `password_changed` / `admin_reset` / `admin_disable` / `admin_delete` / `expired` |

索引：`(user_id, revoked_at)`、`expires_at`、`token_hash` 唯一。

原始令牌 32 字节 `secrets.token_urlsafe(32)`，只在 Cookie 里出现，**永不落库、永不写日志**。

### 2.3 login_attempts（防爆破）

`id INTEGER PK AUTOINCREMENT`、`username`、`ip`、`success`、`created_at`；索引 `(username, created_at)`、`(ip, created_at)`；保留 30 天。

用表而不是内存计数器：重启不清零，将来 `--workers > 1` 也准确。

### 2.4 audit_events

`id`、`actor_user_id`、`actor_username`（快照）、`action`、`target_type`、`target_id`、`detail_json`、`ip`、`user_agent`、`created_at`。

`actor_username` 存快照且不设外键，账号被软删后审计仍可读。保留 180 天。

审计动作清单：

```
auth.login.success / auth.login.failed / auth.login.locked
auth.logout / auth.session.replaced
auth.password.changed
user.created / user.updated / user.disabled / user.enabled
user.deleted / user.password_reset / user.unlocked
```

---

## 3. 认证流程

### 3.1 登录

```
POST /api/auth/login {username, password}
  ├─ 1. 取客户端 IP（X-Real-IP → X-Forwarded-For 首项 → request.client.host）
  ├─ 2. 限速检查（见 3.4）→ 超限 429 + Retry-After
  ├─ 3. 查用户（lower(username)）
  │    ├─ 不存在：仍执行一次 dummy scrypt 校验，耗时与存在时一致
  │    ├─ status != active：统一报"用户名或密码错误"
  │    └─ locked_until > now：429，message 含剩余分钟
  ├─ 4. 校验密码（hmac.compare_digest）
  │    └─ 失败：failed_login_count += 1；≥5 次且 15 分钟内 → locked_until = now+15min；写审计
  ├─ 5. 成功：failed_login_count = 0
  ├─ 6. 事务内：UPDATE user_sessions SET revoked_at=now, revoked_reason='replaced_by_login'
  │           WHERE user_id=? AND revoked_at IS NULL
  ├─ 7. 插入新会话；更新 last_login_at/ip
  ├─ 8. Set-Cookie: tf_session=<access>; HttpOnly; SameSite=Strict; Path=/; Max-Age=1800
  │              tf_refresh=<refresh>; HttpOnly; SameSite=Strict; Path=/api/auth; Max-Age=604800
  └─ 9. 返回 {user, session}
```

两个 Cookie 分工：`tf_session` 带所有请求，`tf_refresh` 的 `Path=/api/auth` 保证它只发往刷新/登出接口，业务请求即使被日志、代理记录也拿不到 refresh。

第 6、7 步在同一个 `session_scope` 事务里，SQLite 写串行化天然防并发重复登录。

### 3.2 每次请求校验

```python
def require_session(request: Request, registry=Depends(...)) -> SessionContext
```

- 白名单直接放行：`/api/health`、`/api/auth/login`（用 `request.url.path` 精确匹配）。
- 读 Cookie → sha256 → 查 sessions JOIN users。
- 无效/过期/已吊销 → 401，body：
  ```json
  {"detail": {"code": "session_revoked", "reason": "replaced_by_login", "message": "账号已在其他位置登录"}}
  ```
- 用户 `disabled` 或 `deleted_at` 非空 → 401 `code=account_disabled`。
- `last_seen_at` 距上次 > 60s 才写库，避免每次轮询都写。
- 不做进程内缓存：SQLite 索引点查是微秒级，缓存会让"踢下线"延迟且多 worker 下不一致。

### 3.3 登出 / 改密

- `POST /api/auth/logout`：吊销当前会话，清 Cookie，写审计。
- `POST /api/auth/password`：校验旧密码 → 强度校验 → 写新哈希 → 吊销该用户所有**其他**会话 → `must_change_password=0`。

### 3.3.1 刷新与轮换（双 token）

`POST /api/auth/refresh`（无需 access，本身在鉴权白名单里）读 `tf_refresh` Cookie，用 sha256 查会话：

| 命中 | 动作 |
|---|---|
| 当前 `refresh_token_hash` | 轮换：签发新 access + 新 refresh；旧 refresh 被换下但仍记在 `previous_refresh_token_hash`，宽限 60 秒（`AUTH_REFRESH_GRACE_SECONDS`） |
| 上一代 hash，60 秒宽限内 | 同上，视为并发刷新（多标签页同时 401） |
| 上一代 hash，超出宽限期 | 判定令牌重放：**吊销整个会话** + 审计 `auth.session.reuse_detected` |
| 都没有 | 401 `session_expired` |

前端并发控制：`refreshSession()` 是单飞 Promise，同一时刻多个请求同时 401 只发一次刷新，其余等结果后一起重试。

access 过期而 refresh 仍有效时，`require_session` 返回 401 但**不吊销会话**，`code=access_expired`，前端刷新后重放原请求；只有两者都失效才回 `session_expired`。

### 3.4 限速策略

| 维度 | 阈值 | 动作 |
|---|---|---|
| 用户名 + IP | 15 分钟内 5 次失败 | 429 + Retry-After |
| 单 IP | 15 分钟内 20 次失败 | 429 |
| 单账号（跨 IP） | 连续 10 次失败 | `locked_until = now+15min`，超管可在界面解锁 |

限速判断在密码哈希**之前**，避免被刷 CPU。失败响应统一为 401 `invalid_credentials`，不区分"用户不存在 / 密码错"。

### 3.5 会话回收

在 `create_app` 的 `ApplicationLifecycle.periodic_actions` 增加：
- `auth-session-cleanup`（1h）：删除 `expires_at < now - 7d` 或 `revoked_at < now - 7d` 的会话行。
- `auth-audit-retention`（24h）：删除 180 天前审计、30 天前 login_attempts。

启动时额外吊销所有 `expires_at < now` 的残留会话。

---

## 4. 挤下线机制（单会话）

**服务端事实**：同一账号只有一条 `revoked_at IS NULL` 的会话。

**客户端感知**：三种时机，全部收敛到同一个前端入口。

| 时机 | 机制 | 延迟 |
|---|---|---|
| 用户正在操作 | 任意 API 返回 401 `session_revoked` | 立即 |
| 用户挂着不动 | `/api/auth/me` 心跳，30s 一次（页面隐藏时 60s，`visibilitychange` 时立即补一次） | ≤30s |
| 上传大文件中 | 该请求本身返回 401 | 请求结束 |

旧客户端体验：全屏遮罩 + 弹窗"你的账号已在 10.0.0.23 登录，当前会话已退出"，按钮跳登录页；不回填用户名，不自动重登（否则会与对方互相踢，形成循环）。

**防止互相踢**：登录页不做自动重试；登录成功后才建立心跳。

**注意**：同一浏览器多标签页共享 Cookie，属同一会话，不会互踢。

---

## 5. API 契约

### 5.1 认证（无需登录的只有 login）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/auth/login` | 登录，成功 Set-Cookie（access + refresh） |
| POST | `/api/auth/refresh` | 用 refresh Cookie 换新 access + 新 refresh（轮换） |
| POST | `/api/auth/logout` | 登出 |
| GET | `/api/auth/me` | 当前用户 + 会话信息（心跳） |
| POST | `/api/auth/password` | 本人改密 |

`GET /api/auth/me` 响应：

```json
{
  "user": {"id": "...", "username": "admin", "display_name": "超级管理员",
           "role": "super_admin", "must_change_password": false},
  "session": {"ip": "192.168.1.10", "created_at": "...", "expires_at": "...", "user_agent": "..."}
}
```

### 5.2 用户管理（仅 super_admin，403 兜底）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/admin/users?q=&status=&page=1&page_size=20` | 分页列表 |
| POST | `/api/admin/users` | 新建（username, display_name, password） |
| PATCH | `/api/admin/users/{id}` | 改 display_name / status |
| POST | `/api/admin/users/{id}/reset-password` | 管理员重置，返回一次性临时密码 |
| POST | `/api/admin/users/{id}/unlock` | 解除锁定 |
| DELETE | `/api/admin/users/{id}` | 软删除 |
| GET | `/api/admin/audit-events?action=&actor=&page=` | 审计查询 |

约束（服务端强制，前端同步隐藏按钮）：

- `role` 不可通过 API 修改；超管唯一性由 DB 保证。
- 不能删除/禁用/重置自己。
- 不能对 `role=super_admin` 执行禁用、删除、改角色。
- 新建用户默认 `role=member`、`must_change_password=1`。
- 重置密码返回的临时密码只出现一次，不写日志、不回查。

错误码：

| 状态码 | code | 场景 |
|---|---|---|
| 401 | `invalid_credentials` | 用户名或密码错误 |
| 401 | `session_revoked` | 会话被新登录挤掉 |
| 401 | `account_disabled` | 账号被禁用/删除 |
| 401 | `session_expired` | access 与 refresh 都过期 |
| 401 | `access_expired` | 仅 access 过期，前端自动刷新后重放 |
| 401 | `refresh_reuse` | refresh 令牌在宽限期外被重放，会话已吊销 |
| 403 | `password_change_required` | 首次登录未改密，只放行 me/password/logout/refresh |
| 403 | `forbidden` | 非超管访问管理接口 / Origin 校验失败 |
| 409 | `username_exists` | 用户名重复 |
| 429 | `too_many_attempts` | 限速/锁定 |

统一错误体：`{"detail": {"code": "...", "message": "中文提示", ...}}`。现有前端 `parseErrorResponse`（`frontend/src/api.ts:635`）已支持对象型 detail，不必改解析逻辑。

---

## 6. 后端接入点（精确到文件）

新增包 `src/yolo_factory/auth/`：

```
auth/
  __init__.py
  models.py        # User / UserSession / LoginAttempt / AuditEvent（继承已有 Base）
  passwords.py     # scrypt 哈希、校验、强度策略、临时密码生成
  service.py       # AuthService：login/logout/verify/reset/CRUD + 审计写入
  dependencies.py  # require_session / require_super_admin
  bootstrap.py     # 幂等种子超管
  router.py        # /api/auth/* 与 /api/admin/* 路由注册函数
  middleware.py    # CSRF(Origin) + 安全响应头 + 客户端 IP 解析
```

修改点：

| 文件 | 位置 | 改动 |
|---|---|---|
| `registry/models.py` | 末尾 import | 让 `Base.metadata` 看到 auth 模型（`from yolo_factory.auth import models as _auth_models`，或在 `auth/models.py` 由 `database.py` 导入） |
| `api/app.py:413` | `FastAPI(...)` | 加 `dependencies=[Depends(require_session)]`、`docs_url=None/redoc_url=None/openapi_url=None`（按环境） |
| `api/app.py:415` 后 | app.state | `app.state.auth = AuthService(registry, ...)`；`bootstrap_super_admin(...)` |
| `api/app.py:462` | `ApplicationLifecycle` | 加会话清理与审计保留两个 PeriodicAction |
| `api/app.py:633` | middleware | 新增 CSRF 与安全头中间件（在 CORS 之后注册） |
| `api/app.py:641` | health | 保持白名单，不改签名 |
| `cli/app.py` | 末尾 | `auth create-admin / reset-password / unlock / list` 四个命令 |
| `pyproject.toml` | 依赖 | 无新增（scrypt、secrets、hashlib 均为标准库） |

### 6.1 全局依赖如何不漏

```python
app = FastAPI(
    title="YOLO Model Factory",
    version="0.2.6-rc.1",
    dependencies=[Depends(require_session)],
    docs_url=None, redoc_url=None, openapi_url=None,
)
```

`dependencies=[...]` 是应用级依赖，对**之后注册的所有路由**生效，包括新增路由。白名单在依赖内部按 path 判断，只放 `/api/health` 与 `/api/auth/login`。这样不依赖任何人记得加装饰器。

> 注意 `/api/health/details` 暴露磁盘、进程、资源信息，**不进白名单**。

### 6.2 客户端 IP

```python
def client_ip(request):
    peer = request.client.host if request.client else None
    if not is_trusted_proxy(peer):     # 只有可信反代才读转发头
        return peer
    real = request.headers.get("x-real-ip")     # nginx 用 $remote_addr 覆盖
    if real: return real
    # XFF 每个代理在右端追加自己看到的地址：从右往左跳过可信代理，
    # 第一个不可信跳就是真实客户端；左端是客户端自己写进去的，不能信。
    for hop in reversed(xff.split(",")):
        if not is_trusted_proxy(hop): return hop
    return peer
```

可信代理网段由 `AUTH_TRUSTED_PROXIES`（逗号分隔 CIDR）配置，未配置时默认 `127.0.0.0/8, ::1/128, 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16`，覆盖 docker-compose 网络与本机反代。直接暴露 8000 端口时，公网客户端不在这些网段里，伪造 `X-Real-IP` 不会生效；生产建议仍显式写成实际代理子网。

### 6.3 CSRF

非安全方法（POST/PUT/PATCH/DELETE）：
- 有 `Origin`：其 scheme+host 必须等于请求 Host（经 `X-Forwarded-Host` 归一）；
- 无 `Origin` 有 `Referer`：同样校验；
- 两者都没有（curl、脚本）：放行，靠 `SameSite=Strict` 与"不允许带凭据的跨域"兜底。

> `SameSite=Strict` 下，从外部链接点进 SPA 的首个顶层导航不带 Cookie；但静态资源不需要身份，随后 XHR 属同站请求，Cookie 正常携带，无掉线问题。

### 6.4 安全响应头

`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`、`Referrer-Policy: same-origin`、`Permissions-Policy: camera=(), microphone=(), geolocation=()`。

CSP 先用 `Content-Security-Policy-Report-Only`（AntD 运行期内联样式，直接上 `style-src 'self'` 会白屏），观察一周再收紧。

### 6.5 Cookie

```python
response.set_cookie(
    "tf_session", access_token,
    max_age=ACCESS_SECONDS,          # 默认 1800
    httponly=True, samesite="strict", secure=cookie_secure, path="/",
)
response.set_cookie(
    "tf_refresh", refresh_token,
    max_age=REFRESH_SECONDS,         # 默认 604800
    httponly=True, samesite="strict", secure=cookie_secure, path="/api/auth",
)
```

`secure` 默认由 `AUTH_COOKIE_SECURE` 决定；未显式设置时，请求带 `X-Forwarded-Proto: https`（nginx 终止 TLS）也会置 1，避免"上了 HTTPS 但 Cookie 仍是明文标记"的常见漏配。不回显 Cookie、不写访问日志。

### 6.6 种子超管

`bootstrap_super_admin(registry)` 在 `create_app` 内调用，逻辑：

1. 查 `role='super_admin'`；存在则直接返回。
2. 用 `YOLO_FACTORY_ADMIN_PASSWORD`（默认 `admin123`）建 `admin`。
3. `must_change_password` 按 `AUTH_FORCE_PASSWORD_CHANGE`（默认 0，以保留 `admin/admin123` 的约定；公网部署设 1）。管理员后来创建或重置的账号不受此开关影响，始终强制改密。
4. 写审计 `user.created`，actor 记为 `system`；用默认口令时在应用日志打 WARN。

幂等：并发启动两次也只会有一个超管（DB 唯一索引兜底）。

### 6.7 破窗命令

```bash
yolo-factory auth reset-password --system configs/system.yaml --username admin
yolo-factory auth unlock         --system configs/system.yaml --username admin
yolo-factory auth create-admin   --system configs/system.yaml
```

`reset-password` 用交互式输入，不用 `--password` 参数（避免进 shell 历史和进程列表）。

### 6.8 传输加密（必读）

密码在库里是 scrypt 哈希，但**登录请求本身是明文 HTTP 时会话直接裸奔**：同网段抓包即可拿到 Cookie 重放。所以"登录要加密"落地的答案是 TLS，不是在前端 JS 里再套一层对称加密（密钥同样从同一个页面下发，中间人一样能拿，纯属自欺）。

已提供 Docker 侧 TLS 终止：

| 文件 | 作用 |
|---|---|
| `docker/nginx.tls.conf` | 80 端口 308 跳 443；443 启用 TLS1.2/1.3、HSTS（1 年）、`server_tokens off`、安全头、CSP Report-Only |
| `docker/web-entrypoint.sh` | `TLS_ENABLED=1` 且证书存在时切到 tls.conf，否则保持纯 HTTP，老部署升级不受影响 |
| `compose.yaml` | `TLS_ENABLED` / `TLS_CERT_PATH` / `TLS_KEY_PATH` 三个环境变量，`${WEB_TLS_PORT:-8443}:443` 端口映射，证书目录只读挂载 |

启用方式：

```bash
# docker-data/tls/ 下放 fullchain.pem 与 privkey.pem
TLS_ENABLED=1 WEB_TLS_PORT=443 docker compose up -d --build
```

证书缺失时容器**拒绝启动**并打印缺哪个文件，不会静默降级成 HTTP。

对外网暴露时另外两条硬要求：`AUTH_COOKIE_SECURE=1`（或让 nginx 传 `X-Forwarded-Proto: https`，服务端会自动置 Secure）、`AUTH_FORCE_PASSWORD_CHANGE=1`。

---

## 7. 前端接入

### 7.1 状态机

```
App 启动
  └─ GET /api/auth/me
      ├─ 200 → 已登录态：
      │        ├─ must_change_password → 强制改密页（不可关闭、不可导航）
      │        └─ 正常 → 渲染现有工作区
      └─ 401 → 登录页（不挂侧栏、不加载任何业务数据）
```

新增文件：

```
frontend/src/auth/AuthContext.tsx      # 状态 + login/logout/refresh + 全局 401 事件
frontend/src/auth/ProtectedApp.tsx     # 包住现有 App 内容
frontend/src/pages/auth/LoginPage.tsx
frontend/src/pages/auth/ChangePasswordPage.tsx
frontend/src/pages/admin/UserManagementPage.tsx   # 列表 + 新建/编辑/重置/禁用/删除 + 审计 Tab
frontend/src/api/auth.ts               # 认证与用户管理 API 封装
```

不建议继续往 `App.tsx`（1,953 行）里堆代码：把现有内容抽成 `WorkspaceShell`，`App.tsx` 只保留"鉴权分流"。

### 7.2 统一 401 处理

`api.ts` 的 6 个请求出口（`getJson`、`postJson`、`mutateJson`、`deleteResource`、`postForm`、`postFormWithProgress`，以及 `downloadBlob`）集中改造：

- 抽出 `request(path, init)`，统一 `credentials: 'same-origin'`；
- 401 时 `window.dispatchEvent(new CustomEvent('auth:expired', {detail}))`，再抛 `ApiError`；
- `AuthContext` 监听 `auth:expired`：`session_revoked` 弹"已在别处登录"，其他 401 静默回登录页。
- **不要** patch `window.fetch`：会污染第三方库行为，且 XHR 上传走不到。

其余约 20 处直接 `fetch` 的下载/图片 URL 是 `<img src>` 与 `fetch`，同源自动带 Cookie，无需改。

### 7.3 界面

- 侧栏底部或右上角：`display_name` + 角色标签 + 下拉「退出登录」。
- 侧栏「系统」组新增「用户管理」，`role !== 'super_admin'` 时不渲染，且路由层再判一次。
- 用户管理表格列：用户名、显示名、状态、最近登录 IP、最近登录时间、创建时间、操作。
- 超管行：仅显示「编辑显示名」，无删除/禁用/重置。
- 重置密码后弹一次性展示框 + 复制按钮，注明"关闭后不可再查看"。
- 删除二次确认要求输入用户名（大厂做法，防误删）。

### 7.4 心跳

`AuthProvider` 内 `setInterval` 30s 调 `/api/auth/me`；`document.visibilitychange` 转为 60s 或立即触发一次；登出/401 时清理定时器。请求失败（网络）不登出，只标记离线。

---

## 8. 测试计划

### 8.1 新增 `tests/integration/test_auth.py`（约 30 用例）

- 匿名访问：遍历 `app.routes`，除 `/api/health`、`/api/auth/login` 外全部 401（含 `/api/health/details`）。
- 登录成功：Cookie 属性 `HttpOnly`、`SameSite=strict`、`Path=/`。
- 错误密码 5 次 → 429；锁定期间正确密码也 429；解锁后可登录。
- 用户不存在与密码错误响应体完全一致。
- 单会话：A 登录 → B 登录 → A 的 `/api/auth/me` 返回 401 `session_revoked`。
- 登出后旧 Cookie 失效。
- 改密后其他会话失效。
- 超管：唯一性（直接插第二个 super_admin 触发 IntegrityError）、不能删除自己、不能禁用超管、成员访问 `/api/admin/*` 403。
- 软删除后：列表不可见、会话失效、用户名不可复用、审计仍可查。
- CSRF：跨站 Origin 的 POST 403。
- 过期会话 401。

### 8.2 存量 104 处 `TestClient` 的处理

不逐个改测试。采用显式测试开关：

```python
# api/app.py
auth_enabled = _auth_enabled()   # 默认 True

def _auth_enabled():
    if os.environ.get("YOLO_FACTORY_ENV") == "test" and \
       os.environ.get("YOLO_FACTORY_AUTH_DISABLED") == "1":
        return False
    return True
```

`tests/conftest.py` 在 import 时（早于所有测试模块与 `create_app` 调用）设置这两个环境变量。生产环境 `YOLO_FACTORY_ENV` 不等于 `test`，开关无效。

代价：业务测试跑在关闭鉴权的路径上。由 `test_auth.py` 的"遍历所有路由断言 401"补上这一环，两组测试合起来覆盖真实行为。文档与注释写明这是唯一例外，禁止在部署脚本设置这两个变量。

### 8.3 前端

- `AuthContext`：未登录渲染登录页；401 事件清空用户；must_change_password 拦截。
- `UserManagementPage`：非超管不渲染入口；删除需输入用户名；重置密码只展示一次。
- 现有 269 个测试：凡渲染 `App` 的用例需 mock `/api/auth/me`。在 `frontend/tests/setup` 里加默认 mock（返回超管），个别用例覆盖为 401。

---

## 9. 上线步骤

1. 备份数据库：`POST /api/operations/database-backups` 或 `yolo-factory` 现有备份命令。
2. 部署新版本；首次启动自动建表并种超管。
3. 用 `admin / admin123` 登录。默认不强制改密（保持该口令可用）；对外网部署请设 `AUTH_FORCE_PASSWORD_CHANGE=1` 或登录后立即改密。
4. 建 1 个成员账号，验证：成员看不到用户管理、直接访问 `/api/admin/users` 返回 403。
5. 两台设备同时登录同一账号，验证旧会话 30s 内被踢。
6. 验证 `docker/deploy.sh` 健康检查仍通过（`/api/health` 未被挡）。
7. 检查 `/docs` 已 404。
8. 记录一条审计事件在界面可查。

回滚：代码回退即可。`users` / `user_sessions` / `audit_events` / `login_attempts` 为新表，旧代码不读取，无兼容问题；但回滚后系统重新无鉴权，需同步断外网访问。

---

## 10. 工作量

| 里程碑 | 内容 | 估时 |
|---|---|---|
| M1 | auth 包、表、密码、会话、全局依赖、白名单、中间件 | 1.5 天 |
| M2 | 用户管理 API、审计、CLI 破窗、生命周期清理 | 0.5 天 |
| M3 | 前端登录/改密/用户管理/401 统一处理/心跳 | 1.0 天 |
| M4 | 测试补齐 + 存量回归 + 部署验证 | 0.5–1 天 |
| 合计 | | **3.5–4 人天** |

风险点集中在 M4 的存量测试改造，其余路径不触碰训练、推理、门禁、数据集逻辑。

---

## 11. 验收结果（2026-11-18 实测）

环境：Windows 11，Python 3.10，SQLite 本地文件，`uvicorn` 单进程 127.0.0.1:8765（临时存储），Node 侧 Vite 7 / Vitest 3。

| 验收项 | 结果 | 证据 |
|---|---|---|
| 后端口径：`pytest tests/unit tests/integration -q` | **445 passed**，用时 138.57s | 含 `tests/integration/test_auth.py` 29 个鉴权用例 |
| 匿名访问业务接口 | 401 | live：`GET /api/tasks` → 401 |
| `/api/health` 公开 | 200 | live |
| `admin/admin123` 登录 | 200 | live，返回 super_admin |
| Cookie 属性 | `HttpOnly` + `SameSite=Strict`；双 Cookie（`tf_session` / `tf_refresh`） | live 读 `Set-Cookie` |
| 同账号二次登录踢掉旧会话 | 旧会话 401 `session_revoked`，新会话 200 | live |
| refresh 轮换 | 200，签发新 access/refresh | live |
| 跨站 Origin 的 POST | 403 | live，`Origin: http://evil.example` |
| 登出 | 204，随后业务接口 401 | live |
| CLI `auth list` | 能列出超管与最近登录 IP | 对同一存储执行 |
| 前端测试 | **274 passed / 64 files** | `npx vitest run` |
| 前端类型与构建 | `tsc -b --force` 无错误；`vite build` 成功 | 产物 `frontend/dist` |
| 明文密码 | 响应与日志均不含；库中仅 scrypt 哈希 | live 断言 + 代码路径 |

以上 live 结果由 `scripts/auth-smoke.py` 自动重放（起临时服务、跑完自动关闭，不落盘到项目数据目录）。

**未验证（不要当成已验收）**：

- **TLS 实际握手**：`docker/nginx.tls.conf` 只做了配置校验，没有用真实证书跑通 `https://` 全链路。
- **浏览器端交互**：登录页、改密页、用户管理页没有跑 Playwright 端到端，只做了类型检查、单元测试与构建。
- **多 worker 并发**：只在单进程 uvicorn 下验证，`--workers > 1` 的踢下线一致性未实测（设计上依赖数据库而非进程内缓存，但没有实测数据）。
- **性能**：登录耗时、scrypt 开销、会话查询延迟均无实测数字。

---

## 12. 后续（不在本次范围）

1. 业务权限：数据集/模型按 `created_by` 归属，删除/发布限创建者或超管。
2. 2FA（TOTP），超管强制。
3. SSO 适配层（OIDC），届时新增 `auth_providers` 表，`users` 加 `external_id`。
4. 审计导出与告警（连续失败、异地登录）。

---

## 13. 交付清单

后端（新增）：

- `src/yolo_factory/auth/models.py`、`passwords.py`、`service.py`、`dependencies.py`、`middleware.py`、`router.py`、`bootstrap.py`、`schemas.py`
- `tests/integration/test_auth.py`（29 用例）
- `scripts/auth-smoke.py`（真实 HTTP 冒烟，15 项断言，自带临时存储）

后端（修改）：

- `src/yolo_factory/api/app.py`（全局鉴权依赖、路由注册、生命周期清理、安全中间件）
- `src/yolo_factory/registry/database.py`（auth 表注册到 metadata）
- `src/yolo_factory/cli/app.py`（`yolo-factory auth create-admin / reset-password / unlock / list`）
- `tests/conftest.py`（仅测试环境关闭鉴权的开关）

前端（新增）：

- `frontend/src/api/client.ts`、`frontend/src/api/auth.ts`、`frontend/src/api/client.test.ts`
- `frontend/src/auth/AuthContext.tsx`、`frontend/src/auth/AuthGate.tsx`
- `frontend/src/pages/auth/LoginPage.tsx`、`ChangePasswordPage.tsx`
- `frontend/src/pages/admin/UserManagementPage.tsx`

前端（修改）：

- `frontend/src/api.ts`（所有请求出口统一走带凭据的 `apiRequest`，401 单飞刷新）
- `frontend/src/main.tsx`、`App.tsx`、`navigation.tsx`、`styles.css`

部署：

- `docker/nginx.tls.conf`、`docker/web-entrypoint.sh`、`docker/nginx.conf`、`docker/web.Dockerfile`、`compose.yaml`
