# 版本留言板（反馈与需求）设计方案

状态：待确认 · 作者：YOLO 全栈工程师 · 日期：2026-11-19

## 1. 一句话方案

给平台的**每个发布版本**挂一块独立留言区：登录用户可以在当前版本下留言（体验反馈 / 问题 / 功能需求）、互相回复、点赞；每个版本自动把点赞最高的 3 条置顶，每条有编号和状态（待评估 → 已排期 → 开发中 → 已完成 / 不采纳）。入口放在顶栏「刷新全部数据」左侧，点开是一个右侧抽屉，不新增导航页。

## 2. 先定一个前提：「版本」指什么

本文按**平台发布版本**设计（`0.2.6-rc.1` 这种），理由是：

- 留言内容是「这个版本用起来怎么样」「想要什么新功能」，主语是平台，不是某份数据。
- 入口在顶栏（全局），不属于任何业务页面。
- 现有「数据集版本」是不可变训练输入，给它挂体验反馈在语义上说不通。

**目前踩到的现实问题**：平台版本号只存在于 `app.py` 的 `FastAPI(version=...)` 和 `/api/health`，界面上任何地方都看不到。所以这个功能顺带补一件事——把当前版本号显示出来。

如果确认你指的是**数据集版本**，改动很小：`release_id` 外键从 `app_releases.id` 换成 `dataset_releases.id`，其余 90% 设计不变；但「体验反馈」类留言就不该挂上去了。

## 3. 参考实现：GitHub Releases + Discussions/Issues

你说"类似 GitHub 的那个"，是 GitHub 常配套使用的两块功能：

| GitHub | 对应到这个方案 |
|---|---|
| **Releases**：每个版本一页，版本说明 + 页面底部评论区 | 每个版本一块留言板，版本说明自动从 `CHANGELOG.md` 生成 |
| **Discussions / Issues**：发帖、回复、👍 反应、按 Top/最新排序、可关闭 | 留言三类（体验/问题/需求）、点赞、最新/最热排序、状态流转 |
| Issue 的 `#123` 编号 | 每条留言有全局编号，口头或截图引用方便（"看 #12 那条"） |
| Issue 时间线：谁在什么时候改了什么状态 | 状态变更时间线（复用现有 `audit_events`，不新建表） |
| Member / Owner 徽标 | 超管回复自动挂「管理员」徽标 |
| Issue 关闭 = 已解决，或关闭 = 不采纳 | 状态 `done` / `declined`，列表默认收起 |
| Canny / UserVoice 的投票看板（需求收集站） | 点赞最高的前 3 条置顶 |

### 采纳与不采纳

| GitHub 的做法 | 我们 | 原因 |
|---|---|---|
| 多种表情 reaction（👍❤️🚀…） | ❌ 只做单一 👍 | 多种表情会让"最高赞"失去唯一含义，置顶规则没法算 |
| Markdown 渲染 | ❌ 纯文本 + 保留换行 | 引入 XSS 面和编辑器成本；内部留言用不上表格和代码块 |
| 嵌套回复 | ❌ 单层 + @显示名 | 移动端缩进两级就看不清；GitHub 自己在弱化多层嵌套 |
| 标签、指派、里程碑 | ❌ 不做 | 内部团队，三类 + 状态已经够用 |
| 订阅与邮件通知 | ❌ 不做 | 顶栏未读徽标足够 |
| 版本说明从 CHANGELOG 生成 | ✅ | 已有 CHANGELOG，避免两处维护 |
| 状态流转 + 时间线 | ✅ | 提需求的人最关心"有没有人看、做没做" |
| 全局编号 #N | ✅ | 讨论时能精确指代 |
| 「Latest」版本标记 | ✅「当前版本」标记 |

一句话：**数据模型和交互照 GitHub 的成熟做法，功能砍到适合内部小团队的最小集。**

## 4. 用户故事

| 角色 | 场景 |
|---|---|
| 普通成员 | 用新版发现导出慢，在当前版本留言，被管理员回复"下个版本修" |
| 普通成员 | 想要「按类别统计 mAP」，提一条功能需求，其他人点赞顶上去 |
| 普通成员 | 看到别人的需求，回复补充细节 |
| 超管 | 看当前版本被顶到最前的 3 条需求，决定下一版做什么 |
| 超管 | 把某条需求状态改成"计划中/已完成"，隐藏广告式或重复留言 |
| 任何人 | 顶栏看到红点数字，知道有新留言或有人回复了自己 |

## 5. 数据模型

5 张新表，全部由 `Base.metadata.create_all` 自动创建（新表不需要 ALTER 迁移；以后改列才需要）。

```sql
-- 平台发布版本（"一块留言板"）
CREATE TABLE app_releases (
  id            VARCHAR(64) PRIMARY KEY,   -- 内部 id，如 rel_0.2.6-rc.1
  version       VARCHAR(64) NOT NULL UNIQUE,
  title         VARCHAR(200) NOT NULL,     -- 展示名，默认 "0.2.6-rc.1 版本"
  notes         TEXT NOT NULL DEFAULT '',  -- 版本说明，自动从 CHANGELOG 抽取草稿
  published_at  DATETIME NOT NULL,
  is_current    BOOLEAN NOT NULL DEFAULT 0, -- 同一时刻只有一条为 1
  created_at    DATETIME NOT NULL
);

-- 留言（含反馈/问题/需求三类）
CREATE TABLE feedback_posts (
  id            VARCHAR(64) PRIMARY KEY,
  seq           INTEGER NOT NULL UNIQUE,   -- 全局编号，界面上显示为 #12
  release_id    VARCHAR(64) NOT NULL REFERENCES app_releases(id) ON DELETE CASCADE,
  user_id       VARCHAR(64) NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
  category      VARCHAR(16) NOT NULL,      -- feedback | bug | feature
  body          TEXT NOT NULL,             -- 纯文本，1~2000 字
  status        VARCHAR(16) NOT NULL DEFAULT 'open', -- open|planned|doing|done|declined
  hidden_at     DATETIME,                  -- 超管隐藏
  deleted_at    DATETIME,                  -- 软删除，作者或超管
  edited_at     DATETIME,                  -- 作者改过正文则非空，界面显示"已编辑"
  created_at    DATETIME NOT NULL,
  updated_at    DATETIME NOT NULL
);
CREATE INDEX ix_feedback_posts_release ON feedback_posts(release_id, created_at DESC);
CREATE INDEX ix_feedback_posts_user ON feedback_posts(user_id);

-- 回复（单层平铺，不嵌套）
CREATE TABLE feedback_replies (
  id            VARCHAR(64) PRIMARY KEY,
  post_id       VARCHAR(64) NOT NULL REFERENCES feedback_posts(id) ON DELETE CASCADE,
  user_id       VARCHAR(64) NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
  body          TEXT NOT NULL,             -- 1~1000 字
  deleted_at    DATETIME,
  created_at    DATETIME NOT NULL
);
CREATE INDEX ix_feedback_replies_post ON feedback_replies(post_id, created_at);

-- 点赞（去重靠主键，天然幂等）
CREATE TABLE feedback_votes (
  user_id       VARCHAR(64) NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  target_type   VARCHAR(8)  NOT NULL,      -- post | reply
  target_id     VARCHAR(64) NOT NULL,
  created_at    DATETIME NOT NULL,
  PRIMARY KEY (user_id, target_type, target_id)
);
CREATE INDEX ix_feedback_votes_target ON feedback_votes(target_type, target_id);

-- 每个用户在每个版本的"看到哪了"，用于未读红点
CREATE TABLE feedback_reads (
  user_id       VARCHAR(64) NOT NULL,
  release_id    VARCHAR(64) NOT NULL,
  last_seen_at  DATETIME NOT NULL,
  PRIMARY KEY (user_id, release_id)
);
```

**刻意不做的冗余**：不在 `feedback_posts` 存 `like_count`/`reply_count` 计数列。内部团队数据量在千级，聚合查询 <10ms；冗余计数会增加点赞并发和删除时的不一致风险。真到万级再加缓存列也不迟。

**编号规则**：`seq` 在插入时取 `MAX(seq)+1`，与留言同一事务；SQLite 是单写者，不会撞号。编号**永不回收**：删掉的 #7 不会让 #8 变成 #7，引用永远有效（和 GitHub issue 编号一致）。

**状态时间线不建新表**：现有 `audit_events` 已有 `target_type` / `target_id` / `detail_json`，状态变更写一条 `action='feedback.status'` 即可，读取时按 `target_id` 查。隐藏/删除同样记录。

**作者信息**：留言/回复只存 `user_id`，展示时 join `users` 取 `display_name` 和 `role`。用户被禁用或删除时，留言保留并显示为「已注销用户」——不级联删留言（保留历史讨论）。

## 6. 规则设计

### 6.1 置顶（核心规则）

- **算法**：当前版本内，未隐藏、未删除的留言按 `like_count DESC, created_at ASC` 取前 3。
- **门槛**：点赞数 ≥ 1 才进置顶区；全 0 赞时置顶区为空，不硬塞。
- **并列**：点赞相同按**先发的在上**（`created_at ASC`）。这样排序稳定，刷新不会跳来跳去。
- **分页去重**：置顶的 3 条从主列表里排除，翻页不会重复出现。
- **管理员不做手动置顶**（v1）：你要求的是"点赞最高的三个"，加手动置顶会和自动规则打架、解释成本高。管理员有「隐藏」，需要打压就隐藏。
- **置顶只影响展示顺序，不影响"最新"排序的结果集**：默认视图 = 置顶区 + 其余按最新；切到"最热"时整个列表按点赞排序，不再单独分区。
- 这与 GitHub Discussions 的「Top」排序是同一套逻辑，差别只是把 Top 3 固定到顶部。

### 6.2 排序与筛选

- 排序：`最新`（created_at DESC，默认）/ `最热`（like_count DESC）。
- 筛选：类别（体验/问题/需求）、状态。
- **默认只显示未关闭的**（`open`/`planned`/`doing`），和 GitHub 默认只列 open issue 一致；切到「已完成」「不采纳」才显示关闭项，关闭项标题带删除线、整条降透明度。
- 分页：`limit=20`，`offset`，返回 `total`；列表采用「加载更多」而不是页码。

### 6.3 点赞

- 只能点赞，不能点踩（避免互踩、规则复杂）。
- 一人一票，靠 `(user_id, target_type, target_id)` 主键保证；重复点赞幂等返回当前计数，不报错。
- 允许给自己的留言点赞（内部小团队，禁止反而需要额外规则解释）。
- 前端乐观更新（+1 立刻显示），失败回滚并提示。
- 回复点赞列为 P2，v1 只做留言点赞（你原话是"每个留言可以回复和点赞"）。

### 6.4 回复

- **单层平铺**，按时间正序。不做嵌套树：移动端一级级缩进很快就看不清，实现成本也高。
- 回复不可再被回复（想回应某条回复，直接 @显示名 即可，v1 不做结构化 @）。
- 留言作者删除留言 → 回复一并软删除（`ON DELETE CASCADE` 只在物理删除时生效，软删除要显式处理）。

### 6.5 权限

| 操作 | 成员 | 超管 |
|---|---|---|
| 查看 | ✅ | ✅ |
| 发留言/回复 | ✅ | ✅ |
| 点赞 | ✅ | ✅ |
| 删自己的 | ✅ | ✅ |
| 删/隐藏别人的 | ❌ | ✅（软删除） |
| 改留言状态 | ❌ | ✅ |
| 新建/编辑版本 | ❌ | ✅ |

- 所有接口都走现有 `require_session`，未登录 401。
- 超管操作写现有审计表 `audit_events`（`action=feedback.hide` 等），和用户管理一致。
- 软删除而不是物理删除：`deleted_at` 非空即不可见，保留追溯能力。

### 6.6 未读提示

- 每个用户在每个版本记录 `last_seen_at`。
- 未读数 = 该版本内「别人的留言」+「别人回复了我的留言」中，`created_at > last_seen_at` 的数量。
- 顶栏徽标 = 所有版本未读数之和；点开某个版本抽屉时，调 `POST /seen` 更新该版本的时间戳。
- 不引入推送/轮询：首页刷新时顺带更新徽标即可（不额外加请求，见 8.2）。

### 6.7 版本创建与说明

- **自动注册**：应用启动时，若运行版本（`APP_VERSION`）在 `app_releases` 中不存在，自动建一条，`notes` 从 `CHANGELOG.md` 中该版本条目抽取草稿；`is_current` 置 1，其余置 0。
- **手动补充**：超管可编辑 `title`/`notes`、可手动新建版本（用于一天内多次发版但不想升版本号的情况）。
- `Unreleased` 段落**不**作为版本入库（未发布内容不建板）。
- 同一个版本号重复部署 → 复用同一块板，不会产生空板。

### 6.8 状态流转与时间线

- 状态：`open`（待评估）→ `planned`（已排期）→ `doing`（开发中）→ `done`（已完成）；或 `declined`（不采纳）。
- 只有超管能改；每次变更写一条审计事件（`action='feedback.status'`，`detail_json={"from": "open", "to": "planned"}`）。
- 留言详情展示时间线：`#12 由 陈诺 创建` → `超管 张三 将状态改为 已排期` → `超管 张三 回复` …（回复本身按时间插入同一条时间线上，和 GitHub issue 的时间线一致）。
- 状态变更**不**自动生成系统回复，避免时间线里出现机器人噪音；超管想说理由就手动回复一条。
- 列表卡片右上角显示状态色块：待评估灰、已排期蓝、开发中橙、已完成绿、不采纳灰划线。

## 7. API 契约

所有返回都带 `liked_by_me`、`like_count`、`reply_count`，由 SQL 一次带出，避免 N+1。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/releases` | 版本列表：`id, version, title, published_at, is_current, post_count, unread_count` |
| GET | `/api/releases/{id}/feedback?sort=new|top&category=&status=&limit=&offset=` | 返回 `{release, pinned: [], items: [], total, counts: {by_category, by_status}}`；`status` 缺省 = 未关闭 |
| GET | `/api/feedback/{post_id}` | 单条详情：留言 + 全部回复 + 时间线 `events[]` |
| POST | `/api/releases/{id}/feedback` | 发留言 `{category, body}` → 201，返回含 `seq` |
| PATCH | `/api/feedback/{post_id}` | 作者改正文（写 `edited_at`）；超管改 `status` |
| DELETE | `/api/feedback/{post_id}` | 软删除（作者/超管） |
| POST | `/api/feedback/{post_id}/replies` | 回复 `{body}` → 201 |
| DELETE | `/api/feedback/replies/{reply_id}` | 软删除（作者/超管） |
| POST | `/api/feedback/{post_id}/vote` | 点赞，幂等 → `{like_count, liked: true}` |
| DELETE | `/api/feedback/{post_id}/vote` | 取消赞，幂等 → `{like_count, liked: false}` |
| POST | `/api/feedback/seen` | `{release_id}` 更新已读位置 |
| GET | `/api/feedback/unread` | `{total, by_release: {id: n}}`（兜底；平时用 overview 里的字段） |
| POST | `/api/releases` | 超管新建版本 |
| PATCH | `/api/releases/{id}` | 超管改 title/notes |

**写接口统一校验**：`body` 去首尾空白后 1~2000 字（回复 1~1000），类别白名单，留言必须属于存在的版本。

**防刷**：内部团队风险低，只做轻量限制——同一用户 60 秒内最多 5 条留言/回复，单条超过 3 次重复内容直接拒。不做验证码。

## 8. 前端设计

### 8.1 入口

顶栏 `Space` 内、「刷新全部数据」按钮左侧插入：

```
[ 💬 留言板 (3) ]  [ ↻ 刷新全部数据 ]  [ 用户名 ]
```

- 按钮：`Button` + `MessageSquareText` 图标，`Tooltip` 文案「留言板 · v0.2.6-rc.1」。
- 有未读时套 `Badge count`（>99 显示 99+，`size="small"`，红色）。
- 移动端只留图标，不显示文字。
- 不新增导航项：留言板是全局辅助功能，进 Dock 会稀释主导航。

### 8.2 抽屉（Drawer）

宽度 `min(720px, 100vw)`，和现有回收站/一致性检查抽屉一致。

```
┌ 留言板 ─────────────────────────────────┐
│ [版本选择器 ▼ 0.2.6-rc.1 当前]  [写留言] │
│ ┌ 版本说明（可折叠）─────────────────┐   │
│ │ • 首页聚合接口 …                    │   │
│ └─────────────────────────────────────┘   │
│ [最新] [最热]  类别: 全部 体验 问题 需求   │
│ ★置顶（点赞前 3）                          │
│  #7 支持按类别导出统计  已排期  👍12 💬3  │
│  #4 训练日志能下载吗     开发中  👍8  💬5  │
│ 最新                                       │
│  #12 导出 200 张图要 40 秒  👍2  💬0      │
│  ...                                      │
│              [ 加载更多 ]                  │
└───────────────────────────────────────────┘
```

- 每条留言：`#编号`、头像 = 显示名首字圆形色块、名字（超管挂「管理员」小标）、类别 Tag（体验=蓝/问题=红/需求=紫）、状态色块、相对时间、正文（`white-space: pre-wrap`，不解析 HTML）、点赞按钮（已赞高亮）、「回复 n」展开。
- 点开单条 = 详情视图（可返回）：正文 + 时间线（创建/状态变更/回复按时间混排）+ 底部输入框。
- 回复展开后：平铺列表 + 底部输入框（Ctrl/⌘+Enter 提交）。
- 超管额外看到：状态下拉、隐藏按钮。
- 已编辑的留言在时间后显示「已编辑」小字。
- 空状态：「这个版本还没有留言，来说说用起来怎么样」+ 写留言按钮。
- 加载：抽屉打开时拉 `GET /api/releases` + 当前版本的 feedback，两次请求并行；版本切换只拉 second。
- 首页徽标：`workspace-overview` 里加 `feedback: {current_release_id, unread}` 字段（见 8.4），不强加请求。

### 8.3 文案

- 入口：留言板
- 按钮：写留言
- 占位：说说这个版本用起来怎么样，或者你希望增加什么功能…
- 置顶区标题：大家觉得重要（按点赞排序，前 3 条）
- 已读提示不需要 toast。

### 8.4 性能预算

- 首屏不多发请求：未读数并入现有 `/api/workspace-overview`（该接口本来就在首页调用）→ 首页请求数仍是 1。
- 打开抽屉：2 个请求，目标 <400ms（服务端 SQL <20ms，响应 gzip 后 <30KB）。
- 列表分页 20 条，避免一次拉全量。
- 排序/筛选切换走服务端，不在前端重排（置顶规则以服务端为准，避免前后端不一致）。

## 9. 安全

- 全部纯文本渲染：React 默认转义，不引入 `dangerouslySetInnerHTML`，不做 Markdown（v1）。
- 正文长度上限 + 类别白名单 + 版本存在性校验。
- 写接口走现有 CSRF/同源策略（现有中间件已限制跨源写）。
- 隐藏/删除写审计日志。
- 不做匿名、不做外链附件：避免垃圾内容和存储滥用。图片附件列为 P2（需接对象存储与配额）。

## 10. 测试与验收

**后端（pytest）**
- 置顶：3 条边界、并列按时间、0 赞不进置顶、隐藏/删除后顺延
- 排序：最新/最热、分页不重复置顶项
- 点赞：并发重复点赞幂等、取消赞、计数正确
- 权限：未登录 401、非作者删除 403、超管可隐藏、状态只有超管能改
- 未读：自己留言不计入、回复我的留言计入、seen 后归零
- 版本：启动自动注册、同版本不重复建、CHANGELOG 抽取、`is_current` 唯一
- 软删除：留言删除后回复不可见、不计入计数
- 编号：并发创建不撞号、删除后编号不复用
- 状态：只有超管能改、时间线事件顺序正确、`done/declined` 默认不出现在列表

**前端（vitest）**
- 顶栏徽标渲染与 99+
- 排序切换、加载更多追加不去重错乱
- 点赞乐观更新与失败回滚
- 空状态 / 版本切换重置列表
- 状态筛选与「已关闭」折叠态

**上线验收**
- 线上开两个账号：A 留言、B 点赞回复，A 的徽标出现未读
- 点赞 4 条不同数量，确认前 3 条置顶且顺序正确
- 超管隐藏第 1 条，第 4 条补位
- 超管把某条改成「已完成」，确认从默认列表消失、时间线出现记录
- 手机宽度 375px 抽屉全屏、输入可用

## 11. 实施计划

| 阶段 | 内容 | 估时 |
|---|---|---|
| 1 | 后端：模型 + 迁移注册 + 版本自动注册 + CHANGELOG 抽取 | 3h |
| 2 | 后端：13 个接口 + 置顶/未读/时间线 SQL + 权限 | 4.5h |
| 3 | 后端测试 | 3.5h |
| 4 | 前端：顶栏入口 + 徽标 + overview 字段 | 1.5h |
| 5 | 前端：抽屉（列表/置顶/排序/分页/点赞/回复/写留言/详情时间线） | 7h |
| 6 | 前端测试 + 移动端适配 | 3h |
| 7 | 构建、部署、线上验收、CHANGELOG | 1.5h |

合计约 **24 小时**，按一个工作日 8 小时算约 3 天；如果砍掉状态与时间线，回到 21.5 小时，约 2.5 天。

建议顺序：先做 1~3 后端并用 curl 验收，再做前端——避免前端做完发现置顶规则要改。

## 12. 风险与取舍

| 风险 | 处理 |
|---|---|
| 点赞刷榜，少数人决定置顶 | 内部团队人数少；置顶只给 3 个，且"最热"视图可见全貌；超管可隐藏 |
| 版本太多太碎（一天多版）导致板子分散 | 建议按"正式发版"建板；日常迭代留 Unreleased，不自动建板 |
| 留言变聊天灌水 | 单层回复 + 轻量限流；后期可加"仅超管可回复"开关 |
| 现有 SQLite 单实例限制 | 无新增并发写压力；留言写入频率极低 |
| 用户被删导致留言悬空 | `ON DELETE RESTRICT` + 展示"已注销用户"，不级联删历史讨论 |

## 13. 明确不做（v1）

- 嵌套回复树、@结构化提醒
- 回复点赞、点踩
- 多表情 reaction（只保留单一 👍）
- Markdown 渲染（纯文本 + 保留换行）
- 标签、指派、里程碑（GitHub issue 的那套项目管理字段）
- 图片/文件附件
- 全文搜索、邮件/短信通知、订阅
- 独立导航页（先进抽屉，量大了再升级成 `/feedback` 页面）
- 跨版本需求看板（"全部版本的需求汇总"）——这是 v2 最有价值的一项，等数据攒起来再做
