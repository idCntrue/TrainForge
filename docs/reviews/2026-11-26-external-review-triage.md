# 外部审查报告核验与分诊（2026-11-26）

被核验对象：`C:\Users\chenNuo\.gemini\antigravity\brain\19975f7f-6728-4a60-88c2-11049b309908\trainforge-review-report-2026-11-25.md`

核验基线：HEAD `6874830`（TrainForge 0.3.0），本地 `D:\YOLO_DATA`，生产 `root@188.239.20.49`（只读查询）。
本轮不改代码；仅新增本文档。

## 一、总体可信度

- **方向可信，事实准确度约八成**：P0 越权下载、门禁与生产分叉、无 seed/无真续训、静态图分组泄漏，这四条都亲手复现或读实了。
- **4 处偏差**：`X-Real-IP` 可绕过限流（生产 nginx 会覆盖该头、API 端口未对外）、cgroup 完全未设限（生产 `.env` 设了 900m，但高于物理 800MB，等于没保护）、推理 `refresh()` 不探测死进程（启动时 `recover_stale_runs` 已覆盖）、默认 `admin123` 仍在用（生产 6 个账号都已改密）。
- **1 处低估**：`.pt` 上传 pickle 反序列化被定为 P2，实际是「任意 member 可在 API 进程内执行代码」，应升 P1。
- **1 处高估**：`import_images` 整文件读入内存，但 Starlette 已把上传落盘（>1MB 走临时文件），峰值是单张 ≤50MB，不是整批。
- **最大盲区**：报告没发现门禁的「空样本即通过」——实测扶梯模型 5 张门禁图里 3 张 0 检测，`pairs=[]` 也判 `mask_consistency=True`。

## 二、逐条分诊

| 报告条目 | 判定 | 证据（file:line / 命令输出） | 真实影响 | 建议动作 |
|---|---|---|---|---|
| P0 `/api/artifacts` 与 `/api/frame-assets/content` 可下载 `registry/factory.db`、`ai_secret.key` | **确认属实，且生产在跑** | `api/app.py:2524-2534` 只校验在 storage root 内；`app.py:3575-3582` 同上；全局仅 `require_session`（`app.py:758`）。临时 TestClient 实测：member 下载 DB `200 / 4096 B`、key `200 / 44 B`。生产镜像同文件同行号，nginx 无拦截（`docker/nginx.tls.conf:67` 仅反代） | 5 个 member 中任何一个都能拿走全库（密码哈希、会话哈希、AI 密文）与 Fernet 主密钥；`/srv/yolo-factory/data/registry/` 下还有 40 个历史 DB 副本 | **立即修** |
| P1 业务/运维接口无 RBAC（备份、缓存清理、级联删、发布） | **确认属实** | 全库只有 `auth/router.py:179` 用了 `require_super_admin`；`app.py:1087-1108`、`1286`、`2897`、`2125` 均无角色校验。临时测试 member 调 `POST /api/operations/database-backups` 返回 `201` | 任意标注员可删整条任务链+磁盘资产、删已发布数据集、发布/删除模型、反复建备份占盘；且**没有 restore**，删了不可恢复 | **立即修** |
| P1 `mask_consistency` 是建议门禁，掩膜坏了也能发布 | **确认属实，属有意取舍** | `models/repository.py:10,221`；`gate_runner.py:231` 把 mask 排除出 `passed`；`tests/unit/models/test_repository.py:90` 测试名就是 `..._non_blocking_advisory` | 分割模型 ONNX 掩膜错位/崩坏不会阻断发布；对像素级业务是硬伤 | **立即修**（至少 segment 任务改阻断） |
| P1 门禁用 `ultralytics.YOLO(onnx)`，生产用 `OnnxDetector` | **确认属实，且已有实证事故** | `gate_runner.py:213` vs `inference/runner.py:188`。2026-11-25 生产 mask 错位 bug 正是 `OnnxDetector` 的 letterbox 裁剪问题，门禁全程通过（修复见 commit `92b6aa2`） | 门禁证明不了生产路径可用，这是「测的不是上线的东西」 | **立即修** |
| P1 无 `seed`/`deterministic`，环境指纹不全 | **确认属实** | `training/models.py:6-28` 无字段；`ultralytics_adapter.py:267-295` 的 `train_options` 无 seed；`manifest.py:54-61` 只记 python/torch/ultralytics | 同数据同参数重跑结果不可复现；本轮扶梯 E1/E2/E5 的 ±0.01 波动无法区分是参数还是随机性 | **立即修（成本低）/ 指纹延后** |
| P1 无 `last.pt` 真续训，`retry` 从头跑 | **确认属实** | `api/app.py:1736` `base_model=source.spec.base_model`；全库无 `resume=True` | 中断即丢全部 epoch；本机驱动复位一晚三次，实际损失过 26 轮 | **立即修** |
| P1 静态上传图每图独立 `source_group`，无跨切分 pHash | **确认属实** | `app.py:2977` `image-source-{uuid}`；切分按 `source_group`；`validation.py:246-257` 只比 SHA-256；pHash 仅存在于 `frames/deduplication.py:27`（手动去重接口） | 同场景连拍会跨 train/val，指标虚高；视频抽帧路径不受影响 | **延后，但数据治理优先** |
| P1 800MB 内存：SAM 永久缓存、图片整读、全局单槽锁 | **部分成立** | SAM 属实（`sam_executor.py:19,29-38` 无驱逐/无 unload）；detector 已有单模型驱逐与 `unload()`（`labeling/detector.py:16-17,47`）；图片峰值单张 ≤50MB（`app.py:2967,2970`）；锁属实（`operation_guard.py:27` 固定 key `"global"`，9 类操作共用） | 真正先崩的是「锁互斥 + SAM 常驻」：一人跑门禁/发布，其他人 SAM/单图检测/备份全部 409；切过 sam2_t+s 后常驻内存 | **延后（1–2 周内）** |
| P1 `client_ip` 信任转发头可绕过登录限流 | **部分成立（当前不可利用）** | `auth/middleware.py:21-32` 直接读 `X-Real-IP`；但 `docker/nginx.tls.conf:72` 用 `$remote_addr` 覆盖该头，且生产 `ss -lntp` 只开 22/80/443，API 8000 未发布 | 从公网走 nginx 无法伪造；若将来直连 API 或换反代，立刻成立 | **延后（顺手加可信代理判断）** |
| P1 默认 `admin/admin123`、不强制改密 | **部分成立（生产已避开）** | `auth/bootstrap.py:12,27-36`；`AUTH_FORCE_PASSWORD_CHANGE` 默认 False（`auth/service.py:76,101`）。生产 6 个账号 `password_changed_at` 均非空，admin 于 11-18 改密 | 代码默认仍危险；当前这份部署没踩中 | **立即修默认值（1 行）/ 生产不紧急** |
| P2 `OnnxDetector` 缺 task 元数据默认 `segment`；batch 同 stem 覆盖 | **确认属实（影响有限）** | `onnx_engine.py:147`；`runner.py:253` 用 `Path(path).stem.jpg`。导入检查器其实能从输出形状推断 task（`imported_inspector.py:20-36`），但 runner 不传 | 无 metadata 的第三方 detect ONNX 会错减 32 通道；官方 ultralytics 导出带 metadata，故实际触发面小 | **延后（改 2 行）** |
| P2 推理进程取消不杀树、`refresh()` 不探测死进程 | **部分成立** | `inference/executor.py:158` Windows 用 `os.kill(SIGTERM)`；但启动时 `app.py:849` 调 `recover_stale_runs`（`executor.py:164-172`）会标 interrupted。生产是 Linux，Windows 分支不生效 | 本机开发场景的小瑕疵，不是生产风险 | **不修（或顺手对齐 training 的树杀）** |
| P2 上传 `.pt` 在主进程 pickle 反序列化 | **确认属实，应升 P1** | `api/app.py:2224` → `imported_inspector.py:45` `YOLO(str(path))`；ultralytics `torch_safe_load` 的 `safe_only` 默认关（读源码确认） | 任意 member 上传恶意 `.pt` = 在 API 容器内执行代码（容器 root），可读全部数据与密钥 | **立即修（升 P1）** |
| P2 无 lint/类型检查、`alembic` 死依赖 | **确认属实** | `pyproject.toml:15` 列 `alembic==1.16.4`，无 `alembic.ini`；无 ruff/mypy/eslint 配置 | 维护成本，不直接影响业务 | **延后** |
| P2 零面积/越界框不拦、同批同名覆盖 | **确认属实（低概率）** | `validation.py:128-136` 只查 `[0,1]`；`release.py:180` 直接 `copy2`；其实导出阶段 `exporter.py:66` 已按 `source.name` 覆盖 | 退化多边形可能训练时报错；同名图会静默丢一张 | **延后** |
| P3 有备份无恢复、无结构化日志 | **确认属实** | `operations/database_backup.py` 只有 `create/list/_prune`；CLI 无 restore；无 request_id 中间件（`request_id` 只做幂等键） | 删库/坏库时只能手工拷回，没演练过 | **延后（建议 60 天内）** |
| P3 前端 `antd` chunk 1,128.61 kB | **确认属实** | `frontend/dist/assets/antd-CDGCRcQU.js` = 1,128,612 B | 首屏多 355 kB gzip | **不修（可接受）** |
| 报告称 638 passed / 1 skipped | **确认属实** | 本地重跑：`638 passed, 1 skipped in 205.81s` | — | — |
| 报告称业务表无 owner、全员平权 | **确认属实，但属文档化债务** | `registry/models.py` 仅 `heavy_operation_leases.owner_id`；`docs/server-deployment-plan-2026-10-15.md:136-138` 明确把「资源归属、对象级授权」列为首次公开访问前必做 | 不是隐藏坑，是计划里没做完就上线了；生产现有 5 个 member | **修 RBAC 时一并处理** |

## 三、外部盲区补充（报告没覆盖）

1. **门禁空样本即通过（最严重）**：`gate_runner.py:161` 对 `pairs=[]` 返回 `True`，`:229` 的 `all()` 也为真。扶梯模型门禁 5 张里 3 张 0 检测，实际只有 2 张有效对比，`gates` 却全绿。等价于「抽了 5 张，其中 3 张没考」。
2. **`YOLO.val` 不传 `imgsz` 的担忧不成立**：实测加载 `best.pt` 后 `model.overrides['imgsz'] == 704`，checkpoint 自带训练分辨率，val 不会偷偷降到 640。报告把它列为缺陷是误读。
3. **生产 cgroup 是 900m，但物理内存只有 800MB**：`docker inspect` 943718400 B、`free -m` total 800、swap 4GB 已用 387MB。有参数但设得比物理内存还大，等于没有保护；报告说「完全未内置」不准确，结论仍然成立。
4. **备份与数据库同盘、无异地副本**：`/srv/yolo-factory/data` 9.0GB，40 个历史 DB 副本全在同一块盘；没有 restore 也没有演练。报告只提了 restore。
5. **配置双份且不一致**：`configs/tasks/otis-inspection-segment.yaml` 与 `otis-inspection-segmentation.yaml` 同一个 `task_id`，前者缺 `class_display_names`；一旦首选文件丢失，中文类名会静默消失。
6. **同名覆盖比报告说的更早一层**：`annotations/exporter.py:66` 在导出时就用 `source.name` 覆盖了，`release.py:180` 只是二次覆盖。
7. **业务表无 owner 是写在部署计划里的已知债**，不是「作者留了债没标」；但它被生产上线越过了前提。
8. **生产 5 个 member、单 uvicorn worker**：`ps` 显示 `--workers 1`，所有进程内缓存/锁都是全局共享，报告对并发的判断成立，但没提 worker=1 这个放大因素。

## 四、如果只做 3 件事

1. **存储与高危接口收口（1–2 天）**：`/api/artifacts`、`/api/frame-assets/content` 改白名单（只允许 `training-runs/`、`inference-runs/`、`model-versions/`、`frame-batches/`，拒绝 `registry/` 和 `.*`）；备份、清理、级联删、发布、导入模型全部 `require_super_admin`；`.pt` 导入改子进程并限管理员；补负向测试。
2. **门禁与生产同源（2–3 天）**：`mask_consistency` 对 segment 改阻断；门禁改用 `OnnxDetector` 跑；样本必须至少有 1 个检出才算有效，空图不计入；顺手补 `db restore`（有备份没恢复等于没备份）。
3. **训练可复现（2–3 天）**：`TrainingRunSpec` 加 `seed`（默认 42）与 `deterministic`；`manifest.json` 补 Git SHA/CUDA/GPU；提供 `resume=True` 从 `last.pt` 续训。

理由：第 1 件是唯一能被外部直接利用的；第 2 件已经让生产踩过一次 mask 错位；第 3 件决定你后面「这版比上版好」的结论是否成立。
