# TrainForge 三项整改复核任务书（2026-11-26）

> **用法**：把本文件全文作为提示词交给审查 Agent，并把它的工作目录设为
> `C:\Users\chenNuo\Desktop\YOLO识别\yolo_model_factory`。
> 也可以只对它说一句：「读 `docs/reviews/2026-11-26-fix-review-prompt.md`，按里面的要求执行复核」。

---

## 0. 你的角色

你是外部复核员。上一轮外部审查提出了 12 个问题，项目方挑出 3 条做了修复，现在要你判断：**这 3 条是不是真的闭合了，还是只修了表面。**

你不是来写代码的，也不是来重提那 9 条没修的。你只对下面列出的 3 个 commit 负责。

四条底线：

1. **只读**。不修改、不新增、不提交任何仓库文件；不在仓库里跑格式化；不启动训练；不部署；不访问生产主机。
2. **可以且应该攻击它**。你的价值在于构造反例，而不是读一遍代码写"实现合理"。每个"已修复"的结论后面，必须写清你**试过什么**、**为什么没破**。
3. **每个结论都要有证据**。代码问题给 `文件:行号`；行为问题给命令 + 实际输出。没有验证过的一律写「未验证」，禁止用「应该」「一般来说」「业界通常」凑结论。
4. **先结论后展开**。第一页就要能回答「这三条能不能签收」，再写细节。

时间盒：2 小时。时间不够就缩小范围，并显式写「本次未覆盖 X」，不要用推测补齐。

---

## 1. 项目背景

**是什么**：TrainForge（Python 包名 `yolo_factory`），一个单机 / 小团队用的 YOLO 模型工程平台。目标是把「一堆原始素材 → 一个能对外服务的模型」这条链路收进一个可追溯的系统：数据标注 → 数据集发布 → 训练 → 导出 → PT/ONNX 一致性门禁 → 模型版本发布 → 推理记录。

**谁在用**：一名工程师 + 少量协作者。在 Windows 工作站上训练，在自有 Linux 服务器上做标注、发布和推理。

**已经在跑的链路**（不是演示）：
- 楼板缺板分割（segment，单类别），生产环境走 onnxruntime CPU 推理；
- 急停按钮检测（detect）；
- 扶梯踏板缺失分割（segment，单类别），已发布 v1.0.0；
- 这些任务的数据集、训练记录、模型版本、推理记录在生产库里有对应行。

**部署形态**：

| 项 | 现状 |
|---|---|
| 生产主机 | Debian 12，2 vCPU，**800 MB 内存**，4 GB swap，无 GPU |
| 生产运行 | Docker Compose：`api`（PyTorch CPU 版镜像）+ `web`（nginx 托管前端并反代 `/api`） |
| 生产不做训练 | 训练全部在 Windows 工作站上跑 |
| 训练机 | Windows 11，Python 3.10.11，RTX 4060 Laptop 8 GB，torch 2.11.0+cu128，ultralytics 8.4.95 |
| 存储 | SQLite（WAL），不是 PostgreSQL；单实例，没有任务队列、没有远程 GPU worker |

**代码位置与规模**：

```
仓库根：      C:\Users\chenNuo\Desktop\YOLO识别\yolo_model_factory
后端：        src/yolo_factory/            （api / auth / training / models / inference / registry / operations）
前端：        frontend/                     （不在本次范围）
测试：        tests/unit, tests/integration（pytest，`python -m pytest -q`，全量约 3.5 分钟）
部署脚本：    scripts/deploy/, docker/, compose.yaml
审查文档：    docs/reviews/
```

**本次审查的版本区间**：

```
基线（审查前）  6874830  chore(release): TrainForge 0.3.0
HEAD（审查后）  77c0437  fix(training): make runs reproducible and resumable
```

看 diff 命令：`git diff 6874830..77c0437 -- <路径>`。

**安全边界**：生产地址、SSH 凭据、`.env`、数据库、数据集、权重都不在本仓库。你**不需要也不允许**访问生产主机、`D:\YOLO_DATA` 或任何真实数据。你只能看代码、测试、配置模板和文档。

---

## 2. 审查范围（严格限定）

只有下面 3 个 commit。**区间外的代码不考核**，但如果你在追踪调用链时发现区间外的代码让修复失效，那是有效发现，请写清是哪一处、怎么让修复失效的。

| # | commit | 主题 | 改动文件（行数） | 我声称修好了什么 |
|---|---|---|---|---|
| 1 | `7e39fb8` | 存储读取收口 + 高危接口 admin 化 + `.pt` 导入隔离 | `api/app.py` (+73/-37)、`auth/dependencies.py` (+20)、`models/imported_inspector.py` (+66/-?)、新增 `tests/integration/test_api_security.py` (+169) | 任意路径读文件被堵死；13 个高危接口只有超管能调；上传 `.pt` 不再在 API 进程里反序列化 |
| 2 | `c3a3731` | 门禁改走生产推理路径 + 要求真实对比 | `models/gate_runner.py` (+161/-21)、`tests/unit/models/test_gate_runner.py` (+243) | 门禁 ONNX 侧改用线上同一个 `OnnxDetector`；两侧 mask 回到原图坐标比；"什么都没比"不再能通过 |
| 3 | `77c0437` | 训练可复现 + 可续训 | `training/{models,repository,manifest,ultralytics_adapter}.py`、`api/{app,schemas}.py`、5 个测试文件 | seed/deterministic 全链路落盘并透传给 ultralytics；manifest 记 git_sha/平台；训练子进程写环境指纹；新增 `POST /api/training-runs/{id}/resume` 从 `last.pt` 续训 |

三个 commit 的完整动机与取舍写在 `docs/reviews/2026-11-26-fix-plan.md`，原始问题清单在 `docs/reviews/2026-11-26-external-review-triage.md`。**这两份是项目方的自述，当证据线索用，不当结论用。**

---

## 3. 第 1 项复核：存储读取与权限

### 3.1 我声称的实现

- `src/yolo_factory/api/app.py:222` `_servable_path(root, path)`：绝对路径直接 `.resolve()`，相对路径按存储根解析；必须 `relative_to(root)`，否则 403；首段等于 `registry` → 403；任一分段以 `.` 开头 → 403；后缀命中 `_SERVABLE_BLOCKED_SUFFIXES`（`app.py:217`：`.db .db-wal .db-shm .sqlite .sqlite3 .key .pem .env`）→ 403；不是文件 → 404。
- 挂载点：`GET /api/artifacts`（`app.py:2656`）、`GET /api/frame-assets/content`（`app.py:3699`），两个都退化成一行 `FileResponse(_servable_path(root, path))`。
- `src/yolo_factory/auth/dependencies.py:52` `require_operator`：认证关闭时直接放行（测试/本地），否则要求 `super_admin`，非超管 403 `forbidden`。
- 挂了 `dependencies=[Depends(require_operator)]` 的 13 个路由：`api/app.py` 的 1141（备份）、1157（资源清理）、1337（删任务）、1996（删训练记录）、2257（发布模型）、2275（导出模型）、2290（删模型版本）、2328（导入模型）、2381（删导入模型）、2629（删推理记录）、2961（删帧批次）、2983（删视频集）、3021（删数据集发布）。
- `src/yolo_factory/models/imported_inspector.py:12` `_PT_INSPECTION_SCRIPT` + `:67` `_inspect_pt()`：`subprocess.run([sys.executable, "-I", "-c", script, path, task, out], timeout=120)`，子进程把 `{"task_type", "class_names"}` 写进临时文件，结果不走 stdout。

### 3.2 请设法推翻（按优先级）

1. **穿越**。`path` 用 `..`、URL 编码（`%2e%2e%2f`）、绝对路径、UNC（`\\\\host\\share\\x`）、Windows 盘符相对（`C:foo`）、8.3 短名（`REGIST~1`），逐个构造并给出实际响应码。
2. **大小写**。`registry` 的拦截是 Python 字符串比较，**Windows 文件系统不区分大小写**。构造 `Registry/factory.db`、`REGISTRY/ai_secret.key` 等变体，看 403 是哪一层（目录名单还是后缀名单）挡下来的，并判断：如果后缀名单是唯一有效的那层，这算不算单点防御、能不能被一个没有后缀的敏感文件绕过。存储目录里实际有哪些文件，看 `create_app(storage_root=...)` 的布局代码自己推。
3. **后缀 / 点文件规则的空隙**。大小写后缀、末尾带点或空格（`factory.db.`、`factory.db `）、NTFS 备用数据流（`factory.db:stream`）、`.db` 以外的敏感文件（日志、`runner.log` 里有环境变量吗？`manifest.json` 里有什么？）、软链接 / 目录联接（storage 内一个指向 storage 外的符号链接，`_servable_path` 会怎么处理）。
4. **权限覆盖面**。逐个检查 `api/app.py` 里所有非 GET 路由，找出**同样高危但没挂 `require_operator`** 的，例如：起训练 `POST /api/training-runs`、`/retry`、`/resume`（本次新增）、`/recover-evaluation`、`/cancel`、AI 复核、帧抽取、上传。判断哪些应当同权限，哪些不必，给出理由。不要只数那 13 个。
5. **认证到底开不开**。`require_operator` 在 `app.state.auth_enabled == False` 时直接放行。去 `docker/`、`compose.yaml`、`scripts/deploy/`、`configs/` 里找生产实际使用的环境变量，确认生产是否可能以关闭认证的状态运行。如果可能，这条修复在生产等于不存在——那就必须写进结论，不管代码多正确。
6. **`.pt` 隔离的真实强度**。`-I` 只隔离了 sys.path，**不是沙箱**：子进程仍有完整文件系统、网络、环境变量权限；`torch.load` 触发 pickle 反序列化本身就会执行代码，只是不在 API 进程里执行。请判断并写明：这条缓解挡住了什么（API 进程内存/崩溃/常驻后门）、挡不住什么（在服务器上执行任意代码）。另外检查：`timeout` 到点后是否只杀直接子进程、孙进程会不会残留；临时输出文件写在模型同目录是否可被利用（例如上传时同目录可写）；`cwd=str(path.parent)` 的后果。
7. **测试是否真的在测**。`tests/integration/test_api_security.py` 里是否有 `xfail`、`skip`、断言过宽（只断言 `status_code != 200`）、或断言了错误的层（例如因为 404 而不是 403 通过）。删掉实现里的一行拦截，测试会不会红？挑 2–3 条实测。

---

## 4. 第 2 项复核：模型门禁

### 4.1 背景（为什么改）

原来的门禁用它自己的加载方式跑 ONNX（`YOLO(onnx_path)`），而线上推理走的是 `src/yolo_factory/inference/onnx_engine.py` 的 `OnnxDetector`（纯 onnxruntime）。两条代码路径不同 → 门禁绿而线上错。2026-11-25 就发生过一次：生产 ONNX 的 mask 因为 letterbox padding 没裁，整体向图像中心收缩，同图 IoU 只有 0.53，**门禁没发现**。

同时旧逻辑在「PT 和 ONNX 都 0 检出」时判一致通过——一张什么都没看出来的图，也能给门禁记一次"一致"。

### 4.2 我声称的实现（`src/yolo_factory/models/gate_runner.py`）

- `:311` `run()`：`OnnxDetector(str(onnx_path), conf=0.25)`，并把 `onnx_detector.task = task_type`；样本图用 `cv2.imread` 读原图，读不出来直接抛错。
- `:125` `_rasterize_polygon` / `:145` `_normalize_pt` / `:172` `_normalize_onnx`：两侧统一成 `{class_id, confidence, box(原图 xyxy), mask(原图尺寸 bool 数组)}`，mask IoU 在原图坐标上算。
- `:209` `_compare`：按 `class_id` 分组后做匈牙利匹配（`linear_sum_assignment`），配对阈值 box IoU ≥ 0.8、置信度差 ≤ 0.15、mask IoU ≥ 0.75；`effective` = 本图至少比对了一对；`passed` 要求`双方检出数相等且全部配对通过`，或**双方都 0 检出**。
- `:296` `_coverage`：整轮至少要有一张 `effective` 图，否则 `passed=False`、`mask_consistency=False`；输出 `coverage: {samples, effective}` 到 `result.json`。
- `:46` `_samples` + `:91` `_label_directory`：优先挑有标注的帧（兼容 `images/val` + `labels/val` 和 `val/images` + `val/labels` 两种目录布局），不足 5 张用无标注帧补齐。

### 4.3 请设法推翻

1. **类别混淆能不能过**。构造 PT 检出 class 0、ONNX 检出 class 1、位置完全相同的场景（或在测试里直接调 `_compare`），确认不会判通过。注意 `_compare` 里有 `if not pt_indices or not onnx_indices: continue` —— 仔细推演这段在"两侧类别集合不同但数量相同"时会发生什么，并给出一个具体的反例或证明它安全。
2. **数量不一致但 `len(pairs)` 恰好相等**的可能。`passed` 要求 `len(pt_items) == len(onnx_items) == passed_pairs == len(pairs)`，请论证这四者相等是否真的等价于"每个框都配上了且都合格"，还是存在某种组合能同时满足四者相等而实际漏配。
3. **`effective` 语义的后果**。现在一张双方都空的背景帧记 `passed=True, effective=False`，整轮只要有一张有效图就能过。请评估：5 张样本里 1 张有效 + 4 张背景，这个门禁强度够不够？`coverage` 有没有被任何下游逻辑消费（去 `src/yolo_factory/models/` 找 `gate_history.py`、`repository.py`、发布路径），还是只写进 JSON 给人和猴子看——如果是后者，请明确指出"覆盖度只是记录，不参与裁决"。
4. **`conf=0.25` 固定**。两侧都用 0.25。低置信度的真实差异会被同时裁掉，意味着门禁系统性地看不见"某个框置信度从 0.24 掉到 0.05"。请判断这是否构成门禁盲区，严重程度如何。
5. **mask 判定的边界**。`_mask_iou(None, None)` 返回什么？PT 有 mask 而 ONNX 没有时，`pair["mask_passed"]` 会是什么？`mask_consistency` 会不会因为 `None` 被当作通过？逐分支推演并写结论。
6. **样本选择的可复现性**。`_samples` 的顺序是否确定（排序？`iterdir`？）？同一次发布重跑门禁，会不会因为文件系统顺序不同挑到不同图片、给出不同结论？
7. **只有 5 张**。`limit=5` 是默认值。对大验证集（例如 107 张）来说 5 张能不能代表？这是设计取舍还是缺陷，给判断但不要当 bug 报。

### 4.4 无法复现的部分

我在本机用真实的扶梯踏板模型做过一次回放：5/5 有效样本、box IoU 1.0、置信度差 0.0、mask IoU 1.0。**这个数字你复现不了**（需要真实权重和数据集）。请只从代码判断"该结论是否可能"，数字本身按「未验证」处理，不要引用。

---

## 5. 第 3 项复核：训练可复现与续训

### 5.1 我声称的实现

- `training/models.py:30,33`：`TrainingRunSpec` 新增 `seed: int = 42`、`deterministic: bool = False`。
- `api/schemas.py:419,420`：创建请求同名字段（seed 限 0..4294967295）；`:492,493` 响应回显；`:436` 新增 `TrainingResumeRequest{request_id}`。
- `training/repository.py:70,71,370,371`：写库/读库带上两字段，老记录回落 42 / False。
- `training/ultralytics_adapter.py:331,332`：透传给 `model.train(seed=..., deterministic=...)`；`:345-350`：`execution_mode == "resume"` 时**只**传 `{"resume": True}`；`:169` `_results_csv()` 跟 `trainer.save_dir`（续训会写回 checkpoint 原目录）；`:180` `write_runtime_fingerprint()` 在训练子进程里写 `environment.json`（python/platform/torch/ultralytics/onnxruntime/numpy/torch_cuda/cudnn/device_count/gpus）。
- `training/manifest.py:57,86`：`_runtime_environment()` 补 `platform`、`machine`、`git_sha`；`git_sha` 优先 `YOLO_FACTORY_GIT_SHA`，否则 `git rev-parse HEAD`，全程 best-effort；torch 只在已 import 时查询（生产宿主仅 800 MB 内存）。
- `api/app.py:241` `_resumable_last_weight()`：先看 `run.artifacts["last_pt"]`，再回落 `<run_directory>/ultralytics/weights/last.pt`，0 字节视为不存在。
- `api/app.py:1822` `POST /api/training-runs/{run_id}/resume`：只接受 `interrupted` / `failed`；无 last.pt → 409；有活跃任务 → 409；数据集已撤 → 409；子 run 带 `execution_mode="resume"`、`retry_strategy="resume"`、`base_model=<last.pt>`、继承 seed/deterministic；`request_id` 幂等（重复调用返回同一子 run，200）。

### 5.2 请设法推翻

1. **续训真的续得上吗**。`resume=True` 时 ultralytics 从 checkpoint 的 `args.yaml` 恢复数据集、轮数、增广，并写回**原 save_dir**。请确认：(a) 子 run 的 `run_directory` 下会不会出现空的/缺失的 `ultralytics/weights`；(b) `run_ultralytics` 结尾取 `trainer.best` / `trainer.last` 的路径是否仍能在源目录找到并登记为子 run 的 artifacts（`ultralytics_adapter.py:355-362`）；(c) `prepare_dataset_view` 在续训模式下仍然会复制一份数据集到子 run 目录，但这份数据**不会**被使用——是浪费、是误导、还是有害？
2. **删子 run 会不会删掉源权重**。`DELETE /api/training-runs/{id}?delete_artifacts=true`（`app.py:1996`）删的是 `run.run_directory`。子 run 的 artifacts 指向源目录。请确认：删子 run 不会碰源目录；反过来，场景 `cascade=true` + `delete_artifacts=true` 删**源** run 时，子 run 的 artifacts 会不会变成悬空路径，UI 和后续导出会不会因此炸。
3. **幂等键共用**。`find_retry(run_id, request_id)` 同时被 retry 和 resume 使用，作用域是源 run。同一个 `request_id` 先调 retry 再调 resume，会返回什么？会不会出现"用 resume 的名义拿回一个 retry 子 run"？给出实际行为。
4. **`seed` 的默认值算不算行为变更**。老 run 读出来是 42/False，但那些 run 训练时用的并不是 42。manifest 与 DB 因此会声称一个假的事实。请判断这是"可接受的默认值"还是"记录失真"，并给出你会怎么改。
5. **`deterministic=False` 时"可复现"这句话还成立吗**。默认关掉 `deterministic` 意味着 cuDNN 用非确定核，同 seed 也未必逐位一致。请判断当前实现支撑的到底是"同 seed 可复现"还是"同 seed 大致可复现"，以及文档/接口里有没有把它说过头。
6. **环境指纹有没有人看**。`environment.json` 写出来了，有没有任何代码读它（搜全仓）？如果只有人肉看，请在结论里写"指纹是留给人的，不是自动校验的"。
7. **`_git_sha` 的可靠性**。`cwd=Path(__file__).resolve().parent` 在源码树里指向 `src/yolo_factory/training/`，在 Docker 镜像里没有 `.git`。确认：镜像构建是否真的注入了 `YOLO_FACTORY_GIT_SHA`（查 `docker/`、`scripts/deploy/`、CI 配置）；没注入时 `git_sha` 是空串而不是错误——这意味着 manifest 声称"可复现"却不知道版本，严重程度你怎么定。
8. **续训的并发与状态机**。resume 前后各查一次活跃任务，但 `training_executor.start()` 自己也会查（`ActiveTrainingRunError`）。两个请求同时到达会怎样？另外：子 run 从 `queued` 起，源 run 的 `interrupted` 状态不会被改动——UI 上会不会出现"两个看起来都能续训的 run"？
9. **测试是否真的在测**。新增的 12 条测试里，有没有断言宽到把 bug 也放过的（例如只断言 201/409，不校验 manifest 内容）？删掉实现里的一行，测试会不会红？挑 3 条实测（resume 端点、`{"resume": True}` 透传、manifest 的 seed）。

---

## 6. 我已知但没做的（不要在结论里当"新发现"）

以下是我在计划文件里明确写下的取舍。你要评判的是**它们是否被诚实披露、后果是否被低估**，而不是"发现"它们：

1. `.pt` 的子进程隔离**不是沙箱**。恶意权重仍能在服务器上执行代码，只是不在 API 进程里。真正的沙箱（容器 + 无网络 + 只读挂载）不在本轮范围。
2. 只做了 3 条，外部审查共 12 条。另外 9 条（未逐条列在本文件，见 triage 文档）**有意未修**。
3. 生产**未部署**这次修复。三个 commit 只在本机仓库，生产镜像还是旧版本。因此"生产已修复"是假的。
4. 门禁的样本数是 5 张，不是全量验证集。
5. 除 `require_operator` 覆盖的 13 个路由外，没有做权限矩阵级别的梳理（这正是第 3.2 节第 4 条让你补的）。
6. 前端完全没动。新增的 `/resume` 端点在 UI 上没有入口。

---

## 7. 环境与怎么跑

```bash
cd "C:\Users\chenNuo\Desktop\YOLO识别\yolo_model_factory"

git log --oneline -3                      # 应看到 77c0437 / c3a3731 / 7e39fb8
git diff 6874830..77c0437 --stat          # 本次全部改动
python -V                                 # 3.10.11
python -m pytest -q                       # 全量，约 3.5 分钟，基线：681 passed, 1 skipped
python -m pytest tests/unit/models/test_gate_runner.py -q
python -m pytest tests/integration/test_api_security.py -q
python -m pytest tests/unit/training tests/integration/test_training_api.py -q
```

跳过的 1 条是 GPU 环境相关（无 CUDA 时跳过），不是失败。

允许：读代码、跑测试、在**临时目录**里写你自己的探测脚本（不要写进仓库）、改测试文件后 `git checkout` 还原（改完必须还原，并在报告里说明改了什么）。
不允许：改实现、commit、起训练、连生产、下载模型、跑超过 5 分钟的命令。

---

## 8. 你必须回答的问题

请在报告最前面用一段话直接回答：

1. 这三条**分别**能不能签收？（能 / 不能 / 有条件能 —— 条件是什么）
2. 有没有一条修复是"看起来修了、实际上在生产环境无效"的？（重点看认证开关、部署注入、`OnnxDetector` 是否真的是线上路径）
3. 三条之间有没有互相矛盾的假设？
4. 如果只允许你再修一件事，修哪个？为什么是它？

---

## 9. 输出格式

**第一页：结论**（不超过 40 行）

```
总体判断：<可签收 / 有条件签收 / 不可签收>
第 1 项 存储与权限：<结论> —— <一句话理由>
第 2 项 门禁：      <结论> —— <一句话理由>
第 3 项 可复现：    <结论> —— <一句话理由>
最该修的一件事：    <file:line> <理由>
```

**随后：逐条问题清单**，每条固定格式：

```
[严重度 P0/P1/P2] <一句话标题>
位置：src/yolo_factory/xxx.py:123
证据：<代码片段 或 命令 + 实际输出>
影响：<会导致什么，在什么条件下触发>
建议：<最小修法>
```

严重度定义：
- **P0**：修复本身无效、被绕过，或引入了新的数据丢失 / 越权 / 假通过。
- **P1**：修复在特定条件下失效，或披露与实现不一致。
- **P2**：可维护性、可读性、测试覆盖不足。

**最后：你试过但没破的尝试**（这部分和问题清单同等重要，写清你构造了什么、为什么没成功）。

不允许：
- 只给结论不给证据；
- 用"建议整体重构"这类无法验收的话；
- 把第 6 节已披露的取舍当作新发现；
- 把「未验证」写成「应该没问题」。
