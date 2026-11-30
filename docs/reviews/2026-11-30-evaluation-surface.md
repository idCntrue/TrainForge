# 模型评估面：阈值推荐 + 误报测试（2026-11-30）

依据：`docs/reviews/2026-11-30-wulabel-survey.md` 的 P0-1 / P0-2。
两条能力合成一个交付面（模型评估页 + `/api/evaluations`），共用执行器、租约、结果落盘和前端入口。

## 一句话

推理默认置信度 0.25 不再拍脑袋：用生产 ONNX 路径在同一份验证集上算 P/R/F1 曲线给出推荐值，并能在无目标视频上量出每小时误报几次、把误报帧直接收成负样本。

## 1. 阈值推荐

### 计算口径

- 数据：模型关联数据集版本的 `val`（或 `test`）划分，图片目录 `val/images`，标签目录同级的 `val/labels`；分割标签取多边形包围盒。
- 推理：`OnnxDetector`（onnxruntime + OpenCV，生产同一条路径），以置信度下限 0.01 跑完整划分，**不用 ultralytics**（11-25 mask 偏移事故的教训）。
- 匹配：逐图、同类、按置信度从高到低贪心匹配，IoU ≥ 0.5；一个预测只能匹配一个标注。
- 统计：阈值取 0.01–0.99 共 99 个整百分点，每个阈值重算 TP/FP/FN → precision / recall / F1。
- 推荐值：F1 最高点；F1 相同时取 precision 更高者；仍然相同取更高阈值（更保守）。
- 每类单独给一条推荐，并带上该类的标注框数（support）。没有标注的类别不给推荐。
- 类别映射：数据集标签里的 task class id → task 类名 → `class_aliases` → 模型 `selected_classes` 下标。映射不上的标注会单独计数，不静默丢弃。

### API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/evaluations` | `{"kind":"threshold","model_version_id":...,"split":"val","max_images":?}` |
| GET | `/api/evaluations?kind=threshold&model_version_id=...&include_results=false` | 历史（列表默认不内联结果） |
| GET | `/api/evaluations/{id}` | 单条详情含 `result` |
| POST | `/api/evaluations/{id}/refresh` / `.../cancel` | 进度刷新 / 取消 |
| DELETE | `/api/evaluations/{id}?delete_artifacts=` | 删除记录（可选删输出目录） |
| GET | `/api/model-versions/{id}/threshold-recommendation` | 最近一次完成的推荐；`available=false` 时带 `reason` |

没有 ONNX 制品 → 409；没有 val/test 划分或标签目录 → 409；模型已归档 → 409。

### 推理表单的「用推荐值」

- `POST /api/inference-runs` 的 `confidence` 改为可空。
- 传 `null` 时，服务端取该模型最近一次完成的阈值评估，用其全局 best threshold，并把**具体数值写进推理记录**（结果可复现，不依赖后续评估是否被删）。
- 没有可用推荐 → 422，提示先跑阈值推荐或直接给数值。
- 前端推理页在置信度滑杆下方显示「验证集推荐 0.xx（F1 0.xxx）」+「用推荐值」按钮；没有推荐时提示默认 0.25 无数据依据。

## 2. 误报测试

### 输入

一条**已完成**的视频推理记录（`result.json` + 源视频仍在）。

### 报警语义

- 分析阈值 `confidence`：低于它的检测不参与判定。
- 连续帧 `consecutive`：同一类别连续 N 帧有检出才报警；缺一帧即清零。
- 冷却 `cooldown_seconds`：报警后同类静默，目标仍在画面也会到冷却结束再报。
- 输出：总报警数、**每小时报警数**（按视频时长折算）、有检出帧数、每类报警次数/检出帧数/检出框数、报警帧列表（帧号、时间戳、类别、置信度、图片路径），列表按 `alarm_frame_limit` 截断但计数完整。

### 大文件

60 MB / 3521 帧的 `result.json` 不整体 `json.loads`：`iter_result_items` 用 `JSONDecoder.raw_decode` 按 1 MB 块流式遍历 `items` 数组，内存里只留一帧。

### 误报帧转负样本

`POST /api/evaluations/{id}/negative-samples`，body `{"task_id": "...", "frame_indices": [3, 7]}`（不传则取全部已保存帧，最多 200）：

1. 帧图片必须在本次评估输出目录内，否则丢弃；
2. 复制到 `frame-batches/<task_id>/alarm-<uuid12>/selected/`；
3. 新建 `VideoCollection` / `VideoAsset` / `FrameBatch` / `FrameAsset(status=selected)`，写 `manifest.json`（`source: false-alarm-negatives`，带 `evaluation_id`）；
4. 调 `annotation_repository.sync_selected_frames(task_id)`，帧随即出现在原生标注页（无任何图形，即负样本）。
5. 标注同步失败不影响批次本身，响应里 `annotation_synced=false`。

## 3. 执行与治理

- 执行器：`LocalEvaluationExecutor`，克隆推理执行器的模式——子进程 `python -m yolo_factory.evaluation.runner`，`manifest.json` + `process.json` + `progress.jsonl`，取消时校验 PID + 创建时间，重启后 `recover_stale_runs` 收尾。
- 计算车道：整段运行持 `compute` 租约；车道被占 → 409，而不是排队。
- 全局同时只允许一个评估（`queued`/`running`），第二个请求 409。
- 新表 `evaluation_runs` 由 `create_all` 自动建表，无需迁移；字段用字符串引用、不加外键，模型/推理记录删除后评估证据仍可查。
- 模型级联删除时：有 active 评估 → 409；否则评估记录随模型删除，`delete_artifacts` 会一并删评估输出目录。
- 系统活动数（`active_operational_work`）计入 `evaluation`。

## 4. 验收对照（survey 的验收条件）

| 条件 | 状态 |
|---|---|
| 在 val 集上可算、可复现同一条阈值曲线 | 已实现；单测覆盖匹配与曲线，集成测试覆盖 manifest（split/labels/类别） |
| 推理表单「用推荐值」真的生效 | 已实现；集成测试断言 `confidence: null` → 记录值 0.42 |
| 无目标视频能给出 alarms/hour 与每类明细 | 已实现；单测覆盖连续帧/冷却/清零/分类统计，集成测试覆盖 API 结果 |
| 选 3 帧加入负样本、标注页可见 | 选帧接口已实现；集成测试断言批次 + `annotation-images` 出现且 `shape_count=0` |
| 所有评估走 `OnnxDetector` | runner 只用 `OnnxDetector`；阈值 manifest 无 ONNX 制品直接 409 |
| 不抄 Wulabel 阈值与代码 | 独立实现，语义相同，未复制代码；Apache-2.0 合规 |

## 5. 验证状态（不要把「测试通过」当成「模型可用」）

- 后端全量：**774 passed, 1 skipped**（含新增 22 个）。
- 前端：`tsc -b` 通过，`vite build` 通过，vitest **439 passed**（导航顺序断言已随新入口更新）。
- **未验证**：推荐阈值在真实工业视频/图片上的效果；误报率在真实无目标素材上的绝对值；真实 ONNX 模型端到端跑一次阈值推荐与误报测试的耗时和显存。以上都需要在有 GPU 数据的环境中实测后补数字，当前一律不写结论。

## 6. 怎么跑

```bash
# 后端
python -m pytest tests/unit/evaluation tests/integration/test_evaluation_api.py -q

# 前端
cd frontend && npm run build && npx vitest run

# 真实运行（API 启动后）
curl -X POST http://127.0.0.1:8000/api/evaluations \
  -H 'Content-Type: application/json' \
  -d '{"kind":"threshold","model_version_id":"<model-id>","split":"val","max_images":300}'

curl -X POST http://127.0.0.1:8000/api/evaluations \
  -H 'Content-Type: application/json' \
  -d '{"kind":"false_alarm","inference_run_id":"<video-run-id>","confidence":0.25,"consecutive":3,"cooldown_seconds":30}'
```

## 7. 已知限制与下一步

- 曲线是整百分点网格，足够做默认值，不做细粒度搜索；要更细可按同一实现增加阈值点。
- 分割任务按包围盒匹配，不看 mask IoU——阈值控制的是分类分数，mask 质量由发布门禁管。
- 负样本只收图片、不生成 `.txt` 空标签文件；导出走既有标注导出链路，空标注即负样本。
- 下一步：在真实 val 集上跑一次，把 best threshold 与生产 0.25 的同条件对比（同划分、同置信度、同 IoU）写进模型卡。

## 8. 2026-11-30 真实运行补充（本节取代第 5 节里的「未验证」项）

- 在楼板缺板 1.0.0（`model-a60899c6e5bf4f9d9103dc4edd0ff84d`）上跑真实 val（107 张）/ test（85 张），640 输入，纯 `OnnxDetector`。
- **首轮运行抓到一个真 bug**：标注框是归一化坐标、检测框是像素坐标，`_match` 直接比 IoU 导致 TP 恒为 0（205 预测 / 86 标注）。已修（`runner._scale_ground_truth`）并加回归测试 `tests/unit/evaluation/test_runner.py`。
- 修复后：val 推荐 0.44（F1 0.910，默认 0.25 为 0.879），test 推荐 0.51（F1 0.979，默认 0.947）；跨划分检验与取舍见报告 `docs/reviews/2026-11-30-floor-slab-threshold-eval.md`，复跑脚本 `scripts/evaluation/run_threshold_eval.py`。
- 模型卡（模型详情抽屉）新增「置信度评估」块：`GET /api/model-versions/{id}/threshold-recommendation` 增加 `baseline`（默认置信度处的同划分曲线点）与 `default_confidence`，面板展示推荐值 vs 0.25 及 P/R 变化，推荐值更差时提示不要切换。
- **仍未验证**：误报测试在真实无目标视频上的绝对值（本轮没有真实负样本视频）；其他模型、不同光照/相机、视频流上的阈值表现。
