# Changelog

All notable changes to this project will be documented in this file.

## Unreleased

## 0.3.0 - 2026-11-25

- This release collects all platform work since 0.2.6-rc.1: AI connections and annotation review, annotation quality checks, the data pipeline and dataset management, the task console, the version-bound feedback board, plus the ONNX segmentation-mask and Windows PT inference fixes.
- Fix PT inference on Windows reporting "no CUDA device": the GPU check now asks torch first (`torch.cuda.is_available()`) and only falls back to the Linux `/dev/nvidia0` node, so an imported `.pt` runs on a laptop whose torch build sees the card. The CPU-only production container keeps refusing PT as before.
- Turn the datasets page into a dataset → version tree: releases are grouped by dataset name (a version already embedded in the name is folded into the same group), each dataset row shows its version count, latest version, task, split, image count and last publish date, rows are collapsed by default and paged at 10 datasets, and expanding one lists its versions with per-version image browsing and deletion. Release summaries now also carry `sample_count`, so historical versions without split stats still show their image total.
- Let an operator attach a remark to any training run: `PATCH /api/training-runs/{run_id}/note` takes a `note` parameter (up to 2000 characters, blank clears it) and stores it in a new `training_runs.note` column added by `migrate_training_run_note`. The note stays editable after the run finishes — the one field worth changing on a historical record — appears on the run card and in the detail drawer with an edit dialog, and the training search now matches notes as well as names, so a conclusion like「最终采用这份」finds the run again.
- Fix source-video grouped splits putting a validation split made entirely of unannotated frames: splitting is now `grouped-stratified` — each of train/val/test is seeded with an annotated video group, the remaining groups follow that split's positive budget, and unannotated videos only move the frame ratio. Publishing now rejects a split that holds images but no annotations (`empty_split_annotations`) and records `split_positive_counts` in the manifest. Republished stair-tread v0.1.1 goes from 0 annotated frames in val (199 images) to 148, and floor-slab v0.1.1 from 7 (141 images) to 86 (107 images).
- Add `scripts/dataset-stats.py`, a read-only profile of a dataset release (image sizes, object-side percentiles, small-object share, objects per image, empty-frame share per split) for choosing the input size before training.
- Fix AI annotation review answering "no obvious problems" almost every time: the model was sent the untouched frame while the prompt claimed "the boxes in the picture are only reference coordinates", and it explicitly forbade reporting a box that does not hug its target — so the one finding it could realistically raise, `loose_box`, was ruled out by design. Every annotation is now drawn onto the picture before it is encoded (polygons as their real outline, boxes as rectangles, each labelled `S1…Sn` to match the prompt), the prompt now says to report a problem you can see and to state which side a loose box misses, and polygons are described as "actual shape shown as the S1 outline on the picture" instead of only a bounding box. Measured on one production frame with the same model: the real annotation returns ok, the same frame with the box moved onto the empty ceiling returns suspect + loose_box at 0.84 confidence and names where the missing slab actually is.
- Fix ONNX segmentation masks collapsing towards the centre of the image: the mask prototypes live on the letterboxed network canvas, and the whole canvas was resized to the original size, so the grey padding was compressed into the picture. The canvas is now resized to the network size, cropped by `pad_x/pad_y`, then resized to the original image (`onnx_engine._mask_to_image`), and the duplicate `addWeighted` in `annotate` is gone. Against ultralytics on the same 704×576 frame the mask IoU goes from 0.53 to 0.976; the 1920×1080 stop-button model with 280px of padding at a 1280 input is fixed by the same change.
- Add read-only AI annotation review (`POST /api/annotation-images/{frame_id}/ai-review`): the annotation page sends the current frame (downscaled to a 1024px long edge JPEG with every annotation already drawn on it and labelled) and the normalised box coordinates to the user's own AI connection and shows advice as text only — it never draws, relabels or deletes anything. Findings are limited to missing target, wrong class, duplicate box and loose box; answers are validated server-side, short `S1…Sn` refs are mapped back to real shape ids, and any reference the model invented is dropped and counted instead of trusted. A non-empty findings list forces the verdict to 存疑, an unparsable answer is reported as `invalid_output` and stored as a failed call, and each review is recorded in `ai_frame_reviews` plus the usage log under `annotation_assist`. The daily call limit on the connection is now enforced for these calls, and the frontend can reopen the last review per frame.
- Support three wire protocols per connection instead of one hard-coded OpenAI shape: OpenAI Chat Completions (default), OpenAI Responses (`/responses`, `input_image`, `reasoning.effort`) and Anthropic Messages (`/messages`, `x-api-key` + `anthropic-version`, base64 image blocks, `thinking.budget_tokens`). Model listing follows the same choice, and gateways that use a different auth header can override the header name and value prefix without changing the request format. Existing rows migrate to `openai_chat` through `migrate_ai_connection_protocol`.
- Add a real capability probe (`POST /api/ai/connections/{id}/probe`): one short text request and one image request with a generated 160×160 PNG containing a red square, asking the model for the colour. Results are stored per connection as 通过 / 存疑 / 失败 with latency, sample reply, model and reasoning level, and each call is written to the usage log — the page never claims text or vision support from the model name alone. A call that succeeds but answers something else is recorded as 存疑, never as a pass. Vision probes and text probes are capped by the existing SSRF checks and response-size limit, and no image is sent unless the user presses 实测.
- Add per-model reasoning control: each model in the catalogue can be configured with no reasoning, an effort ladder (`minimal`/`low`/`medium`/`high` → `reasoning_effort` or `reasoning.effort`) or a token budget (`thinking.budget_tokens` for Anthropic, `enable_thinking` + `thinking_budget` for OpenAI-compatible gateways), with its own default level. Protocol/mode combinations the server cannot express are rejected with a clear message instead of being silently dropped; Anthropic budgets below 1024 tokens are refused and max_tokens is raised above the budget. Model reasoning settings survive refresh only where the user re-saves them, and changing the base URL, key or protocol clears stale probe results.
- Compact the AI connections action column into one row of icon buttons (test, refresh models, models/reasoning, probe, edit, delete) so it no longer wraps.
- Add per-user AI connection management under 系统管理 → AI 接入: each account registers its own OpenAI-compatible endpoint and API key (encrypted at rest with Fernet, only the last four characters are ever returned), tests connectivity, lists and edits the provider's models, marks vision-capable models, picks a default model, sets a daily call limit, and sees token/cost usage with per-currency totals and a paged call log. Connections and usage are strictly private: every query is scoped to the session user, another user's id returns 404, and the super admin has no cross-user view. Base URLs are validated against SSRF (https only by default, no redirects, private/loopback addresses and non-standard ports blocked unless explicitly allowed), and the new endpoints are covered by unit and integration tests.
- Add a read-only annotation quality report: a new `GET /api/annotation-quality?task_id=` scans every active annotation image and flags duplicate same-class boxes (IoU >= 0.90), cross-class overlap (IoU >= 0.85), tiny shapes (< 0.04% of the image), huge shapes (> 90%), out-of-bounds or degenerate legacy boxes, malformed coordinates, and unconfirmed model drafts below 0.50 confidence. The annotation page gains a 质检 drawer that summarizes the scan, groups issues by image, and jumps to the offending image and object; it never modifies annotations.
- Return a reviewed negative sample to the annotation queue instead of failing with "annotated images require shapes": the read-only footer now sends `pending` for images without objects, the backend accepts `reviewed -> pending`, and the button reads 退回待标注.
- Let "append video frames" to an existing batch accept `start_seconds`, `end_seconds` and `max_frames` alongside interval and JPEG quality, validate them through the same entry point as the upload flow, forward them to the extractor, and record them per appended video in the batch manifest for reproducibility.
- Rebuild the data import page around the actual pipeline: a new `GET /api/video-collections/overview` reports, per batch, how many assets are videos vs images, how many frames were extracted, and how many are selected, excluded or still waiting for screening. The page shows the four steps in plain language, per-batch screening progress, a status tag and one next-step action, and replaces the free-text batch-id fields with generated identifiers plus a two-field extract dialog. Deletion now explains its three modes before anything is removed.
- Rebuild the task console around per-task usage: one `GET /api/tasks/overview` aggregates annotation progress, per-class instance counts, dataset releases, training runs, model versions and inference runs. The page gains search, type filters, activity/image/model sorting, a detail drawer with the class contract (copyable as YAML), pipeline-aware next-step links, and typed confirmation for cascade deletion.
- Rework the system status page into a verdict-first layout using `/api/health/details`: metric tiles, pass/warn/error checklist, auto refresh, database backup history, and copyable diagnostics. GPU-unavailable warnings are demoted to an explanatory checklist row.
- Paginate inference history through a new `GET /api/inference-runs/page` endpoint that omits inline results, and remove the sticky action bar that overlapped the upload section.
- Add a version-bound feedback board: each release gets its own board seeded from CHANGELOG notes, with feedback/bug/feature posts, replies, one-click likes, automatic top-three pinned by likes, per-release unread counts in the top bar, and admin status changes (待评估/已排期/开发中/已完成/不采纳) with a timeline backed by existing audit events. Members only see the current version's board; super admins see and manage every version, and release notes are published in Chinese from `CHANGELOG.zh.md`.
- Serve the workbench shell and dashboard from a single bounded `GET /api/workspace-overview` request instead of nine separate calls, and derive dashboard totals from server-side counts.
- Add `limit`/`offset` paging to the dataset-release and video-collection list endpoints, applying the page in SQL before any per-row `manifest.yaml` read.
- Enable gzip for text assets and API JSON in both nginx configurations; the antd chunk drops from 1.1 MB to 352 KB on the wire.
- Answer missing `/assets/*` requests with 404 instead of `index.html`, mark hashed assets immutable and `index.html` no-cache, and reload once on a failed dynamic chunk import with an error boundary as backstop.

## 0.2.6-rc.1 - 2026-08-03

- Replace deprecated FastAPI startup/shutdown handlers with an application lifespan that owns recovery and bounded periodic cleanup threads.
- Add bounded detailed operational health evidence for process memory, host memory, storage, GPU, SQLite, and active work while preserving the compact health endpoint.
- Add guarded SQLite online backups with integrity checks, SHA-256 metadata, managed retention, and no automatic restore behavior.
- Add isolated short and eight-hour stability acceptance modes covering registry operations, restart recovery, lease reclaim, simulated training and inference, verified backup, and process-memory growth.
- Cover restart, expired-lease, and backup-write faults without modifying production storage.
- Remove the responsive Ant Design descriptions warning and split stable frontend vendor groups while keeping route-level lazy loading.
- Unify backend, frontend, API, deployment examples, and bilingual documentation version metadata at 0.2.6-rc.1.
- Publish as a release candidate after the complete automated suites, production build, 60-second isolated acceptance, and an operator-ended partial soak of about one hour; this does not claim the full eight-hour stability gate.

## 0.2.5 - 2026-07-26

- Persist background jobs in SQLite, recover interrupted work after API restarts, and coordinate heavy operations through expiring database leases.
- Add bounded model-gate execution with subprocess cancellation and a configurable timeout.
- Make video append operations atomic across managed files, frame records, video records, and batch manifests.
- Export portable native-annotation archives with images, labels, `classes.txt`, `data.yaml`, a source index, and verified SHA-256 metadata; reviewed empty annotations are retained as negative samples.
- Reject ZIP imports that exceed file-count, expanded-size, compression-ratio, or path-depth limits before extraction.
- Reduce SQLite lock contention with WAL, normal synchronous mode, a five-second busy timeout, and bounded list queries.
- Add compatible status/limit/offset filtering for training runs, inference runs, model versions, and background jobs.
- Cache unchanged dataset image hashes and decode results while continuing to revalidate labels and class statistics on every release.
- Unify backend, frontend, API, deployment examples, and bilingual documentation version metadata at 0.2.5.

## 0.2.2 - 2026-07-26

- Reconcile training and inference subprocesses that exit without a valid terminal event or completed result, preventing permanently active runs.
- Protect restart-time cancellation with persisted process tokens and live command-line identity checks so reused PIDs cannot terminate unrelated processes.
- Release completed subprocess references promptly to avoid accumulating process handles during long-running desktop and server sessions.
- Consume training and inference JSONL progress incrementally with durable byte cursors, partial-line safety, and file-replacement recovery.
- Replace overlapping interval polling with abortable, completion-driven polling, background-tab throttling, and bounded retry backoff.
- Unify backend, frontend, API, and bilingual documentation version metadata at 0.2.2.

## 0.2.0 - 2026-07-23

- Add portable published-model release bundles containing validated PT/ONNX weights, ordered class files, deployment metadata, and SHA-256 checksums.
- Allow one completed training run to register multiple immutable model versions while preventing duplicate model name/version pairs.
- Add model-gate history management with independent ONNX artifacts, diagnostics, safe deletion, and automatic fallback to a previous valid gate run.
- Add imported PT/ONNX inspection and reliable batch inference behavior for externally supplied models.
- Add dataset-storage reconciliation and guarded repair for database/filesystem drift.
- Redesign the model detail drawer, inference controls, training overview, and responsive mobile layouts for dense operational workflows.
- Add Windows training-memory safeguards, resource cleanup controls, and clearer failure diagnostics without modifying managed datasets or cloud runtime data.

## 0.1.1 - 2026-07-20

- Add a four-step training creation wizard with explicit basic settings, strategy controls, early stopping, augmentation parameters, and a final configuration review.
- Diagnose OpenCV and DataLoader host-memory exhaustion correctly, and use a zero-worker GPU loading policy by default to reduce Windows RAM pressure.
- Expose persisted model-gate diagnostics and provide plain-language failure evidence in the model center.
- Add a complete searchable native-annotation guide covering drawing, object selection, class changes, SAM2, review, appended images, and dataset publication.
- Add an adaptive mobile and tablet information architecture with fixed bottom navigation, card-based records, safe-area support, and touch-oriented annotation layouts.
- Add a guarded cloud-to-Windows data synchronization script that verifies SQLite, backs up the local database, migrates storage paths, and never replaces the production cloud database.
- Harden deployment packaging and one-command updates so runtime data, models, `.env`, task-specific configuration, and SQLite databases remain outside release archives.
- Expand bilingual documentation and reviewed desktop/mobile screenshots without publishing customer media, deployment addresses, credentials, or runtime data.
