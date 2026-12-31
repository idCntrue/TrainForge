import { apiRequest, dispatchAuthExpired, refreshSession, type ApiErrorDetail } from './api/client'
import { createRequestId } from './requestId'
import { splitImageUploadBatches } from './uploadPolicy'

export interface HardExample {
  id: string; task_id: string | null; source_type: string; source_ref: Record<string, unknown>
  source_summary: string; source_path: string; media_type: 'image' | 'video'; frame_index: number | null
  class_name: string | null; feedback_type: string; note: string | null; status: string
  dismiss_reason: string | null; target_batch_id: string | null; target_frame_id: string | null
  thumbnail_url: string; created_by: string | null; updated_by: string | null; created_at: string; updated_at: string
}
export interface HardExamplePage { items: HardExample[]; total: number; page: number; page_size: number }
export interface HardExampleMutation { id: string; duplicate?: boolean; status?: string; ok?: boolean; error?: string }
export interface HardExampleLineage {
  item_id: string; target_batch_id: string | null; frame_ids: string[]; reason: string | null
  source_model_version_id: string | null; source_imported_model_id: string | null; baseline_training_run_id: string | null
  dataset_releases: Array<{ id: string; version: string; frames: Array<{ frame_id: string; split: string }>; training_runs: Array<{ id: string; name: string; status: string; comparison: { comparable: boolean; reason: string; baseline: Record<string, number | null> | null; new: Record<string, number | null> | null; difference: Record<string, number> | null } }> }>
}

/** One bounded page of a list that also reports how many rows exist in total. */
export interface WorkspaceList<T> {
  items: T[]
  total: number
  limit: number
}

/**
 * Everything the workbench shell and home page render, fetched in one request.
 * Lists are capped by the server; `total` says how many rows exist so a view
 * that needs the full set can ask for it only when the user opens that view.
 */
export interface WorkspaceOverview {
  summary: DashboardSummary
  tasks: TaskSummary[]
  collections: WorkspaceList<VideoCollectionSummary>
  releases: WorkspaceList<DatasetReleaseSummary>
  training_runs: WorkspaceList<TrainingRunApiResponse>
  models: WorkspaceList<ModelVersionApiResponse>
  inference_runs: WorkspaceList<InferenceRunApiResponse>
  feedback: FeedbackOverview
  health: HealthStatus
}

/** SAM2 checkpoints offered for Smart Select; must match the API whitelist. */
export type SamModel = 'sam2_t.pt' | 'sam2_s.pt' | 'sam2_b.pt'

/** Wire protocols the server can actually call. */
export type AiApiStyle = 'openai_chat' | 'openai_responses' | 'anthropic_messages'

export interface AiModelReasoning {
  mode: 'none' | 'effort' | 'budget' | string
  levels: string[]
  default: string | null
}

export interface AiModelEntry {
  id: string
  vision: boolean
  reasoning?: AiModelReasoning | null
}

export interface AiCapabilityInfo {
  status: string
  message: string
  at: string | null
  latency_ms: number | null
  sample: string | null
  model: string | null
  level: string | null
}

export interface AiTestInfo {
  status: string
  message: string
  at: string | null
  latency_ms: number | null
}

export interface AiConnection {
  id: string
  name: string
  base_url: string
  api_key_last4: string
  api_style: AiApiStyle
  auth_header: string | null
  auth_prefix: string | null
  default_model: string | null
  models: AiModelEntry[]
  capabilities: Record<string, AiCapabilityInfo>
  enabled: boolean
  daily_call_limit: number
  currency: string
  input_price_per_million: number | null
  output_price_per_million: number | null
  last_test: AiTestInfo | null
  last_used_at: string | null
  created_at: string
  updated_at: string
  today_calls: number
  today_tokens: number
  today_cost: number | null
}

export interface AiConnectionInput {
  name: string
  base_url: string
  api_key: string
  api_style?: AiApiStyle
  auth_header?: string | null
  auth_prefix?: string | null
  daily_call_limit?: number
  currency?: string
  input_price_per_million?: number | null
  output_price_per_million?: number | null
}

export interface AiConnectionPatch {
  name?: string
  base_url?: string
  api_key?: string
  api_style?: AiApiStyle
  auth_header?: string | null
  auth_prefix?: string | null
  default_model?: string | null
  daily_call_limit?: number
  currency?: string
  input_price_per_million?: number | null
  output_price_per_million?: number | null
  enabled?: boolean
}

export interface AiCapabilityProbeRequest {
  model?: string | null
  checks?: Array<'text' | 'vision'>
  level?: string | null
}

export interface AiCapabilityProbeResult {
  model: string
  level: string | null
  results: Record<string, AiCapabilityInfo>
  connection: AiConnection
}

export interface AiConnectionTest {
  ok: boolean
  base_url: string
  message: string
  latency_ms: number | null
  models: AiModelEntry[]
  tested_at: string
}

export interface AiUsageTotals {
  calls: number
  success_calls: number
  error_calls: number
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
  cost_by_currency: Record<string, number>
}

export interface AiUsageBucket {
  key: string
  label: string
  calls: number
  total_tokens: number
  currency: string | null
  estimated_cost: number | null
  cost_by_currency: Record<string, number>
}

export interface AiUsageDaily {
  date: string
  calls: number
  total_tokens: number
  cost_by_currency: Record<string, number>
}

export interface AiUsageSummary {
  days: number
  since: string
  until: string
  utc_offset_minutes: number
  totals: AiUsageTotals
  today: AiUsageTotals
  by_connection: AiUsageBucket[]
  by_model: AiUsageBucket[]
  daily: AiUsageDaily[]
}

export interface AiUsageEvent {
  id: string
  connection_id: string
  connection_name: string
  model: string
  purpose: string
  status: string
  error_code: string | null
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
  estimated_cost: number | null
  currency: string
  latency_ms: number | null
  created_at: string
}

export interface AiUsageEventPage {
  items: AiUsageEvent[]
  total: number
  limit: number
  offset: number
}

export type FeedbackCategory = 'feedback' | 'bug' | 'feature'
export type FeedbackStatus = 'open' | 'planned' | 'doing' | 'done' | 'declined'

export interface FeedbackOverview {
  current_release: { id: string; version: string; title: string } | null
  unread: number
  releases: number
}

export interface FeedbackAuthor {
  id: string
  display_name: string
  is_admin: boolean
  is_deleted: boolean
}

export interface AppReleaseSummary {
  id: string
  version: string
  title: string
  notes: string
  published_at: string
  is_current: boolean
  post_count: number
  unread_count: number
}

export interface FeedbackPost {
  id: string
  seq: number
  release_id: string
  category: FeedbackCategory
  body: string
  status: FeedbackStatus
  edited_at: string | null
  created_at: string
  updated_at: string
  author: FeedbackAuthor
  like_count: number
  reply_count: number
  liked_by_me: boolean
}

export interface FeedbackReply {
  id: string
  post_id: string
  body: string
  created_at: string
  author: FeedbackAuthor
}

export interface FeedbackEvent {
  kind: 'created' | 'edited' | 'status'
  at: string
  actor_name: string | null
  from_status: FeedbackStatus | null
  to_status: FeedbackStatus | null
}

export interface FeedbackPostDetail {
  post: FeedbackPost
  replies: FeedbackReply[]
  events: FeedbackEvent[]
}

export interface FeedbackBoard {
  release: AppReleaseSummary
  pinned: FeedbackPost[]
  items: FeedbackPost[]
  total: number
  counts: {
    category: Record<FeedbackCategory, number>
    status: Record<FeedbackStatus, number>
  }
}

export interface FeedbackVoteResult {
  post_id: string
  like_count: number
  liked: boolean
}

export interface DashboardSummary {
  tasks: number
  video_collections: number
  video_assets: number
  frame_batches: number
  annotation_exports: number
  dataset_releases: number
}

export interface TaskSummary {
  id: string
  display_name?: string | null
  task_type: 'detect' | 'segment'
  annotation_format: string
  classes: string[]
  class_display_names: Record<string, string>
  created_at: string
}

export interface CreateTaskRequest {
  id: string
  display_name?: string
  task_type: 'detect' | 'segment'
  classes: string[]
  class_display_names?: Record<string, string>
}

export interface TaskReleaseBrief {
  id: string
  version: string
  display_name?: string | null
  status: string
  created_at: string
}

/** `GET /api/tasks/overview`：任务契约 + 下游数据聚合，全部来自数据库统计。 */
export interface TaskUsage {
  image_total: number
  image_pending: number
  image_annotated: number
  image_reviewed: number
  class_shape_counts: Record<string, number>
  collections: number
  video_assets: number
  video_bytes: number
  dataset_releases: number
  latest_release_at: string | null
  recent_releases: TaskReleaseBrief[]
  training_runs: number
  active_training_runs: number
  latest_training_at: string | null
  models: number
  published_models: number
  latest_model_at: string | null
  inference_runs: number
  latest_inference_at: string | null
  last_activity_at: string | null
}

export interface TaskOverview extends TaskSummary {
  usage: TaskUsage
}

export interface TaskClassExampleShape {
  shape_type: 'box' | 'polygon'
  points: number[]
}

export interface TaskClassExample {
  id: string
  task_id: string
  class_key: string
  caption: string | null
  shapes: TaskClassExampleShape[]
  sort_order: number
  created_at: string
  thumbnail_url: string
  image_url: string
}

export interface VideoCollectionSummary {
  id: string
  task_id: string
  asset_count: number
  total_size_bytes: number
  created_at: string
}

export interface VideoCollectionOverview extends VideoCollectionSummary {
  video_count: number
  image_count: number
  frame_batches: number
  latest_batch_id: string | null
  latest_batch_at: string | null
  frame_total: number
  frame_selected: number
  frame_rejected: number
  frame_candidate: number
  preview_frame_id: string | null
  asset_names: string[]
  annotation_total: number
  annotation_pending: number
  annotation_annotated: number
  annotation_reviewed: number
}

export type VideoCollectionStage = 'empty' | 'need-extract' | 'need-screen' | 'ready' | 'annotating' | 'done' | 'all-rejected'
export type VideoCollectionSort = 'recent_activity' | 'recent_created'
export interface VideoCollectionPage {
  items: VideoCollectionOverview[]
  total: number
  page: number
  page_size: number
  stage_counts: Record<VideoCollectionStage, number>
}
export interface VideoCollectionPageQuery {
  page: number
  page_size: number
  q?: string
  task_id?: string
  stage?: VideoCollectionStage
  sort: VideoCollectionSort
}

export interface VideoCollectionAssetSummary {
  id: string
  original_name: string
  size_bytes: number
  kind: 'video' | 'image'
  preview_frame_id: string | null
}

export interface FrameBatchBrief {
  id: string
  created_at: string
  frame_total: number
  frame_selected: number
  frame_rejected: number
  frame_candidate: number
  interval_seconds: number | null
  jpeg_quality: number | null
  start_seconds: number | null
  end_seconds: number | null
  max_frames: number | null
}

export interface FrameExtractParams {
  interval: number
  quality: number
  startSeconds?: number | null
  endSeconds?: number | null
  maxFrames?: number | null
}

export interface VideoCollectionContents {
  collection: VideoCollectionOverview
  assets: VideoCollectionAssetSummary[]
  asset_total: number
  asset_page: number
  asset_page_size: number
  batches: FrameBatchBrief[]
  preview_frame_ids: string[]
}

export interface DatasetReleaseSummary {
  id: string
  task_id: string
  annotation_export_id: string
  display_name: string
  version: string
  status: string
  release_path: string
  created_at: string
  requested_ratios: { train: number; val: number; test: number } | null
  actual_ratios: Record<string, number>
  split_counts: Record<string, number>
  sample_count?: number | null
  split_seed: number | null
  grouping_strategy: string | null
}

export interface DatasetComparisonSample {
  image_name: string
  frame_id: string | null
  split: string
  box_count: number
  class_counts: Array<{ class_id: number; class_name: string; boxes: number }>
  base_box_count?: number
  target_box_count?: number
  base_split?: string
  target_split?: string
}

export interface DatasetReleaseComparison {
  schema_version: number
  base: { id: string; version: string; display_name: string; task_id: string; created_at: string | null; sample_count: number; split_counts: Record<string, number>; missing_labels: number }
  target: { id: string; version: string; display_name: string; task_id: string; created_at: string | null; sample_count: number; split_counts: Record<string, number>; missing_labels: number }
  summary: { added: number; removed: number; image_changed: number; label_changed: number; split_changed: number; unchanged: number }
  split_summary: Array<{ split: string; base_images: number; target_images: number; added: number; removed: number }>
  classes: Array<{ class_id: number; class_name: string; base_boxes: number; target_boxes: number; delta: number }>
  class_names_changed: boolean
  added: DatasetComparisonSample[]
  removed: DatasetComparisonSample[]
  image_changed: DatasetComparisonSample[]
  label_changed: DatasetComparisonSample[]
  split_changed: DatasetComparisonSample[]
  truncated: Record<string, boolean>
}

export interface DatasetReconciliationFinding {
  key: string
  release_id: string | null
  release_path: string
  task_id: string | null
  version: string | null
  database_exists: boolean
  directory_exists: boolean
  manifest_valid: boolean
  checksums_valid: boolean
  status: 'healthy' | 'missing_artifacts' | 'orphan_directory' | 'invalid_manifest' | 'checksum_failed' | 'missing_provenance' | 'conflict'
  message: string
  allowed_actions: string[]
}

export interface DiskUsage {
  total: number
  used: number
  free: number
}

export interface GpuInfo {
  available: boolean
  device: string | null
  memory_bytes: number | null
  cuda_version: string | null
}

export interface VersionInfo {
  python: string
  torch: string | null
  ultralytics: string | null
  cuda: string | null
}

export interface ActiveJobs {
  training: number
  inference: number
}

export interface DatabaseInfo {
  path: string
  size_bytes: number
}

export interface HealthStatus {
  status: string
  storage_root: string
  disk: DiskUsage
  gpu: GpuInfo
  versions: VersionInfo
  active_jobs: ActiveJobs
  database: DatabaseInfo
}

/** `GET /api/health/details`：比 /health 多出内存水位、GPU 利用率和数据库完整性。 */
export interface HealthDetails {
  sampled_at: string
  api_process_rss_bytes: number | null
  memory: Record<string, number | null>
  storage: {
    total_bytes: number
    used_bytes: number
    free_bytes: number
    free_percent: number
  }
  gpu: {
    name: string
    memory_total_bytes: number
    memory_used_bytes: number
    utilization_percent: number
  } | null
  sqlite: {
    quick_check: string
    database_bytes: number
    wal_bytes: number
  }
  active_work: {
    training: number
    inference: number
    background_jobs: number
    heavy_operation: string | null
  }
  warnings: string[]
}

export interface DatabaseBackupInfo {
  id: string
  relative_path: string
  size_bytes: number
  sha256: string
  integrity_check: string
  created_at: string
}

export interface JobStatus {
  id: string
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'
  progress: number
  message: string
  payload: any
}

export interface FrameAssetSummary {
  id: string
  filename: string
  stored_path: string
  status: 'candidate' | 'selected' | 'rejected' | 'duplicate'
  rejection_reason?: string
  timestamp_ms: number
  frame_index: number
  video_id: string
}

export interface FramePageResponse {
  items: FrameAssetSummary[]
  page: number
  page_size: number
  total: number
  status_counts: { candidate: number; selected: number; rejected: number; duplicate: number }
}

export interface RecycledFrameSummary {
  id: string
  batch_id: string
  filename: string
  stored_path: string
  size_bytes: number
  has_annotation: boolean
  trashed_at: string
  purge_after: string
}

export interface RecycledFramePage {
  items: RecycledFrameSummary[]
  page: number
  page_size: number
  total: number
}

export interface RecycleBinSummary {
  item_count: number
  total_bytes: number
  earliest_purge_after: string | null
}

export interface RejectedFramesSummary {
  count: number
  total_bytes: number
  skipped_annotated_count: number
  skipped_annotated_bytes: number
}

export interface DuplicateGroupSummary {
  canonical: string
  duplicates: string[]
  canonical_frame_id?: string | null
  duplicate_frame_ids?: string[]
}

export type TrainingRunStatus = 'queued' | 'running' | 'evaluating' | 'exporting' | 'verifying' | 'completed' | 'failed' | 'cancelled' | 'interrupted'

export interface TrainingAugmentationOptions {
  mosaic: number
  mixup: number
  copy_paste: number
  degrees: number
  translate: number
  scale: number
  fliplr: number
  hsv_h: number
  hsv_s: number
  hsv_v: number
}

export interface TrainingRunApiResponse {
  id: string
  name: string
  task_type: 'detect' | 'segment'
  dataset_release_id: string
  base_model: string
  epochs: number
  batch: number
  image_size: number
  device: string
  status: TrainingRunStatus
  progress: number
  phase: string
  message: string
  pid: number | null
  run_directory: string | null
  created_at: string
  updated_at: string
  finished_at: string | null
  exit_code: number | null
  epoch: number | null
  total_epochs: number | null
  metrics: Record<string, number | null>
  artifacts: Record<string, string | null>
  selected_classes: string[]
  class_aliases: Record<string, string>
  source_run_id: string | null
  execution_mode: 'train' | 'evaluate_existing' | 'resume'
  retry_strategy: string | null
  /** True only when a surviving checkpoint lets /resume continue this run. */
  can_resume?: boolean
  preset_id: 'custom' | 'smoke' | 'cpu-balanced' | 'gpu-quality'
  patience: number
  optimizer: string
  close_mosaic: number
  augment_profile: 'conservative' | 'standard'
  augmentation: TrainingAugmentationOptions
  note?: string | null
  warnings?: string[]
}

export interface TrainingRunCountsApiResponse {
  all: number
  active: number
  done: number
  problem: number
  training: number
  queued: number
}

export interface TrainingRunPageApiResponse {
  items: TrainingRunApiResponse[]
  total: number
  limit: number
  offset: number
  counts: TrainingRunCountsApiResponse
  latest_completed: TrainingRunApiResponse | null
}

export interface TrainingRunWatchItemApiResponse {
  id: string
  name: string
  task_type: 'detect' | 'segment'
  status: TrainingRunStatus
  progress: number
  message: string
  finished_at: string | null
  updated_at: string
  epoch: number | null
  total_epochs: number | null
  metrics: Record<string, number | null>
}

export interface TrainingRunWatchApiResponse {
  items: TrainingRunWatchItemApiResponse[]
  window_minutes: number
}

export interface TrainingRunPageQuery {
  group: 'all' | 'active' | 'done' | 'problem'
  taskType?: 'detect' | 'segment'
  search?: string
  limit: number
  offset: number
}

export interface TrainingRecoveryOptions {
  can_safe_retry: boolean
  can_resume?: boolean
  can_evaluate_best: boolean
  best_weight_path: string | null
  preserved_artifact_count: number
  reason: string
}

export interface TrainingFailureDiagnostic {
  schema_version: number
  code: string
  summary: string
  action: string
  technical_message: string
  exception_type: string | null
  traceback: string | null
  exit_code: number | null
  failure_phase: string
  failure_scope: string
  last_successful_epoch: number | null
  total_epochs: number | null
  occurred_at: string
  evidence: string[]
  resource_snapshot: Record<string, number | null>
  recoverability: TrainingRecoveryOptions | null
}

export interface TrainingResourceCleanupResult {
  released_bytes: number
  deleted_files: number
  deleted_directories: number
  skipped_symlinks: number
  python_collected_objects: number
  cuda_cache_cleared: boolean
  disk_free_bytes: number
  disk_total_bytes: number
  resource_snapshot: Record<string, number | null>
  warnings: string[]
}

export interface DatasetQualityReport {
  split_images: Record<string, number>
  split_instances: Record<string, number>
  class_instances: Record<string, Record<string, number>>
  empty_label_files: string[]
  missing_label_files: string[]
  imbalance_ratio: number | null
  blockers: string[]
  warnings: string[]
}

export interface TestMetricsReport {
  split: 'test'
  task_type: string
  overall: Record<string, number | null>
  per_class: Array<{ class_id: number; class_name: string; precision: number | null; recall: number | null; map50: number | null; map50_95: number | null }>
}

export interface TrainingQualityReport {
  verdict: 'insufficient_evidence' | 'needs_improvement' | 'trial' | 'ready'
  confidence: 'low' | 'medium' | 'high'
  reasons: string[]
  recommendations: string[]
  best_epoch: number | null
  weakest_classes: TestMetricsReport['per_class']
  thresholds: Record<string, unknown>
}

export interface TrainingEpochMetrics {
  epoch: number
  time?: number
  [key: string]: number | undefined
}

export interface TrainingArtifactApiResponse {
  key: string
  name: string
  kind: 'image' | 'weight' | 'file'
  path: string
  size_bytes: number
}

export interface TrainingRunDetailsApiResponse {
  run_id: string
  configuration: { name: string; task_type: string; dataset_release_id: string; base_model: string; epochs: number; batch: number; image_size: number; device: string; selected_classes: string[]; class_aliases: Record<string, string>; preset_id?: string; patience?: number; optimizer?: string; close_mosaic?: number; augment_profile?: string; augmentation?: TrainingAugmentationOptions }
  completion?: { requested_epochs: number; completed_epochs: number | null; best_epoch: number | null; stopped_early: boolean | null }
  timing: { epoch_seconds: number | null; eta_seconds: number | null }
  split_distribution: { requested_ratios: Record<string, number> | null; actual_ratios: Record<string, number>; split_counts: Record<string, number>; split_seed: number | null; grouping_strategy: string | null }
  epoch_history: TrainingEpochMetrics[]
  latest_metrics: Record<string, number | null>
  artifacts: TrainingArtifactApiResponse[]
  logs: string[]
  warnings: string[]
  failure_diagnostic: TrainingFailureDiagnostic | null
  recovery_options: TrainingRecoveryOptions | null
  related_runs: Array<{ id: string; status: string; name: string; source_run_id: string | null; execution_mode: string; retry_strategy: string | null }>
  dataset_quality: DatasetQualityReport | null
  test_metrics: TestMetricsReport | null
  quality_report: TrainingQualityReport | null
}

export type BaseWeightSource = 'official' | 'history_run' | 'model_version' | 'upload'
export interface TrainingWeightCandidate { id: string; source: 'history_run' | 'model_version'; label: string; task_id: string; dataset_release_id: string; created_at: string; finished_at: string | null; sha256: string; class_names: string[] | null; metrics: Record<string, number | null>; status: string; path: string }
export interface TrainingWeightMapping { status: 'compatible' | 'needs_confirmation' | 'unknown' | 'mismatch' | 'blocked'; requires_confirmation: boolean; weight_classes: string[] | null; training_classes: string[]; matched: string[]; new_classes: string[]; unused_classes: string[] }
export interface WeightMappingRequest { dataset_release_id: string; selected_classes: string[]; class_aliases: Record<string, string>; base_weight_source: BaseWeightSource; base_weight_ref?: string }

export interface CreateTrainingRunApiRequest {
  name: string
  task_type: string
  dataset_release_id: string
  base_model: string
  base_weight_source?: BaseWeightSource
  base_weight_ref?: string
  weight_mapping_confirmed?: boolean
  epochs: number
  batch: number
  image_size: number
  device: string
  selected_classes: string[]
  class_aliases: Record<string, string>
  preset_id?: 'custom' | 'smoke' | 'cpu-balanced' | 'gpu-quality'
  patience?: number
  optimizer?: string
  close_mosaic?: number
  augment_profile?: 'conservative' | 'standard'
  augmentation?: Partial<TrainingAugmentationOptions>
}

export interface TrainingApiClient {
  listTrainingRuns(): Promise<TrainingRunApiResponse[]>
  watchTrainingRuns(windowMinutes?: number): Promise<TrainingRunWatchApiResponse>
  listTrainingRunPage(query: TrainingRunPageQuery): Promise<TrainingRunPageApiResponse>
  getTrainingRun(id: string): Promise<TrainingRunApiResponse>
  createTrainingRun(input: CreateTrainingRunApiRequest): Promise<TrainingRunApiResponse>
  refreshTrainingRun(id: string, signal?: AbortSignal): Promise<TrainingRunApiResponse>
  cancelTrainingRun(id: string): Promise<TrainingRunApiResponse>
  deleteTrainingRun(id: string, deleteArtifacts: boolean, cascade?: boolean): Promise<void>
  retryTrainingRun(id: string, input: { strategy: 'safe'; request_id: string }): Promise<TrainingRunApiResponse>
  resumeTrainingRun(id: string, input: { request_id: string }): Promise<TrainingRunApiResponse>
  recoverTrainingEvaluation(id: string): Promise<TrainingRunApiResponse>
}

export interface ModelVersionApiResponse {
  id: string
  name: string
  version: string
  task_type: 'detect' | 'segment'
  training_run_id: string
  dataset_release_id: string
  selected_classes: string[]
  class_aliases: Record<string, string>
  metrics: Record<string, number | null>
  status: 'candidate' | 'published' | 'blocked' | 'archived'
  gates: Record<string, boolean>
  artifacts: Record<string, { path: string; sha256: string; size_bytes: number; exists: boolean }>
  environment: Record<string, string>
  gate_report_path: string | null
  created_at: string
  updated_at: string
  published_at: string | null
  archived_at: string | null
  quality_report?: TrainingQualityReport | null
}

export interface ModelGatePredictionPair {
  class_id: number
  box_iou: number
  confidence_delta: number
  mask_iou?: number | null
  mask_passed?: boolean
  passed: boolean
}

export interface ModelGateSampleReport {
  source: string
  passed: boolean
  mask_consistency?: boolean
  pt_count: number
  onnx_count: number
  pairs: ModelGatePredictionPair[]
  comparison_path?: string | null
}

export interface ModelGateReport {
  passed?: boolean
  gates?: Record<string, boolean>
  samples?: ModelGateSampleReport[]
}

export interface ModelGateReportApiResponse {
  available: boolean
  report: ModelGateReport | null
  reason: 'not_generated' | 'missing' | string | null
}

export interface ModelGateRunApiResponse {
  id: string
  created_at: string
  status: 'completed' | 'completed_with_warnings' | 'blocked' | 'incomplete' | 'cancelled'
  active: boolean
  gates: Record<string, boolean>
  onnx: { path: string; size_bytes: number; sha256?: string | null; exists: boolean } | null
  report_path: string | null
  total_size_bytes: number
  diagnostics_available: boolean
}

export interface ModelGateRunDeleteApiResponse {
  deleted_run_id: string
  deleted_size_bytes: number
  fallback_run_id: string | null
  model: ModelVersionApiResponse
}

/** `GET /api/inference-runs/page` 的一页历史（不含内联结果）。 */
export interface InferenceRunPage {
  items: InferenceRunApiResponse[]
  total: number
  page: number
  page_size: number
}

export interface InferenceRunApiResponse {
  id: string
  model_version_id: string | null
  imported_model_id: string | null
  mode: 'image' | 'batch' | 'video' | 'mixed'
  runtime: 'pt' | 'onnx'
  sources: string[]
  confidence: number
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled' | 'interrupted'
  progress: number
  message: string
  output_directory: string | null
  result_path: string | null
  result: {
    sources?: Array<{ index: number; kind: 'image' | 'video'; source: string; status: 'completed' | 'failed'; error: string | null; item_indexes: number[]; item_start?: number; item_count?: number; detections_count: number; frame_count: number | null; media_path: string | null; duration_ms: number | null }>
    items?: Array<{ source: string; detections: InferenceDetectionApiResponse[]; speed?: { inference?: number }; media_path?: string | null; raw_onnx_output?: RawOnnxOutputApiResponse; raw_onnx_output_error?: string }>
    media?: string[]
    // 视频结果可以只返回汇总（include_items=false），不返回逐帧明细
    items_truncated?: boolean
    item_count?: number
    detection_count?: number
    average_inference_ms?: number | null
  } | null
  created_at: string
  updated_at: string
  finished_at: string | null
  archived_at?: string | null
}

export interface InferenceBatchResult {
  results: Array<{ id: string; ok: boolean; error?: string; skipped?: boolean }>
  succeeded: number
  skipped: number
  failed: number
}

export interface RawOnnxTensorApiResponse {
  name: string
  shape: number[]
  dtype: string
  elements: number
  min: number | null
  max: number | null
  preview: Array<number | null>
}

export interface RawOnnxOutputApiResponse {
  input: { name: string; shape: number[]; dtype: string }
  outputs: RawOnnxTensorApiResponse[]
  preview_limit: number
}

export interface InferenceDetectionApiResponse {
  class_id: number
  class_name: string
  confidence: number
  box: number[]
  polygon?: number[]
}

export interface CreateInferenceRunApiRequest {
  model_version_id?: string
  imported_model_id?: string
  mode: 'image' | 'batch' | 'video' | 'mixed'
  runtime: 'pt' | 'onnx'
  sources: string[]
  confidence: number
}

/** 置信度曲线上的一个点：阈值 t 下保留 conf >= t 的预测后的 P/R/F1。 */
export interface ThresholdPoint {
  threshold: number
  precision: number
  recall: number
  f1: number
  true_positive?: number
  false_positive?: number
  false_negative?: number
}

export interface ThresholdPerClass {
  class_id: number
  class_name: string
  support: number
  best: ThresholdPoint | null
}

export interface ThresholdErrorSummary {
  threshold: number
  image_count: number
  false_positive: number
  false_negative: number
  wrong_class: number
  file: string
  truncated: boolean
  task_id?: string | null
}

export interface ThresholdResult {
  kind: 'threshold'
  split?: string
  class_names?: string[]
  sample_count: number
  prediction_count?: number
  ground_truth_count?: number
  curve: ThresholdPoint[]
  best: ThresholdPoint | null
  per_class: ThresholdPerClass[]
  task_id?: string | null
  errors?: ThresholdErrorSummary
}

export interface EvaluationErrorBox {
  class_id: number
  class_name: string
  confidence?: number
  box: [number, number, number, number]
  wrong_class_of?: string | null
}

export interface EvaluationErrorImage {
  image_name: string
  image_relpath: string
  frame_id: string | null
  /** False when the release outlived its frames; the API fills this in. */
  frame_available?: boolean
  width: number | null
  height: number | null
  true_positive: number
  false_positive: number
  false_negative: number
  wrong_class: number
  false_positives: EvaluationErrorBox[]
  false_negatives: EvaluationErrorBox[]
}

export interface EvaluationErrorReport {
  schema_version: number
  evaluation_id: string | null
  task_id: string | null
  threshold: number
  iou: number
  class_names: string[]
  counts: { error_images: number; false_positive: number; false_negative: number; wrong_class: number }
  images: EvaluationErrorImage[]
  truncated: boolean
}

export interface FalseAlarmFrame {
  frame_index: number
  timestamp_ms: number
  class_id: number
  class_name: string
  confidence: number
  detection_count?: number
  image_path?: string
}

export interface FalseAlarmPerClass {
  class_id: number
  class_name: string
  alarms: number
  frames_detected: number
  detections: number
}

export interface FalseAlarmResult {
  kind: 'false_alarm'
  video: { fps: number; frame_count: number; duration_seconds: number; source_frame_count?: number | null; incomplete?: boolean }
  totals: { alarms: number; alarms_per_hour: number | null; alarms_per_1000_frames?: number | null; processed_frames?: number; frames_with_detections: number }
  per_class: FalseAlarmPerClass[]
  alarm_frames: FalseAlarmFrame[]
  alarm_frames_truncated?: boolean
}

/** `GET/POST /api/evaluations`：阈值推荐或误报测试的一次运行。 */
export interface EvaluationRunApiResponse {
  id: string
  kind: 'threshold' | 'false_alarm'
  model_version_id: string | null
  inference_run_id: string | null
  dataset_release_id: string | null
  config: Record<string, unknown>
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled' | 'interrupted'
  progress: number
  message: string
  run_directory: string | null
  output_directory: string | null
  result_path: string | null
  result: ThresholdResult | FalseAlarmResult | null
  created_at: string
  updated_at: string
  finished_at: string | null
}

export interface CreateEvaluationRunApiRequest {
  kind: 'threshold' | 'false_alarm'
  model_version_id?: string
  inference_run_id?: string
  split?: 'val' | 'test'
  max_images?: number
  confidence?: number
  consecutive?: number
  cooldown_seconds?: number
  alarm_frame_limit?: number
  save_frame_limit?: number
}

export interface ThresholdRecommendationApiResponse {
  available: boolean
  evaluation_id?: string | null
  split?: string | null
  best?: ThresholdPoint | null
  per_class?: ThresholdPerClass[]
  /** 同划分曲线上产品默认置信度处的点，用于「推荐值 vs 默认值」的对比。 */
  baseline?: ThresholdPoint | null
  default_confidence?: number
  generated_at?: string | null
  reason?: string | null
}


export interface DeliveryReportQuery {
  release_id: string
  training_run_id?: string | null
  model_id?: string | null
  evaluation_id?: string | null
}

export interface DeliveryReportCheck {
  key: string
  label: string
  passed: boolean
  note: string
  action: string
}

export type DeliveryReportStatus = 'ready' | 'trial' | 'insufficient'

export interface DeliveryReportSummary {
  schema_version: number
  report_id: string
  generated_at: string
  title: string
  subtitle: string
  filename: string
  evidence_count: number
  project: { task_id: string; task_name: string; task_type: string; classes: string[]; display_names: Record<string, string> }
  selection: { release_id: string; training_run_id: string | null; model_id: string | null; evaluation_id: string | null }
  verdict: { status: DeliveryReportStatus; headline: string; checks: DeliveryReportCheck[] }
  warnings: string[]
  dataset: { id: string; version: string; sample_count: number; split_images: Record<string, number> }
  training: { run_id: string; name: string; status: string; best_epoch: number | null } | null
  model: { model_id: string; name: string; version: string; status: string } | null
  evaluation: { evaluation_id: string; split: string | null; best: ThresholdPoint | null } | null
}

function deliveryReportQueryString(query: DeliveryReportQuery): string {
  const params = new URLSearchParams({ release_id: query.release_id })
  if (query.training_run_id) params.set('training_run_id', query.training_run_id)
  if (query.model_id) params.set('model_id', query.model_id)
  if (query.evaluation_id) params.set('evaluation_id', query.evaluation_id)
  return params.toString()
}

export interface NegativeSampleApiResponse {
  evaluation_id: string
  batch_id: string
  collection_id: string
  imported_count: number
  frame_ids: string[]
  annotation_synced: boolean
  failures: ImageImportFailure[]
}

export interface ImportedModelApiResponse {
  id: string
  name: string
  task_type: 'detect' | 'segment'
  artifact_format: 'pt' | 'onnx'
  original_name: string
  artifact: { path: string; sha256: string; size_bytes: number; exists: boolean }
  status: string
  class_names: string[]
  created_at: string
  updated_at: string
}

export type AnnotationStatus = 'pending' | 'annotated' | 'reviewed'
export type AnnotationTool = 'select' | 'box' | 'polygon' | 'sam'

export interface AnnotationShapeApiResponse {
  id: string
  class_id: number
  class_name: string
  shape_type: 'box' | 'polygon'
  coordinates: number[]
  source: 'manual' | 'sam2' | 'model'
  status: 'draft' | 'confirmed'
  confidence?: number | null
  model_source?: string | null
  created_at: string
  updated_at: string
}

export interface LabelModelApiResponse {
  model_source: string
  name: string
  task_type: 'detect' | 'segment'
  published_at?: string | null
  mapped_classes: number
  unmapped_classes: string[]
  classes: string[]
}

export interface AnnotationDetectApiResponse {
  image: AnnotationImageApiResponse
  created: number
  unmapped_classes: string[]
  model_was_loaded: boolean
}

export type AiReviewFindingKind = 'missing' | 'wrong_class' | 'duplicate' | 'loose_box'

export interface AiReviewFindingApiResponse {
  kind: AiReviewFindingKind | string
  /** Null when the model described a problem it could not tie to a real box. */
  shape_id: string | null
  ref: string | null
  expected_class: string | null
  message: string
  confidence: number | null
}

export interface AiFrameReviewApiResponse {
  id: string
  frame_id: string
  task_id: string
  connection_id: string
  connection_name: string
  model: string
  level: string | null
  verdict: 'ok' | 'suspect'
  summary: string
  findings: AiReviewFindingApiResponse[]
  /** Findings dropped because they referenced boxes that do not exist. */
  dropped: number
  shape_count: number
  prompt_tokens: number
  completion_tokens: number
  estimated_cost: number | null
  currency: string
  latency_ms: number | null
  created_at: string
}

export interface AiFrameReviewRequest {
  connection_id?: string | null
  model?: string | null
  level?: string | null
}

export interface PrelabelRunApiResponse {
  id: string
  job_id?: string | null
  batch_id?: string | null
  task_id: string
  model_source: string
  model_name: string
  confidence: number
  iou: number
  status: string
  frames_total: number
  frames_processed: number
  frames_skipped: number
  shapes_created: number
  unmapped_classes: string[]
  error?: string | null
  started_at: string
  finished_at?: string | null
}

export interface PrelabelStatsApiResponse {
  model_source: string | null
  totals: { created: number; draft: number; confirmed: number; rejected: number }
  adoption_rate: number | null
  by_class: Array<{ class_name: string; status: string; count: number }>
}

export interface AnnotationImageApiResponse {
  frame_id: string
  task_id: string
  task_type: 'detect' | 'segment'
  image_path: string
  width: number
  height: number
  status: AnnotationStatus
  revision: number
  classes: string[]
  shapes: AnnotationShapeApiResponse[]
  created_at: string
  updated_at: string
  source_name?: string | null
  frame_index?: number | null
  timestamp_ms?: number | null
}

export interface AnnotationImageSummaryApiResponse {
  frame_id: string
  task_id: string
  task_type: 'detect' | 'segment'
  status: AnnotationStatus
  revision: number
  shape_count: number
  created_at: string
  updated_at: string
  source_name?: string | null
  frame_index?: number | null
  timestamp_ms?: number | null
}

export interface AnnotationImagePageResponse {
  items: AnnotationImageSummaryApiResponse[]
  page: number
  page_size: number
  total: number
  status_counts: Record<AnnotationStatus, number>
}

export interface AnnotationSyncApiResponse {
  synced_count: number
  total_count: number
}

export interface AnnotationQualityIssueApiResponse {
  code: string
  severity: 'error' | 'warning'
  frame_id: string
  message: string
  shape_id?: string | null
  related_shape_id?: string | null
  class_name?: string | null
  object_number?: number | null
  related_object_number?: number | null
  source_name?: string | null
  frame_index?: number | null
}

export interface AnnotationQualityReportApiResponse {
  task_id: string
  scanned_images: number
  scanned_shapes: number
  images_with_issues: number
  error_count: number
  warning_count: number
  code_counts: Record<string, number>
  issues: AnnotationQualityIssueApiResponse[]
  truncated: boolean
}

export interface AnnotationShapeMutation {
  revision: number
  class_id: number
  class_name: string
  shape_type: 'box' | 'polygon'
  coordinates: number[]
  source?: 'manual' | 'sam2' | 'model'
}

export interface TrainingStorageErrorDetail {
  code: 'insufficient_training_storage'
  message: string
  free_gib: number
  free_percent: number
  required_gib: number
  required_percent: number
  failed_checks: Array<'absolute' | 'percentage'>
}

export class ApiError extends Error {
  constructor(message: string, readonly status: number, readonly detail?: unknown) {
    super(message)
    this.name = 'ApiError'
  }
}

export interface ImageImportFailure { filename: string; reason: string }

export class ImageImportBatchError extends Error {
  constructor(message: string, readonly importedCount: number, readonly failures: ImageImportFailure[]) {
    super(message)
    this.name = 'ImageImportBatchError'
  }
}

export function imageImportFailures(error: unknown): ImageImportFailure[] | null {
  if (!(error instanceof ApiError) || !error.detail || typeof error.detail !== 'object') return null
  const detail = error.detail as { code?: unknown; failures?: unknown }
  if (detail.code !== 'image_validation_failed' || !Array.isArray(detail.failures)) return null
  return detail.failures.filter((item): item is ImageImportFailure =>
    !!item && typeof item.filename === 'string' && typeof item.reason === 'string')
}

const API_BASE_URL = (import.meta as any).env?.VITE_API_BASE_URL ?? '/api'

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  let response: Response
  try {
    response = signal
      ? await apiRequest(path, { signal })
      : await apiRequest(path)
  } catch {
    throw new Error('API 服务未启动，请运行 scripts/start-ui.ps1')
  }
  if (!response.ok) throw new Error(`API 请求失败：HTTP ${response.status}`)
  const contentType = response.headers.get('content-type') ?? ''
  if (!contentType.includes('application/json')) {
    throw new Error('API 返回了非 JSON 响应，请检查 8000 端口服务')
  }
  return response.json() as Promise<T>
}

// RFC 5987: filename* carries the UTF-8 name (e.g. 交付报告-….zip); the plain
// filename is only an ASCII fallback and would lose the Chinese title.
export function filenameFromContentDisposition(disposition: string | null | undefined): string | undefined {
  if (!disposition) return undefined
  const utf8 = disposition.match(/filename\*=UTF-8''([^;]+)/i)?.[1]
  if (utf8) {
    try {
      return decodeURIComponent(utf8)
    } catch {
      // Malformed percent-encoding: fall back to the ASCII name below.
    }
  }
  return disposition.match(/filename="([^"]+)"/)?.[1]
}

async function downloadBlob(path: string): Promise<{ blob: Blob; filename?: string }> {
  const response = await apiRequest(path)
  if (!response.ok) throw new Error(errorDetail(await response.text().catch(() => '')) || `API request failed: HTTP ${response.status}`)
  const filename = filenameFromContentDisposition(response.headers.get('content-disposition'))
  return { blob: await response.blob(), filename }
}

async function postJson<T>(path: string, body: any, signal?: AbortSignal): Promise<T> {
  let response: Response
  try {
    response = await apiRequest(path, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
      ...(signal ? { signal } : {}),
    })
  } catch {
    throw new Error('API 服务未连接')
  }
  if (!response.ok) {
    const errorText = await response.text().catch(() => '')
    const parsed = parseErrorResponse(errorText)
    const message = parsed.message || `API 请求失败：HTTP ${response.status}`
    if (parsed.detail && typeof parsed.detail === 'object' && !Array.isArray(parsed.detail)) {
      throw new ApiError(message, response.status, parsed.detail)
    }
    throw new Error(message)
  }
  return response.json() as Promise<T>
}

function parseErrorResponse(errorText: string): { message: string; detail?: unknown } {
  try {
    const payload = JSON.parse(errorText) as { detail?: unknown }
    if (typeof payload.detail === 'string') return { message: payload.detail, detail: payload.detail }
    if (payload.detail && typeof payload.detail === 'object' && !Array.isArray(payload.detail)) {
      const detail = payload.detail as { message?: unknown }
      if (typeof detail.message === 'string') return { message: detail.message, detail: payload.detail }
    }
    if (Array.isArray(payload.detail)) {
      const messages = payload.detail.flatMap((item) => {
        if (!item || typeof item !== 'object') return []
        const error = item as { loc?: unknown; msg?: unknown }
        const field = Array.isArray(error.loc) ? error.loc.at(-1) : undefined
        if (typeof error.msg !== 'string') return []
        return [typeof field === 'string' ? `${field}：${error.msg}` : error.msg]
      })
      if (messages.length) return { message: messages.join('；'), detail: payload.detail }
    }
    return { message: errorText, detail: payload.detail }
  } catch {
    return { message: errorText }
  }
}

function errorDetail(errorText: string): string {
  return parseErrorResponse(errorText).message
}

async function mutateJson<T>(method: 'PATCH' | 'PUT' | 'DELETE', path: string, body?: unknown): Promise<T> {
  const response = await apiRequest(path, {
    method,
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!response.ok) {
    const errorText = await response.text().catch(() => '')
    const detail = errorDetail(errorText)
    throw new Error(detail || `API request failed: HTTP ${response.status}`)
  }
  return response.json() as Promise<T>
}

async function deleteResource(path: string): Promise<void> {
  const response = await apiRequest(path, { method: 'DELETE' })
  if (!response.ok) {
    const errorText = await response.text().catch(() => '')
    const detail = errorDetail(errorText)
    throw new Error(detail || `API request failed: HTTP ${response.status}`)
  }
}

/** POST that answers 204 No Content (mark-as-read and similar). */
async function postVoid(path: string, body: unknown): Promise<void> {
  const response = await apiRequest(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!response.ok) {
    const errorText = await response.text().catch(() => '')
    const detail = errorDetail(errorText)
    throw new Error(detail || `API request failed: HTTP ${response.status}`)
  }
}

async function postForm<T>(path: string, form: FormData): Promise<T> {
  const response = await apiRequest(path, { method: 'POST', body: form })
  if (!response.ok) {
    const errorText = await response.text().catch(() => '')
    const parsed = parseErrorResponse(errorText)
    if (parsed.detail && typeof parsed.detail === 'object' && !Array.isArray(parsed.detail)) {
      throw new ApiError(parsed.message, response.status, parsed.detail)
    }
    throw new Error(parsed.message || `API request failed: HTTP ${response.status}`)
  }
  return response.json() as Promise<T>
}

async function sendForm<T>(method: 'POST' | 'PATCH', path: string, form: FormData): Promise<T> {
  const response = await apiRequest(path, { method, body: form })
  if (!response.ok) {
    const errorText = await response.text().catch(() => '')
    const detail = errorDetail(errorText)
    throw new Error(detail || `API request failed: HTTP ${response.status}`)
  }
  return response.json() as Promise<T>
}

export type UploadPhase = 'uploading' | 'renewing' | 'processing'

class UploadConnectionError extends Error {}

async function uploadSessionPreflight(): Promise<void> {
  let response: Response
  try {
    response = await apiRequest('/auth/me')
  } catch {
    throw new Error('无法连接服务器，请检查网络后重试，已选文件仍保留')
  }
  if (response.status === 401) {
    const payload = await response.clone().json().catch(() => null)
    throw new ApiError('登录已过期，请重新登录', 401, payload?.detail)
  }
}

async function uploadConnectionMessage(): Promise<string> {
  try {
    // Check without auth handling first so a successful refresh can be
    // distinguished from an ordinary network interruption.
    const initial = await apiRequest('/auth/me', {}, { authFlow: true })
    if (initial.status === 401) {
      const checked = await apiRequest('/auth/me')
      if (checked.status === 401) return '登录已过期，请重新登录'
      if (checked.ok) return '登录状态在传输过程中已更新，请重试上传，已选文件仍保留'
    }
  } catch {
    // The diagnostic itself may fail while offline.
  }
  return '上传连接中断：请检查网络后重试，已选文件仍保留'
}

async function postFormWithProgress<T>(path: string, form: FormData, onProgress?: (percent: number) => void, onPhase?: (phase: UploadPhase) => void): Promise<T> {
  await uploadSessionPreflight()
  onPhase?.('uploading')
  const upload = async () => {
    try { return await uploadWithProgress<T>(path, form, onProgress, onPhase) }
    catch (error) {
      if (error instanceof UploadConnectionError) throw new Error(await uploadConnectionMessage())
      throw error
    }
  }
  try {
    return await upload()
  } catch (error) {
    if (!(error instanceof ApiError) || error.status !== 401) throw error
    const expired = (detail: unknown): never => {
      dispatchAuthExpired(detail && typeof detail === 'object' ? detail as ApiErrorDetail : null)
      throw new ApiError('登录已过期，请重新登录', 401, detail)
    }
    const terminal = (detail: unknown) => !!detail && typeof detail === 'object' &&
      ['session_expired', 'session_revoked', 'account_disabled'].includes(String((detail as ApiErrorDetail).code))
    if (terminal(error.detail)) return expired(error.detail)
    onPhase?.('renewing')
    onProgress?.(0)
    if (!(await refreshSession())) return expired(error.detail)
    onPhase?.('uploading')
    try { return await upload() }
    catch (retryError) {
      if (retryError instanceof ApiError && retryError.status === 401) {
        if (terminal(retryError.detail)) return expired(retryError.detail)
        throw new ApiError('登录状态在传输过程中已更新，请重试上传，已选文件仍保留', 401, retryError.detail)
      }
      throw retryError
    }
  }
}

/** Only append settings the user actually set; an empty field must stay unset server-side. */
function appendFrameExtractParams(form: FormData, params: FrameExtractParams | undefined): void {
  if (!params) return
  form.append('interval', String(params.interval))
  form.append('quality', String(params.quality))
  if (params.startSeconds != null) form.append('start_seconds', String(params.startSeconds))
  if (params.endSeconds != null) form.append('end_seconds', String(params.endSeconds))
  if (params.maxFrames != null) form.append('max_frames', String(params.maxFrames))
}

function uploadWithProgress<T>(path: string, form: FormData, onProgress?: (percent: number) => void, onPhase?: (phase: UploadPhase) => void): Promise<T> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest()
    request.open('POST', `${API_BASE_URL}${path}`)
    request.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        const percent = Math.min(100, Math.round(event.loaded / event.total * 100))
        onProgress?.(percent)
        if (percent === 100) onPhase?.('processing')
      }
    }
    request.upload.onload = () => { onProgress?.(100); onPhase?.('processing') }
    request.onload = () => {
      if (request.status >= 200 && request.status < 300) {
        try {
          resolve(JSON.parse(request.responseText) as T)
        } catch {
          reject(new Error('服务器返回了无法解析的上传结果'))
        }
        return
      }
      const parsed = parseErrorResponse(request.responseText)
      const fallback = request.status === 413 ? '上传文件过大（HTTP 413）' : request.status === 422 ? '图片校验失败（HTTP 422）' : request.status >= 500 ? `服务器处理失败（HTTP ${request.status}）` : `上传失败（HTTP ${request.status}）`
      const detailMessage = parsed.detail !== undefined ? parsed.message : ''
      reject(new ApiError(detailMessage || fallback, request.status, parsed.detail))
    }
    request.onerror = () => reject(new UploadConnectionError())
    request.onabort = () => reject(new Error('上传已中断，请重试，已选文件仍保留'))
    request.ontimeout = () => reject(new Error('上传连接超时，请重试，已选文件仍保留'))
    request.send(form)
  })
}

export interface DatasetClassCoverage {
  release_id: string
  split_available: Record<string, boolean>
  labels_available?: Record<string, boolean>
  classes: Array<{ class_id: number; class_name: string; splits: Record<string, { instance_count: number; image_count: number; source_group_count: number | null; zero_instances: boolean }> }>
}

export const api = {
  listHardExamples: (params: Record<string, string | number | undefined> = {}) => {
    const query = new URLSearchParams()
    Object.entries(params).forEach(([key, value]) => { if (value !== undefined && value !== '') query.set(key, String(value)) })
    return getJson<HardExamplePage>(`/hard-examples?${query}`)
  },
  createHardExample: (input: { inference_run_id: string; source_index: number; frame_index?: number; task_id?: string; feedback_type: string; class_name?: string; note?: string }) => postJson<HardExampleMutation>('/hard-examples', input),
  hardExamplesFromEvaluation: (id: string, input: { task_id?: string; frame_indices?: number[]; image_relpaths?: string[] }) => postJson<{ results: HardExampleMutation[]; total: number }>(`/hard-examples/from-evaluation/${encodeURIComponent(id)}`, input),
  importHardExample: (id: string, input: { target_task_id?: string; target_batch_id?: string }) => postJson<HardExampleMutation>(`/hard-examples/${encodeURIComponent(id)}/import`, input),
  ignoreHardExample: (id: string, reason?: string) => postJson<HardExampleMutation>(`/hard-examples/${encodeURIComponent(id)}/ignore`, { reason }),
  bulkHardExamples: (input: { ids: string[]; action: 'import' | 'ignore' | 'restore'; target_task_id?: string; target_batch_id?: string; reason?: string }) => postJson<{ results: HardExampleMutation[]; succeeded: number; failed: number }>('/hard-examples/bulk', input),
  hardExampleThumbnail: (id: string) => `${API_BASE_URL}/hard-examples/${encodeURIComponent(id)}/thumbnail`,
  mineHardExamples: (id: string, input: { low: number; high: number; max_items: number; task_id?: string }) => postJson<{ job_id: string }>(`/inference-runs/${encodeURIComponent(id)}/low-confidence-mining`, input),
  hardExampleLineage: (id: string) => getJson<HardExampleLineage>(`/hard-examples/${encodeURIComponent(id)}/lineage`),
  dashboard: () => getJson<DashboardSummary>('/dashboard'),
  workspaceOverview: () => getJson<WorkspaceOverview>('/workspace-overview'),
  appReleases: () => getJson<AppReleaseSummary[]>('/releases'),
  feedbackBoard: (
    releaseId: string,
    params: {
      sort?: 'new' | 'top'
      category?: FeedbackCategory
      status?: FeedbackStatus | 'open' | 'closed' | 'all'
      limit?: number
      offset?: number
    } = {},
  ) => {
    const query = new URLSearchParams()
    if (params.sort) query.set('sort', params.sort)
    if (params.category) query.set('category', params.category)
    if (params.status) query.set('status', params.status)
    if (params.limit !== undefined) query.set('limit', String(params.limit))
    if (params.offset !== undefined) query.set('offset', String(params.offset))
    const suffix = query.toString()
    return getJson<FeedbackBoard>(
      `/releases/${encodeURIComponent(releaseId)}/feedback${suffix ? `?${suffix}` : ''}`,
    )
  },
  createFeedbackPost: (releaseId: string, input: { category: FeedbackCategory; body: string }) =>
    postJson<FeedbackPost>(`/releases/${encodeURIComponent(releaseId)}/feedback`, input),
  feedbackDetail: (postId: string) =>
    getJson<FeedbackPostDetail>(`/feedback/${encodeURIComponent(postId)}`),
  updateFeedbackPost: (postId: string, input: { body?: string; status?: FeedbackStatus }) =>
    mutateJson<FeedbackPost>('PATCH', `/feedback/${encodeURIComponent(postId)}`, input),
  deleteFeedbackPost: (postId: string) =>
    deleteResource(`/feedback/${encodeURIComponent(postId)}`),
  createFeedbackReply: (postId: string, body: string) =>
    postJson<FeedbackReply>(`/feedback/${encodeURIComponent(postId)}/replies`, { body }),
  deleteFeedbackReply: (replyId: string) =>
    deleteResource(`/feedback/replies/${encodeURIComponent(replyId)}`),
  voteFeedbackPost: (postId: string) =>
    postJson<FeedbackVoteResult>(`/feedback/${encodeURIComponent(postId)}/vote`, {}),
  unvoteFeedbackPost: (postId: string) =>
    mutateJson<FeedbackVoteResult>('DELETE', `/feedback/${encodeURIComponent(postId)}/vote`),
  markFeedbackSeen: (releaseId: string) => postVoid('/feedback/seen', { release_id: releaseId }),
  updateAppRelease: (releaseId: string, input: { title?: string; notes?: string }) =>
    mutateJson<AppReleaseSummary>('PATCH', `/releases/${encodeURIComponent(releaseId)}`, input),
  tasks: () => getJson<TaskSummary[]>('/tasks'),
  taskOverviews: () => getJson<TaskOverview[]>('/tasks/overview'),
  createTask: (input: CreateTaskRequest) => postJson<TaskSummary>('/tasks', input),
  updateTask: (id: string, payload: { class_display_names: Record<string, string>; display_name: string; append_classes: { name: string; display_name?: string }[]; task_type?: 'detect' | 'segment' }) => mutateJson<TaskSummary>('PATCH', `/tasks/${id}`, payload),
  deleteTask: (id: string, deleteArtifacts = true, cascade = false) => deleteResource(`/tasks/${id}?delete_artifacts=${deleteArtifacts}&cascade=${cascade}`),
  listTaskClassExamples: (taskId: string) => getJson<TaskClassExample[]>(`/tasks/${encodeURIComponent(taskId)}/class-examples`),
  createTaskClassExample: (taskId: string, form: FormData) => sendForm<TaskClassExample>('POST', `/tasks/${encodeURIComponent(taskId)}/class-examples`, form),
  createTaskClassExampleFromDataset: (taskId: string, input: { release_id: string; image_path: string; class_key: string; shapes_json: TaskClassExampleShape[]; caption: string }) => postJson<TaskClassExample>(`/tasks/${encodeURIComponent(taskId)}/class-examples/from-dataset`, input),
  createTaskClassExampleFromAnnotation: (taskId: string, input: { frame_id: string; class_key: string; shape_ids?: string[]; caption: string }) => postJson<TaskClassExample>(`/tasks/${encodeURIComponent(taskId)}/class-examples/from-annotation`, input),
  updateTaskClassExampleFromDataset: (taskId: string, exampleId: string, input: { release_id: string; image_path: string; shapes_json: TaskClassExampleShape[]; caption: string; sort_order?: number }) => mutateJson<TaskClassExample>('PATCH', `/tasks/${encodeURIComponent(taskId)}/class-examples/${encodeURIComponent(exampleId)}/from-dataset`, input),
  updateTaskClassExample: (taskId: string, exampleId: string, form: FormData) => sendForm<TaskClassExample>('PATCH', `/tasks/${encodeURIComponent(taskId)}/class-examples/${encodeURIComponent(exampleId)}`, form),
  deleteTaskClassExample: (taskId: string, exampleId: string) => deleteResource(`/tasks/${encodeURIComponent(taskId)}/class-examples/${encodeURIComponent(exampleId)}`),
  getTaskClassExampleImageUrl: (exampleId: string) => `${API_BASE_URL}/task-class-examples/${encodeURIComponent(exampleId)}/image`,
  getTaskClassExampleThumbnailUrl: (exampleId: string) => `${API_BASE_URL}/task-class-examples/${encodeURIComponent(exampleId)}/thumbnail`,
  collections: () => getJson<VideoCollectionSummary[]>('/video-collections'),
  collectionOverviews: () => getJson<VideoCollectionOverview[]>('/video-collections/overview'),
  collectionOverviewsPage: (input: VideoCollectionPageQuery) => {
    const params = new URLSearchParams({ page: String(input.page), page_size: String(input.page_size), sort: input.sort })
    if (input.q) params.set('q', input.q)
    if (input.task_id) params.set('task_id', input.task_id)
    if (input.stage) params.set('stage', input.stage)
    return getJson<VideoCollectionPage>(`/video-collections/overview/page?${params}`)
  },
  collectionContents: (id: string, page = 1, pageSize = 24) =>
    getJson<VideoCollectionContents>(`/video-collections/${encodeURIComponent(id)}/contents?asset_page=${page}&asset_page_size=${pageSize}`),
  getFrameThumbnailUrl: (frameId: string) => `${API_BASE_URL}/frame-assets/${encodeURIComponent(frameId)}/thumbnail`,
  releases: () => getJson<DatasetReleaseSummary[]>('/dataset-releases'),
  datasetClassCoverage: (id: string) => getJson<DatasetClassCoverage>(`/dataset-releases/${encodeURIComponent(id)}/class-coverage`),
  compareDatasetReleases: (baseId: string, targetId: string) => getJson<DatasetReleaseComparison>(
    `/dataset-releases/compare?base_id=${encodeURIComponent(baseId)}&target_id=${encodeURIComponent(targetId)}`,
  ),
  reconcileDatasetReleases: () => getJson<DatasetReconciliationFinding[]>('/dataset-releases/reconciliation'),
  registerReconciledDatasetRelease: (releasePath: string) => postJson<DatasetReleaseSummary>('/dataset-releases/reconciliation/register', { release_path: releasePath }),
  health: () => getJson<HealthStatus>('/health'),
  healthDetails: () => getJson<HealthDetails>('/health/details'),
  listDatabaseBackups: () => getJson<DatabaseBackupInfo[]>('/operations/database-backups'),
  createDatabaseBackup: () => postJson<DatabaseBackupInfo>('/operations/database-backups', {}),
  cleanupTrainingResources: () => postJson<TrainingResourceCleanupResult>('/training-resources/cleanup', {}),
  reproduceTrainingRun: (id: string) => postJson<TrainingRunApiResponse>(`/training-runs/${encodeURIComponent(id)}/reproduce`, {}),
  getTrainingReproducibility: (id: string, baseline: string) => getJson<{ reproducible: boolean | null; reason: string; max_abs_diff: number | null; first_drift_epoch: number | null }>(`/training-runs/${encodeURIComponent(id)}/reproducibility?baseline=${encodeURIComponent(baseline)}`),
  listTrainingRuns: () => getJson<TrainingRunApiResponse[]>('/training-runs'),
  watchTrainingRuns: (windowMinutes = 15) => getJson<TrainingRunWatchApiResponse>(`/training-runs/watch?window_minutes=${windowMinutes}`),
  listTrainingRunPage: ({ group, taskType, search, limit, offset }: TrainingRunPageQuery) => {
    const params = new URLSearchParams({ group, limit: String(limit), offset: String(offset) })
    if (taskType) params.set('task_type', taskType)
    if (search && search.trim()) params.set('search', search.trim())
    return getJson<TrainingRunPageApiResponse>(`/training-runs/page?${params.toString()}`)
  },
  getTrainingRun: (id: string) => getJson<TrainingRunApiResponse>(`/training-runs/${id}`),
  getTrainingRunDetails: (id: string) => getJson<TrainingRunDetailsApiResponse>(`/training-runs/${id}/details`),
  getTrainingWeightCandidates: (id: string) => getJson<TrainingWeightCandidate[]>(`/training-weight-candidates?dataset_release_id=${encodeURIComponent(id)}`),
  checkTrainingWeightMapping: (input: WeightMappingRequest) => postJson<TrainingWeightMapping>('/training-weight-mapping/check', input),
  checkTrainingWeightMappingUpload: (input: Pick<WeightMappingRequest, 'dataset_release_id' | 'selected_classes' | 'class_aliases'>, file: File) => {
    const form = new FormData()
    form.append('dataset_release_id', input.dataset_release_id)
    form.append('selected_classes', JSON.stringify(input.selected_classes))
    form.append('class_aliases', JSON.stringify(input.class_aliases))
    form.append('file', file)
    return postForm<TrainingWeightMapping>('/training-weight-mapping/check-upload', form)
  },
  createTrainingRun: (input: CreateTrainingRunApiRequest) => postJson<TrainingRunApiResponse>('/training-runs', input),
  createTrainingRunWithWeight: (input: CreateTrainingRunApiRequest, file: File, onProgress?: (percent: number) => void) => {
    const form = new FormData()
    form.append('name', input.name)
    form.append('task_type', input.task_type)
    form.append('dataset_release_id', input.dataset_release_id)
    form.append('epochs', String(input.epochs))
    form.append('batch', String(input.batch))
    form.append('image_size', String(input.image_size))
    form.append('device', input.device)
    form.append('selected_classes', JSON.stringify(input.selected_classes))
    form.append('class_aliases', JSON.stringify(input.class_aliases))
    if (input.preset_id !== undefined) form.append('preset_id', input.preset_id)
    if (input.patience !== undefined) form.append('patience', String(input.patience))
    if (input.optimizer !== undefined) form.append('optimizer', input.optimizer)
    if (input.close_mosaic !== undefined) form.append('close_mosaic', String(input.close_mosaic))
    if (input.augment_profile !== undefined) form.append('augment_profile', input.augment_profile)
    if (input.augmentation !== undefined) form.append('augmentation', JSON.stringify(input.augmentation))
    form.append('base_weight_source', 'upload')
    form.append('weight_mapping_confirmed', String(input.weight_mapping_confirmed ?? false))
    form.append('base_model_file', file)
    return postFormWithProgress<TrainingRunApiResponse>('/training-runs/upload', form, onProgress)
  },
  refreshTrainingRun: (id: string, signal?: AbortSignal) => postJson<TrainingRunApiResponse>(`/training-runs/${id}/refresh`, {}, signal),
  cancelTrainingRun: (id: string) => postJson<TrainingRunApiResponse>(`/training-runs/${id}/cancel`, {}),
  retryTrainingRun: (id: string, input: { strategy: 'safe'; request_id: string }) => postJson<TrainingRunApiResponse>(`/training-runs/${id}/retry`, input),
  resumeTrainingRun: (id: string, input: { request_id: string }) => postJson<TrainingRunApiResponse>(`/training-runs/${id}/resume`, input),
  recoverTrainingEvaluation: (id: string) => postJson<TrainingRunApiResponse>(`/training-runs/${id}/recover-evaluation`, {}),
  updateTrainingRunNote: (id: string, note: string | null) => mutateJson<TrainingRunApiResponse>('PATCH', `/training-runs/${id}/note`, { note }),
  deleteTrainingRun: (id: string, deleteArtifacts = false, cascade = false) => deleteResource(`/training-runs/${id}?delete_artifacts=${deleteArtifacts}&cascade=${cascade}`),
  listModelVersions: () => getJson<ModelVersionApiResponse[]>('/model-versions'),
  createModelVersion: (input: { training_run_id: string; name: string; version: string }) => postJson<ModelVersionApiResponse>('/model-versions', input),
  runModelGates: (id: string) => postJson<ModelVersionApiResponse>(`/model-versions/${id}/gates`, {}),
  getModelGateStatus: (id: string) => getJson<{ model_id: string; running: boolean }>(`/model-versions/${id}/gates/status`),
  cancelModelGates: (id: string) => postJson<{ model_id: string; status: string }>(`/model-versions/${id}/gates/cancel`, {}),
  getModelGateReport: (id: string) => getJson<ModelGateReportApiResponse>(`/model-versions/${id}/gate-report`),
  listModelGateRuns: (id: string) => getJson<ModelGateRunApiResponse[]>(`/model-versions/${id}/gate-runs`),
  deleteModelGateRun: (id: string, runId: string) => mutateJson<ModelGateRunDeleteApiResponse>('DELETE', `/model-versions/${id}/gate-runs/${encodeURIComponent(runId)}`),
  publishModel: (id: string) => postJson<ModelVersionApiResponse>(`/model-versions/${id}/publish`, {}),
  archiveModel: (id: string) => postJson<ModelVersionApiResponse>(`/model-versions/${id}/archive`, {}),
  downloadModelRelease: (id: string) => downloadBlob(`/model-versions/${id}/export`),
  deleteModel: (id: string, deleteArtifacts = false, cascade = false) => deleteResource(`/model-versions/${id}?delete_artifacts=${deleteArtifacts}&cascade=${cascade}`),
  // 历史列表不内联结果：一次带全部结果的响应可达上百 MB（实测 46 条 = 76 MB / 34 秒）。
  // 单条详情走 getInferenceRun。
  listInferenceRuns: (signal?: AbortSignal) => getJson<InferenceRunApiResponse[]>('/inference-runs?include_results=false&limit=200', signal),
  listInferenceRunsPage: (
    params: { page?: number; page_size?: number; status?: string; mode?: string; archived?: boolean } = {},
    signal?: AbortSignal,
  ) => {
    const query = new URLSearchParams()
    if (params.page) query.set('page', String(params.page))
    if (params.page_size) query.set('page_size', String(params.page_size))
    if (params.status) query.set('status', params.status)
    if (params.mode) query.set('mode', params.mode)
    if (params.archived) query.set('archived', 'true')
    const suffix = query.toString()
    return getJson<InferenceRunPage>(`/inference-runs/page${suffix ? `?${suffix}` : ''}`, signal)
  },
  getInferenceRun: (id: string, includeItems = true) => getJson<InferenceRunApiResponse>(`/inference-runs/${id}?include_items=${includeItems}`),
  getInferenceRunItems: (id: string, sourceIndex: number, offset = 0, limit = 50) => getJson<{ source_index: number; offset: number; limit: number; total: number; items: NonNullable<NonNullable<InferenceRunApiResponse['result']>['items']> }>(`/inference-runs/${encodeURIComponent(id)}/items?source_index=${sourceIndex}&offset=${offset}&limit=${limit}`),
  createInferenceRun: (input: CreateInferenceRunApiRequest) => postJson<InferenceRunApiResponse>('/inference-runs', input),
  uploadInferenceRun: (input: Omit<CreateInferenceRunApiRequest, 'sources'>, files: File[], onProgress?: (percent: number) => void) => {
    const form = new FormData()
    if (input.model_version_id) form.append('model_version_id', input.model_version_id)
    if (input.imported_model_id) form.append('imported_model_id', input.imported_model_id)
    form.append('mode', input.mode)
    form.append('runtime', input.runtime)
    form.append('confidence', String(input.confidence))
    files.forEach((file) => form.append('files', file))
    return postFormWithProgress<InferenceRunApiResponse>('/inference-runs/upload', form, onProgress)
  },
  listImportedModels: () => getJson<ImportedModelApiResponse[]>('/imported-models'),
  uploadImportedModel: (input: { name: string; task_type: 'detect' | 'segment'; class_names: string[] }, file: File, onProgress?: (percent: number) => void) => {
    const form = new FormData()
    form.append('name', input.name)
    form.append('task_type', input.task_type)
    form.append('class_names', JSON.stringify(input.class_names))
    form.append('file', file)
    return postFormWithProgress<ImportedModelApiResponse>('/imported-models', form, onProgress)
  },
  deleteImportedModel: (id: string, deleteArtifact = true) => deleteResource(`/imported-models/${id}?delete_artifact=${deleteArtifact}`),
  refreshInferenceRun: (id: string, signal?: AbortSignal) => postJson<InferenceRunApiResponse>(`/inference-runs/${id}/refresh`, {}, signal),
  cancelInferenceRun: (id: string) => postJson<InferenceRunApiResponse>(`/inference-runs/${id}/cancel`, {}),
  batchInferenceAction: (ids: string[], action: 'archive' | 'unarchive' | 'delete') => postJson<InferenceBatchResult>('/inference-runs/batch-action', { ids, action }),
  deleteInferenceRun: (id: string, deleteArtifacts = false) => deleteResource(`/inference-runs/${id}?delete_artifacts=${deleteArtifacts}`),
  // 评估（阈值推荐 / 误报测试）：历史列表默认不内联结果，单条详情才带。
  listEvaluations: (
    params: { kind?: 'threshold' | 'false_alarm'; status?: string; model_version_id?: string; inference_run_id?: string; include_results?: boolean; limit?: number; offset?: number } = {},
    signal?: AbortSignal,
  ) => {
    const query = new URLSearchParams()
    if (params.kind) query.set('kind', params.kind)
    if (params.status) query.set('status', params.status)
    if (params.model_version_id) query.set('model_version_id', params.model_version_id)
    if (params.inference_run_id) query.set('inference_run_id', params.inference_run_id)
    if (params.include_results === false) query.set('include_results', 'false')
    if (params.limit !== undefined) query.set('limit', String(params.limit))
    if (params.offset !== undefined) query.set('offset', String(params.offset))
    const suffix = query.toString()
    return getJson<EvaluationRunApiResponse[]>(`/evaluations${suffix ? `?${suffix}` : ''}`, signal)
  },
  getEvaluation: (id: string) => getJson<EvaluationRunApiResponse>(`/evaluations/${encodeURIComponent(id)}`),
  getEvaluationErrors: (id: string) => getJson<EvaluationErrorReport>(`/evaluations/${encodeURIComponent(id)}/errors`),
  createEvaluation: (input: CreateEvaluationRunApiRequest) => postJson<EvaluationRunApiResponse>('/evaluations', input),
  refreshEvaluation: (id: string, signal?: AbortSignal) => postJson<EvaluationRunApiResponse>(`/evaluations/${encodeURIComponent(id)}/refresh`, {}, signal),
  cancelEvaluation: (id: string) => postJson<EvaluationRunApiResponse>(`/evaluations/${encodeURIComponent(id)}/cancel`, {}),
  deleteEvaluation: (id: string, deleteArtifacts = false) => deleteResource(`/evaluations/${encodeURIComponent(id)}?delete_artifacts=${deleteArtifacts}`),
  createNegativeSamples: (id: string, input: { task_id: string; frame_indices?: number[] }) =>
    postJson<NegativeSampleApiResponse>(`/evaluations/${encodeURIComponent(id)}/negative-samples`, input),
  getThresholdRecommendation: (modelId: string) =>
    getJson<ThresholdRecommendationApiResponse>(`/model-versions/${encodeURIComponent(modelId)}/threshold-recommendation`),
  deliveryReportSummary: (query: DeliveryReportQuery, signal?: AbortSignal) =>
    getJson<DeliveryReportSummary>(`/delivery-reports/summary?${deliveryReportQueryString(query)}`, signal),
  deliveryReportDocumentUrl: (query: DeliveryReportQuery) =>
    `${API_BASE_URL}/delivery-reports/document?${deliveryReportQueryString(query)}`,
  downloadDeliveryReport: (query: DeliveryReportQuery) =>
    downloadBlob(`/delivery-reports/package?${deliveryReportQueryString(query)}`),
  syncAnnotationImages: (taskId: string) => postJson<AnnotationSyncApiResponse>('/annotation-images/sync', { task_id: taskId }),
  listAnnotationImages: (taskId?: string, status?: AnnotationStatus, page = 1, pageSize = 30) => {
    const params = new URLSearchParams()
    if (taskId) params.set('task_id', taskId)
    if (status) params.set('status', status)
    params.set('page', String(page))
    params.set('page_size', String(pageSize))
    const query = params.toString()
    return getJson<AnnotationImagePageResponse>(`/annotation-images${query ? `?${query}` : ''}`)
  },
  getAnnotationImage: (frameId: string) => getJson<AnnotationImageApiResponse>(`/annotation-images/${encodeURIComponent(frameId)}`),
  getAnnotationQuality: (taskId: string) => getJson<AnnotationQualityReportApiResponse>(`/annotation-quality?task_id=${encodeURIComponent(taskId)}`),
  getAnnotationImageUrl: (frameId: string) => `${API_BASE_URL}/annotation-images/${encodeURIComponent(frameId)}/content`,
  getAnnotationThumbnailUrl: (frameId: string) => `${API_BASE_URL}/annotation-images/${encodeURIComponent(frameId)}/thumbnail`,
  createAnnotationShape: (frameId: string, input: AnnotationShapeMutation) =>
    postJson<AnnotationImageApiResponse>(`/annotation-images/${frameId}/shapes`, input),
  updateAnnotationShape: (frameId: string, shapeId: string, input: AnnotationShapeMutation) =>
    mutateJson<AnnotationImageApiResponse>('PUT', `/annotation-images/${frameId}/shapes/${shapeId}`, input),
  deleteAnnotationShape: (frameId: string, shapeId: string, revision: number) =>
    mutateJson<AnnotationImageApiResponse>('DELETE', `/annotation-images/${frameId}/shapes/${shapeId}?revision=${revision}`),
  setAnnotationStatus: (frameId: string, revision: number, status: AnnotationStatus) =>
    postJson<AnnotationImageApiResponse>(`/annotation-images/${frameId}/status`, { revision, status }),
  suggestAnnotationWithSam: (frameId: string, input: { revision: number; class_id: number; class_name: string; model: SamModel; point: [number, number] }) =>
    postJson<AnnotationImageApiResponse>(`/annotation-images/${frameId}/sam`, input),
  previewAnnotationWithSam: (frameId: string, input: { model: SamModel; positive_points: [number, number][]; negative_points: [number, number][]; simplify: number }) =>
    postJson<{ polygon: number[]; model: string; model_was_loaded: boolean }>(`/annotation-images/${frameId}/sam/preview`, input),
  detectAnnotationObjects: (frameId: string, input: { revision: number; model_source: string; confidence?: number; iou?: number }) =>
    postJson<AnnotationDetectApiResponse>(`/annotation-images/${frameId}/detect`, input),
  reviewAnnotationFrame: (frameId: string, input: AiFrameReviewRequest = {}) =>
    postJson<AiFrameReviewApiResponse>(`/annotation-images/${frameId}/ai-review?utc_offset_minutes=${-new Date().getTimezoneOffset()}`, input),
  getLatestFrameReview: (frameId: string) =>
    getJson<AiFrameReviewApiResponse | null>(`/annotation-images/${frameId}/ai-review`),
  setAnnotationShapeStatus: (frameId: string, shapeId: string, revision: number, status: 'confirmed' | 'rejected') =>
    postJson<AnnotationImageApiResponse>(`/annotation-images/${frameId}/shapes/${shapeId}/status`, { revision, status }),
  confirmAllAnnotationDrafts: (frameId: string, revision: number) =>
    postJson<AnnotationImageApiResponse>(`/annotation-images/${frameId}/drafts/confirm`, { revision }),
  listLabelModels: (taskId: string) => getJson<LabelModelApiResponse[]>(`/label-models?task_id=${encodeURIComponent(taskId)}`),
  startBatchPrelabel: (batchId: string, input: { model_source: string; confidence?: number; iou?: number; overwrite?: boolean }) =>
    postJson<{ run_id: string; job_id: string; frames_total: number; frames_skipped: number }>(`/frame-batches/${encodeURIComponent(batchId)}/prelabel`, input),
  listPrelabelRuns: (taskId?: string) => getJson<PrelabelRunApiResponse[]>(`/prelabel-runs${taskId ? `?task_id=${encodeURIComponent(taskId)}` : ''}`),
  cancelPrelabelRun: (runId: string) => postVoid(`/prelabel-runs/${encodeURIComponent(runId)}/cancel`, {}),
  getPrelabelStats: (modelSource?: string, taskId?: string) => {
    const params = new URLSearchParams()
    if (modelSource) params.set('model_source', modelSource)
    if (taskId) params.set('task_id', taskId)
    const query = params.toString()
    return getJson<PrelabelStatsApiResponse>(`/prelabel-stats${query ? `?${query}` : ''}`)
  },
  exportNativeAnnotations: (taskId: string, exportName: string) =>
    postJson<{ export_id: string; extracted_root: string; sample_count: number; duplicate_samples_skipped?: number }>('/annotation-exports/native', { task_id: taskId, export_name: exportName }),
  getArtifactUrl: (path: string) => `${API_BASE_URL}/artifacts?path=${encodeURIComponent(path)}`,
  getAnnotationPackageUrl: (batchId: string) => `${API_BASE_URL}/annotation-packages/${encodeURIComponent(batchId)}/download`,

  // UI-2 new methods
  importVideos: (taskId: string, collectionId: string, sourceDir: string) =>
    postJson<{ job_id: string }>('/video-collections', { task_id: taskId, collection_id: collectionId, source_dir: sourceDir }),
  uploadVideos: (
    taskId: string,
    collectionId: string,
    files: File[],
    options?: { batchId?: string; extract?: boolean; params?: FrameExtractParams },
    onProgress?: (percent: number) => void,
    onPhase?: (phase: UploadPhase) => void,
  ) => {
    const form = new FormData()
    form.append('task_id', taskId)
    form.append('collection_id', collectionId)
    if (options?.extract) {
      form.append('extract', 'true')
      if (options.batchId) form.append('batch_id', options.batchId)
      appendFrameExtractParams(form, options.params)
    }
    files.forEach((file) => form.append('files', file))
    return postFormWithProgress<{ job_id: string; uploaded_count: number; filenames: string[]; batch_id: string | null }>('/video-collections/upload', form, onProgress, onPhase)
  },

  getJobStatus: (jobId: string) =>
    getJson<JobStatus>(`/jobs/${jobId}`),

  extractFrames: (collectionId: string, batchId: string, params: FrameExtractParams) =>
    postJson<{ job_id: string }>('/frame-batches', {
      collection_id: collectionId,
      batch_id: batchId,
      interval: params.interval,
      quality: params.quality,
      start_seconds: params.startSeconds ?? null,
      end_seconds: params.endSeconds ?? null,
      max_frames: params.maxFrames ?? null,
    }),


  listBatches: () =>
    getJson<{ id: string; collection_id: string }[]>('/frame-batches'),
  deleteFrameBatch: (id: string, deleteArtifacts = false) => deleteResource(`/frame-batches/${id}?delete_artifacts=${deleteArtifacts}`),
  deleteVideoCollection: (id: string, deleteArtifacts = false, cascade = false) => deleteResource(`/video-collections/${id}?delete_artifacts=${deleteArtifacts}&cascade=${cascade}`),
  deleteDatasetRelease: (id: string, deleteArtifacts = false, cascade = false) => deleteResource(`/dataset-releases/${id}?delete_artifacts=${deleteArtifacts}&cascade=${cascade}`),
  uploadImages: (taskId: string, batchId: string, files: File[], onProgress?: (percent: number) => void, onPhase?: (phase: UploadPhase) => void) => {
    const form = new FormData()
    form.append('task_id', taskId)
    form.append('batch_id', batchId)
    files.forEach((file) => form.append('files', file))
    return postFormWithProgress<{ collection_id: string; batch_id: string; imported_count: number; frames: FrameAssetSummary[]; failures: ImageImportFailure[] }>('/image-imports', form, onProgress, onPhase)
  },
  appendBatchImages: async (batchId: string, files: File[], onProgress?: (completedFiles: number, totalFiles: number) => void, onTransfer?: (percent: number, phase: UploadPhase) => void) => {
    const batches = splitImageUploadBatches(files)
    const frames: FrameAssetSummary[] = []
    const failures: ImageImportFailure[] = []
    let importedCount = 0
    let completedFiles = 0
    let completedBytes = 0
    const totalBytes = files.reduce((sum, file) => sum + file.size, 0)

    for (const batch of batches) {
      const form = new FormData()
      batch.forEach((file) => form.append('files', file))
      const batchBytes = batch.reduce((sum, file) => sum + file.size, 0)
      let phase: UploadPhase = 'uploading'
      let batchPercent = 0
      try {
        const path = `/frame-batches/${encodeURIComponent(batchId)}/images`
        const result = onTransfer
          ? await postFormWithProgress<{ batch_id: string; imported_count: number; frames?: FrameAssetSummary[]; failures?: ImageImportFailure[] }>(path, form,
            (percent) => { batchPercent = percent; onTransfer(totalBytes ? Math.round((completedBytes + batchBytes * percent / 100) / totalBytes * 100) : 0, phase) },
            (next) => { phase = next; if (next === 'renewing') batchPercent = 0; onTransfer(totalBytes ? Math.round((completedBytes + batchBytes * batchPercent / 100) / totalBytes * 100) : 0, next) })
          : await postForm<{ batch_id: string; imported_count: number; frames?: FrameAssetSummary[]; failures?: ImageImportFailure[] }>(path, form)
        importedCount += result.imported_count
        frames.push(...(result.frames ?? []))
        failures.push(...(result.failures ?? []))
      } catch (error) {
        const rejected = imageImportFailures(error)
        if (!rejected) throw new ImageImportBatchError(error instanceof Error ? error.message : '上传中断', importedCount, failures)
        failures.push(...rejected)
      }
      completedFiles += batch.length
      completedBytes += batchBytes
      onProgress?.(completedFiles, files.length)
    }

    return { batch_id: batchId, imported_count: importedCount, frames, failures }
  },
  appendBatchVideos: (batchId: string, files: File[], params: FrameExtractParams, onProgress?: (percent: number) => void, onPhase?: (phase: UploadPhase) => void) => {
    const form = new FormData()
    files.forEach((file) => form.append('files', file))
    appendFrameExtractParams(form, params)
    return postFormWithProgress<{ job_id: string; uploaded_count: number; filenames: string[] }>(
      `/frame-batches/${encodeURIComponent(batchId)}/videos`, form, onProgress, onPhase,
    )
  },
  trashBatchFrames: (batchId: string, input: { mode: 'explicit' | 'all_matching'; ids?: string[]; names?: string[]; status?: string; search?: string; excluded_ids?: string[]; request_id: string }) =>
    postJson<{ affected_count: number; retention_days: number }>(`/frame-batches/${batchId}/frames/trash`, input),
  listRecycledFrames: (page = 1, pageSize = 30) => getJson<RecycledFramePage>(`/recycle-bin/frames?page=${page}&page_size=${pageSize}`),
  getRecycleBinSummary: () => getJson<RecycleBinSummary>('/recycle-bin/summary'),
  getRejectedFramesSummary: (batchId: string) => getJson<RejectedFramesSummary>(`/frame-batches/${encodeURIComponent(batchId)}/rejected-frames/summary`),
  purgeRejectedFrames: (batchId: string, confirmCount: number) => postJson<{ deleted_count: number; released_bytes: number; failed_keys: string[]; skipped_annotated_count: number }>(`/frame-batches/${encodeURIComponent(batchId)}/rejected-frames/purge`, { confirm_count: confirmCount, request_id: createRequestId() }),
  restoreRecycledFrames: (ids: string[]) => postJson<{ affected_count: number }>('/recycle-bin/frames/restore', { ids, request_id: createRequestId() }),
  purgeRecycledFrames: (ids: string[]) => mutateJson<{ deleted_count: number; released_bytes: number }>('DELETE', '/recycle-bin/frames', { ids, request_id: createRequestId(), confirm_count: ids.length }),
  purgeExpiredRecycledFrames: () => postJson<{ deleted_count: number; released_bytes: number }>('/recycle-bin/purge-expired', {}),
  listDatasetReleaseImages: (releaseId: string) => getJson<Array<{ path: string; name: string; size_bytes: number }>>(`/dataset-releases/${releaseId}/images`),
  getDatasetReleaseImageUrl: (releaseId: string, path: string) => `${API_BASE_URL}/dataset-releases/${releaseId}/images/content?path=${encodeURIComponent(path)}`,

  listBatchFrames: (batchId: string, page = 1, pageSize = 60, status?: string, search = '') => {
    const params = new URLSearchParams({ page: String(page), page_size: String(pageSize) })
    if (status) params.set('status', status)
    if (search) params.set('search', search)
    return getJson<FramePageResponse>(`/frame-batches/${batchId}/frames?${params}`)
  },
  bulkFrameSelection: (batchId: string, input: { selection: { mode: 'explicit' | 'all_matching'; ids?: string[]; status?: string; search?: string; excluded_ids?: string[] }; target_status: string }) =>
    postJson<{ job_id: string; affected_count: number }>(`/frame-batches/${batchId}/bulk-selection`, input),

  getBatchDuplicates: (batchId: string) =>
    getJson<DuplicateGroupSummary[]>(`/frame-batches/${batchId}/duplicates`),

  updateFrameSelection: (batchId: string, selections: Record<string, string>) =>
    postJson<any>(`/frame-batches/${batchId}/selection`, { selections }),

  createAnnotationPackage: (batchId: string) =>
    postJson<{ sha256: string; path: string; download_url: string }>(`/frame-batches/${batchId}/annotation-package`, {}),

  importAnnotations: (taskId: string, archivePath: string, project: string, providerVersion: string) =>
    postJson<{ import_id: string; extracted_root: string; sample_count: number }>('/annotation-imports', {
      task_id: taskId,
      archive_path: archivePath,
      project,
      provider_version: providerVersion,
    }),
  uploadAnnotations: (taskId: string, file: File, project: string, providerVersion: string, onProgress?: (percent: number) => void) => {
    const form = new FormData()
    form.append('task_id', taskId)
    form.append('project', project)
    form.append('provider_version', providerVersion)
    form.append('file', file)
    return postFormWithProgress<{ import_id: string; extracted_root: string; sample_count: number }>('/annotation-imports/upload', form, onProgress)
  },

  releaseDataset: (
    taskId: string,
    annotationImportId: string,
    displayName: string,
    version: string,
    splitRatios = { train: 70, val: 20, test: 10 },
    splitSeed = 42,
    splitMode: 'baseline' | 'incremental_train_only' = 'baseline',
    baseReleaseId: string | null = null,
  ) =>
    postJson<{ release_id: string; release_path: string }>('/dataset-releases', {
      task_id: taskId,
      annotation_import_id: annotationImportId,
      display_name: displayName,
      version,
      split_ratios: splitRatios,
      split_seed: splitSeed,
      split_mode: splitMode,
      base_release_id: baseReleaseId,
    }),

  getFrameAssetUrl: (path: string) =>
    `${API_BASE_URL}/frame-assets/content?path=${encodeURIComponent(path)}`,

  aiTimezoneOffset: () => -new Date().getTimezoneOffset(),
  listAiConnections: () =>
    getJson<AiConnection[]>(`/ai/connections?utc_offset_minutes=${-new Date().getTimezoneOffset()}`),
  createAiConnection: (input: AiConnectionInput) =>
    postJson<AiConnection>('/ai/connections', input),
  updateAiConnection: (id: string, patch: AiConnectionPatch) =>
    mutateJson<AiConnection>('PATCH', `/ai/connections/${id}`, patch),
  deleteAiConnection: (id: string) => deleteResource(`/ai/connections/${id}`),
  testAiConnection: (id: string) => postJson<AiConnectionTest>(`/ai/connections/${id}/test`, {}),
  probeAiConnection: (id: string, input: AiCapabilityProbeRequest = {}) =>
    postJson<AiCapabilityProbeResult>(`/ai/connections/${id}/probe`, input),
  refreshAiModels: (id: string) => postJson<AiConnectionTest>(`/ai/connections/${id}/models/refresh`, {}),
  setAiModels: (id: string, models: AiModelEntry[]) =>
    mutateJson<AiConnection>('PUT', `/ai/connections/${id}/models`, { models }),
  getAiUsageSummary: (days: number) =>
    getJson<AiUsageSummary>(`/ai/usage/summary?days=${days}&utc_offset_minutes=${-new Date().getTimezoneOffset()}`),
  listAiUsageEvents: (limit = 50, offset = 0) =>
    getJson<AiUsageEventPage>(`/ai/usage/events?limit=${limit}&offset=${offset}`),
}
