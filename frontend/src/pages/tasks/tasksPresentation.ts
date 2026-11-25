import type { TaskOverview, TaskUsage } from '../../api'
import { annotationHandoffSearch, trainingHandoffSearch } from '../../workflowHandoff'

export type TaskTypeFilter = 'all' | 'detect' | 'segment'
export type TaskSortKey = 'activity' | 'name' | 'images' | 'models'

export interface TaskAnnotationProgress {
  total: number
  done: number
  pending: number
  reviewed: number
  percent: number
}

export interface ClassContractRow {
  classId: number
  className: string
  displayName: string
  instances: number
}

export interface ClassDraftRow {
  name: string
  display_name?: string
}

export const taskTypeLabel = (taskType: string): string => taskType === 'segment' ? '实例分割' : '目标检测'

/** 已标注 = annotated + reviewed；待标注只算 pending，未知状态不计入进度分母之外。 */
export function taskAnnotationProgress(usage: TaskUsage): TaskAnnotationProgress {
  const total = Math.max(0, usage.image_total)
  const pending = Math.max(0, usage.image_pending)
  const reviewed = Math.max(0, usage.image_reviewed)
  const annotated = Math.max(0, usage.image_annotated)
  const done = Math.min(total, annotated + reviewed)
  return {
    total,
    done,
    pending,
    reviewed,
    percent: total > 0 ? Math.round((done / total) * 100) : 0,
  }
}

export function taskTotals(tasks: TaskOverview[]) {
  return tasks.reduce(
    (totals, task) => ({
      tasks: totals.tasks + 1,
      images: totals.images + task.usage.image_total,
      reviewed: totals.reviewed + task.usage.image_reviewed,
      releases: totals.releases + task.usage.dataset_releases,
      publishedModels: totals.publishedModels + task.usage.published_models,
      activeTraining: totals.activeTraining + task.usage.active_training_runs,
    }),
    { tasks: 0, images: 0, reviewed: 0, releases: 0, publishedModels: 0, activeTraining: 0 },
  )
}

export function filterTasks(
  tasks: TaskOverview[],
  filters: { query?: string; taskType?: TaskTypeFilter },
): TaskOverview[] {
  const query = (filters.query ?? '').trim().toLowerCase()
  const taskType = filters.taskType ?? 'all'
  return tasks.filter((task) => {
    if (taskType !== 'all' && task.task_type !== taskType) return false
    if (!query) return true
    const haystack = [task.display_name ?? '', task.id, ...task.classes, ...Object.values(task.class_display_names)].join(' ').toLowerCase()
    return haystack.includes(query)
  })
}

export function sortTasks(tasks: TaskOverview[], sort: TaskSortKey): TaskOverview[] {
  const sorted = [...tasks]
  if (sort === 'name') {
    sorted.sort((a, b) => (a.display_name || a.id).localeCompare(b.display_name || b.id, 'zh-CN'))
    return sorted
  }
  if (sort === 'images') {
    sorted.sort((a, b) => b.usage.image_total - a.usage.image_total || a.id.localeCompare(b.id))
    return sorted
  }
  if (sort === 'models') {
    sorted.sort((a, b) => b.usage.published_models - a.usage.published_models || b.usage.models - a.usage.models || a.id.localeCompare(b.id))
    return sorted
  }
  sorted.sort((a, b) => {
    const left = a.usage.last_activity_at ? new Date(a.usage.last_activity_at).getTime() : 0
    const right = b.usage.last_activity_at ? new Date(b.usage.last_activity_at).getTime() : 0
    return right - left || a.id.localeCompare(b.id)
  })
  return sorted
}

export interface TaskNextStep {
  label: string
  hint: string
  view: string
  search?: string
}

/**
 * 任务当前最该做的一件事。规则按流水线顺序判断：先有素材，再有标注，
 * 再发布数据集，再训练，再发布模型，最后推理。
 */
export function taskNextStep(task: Pick<TaskOverview, 'id'> & { usage: TaskUsage }): TaskNextStep {
  const usage = task.usage
  if (!usage.collections && !usage.image_total) {
    return { label: '导入视频或图片', hint: '这个任务还没有任何素材，先上传视频或图片再抽帧。', view: 'videos' }
  }
  if (!usage.image_total) {
    return { label: '抽帧并挑选图片', hint: '已有视频批次，但还没有进入标注的图片。', view: 'review' }
  }
  if (usage.image_pending > 0) {
    return {
      label: '继续标注',
      hint: `还有 ${usage.image_pending} 张图片没有标注完成。`,
      view: 'annotation',
      search: annotationHandoffSearch(task.id),
    }
  }
  if (!usage.dataset_releases) {
    return {
      label: '导出数据集版本',
      hint: '图片已标注完，可以在原生标注页导出并发布不可变数据集。',
      view: 'annotation',
      search: annotationHandoffSearch(task.id),
    }
  }
  const latestPublished = usage.recent_releases.find((release) => release.status === 'published')
  if (!usage.training_runs) {
    return latestPublished
      ? { label: '用数据集训练', hint: `用最新发布版本 v${latestPublished.version} 发起一次训练。`, view: 'training', search: trainingHandoffSearch(latestPublished.id) }
      : { label: '检查数据集状态', hint: '已有数据集记录，但没有可用的已发布版本。', view: 'datasets' }
  }
  if (!usage.published_models) {
    return { label: '发布一个模型', hint: '训练已经跑过，还差一次门禁或发布。', view: 'models' }
  }
  return { label: '运行一次推理', hint: '已有可用模型，可以做一次图片、批量或视频推理。', view: 'inference' }
}

export function formatRelativeTime(value: string | null | undefined, now: number = Date.now()): string {
  if (!value) return '—'
  const timestamp = new Date(value).getTime()
  if (!Number.isFinite(timestamp)) return '—'
  const seconds = Math.round((now - timestamp) / 1000)
  if (seconds < 45) return '刚刚'
  if (seconds < 3600) return `${Math.max(1, Math.round(seconds / 60))} 分钟前`
  if (seconds < 86400) return `${Math.round(seconds / 3600)} 小时前`
  if (seconds < 86400 * 7) return `${Math.round(seconds / 86400)} 天前`
  const date = new Date(timestamp)
  const pad = (part: number) => String(part).padStart(2, '0')
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
}

/** 复制给 data.yaml 用的类别契约，顺序就是 class id。 */
export function classContractText(task: Pick<TaskOverview, 'id' | 'display_name' | 'task_type' | 'annotation_format' | 'classes' | 'class_display_names'>): string {
  const header = `# ${task.display_name || task.id} (${task.id}) · ${task.annotation_format} · ${task.classes.length} 类`
  const names = task.classes.map((name, classId) => {
    const displayName = task.class_display_names[name]
    return `  ${classId}: ${name}${displayName ? `  # ${displayName}` : ''}`
  })
  return [header, 'names:', ...names].join('\n')
}

export function classContractRows(task: Pick<TaskOverview, 'classes' | 'class_display_names'> & { usage: Pick<TaskUsage, 'class_shape_counts'> }): ClassContractRow[] {
  return task.classes.map((className, classId) => ({
    classId,
    className,
    displayName: task.class_display_names[className] ?? '',
    instances: task.usage.class_shape_counts[className] ?? 0,
  }))
}

/**
 * 校验新建任务的类别草稿。返回第一条错误，全部合法时返回 null。
 * 类别名重复会让 YOLO 的 names 映射自相矛盾，所以在提交前拦住。
 */
export function validateClassDraft(rows: ClassDraftRow[]): string | null {
  if (!rows.length) return '至少需要一个类别'
  const seen = new Map<string, number>()
  for (const [index, row] of rows.entries()) {
    const name = row.name.trim()
    if (!name) return `第 ${index + 1} 行类别标识不能为空`
    if (!/^[A-Za-z0-9_-]+$/.test(name)) return `类别标识「${name}」只能包含字母、数字、下划线和连字符`
    if (seen.has(name)) return `类别标识「${name}」重复（第 ${seen.get(name)! + 1} 行和第 ${index + 1} 行）`
    seen.set(name, index)
  }
  return null
}

export function buildClassPayload(rows: ClassDraftRow[]): { classes: string[]; classDisplayNames: Record<string, string> } {
  const classes = rows.map((row) => row.name.trim())
  const classDisplayNames = Object.fromEntries(
    rows
      .map((row) => [row.name.trim(), (row.display_name ?? '').trim()] as const)
      .filter(([, displayName]) => Boolean(displayName)),
  )
  return { classes, classDisplayNames }
}

export function deleteImpactText(usage: TaskUsage): string {
  const parts = [
    usage.dataset_releases ? `${usage.dataset_releases} 个数据集版本` : '',
    usage.training_runs ? `${usage.training_runs} 次训练` : '',
    usage.models ? `${usage.models} 个模型版本` : '',
    usage.inference_runs ? `${usage.inference_runs} 次推理` : '',
    usage.collections ? `${usage.collections} 个视频批次` : '',
    usage.image_total ? `${usage.image_total} 张标注图片` : '',
  ].filter(Boolean)
  return parts.length ? `该任务下还有 ${parts.join('、')}。` : '该任务目前没有任何下游数据。'
}
