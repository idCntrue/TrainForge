import type { TaskSummary } from './api'

type TaskLike = Pick<TaskSummary, 'id' | 'display_name'>

/** 界面上给人看的任务名称；没有填名称时退回系统标识。 */
export function taskDisplayName(task: TaskLike): string {
  return task.display_name?.trim() || task.id
}

/** 「名称（系统标识）」：名称用于识别，标识用于确认数据目录/接口对应关系。 */
export function taskQualifiedName(task: TaskLike): string {
  const name = task.display_name?.trim()
  return name ? `${name}（${task.id}）` : task.id
}

/** 下拉选项：名称在前，类型在后；没填名称时显示标识。 */
export function taskOptionLabel(task: Pick<TaskSummary, 'id' | 'display_name' | 'task_type'>): string {
  const type = task.task_type === 'detect' ? '检测' : '分割'
  return `${taskDisplayName(task)} · ${type}`
}
