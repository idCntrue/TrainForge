import type { HealthDetails, HealthStatus } from '../../api'

/** 低于这个可用空间就提示清理（GB）。 */
export const LOW_DISK_GIB = 8
/** 容器/进程内存占用超过这个比例就提示。 */
export const HIGH_MEMORY_PERCENT = 85

export type DiagnosticState = 'ok' | 'warn' | 'error' | 'info' | 'unknown'

export interface DiagnosticItem {
  key: string
  label: string
  state: DiagnosticState
  detail: string
}

export function formatBytes(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '-'
  if (value < 1024) return `${Math.round(value)} B`
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KB`
  if (value < 1024 ** 3) return `${(value / 1024 ** 2).toFixed(1)} MB`
  return `${(value / 1024 ** 3).toFixed(1)} GB`
}

/**
 * 采样告警里有一部分是部署方式决定的正常现象：没有 GPU 的机器上，
 * nvidia-smi 探测必然失败。这类告警不该顶到页面最上面当异常展示。
 */
const EXPECTED_WARNING = /^GPU metrics unavailable/i

export function classifyWarnings(warnings: string[]): { expected: string[]; unexpected: string[] } {
  const expected: string[] = []
  const unexpected: string[] = []
  for (const warning of warnings) {
    if (EXPECTED_WARNING.test(warning)) expected.push(warning)
    else unexpected.push(warning)
  }
  return { expected, unexpected }
}

export function usagePercent(used: number | null | undefined, total: number | null | undefined): number {
  if (!used || !total || total <= 0) return 0
  return Math.min(100, Math.max(0, Math.round((used / total) * 100)))
}

/** cgroup v2 字段在非容器环境或旧内核下可能缺失，取第一个有值的。 */
export function containerMemory(details: HealthDetails | null): { used: number | null; limit: number | null; peak: number | null; oomKills: number | null } {
  const memory = details?.memory ?? {}
  const used = memory.cgroup_memory_current_bytes ?? null
  const limit = memory.cgroup_memory_limit_bytes ?? null
  const peak = memory.cgroup_memory_peak_bytes ?? null
  const oomKills = memory.cgroup_memory_oom_kill ?? null
  return { used, limit, peak, oomKills }
}

/**
 * 把 health + details 翻译成「能一眼看懂」的体检结论。
 * GPU 不可用在这台部署上是正常状态（CPU 推理），所以记 info 而不是 error。
 */
export function buildDiagnostics(health: HealthStatus | null, details: HealthDetails | null): DiagnosticItem[] {
  const items: DiagnosticItem[] = []

  const disk = details?.storage
  if (disk && disk.total_bytes > 0) {
    const freeGiB = disk.free_bytes / 1024 ** 3
    const usedPercent = usagePercent(disk.used_bytes, disk.total_bytes)
    items.push({
      key: 'disk',
      label: '磁盘空间',
      state: freeGiB < LOW_DISK_GIB / 2 ? 'error' : freeGiB < LOW_DISK_GIB ? 'warn' : 'ok',
      detail: `已用 ${usedPercent}%，剩余 ${freeGiB.toFixed(1)} GB`,
    })
  } else if (health?.disk) {
    const freeGiB = health.disk.free / 1024 ** 3
    items.push({
      key: 'disk',
      label: '磁盘空间',
      state: freeGiB < LOW_DISK_GIB / 2 ? 'error' : freeGiB < LOW_DISK_GIB ? 'warn' : 'ok',
      detail: `已用 ${usagePercent(health.disk.used, health.disk.total)}%，剩余 ${freeGiB.toFixed(1)} GB`,
    })
  } else {
    items.push({ key: 'disk', label: '磁盘空间', state: 'unknown', detail: '未取到磁盘数据' })
  }

  const quickCheck = details?.sqlite.quick_check
  items.push(quickCheck
    ? { key: 'sqlite', label: '数据库完整性', state: quickCheck === 'ok' ? 'ok' : 'error', detail: quickCheck === 'ok' ? 'PRAGMA quick_check 通过' : `quick_check 返回 ${quickCheck}` }
    : { key: 'sqlite', label: '数据库完整性', state: 'unknown', detail: '未执行完整性检查' })

  const gpu = health?.gpu
  items.push(gpu?.available
    ? { key: 'gpu', label: 'GPU', state: 'ok', detail: [gpu.device, gpu.memory_bytes ? formatBytes(gpu.memory_bytes) : null].filter(Boolean).join(' · ') || '可用' }
    : { key: 'gpu', label: 'GPU', state: 'info', detail: '不可用，当前按 CPU 推理（不影响使用）' })

  const memory = containerMemory(details)
  const memoryPercent = usagePercent(memory.used, memory.limit)
  if (memory.used != null && memory.limit != null) {
    items.push({
      key: 'memory',
      label: '容器内存',
      state: memoryPercent >= 95 ? 'error' : memoryPercent >= HIGH_MEMORY_PERCENT ? 'warn' : 'ok',
      detail: `${formatBytes(memory.used)} / ${formatBytes(memory.limit)}（${memoryPercent}%）`,
    })
  }

  const { expected, unexpected } = classifyWarnings(details?.warnings ?? [])
  items.push(unexpected.length
    ? { key: 'warnings', label: '后端采样', state: 'warn', detail: `${unexpected.length} 条，见上方提示` }
    : expected.length
      ? { key: 'warnings', label: '后端采样', state: 'ok', detail: '只有 GPU 探测告警（无 GPU 机器上属正常）' }
      : { key: 'warnings', label: '后端采样', state: 'ok', detail: '无告警' })

  return items
}

export function diagnosticSummary(items: DiagnosticItem[]): { state: DiagnosticState; text: string } {
  if (items.some((item) => item.state === 'error')) return { state: 'error', text: '存在需要处理的问题' }
  if (items.some((item) => item.state === 'warn')) return { state: 'warn', text: '有项目需要留意' }
  if (items.some((item) => item.state === 'unknown')) return { state: 'unknown', text: '部分项目未取到数据' }
  return { state: 'ok', text: '全部检查通过' }
}

/** 复制到剪贴板的一段纯文本，贴给别人排障时不用再问一遍环境。 */
export function buildDiagnosticText(health: HealthStatus | null, details: HealthDetails | null, items: DiagnosticItem[]): string {
  const lines: string[] = ['TrainForge 系统状态', `导出时间: ${new Date().toLocaleString('zh-CN')}`]
  if (details?.sampled_at) lines.push(`后端采样: ${details.sampled_at}`)
  lines.push('', '[体检]')
  for (const item of items) lines.push(`- ${item.label}: ${item.state.toUpperCase()} - ${item.detail}`)
  lines.push('', '[存储]')
  lines.push(`根目录: ${health?.storage_root ?? '-'}`)
  if (details) {
    lines.push(`磁盘: 已用 ${formatBytes(details.storage.used_bytes)} / ${formatBytes(details.storage.total_bytes)}，剩余 ${formatBytes(details.storage.free_bytes)}`)
    lines.push(`数据库: ${formatBytes(details.sqlite.database_bytes)}，WAL ${formatBytes(details.sqlite.wal_bytes)}，quick_check=${details.sqlite.quick_check}`)
  } else if (health?.database) {
    lines.push(`数据库: ${formatBytes(health.database.size_bytes)} (${health.database.path})`)
  }
  lines.push('', '[计算]')
  lines.push(`GPU: ${health?.gpu?.available ? health.gpu.device ?? '可用' : '不可用（CPU 推理）'}`)
  const memory = containerMemory(details)
  if (memory.used != null && memory.limit != null) lines.push(`容器内存: ${formatBytes(memory.used)} / ${formatBytes(memory.limit)}`)
  if (details?.api_process_rss_bytes != null) lines.push(`API 进程 RSS: ${formatBytes(details.api_process_rss_bytes)}`)
  lines.push('', '[运行环境]')
  lines.push(`Python ${health?.versions.python ?? '-'} · Torch ${health?.versions.torch ?? '-'} · Ultralytics ${health?.versions.ultralytics ?? '-'} · CUDA ${health?.versions.cuda ?? '-'}`)
  lines.push('', '[活跃任务]')
  lines.push(`训练 ${details?.active_work.training ?? health?.active_jobs.training ?? 0} · 推理 ${details?.active_work.inference ?? health?.active_jobs.inference ?? 0} · 后台任务 ${details?.active_work.background_jobs ?? 0}`)
  if (details?.active_work.heavy_operation) lines.push(`进行中的重操作: ${details.active_work.heavy_operation}`)
  const warnings = classifyWarnings(details?.warnings ?? [])
  if (warnings.unexpected.length || warnings.expected.length) {
    lines.push('', '[告警]')
    for (const warning of warnings.unexpected) lines.push(`- ${warning}`)
    for (const warning of warnings.expected) lines.push(`- (预期) ${warning}`)
  }
  return lines.join('\n')
}
