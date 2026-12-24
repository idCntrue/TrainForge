export function formatRecycleBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  const unitIndex = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1)
  const value = bytes / 1024 ** unitIndex
  return `${Number(value.toFixed(value >= 10 || unitIndex === 0 ? 0 : 1))} ${units[unitIndex]}`
}

export function formatRecycleExpiry(value: string | null): string {
  if (!value) return '--'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return '--'
  const parts = new Intl.DateTimeFormat('zh-CN', {
    year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false,
  }).formatToParts(date)
  const part = (type: Intl.DateTimeFormatPartTypes) => parts.find((item) => item.type === type)?.value ?? ''
  return `${part('year')}-${part('month')}-${part('day')} ${part('hour')}:${part('minute')}`
}

export function recycleTrashConfirmation(count: number): string {
  return `将 ${count} 张图片移入回收站，并保留图片和原标注 7 天。期间可以随时恢复。`
}

export function recyclePurgeConfirmation(count: number): string {
  return `将永久删除 ${count} 张图片及其原标注，删除后无法恢复。`
}

export function rejectedPurgeConfirmation(count: number, bytes: number, skippedAnnotatedCount: number): string {
  const base = `将不经过回收站，立即从磁盘永久删除本批 ${count} 张未带标注的已排除图片（约 ${formatRecycleBytes(bytes)}），删除后无法恢复。原始视频保留，可重新生成图片；已发布的数据集版本不受影响。`
  return skippedAnnotatedCount > 0
    ? `${base}另有 ${skippedAnnotatedCount} 张带标注的已排除图片将保留，不会被删除。`
    : base
}

export function rejectedPurgeTooltip(count: number, skippedAnnotatedCount: number): string {
  if (count === 0 && skippedAnnotatedCount > 0) {
    return `还有 ${skippedAnnotatedCount} 张带标注的已排除图片已保留，不会被删除`
  }
  const base = '永久删除本批次未带标注的已排除图片文件（不经过回收站、立即释放磁盘，保留原始视频；带标注的会保留）'
  return skippedAnnotatedCount > 0 ? `${base}。另有 ${skippedAnnotatedCount} 张带标注的已排除图片将保留` : base
}
