import type { InferenceMode } from '../../platform/types'

const images = new Set(['jpg', 'jpeg', 'png', 'bmp', 'webp', 'tif', 'tiff'])
const videos = new Set(['mp4', 'avi', 'mov', 'mkv', 'm4v'])
export const inferenceAccept = '.jpg,.jpeg,.png,.bmp,.webp,.tif,.tiff,.mp4,.avi,.mov,.mkv,.m4v'
export function fileKind(name: string): 'image' | 'video' | undefined {
  const ext = name.split('.').pop()?.toLowerCase() ?? ''
  return images.has(ext) ? 'image' : videos.has(ext) ? 'video' : undefined
}
export function inferMode(files: Array<{ name: string }>): InferenceMode {
  const imageCount = files.filter((file) => fileKind(file.name) === 'image').length
  const videoCount = files.filter((file) => fileKind(file.name) === 'video').length
  return videoCount && (imageCount || videoCount > 1) ? 'mixed' : videoCount ? 'video' : imageCount > 1 ? 'batch' : 'image'
}
export function sourceSummary(names: string[]): string {
  const imageCount = names.filter((name) => fileKind(name) === 'image').length
  const videoCount = names.filter((name) => fileKind(name) === 'video').length
  return `${names.length} 个素材（${imageCount} 张图片 · ${videoCount} 个视频）`
}
export function modeLabel(mode: InferenceMode, names: string[]): string {
  if (mode === 'mixed') return names.every((name) => fileKind(name) === 'video') ? '视频批量' : '混合'
  return { image: '图片', batch: '图片批量', video: '视频' }[mode]
}
export function downloadFilename(source: string, confidence: number, media: string): string {
  const filename = source.split(/[\\/]/).pop() || 'result'
  const stem = filename.replace(/\.[^.]*$/, '').replace(/[<>:"/\\|?*\x00-\x1f]/g, '_') || 'result'
  const extension = media.split(/[\\/]/).pop()?.match(/\.[^.]+$/)?.[0] ?? ''
  return `${stem}_${String(confidence)}_result${extension.replace(/[<>:"/\\|?*\x00-\x1f]/g, '_')}`
}
export function buildArtifactDownloads(results: Array<{ sourceName: string; mediaPath?: string; status?: string }>, confidence: number): Array<{ path: string; filename: string }> {
  const used = new Set<string>()
  return results.flatMap((result) => {
    if (!result.mediaPath || result.status === 'failed') return []
    const original = downloadFilename(result.sourceName, confidence, result.mediaPath)
    const dot = original.lastIndexOf('.')
    const stem = dot > 0 ? original.slice(0, dot) : original
    const extension = dot > 0 ? original.slice(dot) : ''
    let filename = original
    for (let number = 2; used.has(filename.toLowerCase()); number += 1) filename = `${stem} (${number})${extension}`
    used.add(filename.toLowerCase())
    return [{ path: result.mediaPath, filename }]
  })
}
export function validateCandidate(file: { name: string; size: number }, current: Array<{ name: string; size: number }>): string | undefined {
  const kind = fileKind(file.name)
  if (!kind) return '不支持的文件类型'
  if (!file.size) return '文件为空'
  if (current.some((item) => item.name.toLowerCase() === file.name.toLowerCase())) return '文件名重复（服务端不支持同名文件）'
  const count = current.filter((item) => fileKind(item.name) === kind).length
  if (kind === 'image' && count >= 200) return '图片最多 200 张'
  if (kind === 'video' && count >= 10) return '视频最多 10 个'
}
export function formatFileSize(size: number): string {
  return size >= 1024 * 1024 ? `${(size / 1024 / 1024).toFixed(1)} MB` : `${(size / 1024).toFixed(1)} KB`
}
