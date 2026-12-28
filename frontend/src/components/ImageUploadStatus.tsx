import { Alert, Progress } from 'antd'
import type { UploadPhase } from '../api'

export function imageUploadPhaseText(phase: UploadPhase, percent: number): string {
  if (phase === 'renewing') return '登录凭证已过期，正在续期并重新上传…'
  if (phase === 'processing' || percent >= 100) return '正在校验并导入图片，请稍候'
  return `正在上传 ${percent}%`
}

export function ImageUploadStatus({ files, uploading, percent, phase, error }: {
  files: Array<{ size: number }>; uploading: boolean; percent: number; phase: UploadPhase; error?: string
}) {
  const bytes = files.reduce((sum, file) => sum + file.size, 0)
  const size = bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(2)} GB` : `${(bytes / 1024 ** 2).toFixed(2)} MB`
  return <div aria-live="polite">
    {files.length > 0 && <p>已选择 {files.length} 张图片 · 总大小 {size}</p>}
    {uploading && <><Progress percent={percent} status="active" size="small" /><p>{imageUploadPhaseText(phase, percent)}</p></>}
    {error && <Alert type="error" showIcon message="图片上传失败" description={error} />}
  </div>
}
