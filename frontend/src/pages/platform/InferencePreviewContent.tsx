import { Alert, Button, Empty, Spin } from 'antd'
import { FileImage } from 'lucide-react'
import type { InferenceRun } from '../../platform/types'
import { inferenceStatusLabel } from './inferencePresentation'
import { InferenceResultViewer } from './InferenceResultViewer'

export function InferencePreviewContent({ loading, error, running, run, onRetry, showStructuredMasks, onStructuredMasksChange }: {
  loading: boolean; error?: string; running: boolean; run?: InferenceRun; onRetry: () => void
  showStructuredMasks: boolean; onStructuredMasksChange: (checked: boolean) => void
}) {
  if (loading) return <Spin tip="正在加载推理结果…"><div style={{ height: 240 }} /></Spin>
  if (error) return <Alert type="error" showIcon message="推理结果加载失败" description={error} action={<Button size="small" onClick={onRetry}>重试</Button>} />
  if (running || (run && ['queued', 'running'].includes(run.status))) return <Spin tip="后台推理中，可离开页面后从历史恢复"><div style={{ height: 240 }} /></Spin>
  if (!run) return <Empty image={<FileImage size={52} />} description="提交推理后在此查看真实结果" />
  if (run.status !== 'completed' && !(run.mode === 'mixed' && run.results.length)) return <Alert type="error" showIcon message={`推理${inferenceStatusLabel(run.status)}`} description="请检查输入路径、模型制品和 Runner 日志。" />
  return <InferenceResultViewer run={run} showStructuredMasks={showStructuredMasks} onStructuredMasksChange={onStructuredMasksChange} />
}
