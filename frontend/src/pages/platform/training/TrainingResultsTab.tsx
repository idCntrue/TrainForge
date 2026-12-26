import { useEffect, useState } from 'react'
import { Alert, Button, Empty, Image, Modal } from 'antd'
import { api, type TrainingArtifactApiResponse, type TrainingRunDetailsApiResponse } from '../../../api'
import { artifactLabel } from './trainingDetails'
import { resultImageGroups } from './trainingDashboardPresentation'

function ImageGroup({ title, description, images }: { title: string; description: string; images: TrainingArtifactApiResponse[] }) {
  if (!images.length) return null
  return <section className="training-result-group">
    <div><h3>{title}</h3><p>{description}</p></div>
    <div className="training-result-grid">{images.map((artifact) => <figure key={artifact.path}>
      <Image src={api.getArtifactUrl(artifact.path)} alt={artifactLabel(artifact.key)} />
      <figcaption><strong>{artifactLabel(artifact.key)}</strong><span>{artifact.name}</span></figcaption>
    </figure>)}</div>
  </section>
}

export function TrainingResultsTab({ details }: { details: TrainingRunDetailsApiResponse }) {
  const [childId, setChildId] = useState<string | null>(null)
  const [status, setStatus] = useState('')
  useEffect(() => {
    setChildId(details.related_runs.find((run) => run.retry_strategy === 'reproduce')?.id ?? null)
    setStatus('')
  }, [details.run_id, details.related_runs])
  useEffect(() => {
    if (!childId) return
    let cancelled = false
    const poll = async () => {
      try {
        const child = await api.getTrainingRun(childId)
        if (cancelled) return
        if (child.status === 'completed') {
          const result = await api.getTrainingReproducibility(childId, details.run_id)
          if (!cancelled) setStatus(result.reproducible === true ? '同环境逐轮指标一致' : result.reason === 'environment_mismatch' ? '环境不同，无法比较' : result.reason === 'parameter_mismatch' ? '训练参数不同，无法比较' : `对比结果：${result.reason}，首次漂移轮次：${result.first_drift_epoch ?? '未知'}`)
        } else setStatus(`复跑状态：${child.status}`)
      } catch (error) { if (!cancelled) setStatus(error instanceof Error ? error.message : '加载复跑状态失败') }
    }
    void poll()
    const timer = window.setInterval(() => void poll(), 5000)
    return () => { cancelled = true; window.clearInterval(timer) }
  }, [childId, details.run_id])
  const verification = <section><Button onClick={() => Modal.confirm({ title: '复跑验证', content: '将重新完整训练，耗时与原训练相近。GPU 运算不保证位级一致。', okText: '开始复跑', onOk: async () => { try { const run = await api.reproduceTrainingRun(details.run_id); setChildId(run.id); setStatus('复跑已提交') } catch (error) { setStatus(error instanceof Error ? error.message : '复跑失败') } } })}>复跑验证</Button>{status && <p>{status}</p>}<p>GPU 运算不保证位级一致。</p></section>
  const groups = resultImageGroups(details.artifacts)
  const imageCount = Object.values(groups).reduce((sum, items) => sum + items.length, 0)
  if (!imageCount) return <>{verification}<Empty description="训练产生预测样例和评估图后，将在这里自动分类展示" /></>
  return <Image.PreviewGroup><div className="training-result-groups">{verification}
    <Alert type="info" showIcon message="先看预测样例，再看诊断图" description="预测样例最直观；混淆矩阵和统计曲线用于进一步定位漏检、误检与类别混淆。点击任意图片可以放大查看。" />
    <ImageGroup title="预测效果样例" description="检查目标轮廓或检测框是否贴合，有没有明显漏检、误检和类别错误。" images={groups.predictions} />
    <ImageGroup title="类别混淆诊断" description="对角线越集中通常越好；非对角线的高值表示两个类别容易被模型混淆。" images={groups.confusion} />
    <ImageGroup title="评估统计曲线" description="用于判断不同置信度下精确率、召回率与综合质量的变化。" images={groups.curves} />
    <ImageGroup title="其他训练图像" description="包含训练批次、标签分布等辅助证据，用于排查数据和训练过程。" images={groups.other} />
  </div></Image.PreviewGroup>
}
