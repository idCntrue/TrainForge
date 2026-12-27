import { useEffect, useState } from 'react'
import { Alert, Button, Form, Input, InputNumber, Modal, Select, message } from 'antd'
import { api, type JobStatus } from '../../api'
import type { InferenceResult, InferenceRun } from '../../platform/types'

export function HardExampleActions({ run, result, frameIndex }: { run: InferenceRun; result: InferenceResult; frameIndex: number }) {
  const [feedbackOpen, setFeedbackOpen] = useState(false)
  const [miningOpen, setMiningOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [jobId, setJobId] = useState<string>()
  const [job, setJob] = useState<JobStatus>()
  const [feedback] = Form.useForm()
  const [mining] = Form.useForm()
  const video = result.kind === 'video' || run.mode === 'video'
  const sourceIndex = (run.sourceNames ?? run.results.map((item) => item.sourceName)).indexOf(result.sourceName)
  useEffect(() => {
    if (!jobId) return
    let stopped = false
    let timer: number | undefined
    const poll = async () => {
      try {
        const current = await api.getJobStatus(jobId)
        if (stopped) return
        setJob(current)
        if (!['completed', 'failed', 'cancelled', 'interrupted'].includes(current.status)) timer = window.setTimeout(poll, 1500)
      } catch (error) { if (!stopped) message.error(error instanceof Error ? error.message : '任务状态加载失败') }
    }
    void poll()
    return () => { stopped = true; if (timer) window.clearTimeout(timer) }
  }, [jobId])
  const submitFeedback = async () => {
    try {
      const values = await feedback.validateFields()
      if (sourceIndex < 0) { message.error('无法确定当前素材来源'); return }
      setBusy(true)
      const response = await api.createHardExample({ inference_run_id: run.id, source_index: sourceIndex,
        ...(video ? { frame_index: values.frame - 1 } : {}), feedback_type: values.feedback_type,
        class_name: values.class_name || undefined, note: values.note || undefined })
      message.success(response.duplicate ? '该难例已在队列中' : '已加入难例队列')
      setFeedbackOpen(false); feedback.resetFields()
    } catch (error) { if (error instanceof Error) message.error(error.message) } finally { setBusy(false) }
  }
  const startMining = async () => {
    try {
      const values = await mining.validateFields()
      if (values.low >= values.high) { message.warning('置信度下限必须小于上限'); return }
      setBusy(true)
      const result = await api.mineHardExamples(run.id, values)
      setJob(undefined); setJobId(result.job_id); setMiningOpen(false); message.success('已提交低置信难例挖掘任务')
    } catch (error) { if (error instanceof Error) message.error(error.message) } finally { setBusy(false) }
  }
  if (run.status !== 'completed') return null
  return <>
    <Button size="small" disabled={result.status === 'failed'} onClick={() => { feedback.setFieldValue('frame', frameIndex + 1); setFeedbackOpen(true) }}>加入难例</Button>
    <Button size="small" onClick={() => setMiningOpen(true)}>挖掘低置信难例</Button>
    {job && <span role="status">{job.message}</span>}
    <Modal title="加入难例" open={feedbackOpen} onCancel={() => setFeedbackOpen(false)} onOk={() => void submitFeedback()} confirmLoading={busy} okText="加入队列" destroyOnHidden>
      <Form form={feedback} layout="vertical" initialValues={{ feedback_type: 'false_positive', frame: 1 }}>
        {video && <Form.Item name="frame" label="视频帧序号（从 1 开始）" rules={[{ required: true }]}><InputNumber min={1} max={result.frameCount ?? undefined} precision={0} /></Form.Item>}
        <Form.Item name="feedback_type" label="问题类型" rules={[{ required: true }]}><Select options={[
          { value: 'false_positive', label: '误检' }, { value: 'false_negative', label: '漏检' },
          { value: 'wrong_class', label: '错类' }, { value: 'other', label: '其他' },
        ]} /></Form.Item>
        <Form.Item name="class_name" label="涉及类别（可选）"><Input maxLength={160} /></Form.Item>
        <Form.Item name="note" label="备注（可选）"><Input.TextArea maxLength={500} showCount /></Form.Item>
      </Form>
    </Modal>
    <Modal title="挖掘低置信难例" open={miningOpen} onCancel={() => setMiningOpen(false)} onOk={() => void startMining()} confirmLoading={busy} okText="开始挖掘" destroyOnHidden>
      <Alert type="info" showIcon message="只扫描已有推理结果，候选需人工确认后才能转入标注。" />
      <Form form={mining} layout="vertical" initialValues={{ low: .15, high: .5, max_items: 50 }}>
        <Form.Item name="low" label="置信度下限" rules={[{ required: true }]}><InputNumber min={0} max={1} step={0.05} /></Form.Item>
        <Form.Item name="high" label="置信度上限（不含）" rules={[{ required: true }]}><InputNumber min={0} max={1} step={0.05} /></Form.Item>
        <Form.Item name="max_items" label="最多候选数" rules={[{ required: true }]}><InputNumber min={1} max={200} precision={0} /></Form.Item>
      </Form>
    </Modal>
  </>
}
