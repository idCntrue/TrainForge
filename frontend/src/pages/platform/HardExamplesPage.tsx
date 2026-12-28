import { formatBeijingDateTime } from '../../time'
import { useCallback, useEffect, useState } from 'react'
import { Alert, Button, Card, Checkbox, Col, Empty, Form, Input, Modal, Pagination, Row, Select, Space, Spin, Tag, Typography, message } from 'antd'
import { api, type HardExample, type HardExampleLineage, type TaskSummary } from '../../api'
import type { WorkflowNavigate } from '../../workflowHandoff'
import { hardExampleSourceSearch } from './hardExampleLinks'

const sources: Record<string, string> = { inference_feedback: '推理反馈', threshold_error: '阈值错例', false_alarm: '误报报警帧', low_confidence: '低置信候选' }
const types: Record<string, string> = { false_positive: '误检', false_negative: '漏检', wrong_class: '错类', low_confidence: '低置信', other: '其他' }
const statuses: Record<string, string> = { pending: '待处理', imported: '已转入', linked: '已关联', ignored: '已忽略' }
const options = (mapping: Record<string, string>) => Object.entries(mapping).map(([value, label]) => ({ value, label }))

export default function HardExamplesPage({ onNavigate }: { onNavigate: WorkflowNavigate }) {
  const [tasks, setTasks] = useState<TaskSummary[]>([])
  const [items, setItems] = useState<HardExample[]>([])
  const [counts, setCounts] = useState<Record<string, number>>({})
  const [filters, setFilters] = useState<Record<string, string>>({})
  const [page, setPage] = useState(1)
  const [total, setTotal] = useState(0)
  const [selected, setSelected] = useState<string[]>([])
  const [loading, setLoading] = useState(true)
  const [revision, setRevision] = useState(0)
  const [importIds, setImportIds] = useState<string[]>([])
  const [ignoreIds, setIgnoreIds] = useState<string[]>([])
  const [ignoreReason, setIgnoreReason] = useState('')
  const [lineage, setLineage] = useState<HardExampleLineage>()
  const [form] = Form.useForm()
  const reload = useCallback(() => { setSelected([]); setRevision((value) => value + 1) }, [])
  useEffect(() => { void api.tasks().then(setTasks).catch((error) => message.error(error.message)) }, [])
  useEffect(() => {
    let active = true
    setLoading(true)
    void Promise.all([
      api.listHardExamples({ ...filters, page, page_size: 12 }),
      ...Object.keys(statuses).map((status) => api.listHardExamples({ status, page_size: 1 })),
      ...Object.keys(sources).map((source_type) => api.listHardExamples({ source_type, page_size: 1 })),
    ]).then(([list, ...summary]) => {
      if (!active) return
      setItems(list.items); setTotal(list.total)
      setCounts(Object.fromEntries([...Object.keys(statuses), ...Object.keys(sources)].map((key, index) => [key, summary[index].total])))
    }).catch((error) => { if (active) message.error(error.message) }).finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [filters, page, revision])
  const setFilter = (key: string, value?: string) => { setPage(1); setSelected([]); setFilters((current) => ({ ...current, [key]: value ?? '' })) }
  const execute = async (action: 'import' | 'ignore' | 'restore', ids: string[], extra: { target_task_id?: string; target_batch_id?: string; reason?: string } = {}) => {
    try {
      const result = await api.bulkHardExamples({ ids, action, ...extra })
      const failures = result.results.filter((item) => !item.ok).map((item) => `${item.id}：${item.error ?? '未知原因'}`)
      message.info(`成功 ${result.succeeded} 条，失败 ${result.failed} 条${failures.length ? `：${failures.join('；')}` : ''}`, 8)
      setImportIds([]); setIgnoreIds([]); setIgnoreReason(''); reload()
    } catch (error) { message.error(error instanceof Error ? error.message : '操作失败') }
  }
  const showLineage = async (item: HardExample) => {
    try { setLineage(await api.hardExampleLineage(item.id)) } catch (error) { message.error(error instanceof Error ? error.message : '来源追踪加载失败') }
  }
  return <main className="hard-examples-page" style={{ minWidth: 0, padding: 16, paddingBottom: 90 }}>
    <h1>难例回流</h1><p>查看模型错例，确认后转入标注；不会自动修改数据集。</p>
    <Space wrap>{Object.entries(statuses).map(([key, label]) => <Tag key={key}>{label} {counts[key] ?? '—'}</Tag>)}{Object.entries(sources).map(([key, label]) => <Tag key={key} color="cyan">{label} {counts[key] ?? '—'}</Tag>)}</Space>
    <Space wrap style={{ display: 'flex', margin: '16px 0' }}>
      <Select allowClear placeholder="任务" style={{ width: 155 }} options={tasks.map((task) => ({ value: task.id, label: task.display_name || task.id }))} onChange={(value) => setFilter('task_id', value)} />
      <Select allowClear placeholder="来源" style={{ width: 145 }} options={options(sources)} onChange={(value) => setFilter('source_type', value)} />
      <Select allowClear placeholder="问题类型" style={{ width: 145 }} options={options(types)} onChange={(value) => setFilter('feedback_type', value)} />
      <Select allowClear placeholder="状态" style={{ width: 130 }} options={options(statuses)} onChange={(value) => setFilter('status', value)} />
      <Input.Search placeholder="类别" style={{ width: 140 }} allowClear onSearch={(value) => setFilter('class_name', value)} />
      <Input.Search placeholder="搜索素材或备注" style={{ width: 180 }} allowClear onSearch={(value) => setFilter('keyword', value)} />
      <Button onClick={reload}>刷新</Button>
    </Space>
    {!!selected.length && <Space wrap style={{ marginBottom: 12 }}><span>已选 {selected.length} 条</span><Button onClick={() => setImportIds(selected)}>转入标注</Button><Button onClick={() => setIgnoreIds(selected)}>忽略</Button><Button onClick={() => void execute('restore', selected)}>恢复</Button><Button onClick={() => setSelected([])}>取消选择</Button></Space>}
    {loading ? <Spin /> : !items.length ? <Empty description="暂无难例" /> : <Row gutter={[12, 12]}>{items.map((item) => <Col xs={24} sm={12} xl={8} key={item.id}>
      <Card size="small" style={{ height: '100%', minWidth: 0 }} title={<Checkbox checked={selected.includes(item.id)} onChange={(event) => setSelected((current) => event.target.checked ? [...current, item.id] : current.filter((id) => id !== item.id))}>{statuses[item.status] ?? item.status}</Checkbox>}>
        <Space align="start" style={{ maxWidth: '100%' }}><img src={api.hardExampleThumbnail(item.id)} alt="难例缩略图" loading="lazy" style={{ width: 96, height: 72, objectFit: 'cover', borderRadius: 8 }} /><div style={{ minWidth: 0, overflowWrap: 'anywhere' }}><strong>{sources[item.source_type] ?? item.source_type}</strong><p>{item.source_summary}</p><Tag>{types[item.feedback_type] ?? item.feedback_type}</Tag>{item.class_name && <Tag>{item.class_name}</Tag>}</div></Space>
        {item.note && <p>{item.note}</p>}<p>任务：{tasks.find((task) => task.id === item.task_id)?.display_name || item.task_id || '未指定'} · {formatBeijingDateTime(item.created_at)}</p>
        {Boolean(item.source_ref.inference_run_id || item.source_ref.evaluation_id) && <p>来源记录：{String(item.source_ref.inference_run_id || item.source_ref.evaluation_id)}</p>}
        <Space wrap>{item.status === 'pending' && <><Button size="small" onClick={() => setImportIds([item.id])}>转入标注</Button><Button size="small" onClick={() => setIgnoreIds([item.id])}>忽略</Button></>}{item.status === 'ignored' && <Button size="small" onClick={() => void execute('restore', [item.id])}>恢复</Button>}{item.target_batch_id && <Button size="small" onClick={() => void showLineage(item)}>来源追踪</Button>}{Boolean(item.source_ref.inference_run_id) && <Button size="small" onClick={() => onNavigate('inference', { search: hardExampleSourceSearch('inference', String(item.source_ref.inference_run_id)) })}>打开推理页</Button>}{Boolean(item.source_ref.evaluation_id) && <Button size="small" onClick={() => onNavigate('evaluation', { search: hardExampleSourceSearch('evaluation', String(item.source_ref.evaluation_id)) })}>打开评估页</Button>}</Space>
      </Card>
    </Col>)}</Row>}
    <Pagination style={{ marginTop: 16 }} current={page} pageSize={12} total={total} showSizeChanger={false} onChange={(value) => { setPage(value); setSelected([]) }} />
    <Modal title={`转入标注（${importIds.length} 条）`} open={!!importIds.length} onCancel={() => setImportIds([])} onOk={() => { void form.validateFields().then((values) => execute('import', importIds, values)) }} okText="转入标注" destroyOnHidden>
      <p>留空批次将新建难例批次；已有平台帧优先直接关联。</p><Form form={form} layout="vertical"><Form.Item name="target_task_id" label="目标任务（不选则沿用来源任务）"><Select allowClear options={tasks.map((task) => ({ value: task.id, label: task.display_name || task.id }))} /></Form.Item><Form.Item name="target_batch_id" label="已有批次 ID（可选）"><Input /></Form.Item></Form>
    </Modal>
    <Modal title={`忽略难例（${ignoreIds.length} 条）`} open={!!ignoreIds.length} onCancel={() => setIgnoreIds([])} onOk={() => void execute('ignore', ignoreIds, { reason: ignoreReason || undefined })} okText="忽略"><Input.TextArea value={ignoreReason} onChange={(event) => setIgnoreReason(event.target.value)} maxLength={500} placeholder="忽略原因（可选）" /></Modal>
    <Modal title="难例来源追踪" open={!!lineage} onCancel={() => setLineage(undefined)} footer={null} width={760}><p>批次：{lineage?.target_batch_id ?? '—'} · 帧数：{lineage?.frame_ids.length ?? 0}</p><p>来源模型：{lineage?.source_model_version_id || lineage?.source_imported_model_id || '未知'} · 基线训练：{lineage?.baseline_training_run_id || '未知'}</p>{lineage?.reason && <Alert type="info" showIcon message={lineage.reason} />}{lineage?.dataset_releases.map((release) => <Card size="small" key={release.id} title={`数据集 ${release.version} · ${release.id}`}><p>关联 {release.frames.length} 帧</p>{release.training_runs.map((run) => <div key={run.id}><Typography.Text strong>{run.name} · {run.status}</Typography.Text><p>{run.comparison.reason}</p>{run.comparison.comparable && <pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{JSON.stringify({ 基线: run.comparison.baseline, 新训练: run.comparison.new, 差值: run.comparison.difference }, null, 2)}</pre>}</div>)}</Card>)}</Modal>
  </main>
}
