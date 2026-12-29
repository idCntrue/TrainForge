import { formatBeijingDateTime } from '../../time'
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Alert,
  Button,
  Drawer,
  Dropdown,
  Empty,
  Form,
  Input,
  Modal,
  Progress,
  Select,
  Skeleton,
  Space,
  Table,
  Tag,
  Tooltip,
  message,
} from 'antd'
import type { ColumnsType } from 'antd/es/table'
import {
  ArrowRight,
  Boxes,
  Database,
  FlaskConical,
  Images,
  MoreHorizontal,
  Pencil,
  Plus,
  RefreshCw,
  ScanSearch,
  Search,
  Trash2,
} from 'lucide-react'

import { api } from '../../api'
import type { TaskClassExample, TaskOverview, TaskUsage } from '../../api'
import { ClassExampleEditor } from './ClassExampleEditor'
import { ClassExampleOverlay } from './ClassExampleOverlay'
import { MAX_CLASS_EXAMPLES } from './classExamplePresentation'
import { MobileRecordCard } from '../../components/mobile/MobileRecordCard'
import { PageHeader } from '../../components/platform/PageHeader'
import { statusLabel } from '../../components/platform/statusPresentation'
import { useMobileViewport } from '../../responsive/useMobileViewport'
import { taskDisplayNameRows, addAppendClassRow, removeAppendClassRow, validateAppendClasses, buildTaskUpdatePayload, appendClassNotice, appendDatasetNotice, appendModelNotice } from './taskDisplayNames'
import type { AppendedClass } from './taskDisplayNames'
import type { TaskDisplayNameRow } from './taskDisplayNames'
import { annotationHandoffSearch, trainingHandoffSearch } from '../../workflowHandoff'
import type { WorkflowNavigate } from '../../workflowHandoff'
import {
  buildClassPayload,
  classContractRows,
  classContractText,
  deleteImpactText,
  filterTasks,
  formatRelativeTime,
  sortTasks,
  taskAnnotationProgress,
  taskNextStep,
  taskTotals,
  taskTypeLabel,
  validateClassDraft,
} from './tasksPresentation'
import type { ClassDraftRow, TaskSortKey, TaskTypeFilter } from './tasksPresentation'

const typeFilterOptions = [
  { value: 'all', label: '全部类型' },
  { value: 'detect', label: '目标检测' },
  { value: 'segment', label: '实例分割' },
]

const sortOptions = [
  { value: 'activity', label: '按最近活动' },
  { value: 'name', label: '按名称' },
  { value: 'images', label: '按图片数量' },
  { value: 'models', label: '按模型数量' },
]

function MetricTile({ icon, tone, label, value, detail }: {
  icon: React.ReactNode
  tone: 'green' | 'blue' | 'amber' | 'teal'
  label: string
  value: React.ReactNode
  detail: React.ReactNode
}) {
  return (
    <div className="platform-metric task-metric">
      <span className={`platform-metric-icon ${tone}`}>{icon}</span>
      <div>
        <span>{label}</span>
        <strong>{value}</strong>
        <small>{detail}</small>
      </div>
    </div>
  )
}

function AnnotationCell({ usage }: { usage: TaskUsage }) {
  const progress = taskAnnotationProgress(usage)
  if (!progress.total) return <span className="task-muted">还没有图片</span>
  return (
    <div className="task-progress">
      <Progress percent={progress.percent} showInfo={false} size="small" strokeColor="#2f7a5a" />
      <div className="task-progress-caption">
        <span>{progress.done}/{progress.total} 已标注</span>
        {progress.pending > 0 ? <small>待标注 {progress.pending}</small> : <small>全部处理完</small>}
      </div>
    </div>
  )
}

function AssetCounts({ usage }: { usage: TaskUsage }) {
  return (
    <div className="task-asset-counts">
      <span><Database size={13} />数据集 {usage.dataset_releases}</span>
      <span><FlaskConical size={13} />训练 {usage.training_runs}</span>
      <span><Boxes size={13} />模型 {usage.models}</span>
      <span><ScanSearch size={13} />推理 {usage.inference_runs}</span>
    </div>
  )
}

export default function TasksPage({ onNavigate, refreshDashboard }: {
  onNavigate: WorkflowNavigate
  refreshDashboard: () => void
}) {
  const isMobile = useMobileViewport()
  const [rows, setRows] = useState<TaskOverview[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [query, setQuery] = useState('')
  const [taskType, setTaskType] = useState<TaskTypeFilter>('all')
  const [sort, setSort] = useState<TaskSortKey>('activity')
  const [drawerId, setDrawerId] = useState<string>()
  const [createOpen, setCreateOpen] = useState(false)
  const [editingTask, setEditingTask] = useState<TaskOverview>()
  const [editError, setEditError] = useState('')
  const [taskExamples, setTaskExamples] = useState<TaskClassExample[]>([])
  const [examplesLoading, setExamplesLoading] = useState(false)
  const [exampleEditor, setExampleEditor] = useState<{ classKey: string; existing?: TaskClassExample } | null>(null)
  const [appendRows, setAppendRows] = useState<AppendedClass[]>([])
  const [submitting, setSubmitting] = useState(false)
  const [deleteTarget, setDeleteTarget] = useState<{ task: TaskOverview; cascade: boolean }>()
  const [deleteConfirm, setDeleteConfirm] = useState('')
  const [createForm] = Form.useForm()
  const [editForm] = Form.useForm<{ display_name?: string; task_type: 'detect' | 'segment'; rows: TaskDisplayNameRow[] }>()
  const draftRows = Form.useWatch('class_rows', createForm) as ClassDraftRow[] | undefined

  const load = useCallback(async () => {
    setLoading(true)
    try {
      setRows(await api.taskOverviews())
      setError('')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '无法读取任务列表')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { void load() }, [load])

  const visible = useMemo(
    () => sortTasks(filterTasks(rows, { query, taskType }), sort),
    [rows, query, taskType, sort],
  )
  const totals = useMemo(() => taskTotals(rows), [rows])
  const drawerTask = rows.find((task) => task.id === drawerId)
  const detectCount = rows.filter((task) => task.task_type === 'detect').length

  const reloadAll = async () => {
    await load()
    refreshDashboard()
  }

  const resetCreateForm = () => {
    createForm.resetFields()
    createForm.setFieldsValue({ task_type: 'detect', class_rows: [{ name: '', display_name: '' }] })
  }
  const openCreate = () => {
    resetCreateForm()
    setCreateOpen(true)
  }
  const closeCreate = () => {
    setCreateOpen(false)
    resetCreateForm()
  }

  const createTask = async () => {
    try {
      const values = await createForm.validateFields()
      const draft = (values.class_rows ?? []) as ClassDraftRow[]
      const issue = validateClassDraft(draft)
      if (issue) {
        message.error(issue)
        return
      }
      const { classes, classDisplayNames } = buildClassPayload(draft)
      setSubmitting(true)
      const created = await api.createTask({
        id: values.id,
        display_name: values.display_name?.trim() || undefined,
        task_type: values.task_type,
        classes,
        class_display_names: classDisplayNames,
      })
      closeCreate()
      await reloadAll()
      setDrawerId(created.id)
      message.success('任务创建成功，可以开始导入图片或视频')
    } catch (error) {
      if (error instanceof Error) message.error(error.message)
    } finally {
      setSubmitting(false)
    }
  }

  const openEdit = (task: TaskOverview) => {
    setEditingTask(task)
    setEditError('')
    setAppendRows([])
    setTaskExamples([])
    setExampleEditor(null)
    editForm.setFieldsValue({
      display_name: task.display_name ?? '',
      task_type: task.task_type,
      rows: taskDisplayNameRows(task.classes, task.class_display_names),
    })
    void reloadExamples(task.id)
  }

  const reloadExamples = async (taskId: string) => {
    setExamplesLoading(true)
    try {
      setTaskExamples(await api.listTaskClassExamples(taskId))
    } catch {
      setTaskExamples([])
    } finally {
      setExamplesLoading(false)
    }
  }

  const deleteClassExample = (taskId: string, example: TaskClassExample) => {
    Modal.confirm({
      title: '删除这张示例图？',
      content: '示例图和手工画的轮廓会一起删除，不影响任务类别和已有标注。',
      okText: '删除',
      okButtonProps: { danger: true },
      onOk: async () => {
        try {
          await api.deleteTaskClassExample(taskId, example.id)
          await reloadExamples(taskId)
          message.success('示例图已删除')
        } catch (error) {
          message.error(error instanceof Error ? error.message : '删除示例图失败')
          throw error
        }
      },
    })
  }

  const saveEdit = async () => {
    if (!editingTask) return
    try {
      const values = await editForm.validateFields()
      const issue = validateAppendClasses(appendRows, editingTask.classes)
      if (issue) {
        message.error(issue)
        return
      }
      setSubmitting(true)
      setEditError('')
      await api.updateTask(editingTask.id, buildTaskUpdatePayload(values.rows, values.display_name ?? '', appendRows, editingTask.task_type, values.task_type))
      setEditingTask(undefined)
      await reloadAll()
      message.success('任务信息已更新，其他页面会立即使用新的名称')
    } catch (error) {
      if (error instanceof Error) { setEditError(error.message); message.error(error.message) }
    } finally {
      setSubmitting(false)
    }
  }

  const askDelete = (task: TaskOverview, cascade: boolean) => {
    setDeleteConfirm('')
    setDeleteTarget({ task, cascade })
  }

  const confirmDelete = async () => {
    if (!deleteTarget) return
    setSubmitting(true)
    try {
      await api.deleteTask(deleteTarget.task.id, true, deleteTarget.cascade)
      if (drawerId === deleteTarget.task.id) setDrawerId(undefined)
      setDeleteTarget(undefined)
      await reloadAll()
      message.success(deleteTarget.cascade ? '任务及全部下游数据已删除' : '任务已删除')
    } catch (error) {
      message.error(error instanceof Error ? error.message : '删除任务失败')
    } finally {
      setSubmitting(false)
    }
  }

  const goAnnotate = (taskId: string) => onNavigate('annotation', { search: annotationHandoffSearch(taskId) })
  const goNextStep = (task: TaskOverview) => {
    const step = taskNextStep(task)
    onNavigate(step.view as Parameters<WorkflowNavigate>[0], step.search ? { search: step.search } : undefined)
  }

  const columns: ColumnsType<TaskOverview> = [
    {
      title: '任务',
      dataIndex: 'id',
      width: 234,
      render: (_, task) => <div className="task-row-identity">
        <div className="task-row-title">
          <strong>{task.display_name || task.id}</strong>
          <Tag color={task.task_type === 'detect' ? 'blue' : 'purple'}>{taskTypeLabel(task.task_type)}</Tag>
        </div>
        {task.display_name ? <code className="task-row-id">{task.id}</code> : null}
        {task.usage.active_training_runs > 0
          ? <span className="task-live-flag"><span className="task-live-dot" />{task.usage.active_training_runs} 次训练进行中</span>
          : null}
      </div>,
    },
    { title: '标注进度', width: 190, render: (_, task) => <AnnotationCell usage={task.usage} /> },
    {
      title: '类别契约',
      width: 230,
      render: (_, task) => <div className="tag-list task-class-chips">
        {task.classes.slice(0, 3).map((className) => (
          <Tag key={className}>{task.class_display_names[className] || className}</Tag>
        ))}
        {task.classes.length > 3 ? <Tag>+{task.classes.length - 3}</Tag> : null}
      </div>,
    },
    { title: '关联资产', width: 176, render: (_, task) => <AssetCounts usage={task.usage} /> },
    {
      title: '最近活动',
      width: 116,
      render: (_, task) => <Tooltip title={task.usage.last_activity_at ? formatBeijingDateTime(task.usage.last_activity_at) : ''}>
        <span className="task-activity">{formatRelativeTime(task.usage.last_activity_at)}</span>
      </Tooltip>,
    },
    {
      title: '下一步',
      width: 178,
      render: (_, task) => {
        const step = taskNextStep(task)
        return <Button type="link" size="small" className="task-next-step" onClick={(event) => {
          event.stopPropagation()
          goNextStep(task)
        }}>{step.label}<ArrowRight size={13} /></Button>
      },
    },
    {
      title: '操作',
      width: 132,
      fixed: 'right',
      render: (_, task) => <div className="task-row-actions" onClick={(event) => event.stopPropagation()}>
        <Button size="small" onClick={() => setDrawerId(task.id)}>详情</Button>
        <Dropdown
          trigger={['click']}
          menu={{
            items: [
              { key: 'annotate', label: '进入标注' },
              { key: 'edit', label: '编辑任务信息（名称/类别/示例图）' },
              { type: 'divider' },
              { key: 'delete', label: '安全删除任务', danger: true },
              { key: 'cascade', label: '级联删除全部数据', danger: true },
            ],
            onClick: ({ key }) => {
              if (key === 'annotate') goAnnotate(task.id)
              else if (key === 'edit') openEdit(task)
              else askDelete(task, key === 'cascade')
            },
          }}
        >
          <Button size="small" icon={<MoreHorizontal size={15} />} aria-label={`更多 ${task.id} 操作`} />
        </Dropdown>
      </div>,
    },
  ]

  return (
    <div className="stack task-console">
      <PageHeader
        title="任务管理"
        description="每个任务定义稳定的类别契约；图片、数据集、训练、模型和推理都按任务归档。"
        actions={<Space>
          <Button icon={<RefreshCw size={15} />} loading={loading} onClick={() => void load()}>刷新</Button>
          <Button type="primary" icon={<Plus size={16} />} onClick={openCreate}>新建任务</Button>
        </Space>}
      />

      {error ? <Alert type="error" showIcon message="读取任务列表失败" description={error} action={<Button size="small" onClick={() => void load()}>重试</Button>} /> : null}

      <section className="platform-metric-grid">
        <MetricTile icon={<Boxes size={19} />} tone="green" label="任务契约" value={loading ? '—' : totals.tasks} detail={`目标检测 ${detectCount} · 实例分割 ${totals.tasks - detectCount}`} />
        <MetricTile icon={<Images size={19} />} tone="blue" label="标注图片" value={loading ? '—' : totals.images} detail={`已审核 ${totals.reviewed} 张`} />
        <MetricTile icon={<Database size={19} />} tone="teal" label="数据集版本" value={loading ? '—' : totals.releases} detail="不可变发布版本" />
        <MetricTile icon={<FlaskConical size={19} />} tone="amber" label="已发布模型" value={loading ? '—' : totals.publishedModels} detail={totals.activeTraining > 0 ? `另有 ${totals.activeTraining} 次训练进行中` : '当前没有进行中的训练'} />
      </section>

      <section className="platform-panel task-list-panel">
        <div className="platform-panel-heading task-list-heading">
          <div>
            <h3>任务列表</h3>
            <p>点击任意一行查看类别契约、数据资产和下一步动作。</p>
          </div>
          <div className="platform-filterbar">
            <Input
              allowClear
              prefix={<Search size={15} />}
              placeholder="搜索任务名称、标识或类别"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              style={{ width: 236 }}
            />
            <Select value={taskType} onChange={(value) => setTaskType(value)} options={typeFilterOptions} />
            <Select value={sort} onChange={(value) => setSort(value)} options={sortOptions} />
          </div>
        </div>

        {loading && !rows.length ? <Skeleton active paragraph={{ rows: 6 }} /> : null}

        {!loading && !rows.length ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="还没有任务，先创建一个检测或分割任务">
          <Button type="primary" icon={<Plus size={16} />} onClick={openCreate}>新建任务</Button>
        </Empty> : null}

        {rows.length && isMobile ? <div className="mobile-record-list">
          {visible.map((task) => {
            const progress = taskAnnotationProgress(task.usage)
            const step = taskNextStep(task)
            return <MobileRecordCard
              key={task.id}
              title={task.display_name || task.id}
              subtitle={<>{taskTypeLabel(task.task_type)} · {task.id}</>}
              status={task.usage.active_training_runs > 0 ? <Tag color="processing">训练中</Tag> : <Tag color={task.task_type === 'detect' ? 'blue' : 'purple'}>{task.classes.length} 类</Tag>}
              progress={progress.total ? <Progress percent={progress.percent} showInfo={false} size="small" strokeColor="#2f7a5a" /> : undefined}
              metadata={[['图片', progress.total], ['已标注', progress.done]]}
              metric={step.label}
              onClick={() => setDrawerId(task.id)}
              actions={<Button size="small" onClick={() => goAnnotate(task.id)}>进入标注</Button>}
            />
          })}
          {!visible.length ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="没有匹配的任务" /> : null}
        </div> : null}

        {rows.length && !isMobile ? <Table
          rowKey="id"
          size="middle"
          loading={loading}
          columns={columns}
          dataSource={visible}
          scroll={{ x: 1240 }}
          pagination={visible.length > 12 ? { pageSize: 12, showSizeChanger: false } : false}
          onRow={(task) => ({ onClick: () => setDrawerId(task.id) })}
          rowClassName="task-row"
          locale={{ emptyText: <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="没有匹配的任务" /> }}
        /> : null}
      </section>

      <Drawer
        className="task-detail-drawer"
        width={isMobile ? '100%' : 'min(620px, calc(100vw - 32px))'}
        open={Boolean(drawerTask)}
        onClose={() => setDrawerId(undefined)}
        title={drawerTask ? <div className="task-detail-title">
          <div><strong>{drawerTask.display_name || drawerTask.id}</strong><code>{drawerTask.id}</code></div>
          <Tag color={drawerTask.task_type === 'detect' ? 'blue' : 'purple'}>{taskTypeLabel(drawerTask.task_type)}</Tag>
        </div> : ''}
        extra={drawerTask ? <Space>
          <Button icon={<Pencil size={14} />} onClick={() => openEdit(drawerTask)}>编辑</Button>
          <Button type="primary" onClick={() => goAnnotate(drawerTask.id)}>进入标注</Button>
        </Space> : null}
      >
        {drawerTask ? <TaskDetail task={drawerTask} onNavigate={onNavigate} onEdit={() => openEdit(drawerTask)} onDelete={(cascade) => askDelete(drawerTask, cascade)} /> : null}
      </Drawer>

      <Modal
        title="新建 YOLO 任务"
        open={createOpen}
        okText="创建任务"
        cancelText="取消"
        confirmLoading={submitting}
        onOk={() => void createTask()}
        onCancel={closeCreate}
        afterClose={resetCreateForm}
        destroyOnHidden
        width={620}
      >
        <Alert type="info" showIcon message="类别顺序决定 YOLO 标签里的 class id，任务投入使用后要保持稳定。" style={{ marginBottom: 16 }} />
        <Form form={createForm} layout="vertical" initialValues={{ task_type: 'detect', class_rows: [{ name: '', display_name: '' }] }}>
          <Form.Item name="display_name" label="任务名称" extra="给人看的名称，会显示在所有页面；留空则显示系统标识。" rules={[{ max: 200, message: '任务名称不能超过 200 个字符' }]}>
            <Input allowClear maxLength={200} placeholder="例如：表面缺陷检测" />
          </Form.Item>
          <Form.Item name="id" label="任务系统标识" extra="数据目录、接口和训练记录都使用它，创建后不可修改。" rules={[{ required: true, message: '请输入任务系统标识' }, { pattern: /^[a-z0-9]+(?:-[a-z0-9]+)*$/, message: '请使用小写字母、数字和连字符，例如 surface-defects' }]}>
            <Input placeholder="surface-defects" />
          </Form.Item>
          <Form.Item name="task_type" label="任务类型" rules={[{ required: true }]}>
            <Select options={[{ value: 'detect', label: '目标检测（矩形框 / yolo-detect）' }, { value: 'segment', label: '实例分割（多边形 / yolo-seg）' }]} />
          </Form.Item>
          <Form.Item label="标注类别" extra="class id 按行顺序从 0 开始；英文标识用于训练，中文名称用于界面识别。" required>
            <Form.List name="class_rows">
              {(fields, { add, remove }) => <Space direction="vertical" style={{ width: '100%' }}>
                {fields.map((field, index) => <Space.Compact block key={field.key}>
                  <Form.Item noStyle name={[field.name, 'name']} rules={[{ required: true, message: '请输入英文标识' }, { pattern: /^[A-Za-z0-9_-]+$/, message: '仅支持字母、数字、_ 和 -' }]}>
                    <Input addonBefore={`ID ${index}`} placeholder="scratch" />
                  </Form.Item>
                  <Form.Item noStyle name={[field.name, 'display_name']}>
                    <Input placeholder="中文显示名，例如：划痕" />
                  </Form.Item>
                  <Button danger icon={<Trash2 size={15} />} aria-label={`删除类别 ${index}`} disabled={fields.length === 1} onClick={() => remove(field.name)} />
                </Space.Compact>)}
                <Button type="dashed" icon={<Plus size={15} />} onClick={() => add({ name: '', display_name: '' })}>添加类别</Button>
              </Space>}
            </Form.List>
          </Form.Item>
          <div className="task-class-preview">
            <span>class id 预览</span>
            <div>
              {(draftRows ?? []).map((row, index) => <code key={index}>{index}: {row?.name?.trim() || '—'}</code>)}
            </div>
          </div>
        </Form>
      </Modal>

      <Modal
        title={`编辑任务信息 · ${editingTask?.id ?? ''}`}
        open={Boolean(editingTask)}
        okText="保存"
        cancelText="取消"
        confirmLoading={submitting}
        onOk={() => void saveEdit()}
        onCancel={() => { setEditingTask(undefined); setExampleEditor(null) }}
        destroyOnHidden
        width={680}
      >
        <Alert type="info" showIcon message="任务名称只影响界面显示；系统标识、Class ID、英文类别和顺序已锁定，不会影响已有标注与训练记录。" style={{ marginBottom: 16 }} />
        <Form form={editForm} layout="vertical">
          {editError && <Alert type="error" showIcon message={editError} style={{ marginBottom: 16 }} />}
          <Form.Item name="display_name" label="任务名称" extra="给人看的名称，例如「表面缺陷检测」。留空则显示系统标识。" rules={[{ max: 200, message: '任务名称不能超过 200 个字符' }]}>
            <Input allowClear placeholder={editingTask?.id} />
          </Form.Item>
          <Form.Item name="task_type" label="任务类型" extra="仅在没有标注形状、类别示例图、数据集版本、训练和模型时才能切换；已有标注导出记录也不能切换。" rules={[{ required: true }]}>
            <Select options={[{ value: 'detect', label: '检测（画矩形）' }, { value: 'segment', label: '分割（画多边形）' }]} />
          </Form.Item>
          <Form.List name="rows">{(fields) => <Space direction="vertical" style={{ width: '100%' }}>
            {fields.map((field, index) => {
              const meta = editingTask ? classContractRows(editingTask)[index] : undefined
              const classKey = meta?.className ?? ''
              const classExamples = taskExamples.filter((example) => example.class_key === classKey)
              const classLabel = editingTask?.class_display_names[classKey] || classKey
              return <div className="task-class-edit-block" key={field.key}>
                <div className="task-class-edit-row">
                  <div>
                    <strong>ID {meta?.classId ?? index}</strong>
                    <code>{classKey}</code>
                    <small>{meta?.instances ?? 0} 个标注实例</small>
                  </div>
                  <Form.Item name={[field.name, 'classId']} hidden><Input /></Form.Item>
                  <Form.Item name={[field.name, 'className']} hidden><Input /></Form.Item>
                  <Form.Item name={[field.name, 'displayName']} label="中文显示名称" style={{ margin: 0 }}>
                    <Input allowClear placeholder="例如：电梯编号标签" />
                  </Form.Item>
                </div>
                {editingTask && classKey ? <div className="task-class-example-manager">
                  <div className="task-class-example-head">
                    <span>示例图 <b>{classExamples.length}/{MAX_CLASS_EXAMPLES}</b></span>
                    <Tooltip title={classExamples.length >= MAX_CLASS_EXAMPLES ? `每个类别最多 ${MAX_CLASS_EXAMPLES} 张示例图` : ''}>
                      <Button
                        size="small"
                        icon={<Plus size={13} />}
                        loading={examplesLoading}
                        disabled={classExamples.length >= MAX_CLASS_EXAMPLES}
                        onClick={() => setExampleEditor({ classKey })}
                      >添加示例图</Button>
                    </Tooltip>
                  </div>
                  {classExamples.length
                    ? <div className="task-class-example-grid">
                      {classExamples.map((example) => <div className="task-class-example-item" key={example.id}>
                        <button type="button" className="task-class-example-thumb" onClick={() => setExampleEditor({ classKey, existing: example })} aria-label="编辑示例图">
                          <img loading="lazy" src={api.getTaskClassExampleThumbnailUrl(example.id)} alt={example.caption ?? `${classLabel} 示例`} />
                          <ClassExampleOverlay shapes={example.shapes} color="#e5484d" />
                        </button>
                        <div className="task-class-example-meta">
                          <span title={example.caption ?? ''}>{example.caption || '未填写说明'}</span>
                          <Space size={2}>
                            <Button size="small" type="text" icon={<Pencil size={13} />} onClick={() => setExampleEditor({ classKey, existing: example })}>编辑</Button>
                            <Button size="small" type="text" danger icon={<Trash2 size={13} />} onClick={() => deleteClassExample(editingTask.id, example)}>删除</Button>
                          </Space>
                        </div>
                      </div>)}
                    </div>
                    : <p className="task-class-example-empty">还没有示例图。添加后会在标注页显示给标注员参考。</p>}
                </div> : null}
              </div>
            })}
          </Space>}</Form.List>
          <section className="task-append-classes">
            <h3>追加新类别</h3>
            <p>{appendClassNotice}</p>
            <Alert type="warning" showIcon message={appendDatasetNotice} description={appendModelNotice} />
            {appendRows.map((row, index) => <div className="task-append-row" key={index}>
              <label>英文标识（必填）
                <Input value={row.name} placeholder="例如：scratch" aria-label={`新类别 ${index + 1} 英文标识`} onChange={(event) => setAppendRows((rows) => rows.map((item, i) => i === index ? { ...item, name: event.target.value } : item))} />
              </label>
              <label>中文显示名称（可选）
                <Input value={row.display_name} placeholder="例如：划痕" aria-label={`新类别 ${index + 1} 中文显示名称`} onChange={(event) => setAppendRows((rows) => rows.map((item, i) => i === index ? { ...item, display_name: event.target.value } : item))} />
              </label>
              <Button danger icon={<Trash2 size={15} />} aria-label={`删除新类别 ${index + 1}`} onClick={() => setAppendRows((rows) => removeAppendClassRow(rows, index))} />
            </div>)}
            <Button type="dashed" icon={<Plus size={15} />} onClick={() => setAppendRows(addAppendClassRow)}>添加新类别</Button>
          </section>
        </Form>
      </Modal>

      {editingTask && exampleEditor ? <ClassExampleEditor
        open
        taskId={editingTask.id}
        taskType={editingTask.task_type}
        classKey={exampleEditor.classKey}
        classLabel={editingTask.class_display_names[exampleEditor.classKey] || exampleEditor.classKey}
        existing={exampleEditor.existing}
        onCancel={() => setExampleEditor(null)}
        onSaved={() => { setExampleEditor(null); void reloadExamples(editingTask.id) }}
      /> : null}

      <Modal
        title={deleteTarget?.cascade ? `级联删除任务「${deleteTarget.task.display_name || deleteTarget.task.id}」` : `删除任务「${deleteTarget?.task.display_name || deleteTarget?.task.id || ''}」`}
        open={Boolean(deleteTarget)}
        okText={deleteTarget?.cascade ? '确认级联删除' : '确认删除'}
        cancelText="取消"
        okButtonProps={{
          danger: true,
          disabled: Boolean(deleteTarget?.cascade && deleteConfirm.trim() !== deleteTarget.task.id),
          loading: submitting,
        }}
        onOk={() => void confirmDelete()}
        onCancel={() => setDeleteTarget(undefined)}
      >
        <Alert
          type={deleteTarget?.cascade ? 'error' : 'warning'}
          showIcon
          message={deleteTarget?.cascade ? '将永久删除该任务和它的全部下游数据' : '仅删除任务记录'}
          description={deleteTarget ? deleteTarget.cascade
            ? `${deleteImpactText(deleteTarget.task.usage)}图片、视频、标注、数据集、训练、模型、推理记录和托管产物都会被移除，无法恢复。`
            : `${deleteImpactText(deleteTarget.task.usage)}存在任何下游数据时系统会拒绝删除，可用级联删除。` : ''}
        />
        {deleteTarget?.cascade ? <div className="task-delete-confirm">
          <label htmlFor="task-delete-confirm-input">输入任务标识 <code>{deleteTarget.task.id}</code> 以确认</label>
          <Input id="task-delete-confirm-input" autoComplete="off" value={deleteConfirm} onChange={(event) => setDeleteConfirm(event.target.value)} placeholder={deleteTarget.task.id} />
        </div> : null}
      </Modal>
    </div>
  )
}

function TaskDetail({ task, onNavigate, onEdit, onDelete }: {
  task: TaskOverview
  onNavigate: WorkflowNavigate
  onEdit: () => void
  onDelete: (cascade: boolean) => void
}) {
  const usage = task.usage
  const progress = taskAnnotationProgress(usage)
  const classRows = classContractRows(task)
  const step = taskNextStep(task)
  const latestPublished = usage.recent_releases.find((release) => release.status === 'published')

  return <div className="task-detail">
    <div className="task-detail-summary">
      <div><span>图片</span><strong>{usage.image_total}</strong><small>待标注 {usage.image_pending}</small></div>
      <div><span>已标注</span><strong>{progress.done}</strong><small>已审核 {usage.image_reviewed}</small></div>
      <div><span>数据集</span><strong>{usage.dataset_releases}</strong><small>最近 {formatRelativeTime(usage.latest_release_at)}</small></div>
      <div><span>训练</span><strong>{usage.training_runs}</strong><small>{usage.active_training_runs ? `${usage.active_training_runs} 个进行中` : '无进行中'}</small></div>
      <div><span>模型</span><strong>{usage.models}</strong><small>已发布 {usage.published_models}</small></div>
      <div><span>推理</span><strong>{usage.inference_runs}</strong><small>最近 {formatRelativeTime(usage.latest_inference_at)}</small></div>
    </div>

    <div className="task-detail-next">
      <div>
        <span>下一步</span>
        <strong>{step.label}</strong>
        <small>{step.hint}</small>
      </div>
      <Button type="primary" onClick={() => onNavigate(step.view as Parameters<WorkflowNavigate>[0], step.search ? { search: step.search } : undefined)}>{step.label}<ArrowRight size={14} /></Button>
    </div>

    <section className="task-detail-section">
      <h4>标注进度</h4>
      {progress.total ? <>
        <Progress percent={progress.percent} strokeColor="#2f7a5a" />
        <div className="task-detail-progress-legend">
          <span><i className="legend-done" />已标注/已审核 {progress.done}</span>
          <span><i className="legend-pending" />待标注 {progress.pending}</span>
          <span>共 {progress.total} 张</span>
        </div>
      </> : <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="还没有标注图片，先导入视频或图片并抽帧" />}
    </section>

    <section className="task-detail-section">
      <h4>类别契约 <small>实例数来自未拒绝的标注形状</small><Button
        size="small"
        type="link"
        className="task-copy-contract"
        onClick={() => {
          void navigator.clipboard.writeText(classContractText(task)).then(
            () => message.success('类别契约已复制，可直接贴进 data.yaml'),
            () => message.error('浏览器不允许写剪贴板'),
          )
        }}
      >复制 YAML</Button></h4>
      <Table
        size="small"
        rowKey="classId"
        pagination={false}
        dataSource={classRows}
        columns={[
          { title: 'Class ID', dataIndex: 'classId', width: 84 },
          { title: '英文标识', dataIndex: 'className', width: 150, render: (value: string) => <code>{value}</code> },
          { title: '中文名称', dataIndex: 'displayName', render: (value: string) => value || <span className="task-muted">未设置</span> },
          { title: '实例数', dataIndex: 'instances', width: 84, align: 'right' as const },
        ]}
      />
    </section>

    <section className="task-detail-section">
      <h4>数据资产</h4>
      <div className="task-detail-kv">
        <div><span>视频批次</span><strong>{usage.collections}</strong></div>
        <div><span>视频文件</span><strong>{usage.video_assets}</strong></div>
        <div><span>视频占用</span><strong>{formatBytes(usage.video_bytes)}</strong></div>
        <div><span>创建时间</span><strong>{formatBeijingDateTime(task.created_at, 'YYYY-MM-DD')}</strong></div>
      </div>
      <h5>最近的数据集版本</h5>
      {usage.recent_releases.length ? <div className="task-release-list">
        {usage.recent_releases.map((release) => <div className="task-release-row" key={release.id}>
          <div>
            <strong>{release.display_name || release.id} <span>v{release.version}</span></strong>
            <small>{formatRelativeTime(release.created_at)} · {statusLabel(release.status)}</small>
          </div>
          {release.status === 'published'
            ? <Button size="small" onClick={() => onNavigate('training', { search: trainingHandoffSearch(release.id) })}>用它训练</Button>
            : <Tag color="orange">{statusLabel(release.status)}</Tag>}
        </div>)}
      </div> : <p className="task-muted">还没有数据集版本。完成标注后在原生标注页导出发布。</p>}
    </section>

    <section className="task-detail-section">
      <h4>训练与模型</h4>
      <div className="task-detail-links">
        <Button onClick={() => onNavigate('training')}>打开训练运行</Button>
        <Button onClick={() => onNavigate('models')}>打开模型中心</Button>
        <Button onClick={() => onNavigate('inference')}>打开推理工作台</Button>
        {latestPublished ? <Button onClick={() => onNavigate('training', { search: trainingHandoffSearch(latestPublished.id) })}>用最新发布版本再训一次</Button> : null}
      </div>
    </section>

    <section className="task-detail-section task-detail-danger">
      <h4>任务维护</h4>
      <div className="task-detail-links">
        <Button icon={<Pencil size={14} />} onClick={onEdit}>编辑名称与类别中文名</Button>
        <Button danger onClick={() => onDelete(false)}>安全删除</Button>
        <Button danger onClick={() => onDelete(true)}>级联删除</Button>
      </div>
    </section>
  </div>
}

function formatBytes(bytes: number): string {
  if (!bytes) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  const exponent = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)))
  const value = bytes / 1024 ** exponent
  return `${value >= 10 || exponent === 0 ? Math.round(value) : value.toFixed(1)} ${units[exponent]}`
}

