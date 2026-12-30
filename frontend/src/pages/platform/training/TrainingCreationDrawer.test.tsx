import { renderToStaticMarkup } from 'react-dom/server'
import { Form } from 'antd'
import { describe, expect, it } from 'vitest'
import { collectTrainingFormValues, TrainingCreationWizardContent } from './TrainingCreationDrawer'

const props = {
  releases: [{ id: 'release-1', label: '数据集 A' }],
  tasks: [{ id: 'task-1', task_type: 'segment' as const, classes: ['door'], class_display_names: { door: '门' } }],
  selectedClasses: [], activeTask: 'segment' as const, activeDevice: 'cpu', activePreset: 'custom' as const,
  useCustomWeight: false, customWeightFile: null, weightUploadProgress: 0,
  onDatasetChange: () => undefined, onWeightModeChange: () => undefined,
  onWeightFileChange: () => undefined, onStorageFailureClose: () => undefined,
}

function Harness({ step, initialValues, overrides }: { step: number; initialValues?: Record<string, unknown>; overrides?: Record<string, unknown> }) {
  const [form] = Form.useForm()
  const merged = { ...props, ...overrides } as typeof props
  return <Form form={form} initialValues={initialValues}><TrainingCreationWizardContent {...merged} form={form} step={step} /></Form>
}

describe('TrainingCreationDrawer', () => {
  it('restricts external weight uploads and explains the risk to administrators', () => {
    const member = renderToStaticMarkup(<Harness step={0} overrides={{ canUploadWeight: false }} />)
    expect(member).toContain('仅超级管理员可上传外部权重')
    expect(member).toContain('disabled')
    const admin = renderToStaticMarkup(<Harness step={0} overrides={{ canUploadWeight: true, weightMode: 'upload' }} />)
    expect(admin).toContain('外来 .pt 会在服务端反序列化加载，请仅使用可信来源')
    expect(admin).not.toContain('仅超级管理员可上传外部权重')
  })

  it('shows history source and mapping confirmation', () => {
    const html = renderToStaticMarkup(<Harness step={0} initialValues={{ datasetReleaseId: 'release-1' }} overrides={{ weightMode: 'history', weightRef: 'history_run:r1', candidates: [{ source: 'history_run', id: 'r1', label: '历史训练 A', dataset_release_id: 'release-1', sha256: '1234567890123456', class_names: ['door'], created_at: '2026-01-01', metrics: {} }], mapping: { status: 'needs_confirmation', requires_confirmation: true, weight_classes: null, training_classes: ['door'], matched: [], new_classes: ['door'], unused_classes: [] } }} />)
    expect(html).toContain('历史训练 A')
    expect(html).toContain('我已确认上述类别映射')
    expect(html).toContain('断点续训')
  })

  it('submits the complete preserved form store after validation', async () => {
    const complete = { name: 'run', task: 'segment', datasetReleaseId: 'release-1' }
    const form = { validateFields: async () => ({ optimizer: 'auto' }), getFieldsValue: (all?: boolean) => all ? complete : {} }
    await expect(collectTrainingFormValues(form as never)).resolves.toEqual(complete)
  })

  it('renders the four-step navigation and only the active basic fields', () => {
    const html = renderToStaticMarkup(<Harness step={0} />)
    for (const label of ['数据与模型', '训练设置', '数据增强', '确认启动']) expect(html).toContain(label)
    expect(html).toContain('这次训练叫什么')
    expect(html).toContain('本任务历史权重')
    expect(html).toContain('上传自己的 .pt')
    expect(html).toContain('官方 YOLO 预训练权重')
    expect(html).not.toContain('提前停止耐心值')
  })

  it('keeps patience, optimizer and mosaic behind an advanced section on the settings step', () => {
    const html = renderToStaticMarkup(<Harness step={1} />)
    expect(html).toContain('高级训练设置（提前停止、优化器、Mosaic 收尾）')
    expect(html).toContain('训练方案')
    expect(html).toContain('每批图片数')
  })

  it('uses stable body and footer classes for responsive layout', () => {
    const html = renderToStaticMarkup(<Harness step={3} />)
    expect(html).toContain('training-wizard-body')
    expect(html).toContain('启动前确认')
  })

  it('suggests a measured model and batch when a GPU is selected', () => {
    const html = renderToStaticMarkup(<Harness
      step={1}
      initialValues={{ task: 'detect', device: 'cuda:0', imageSize: 640, batch: 8 }}
      overrides={{ activeTask: 'detect', activeDevice: 'cuda:0', gpuName: 'NVIDIA GeForce RTX 4060 Laptop GPU', gpuMemoryGb: 8 }}
    />)
    expect(html).toContain('按本机显存推荐：yolo26s.pt · batch 16')
    expect(html).toContain('4.26 GB')
    expect(html).toContain('应用建议')
  })

  it('says so instead of guessing when the image size was never measured', () => {
    const html = renderToStaticMarkup(<Harness
      step={1}
      initialValues={{ task: 'detect', device: 'cuda:0', imageSize: 1024, batch: 8 }}
      overrides={{ activeTask: 'detect', activeDevice: 'cuda:0', gpuMemoryGb: 8 }}
    />)
    expect(html).toContain('当前输入尺寸没有实测显存数据')
    expect(html).not.toContain('按本机显存推荐')
  })

  it('shows no VRAM suggestion on the CPU device', () => {
    const html = renderToStaticMarkup(<Harness
      step={1}
      initialValues={{ task: 'detect', device: 'cpu', imageSize: 640, batch: 2 }}
      overrides={{ activeTask: 'detect', activeDevice: 'cpu', gpuMemoryGb: 8 }}
    />)
    expect(html).not.toContain('按本机显存推荐')
  })

  it('summarizes preserved values from fields that are no longer mounted', () => {
    const html = renderToStaticMarkup(<Harness step={3} initialValues={{ name: '已填写训练', task: 'segment', datasetReleaseId: 'release-1', baseModel: 'yolo11n-seg.pt', epochs: 150, batch: 1, imageSize: 640, device: 'cpu', patience: 25, optimizer: 'AdamW', closeMosaic: 10 }} />)
    expect(html).toContain('已填写训练')
    expect(html).toContain('数据集 A')
    expect(html).toContain('AdamW')
    expect(html).toContain('本次训练摘要')
    expect(html).toContain('数据增强')
  })
})
