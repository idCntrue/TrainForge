import { formatBeijingDateTime } from '../../../time'
import { useEffect, useState, type ReactNode } from 'react'
import { Alert, AutoComplete, Button, Checkbox, Collapse, Drawer, Form, Input, InputNumber, Progress, Segmented, Select, Space, Steps, Tag, Upload as AntUpload } from 'antd'
import type { FormInstance } from 'antd'
import { Upload } from 'lucide-react'

import type { TrainingStorageErrorDetail, TrainingWeightCandidate, TrainingWeightMapping } from '../../../api'
import type { CreateTrainingRunInput, TaskType } from '../../../platform/types'
import { formatClassLabel } from '../../annotation/classLabels'
import { buildConfirmationRows, moveWizardStep, trainingCreationSteps } from './trainingCreationWizard'
import { augmentationPatchForProfile, isStrategyField, strategyPatchForPreset, validateCloseMosaic } from './trainingStrategyForm'
import { cpuTrainingPolicy } from './trainingResourcePolicy'
import { trainingFormInitialValues } from './trainingFormDefaults'
import { recommendTrainingSettings, VRAM_MEASUREMENT_BASIS } from './trainingVramRecommendation'

type PresetId = NonNullable<CreateTrainingRunInput['presetId']>
type WizardTask = { id: string; task_type: TaskType; classes: string[]; class_display_names: Record<string, string> }
type WizardRelease = { id: string; label: string }

interface ContentProps {
  canUploadWeight?: boolean
  form: FormInstance<CreateTrainingRunInput>
  step: number
  releases: WizardRelease[]
  tasks: WizardTask[]
  selectedClasses: string[]
  coverageContent?: ReactNode
  activeTask: TaskType
  activeDevice: string
  activePreset: PresetId
  gpuName?: string | null
  gpuMemoryGb?: number | null
  activeAugmentProfile?: 'conservative' | 'standard'
  useCustomWeight: boolean
  weightMode?: 'official' | 'history' | 'upload'
  weightRef?: string
  candidates?: TrainingWeightCandidate[]
  candidatesLoading?: boolean
  candidateError?: string
  mapping?: TrainingWeightMapping
  mappingError?: string
  mappingConfirmed?: boolean
  onWeightSourceChange?: (mode: 'official' | 'history' | 'upload') => void
  onWeightRefChange?: (value: string) => void
  onMappingConfirmedChange?: (value: boolean) => void
  customWeightFile: File | null
  weightUploadProgress: number
  storageFailure?: TrainingStorageErrorDetail
  onDatasetChange: (releaseId: string) => void
  onWeightModeChange: (custom: boolean) => void
  onWeightFileChange: (file: File | null) => void
  onStorageFailureClose: () => void
}

const modelPresets = {
  detect: ['yolov8n.pt', 'yolov8s.pt', 'yolo11n.pt', 'yolo11s.pt', 'yolo26n.pt', 'yolo26s.pt'],
  segment: ['yolov8n-seg.pt', 'yolov8s-seg.pt', 'yolo11n-seg.pt', 'yolo11s-seg.pt', 'yolo26n-seg.pt', 'yolo26s-seg.pt'],
}

const presetHints: Record<PresetId, string> = {
  smoke: '只跑少量轮次，用最快速度确认数据、标注和流程是否正常，不追求精度。',
  'cpu-balanced': 'CPU 上的稳妥配置：控制 batch 和分辨率，兼顾速度与效果。',
  'gpu-quality': 'GPU 上的高精度配置：更多轮次和更强增强，训练更久。',
  custom: '手动调整下方参数；改动任何训练参数都会自动切换到「自定义」。',
}

const augmentationGroups = [
  {
    key: 'combo',
    title: '组合增强',
    hint: '把多张图片拼在一起，让模型适应拥挤、遮挡和复杂背景。',
    fields: [
      ['mosaic', 'Mosaic 概率', 0.1, 1],
      ['mixup', 'MixUp 概率', 0.05, 1],
      ['copy_paste', 'Copy-Paste 概率', 0.05, 1],
    ],
  },
  {
    key: 'geometry',
    title: '几何变换',
    hint: '模拟拍摄角度、距离和方向的变化。数值是每张图被变换的概率或幅度。',
    fields: [
      ['degrees', '旋转角度', 1, 45],
      ['translate', '平移比例', 0.05, 0.5],
      ['scale', '缩放幅度', 0.05, 0.9],
      ['fliplr', '水平翻转概率', 0.1, 1],
    ],
  },
  {
    key: 'color',
    title: '色彩扰动',
    hint: '模拟不同光照、相机白平衡和曝光差异。',
    fields: [
      ['hsv_h', '色相扰动', 0.005, 0.1],
      ['hsv_s', '饱和度扰动', 0.05, 1],
      ['hsv_v', '明度扰动', 0.05, 1],
    ],
  },
] as const

function SectionHeading({ title, hint }: { title: string; hint: string }) {
  return <div className="training-wizard-section-head">
    <h3>{title}</h3>
    <p>{hint}</p>
  </div>
}

export function TrainingCreationWizardContent(props: ContentProps) {
  const policy = cpuTrainingPolicy(props.activeTask)
  const epochs = Form.useWatch('epochs', { form: props.form, preserve: true }) ?? props.form.getFieldValue('epochs')
  const activeImageSize = Form.useWatch('imageSize', { form: props.form, preserve: true }) ?? props.form.getFieldValue('imageSize')
  const isGpu = !props.activeDevice.toLowerCase().startsWith('cpu')
  const recommendFor = (imageSize: number) => recommendTrainingSettings({
    vramGb: props.gpuMemoryGb,
    task: props.activeTask,
    imageSize,
  })
  const recommendation = isGpu && props.gpuMemoryGb ? recommendFor(activeImageSize) : null
  const datasetTask = props.tasks.find((item) => item.task_type === props.activeTask)
  const classOptions = (datasetTask?.classes ?? []).map((value) => ({
    value,
    label: formatClassLabel(value, datasetTask?.class_display_names),
  }))
  const applyPreset = (presetId: PresetId) => {
    try {
      const patch = strategyPatchForPreset(presetId, props.activeTask, props.activeDevice, props.form.getFieldsValue())
      // The GPU preset's batch is measured against this machine's VRAM instead
      // of the fixed 8 it falls back to on unmeasured cards.
      const targetSize = typeof patch.imageSize === 'number' ? patch.imageSize : activeImageSize
      const rec = presetId === 'gpu-quality' && isGpu ? recommendFor(targetSize) : null
      props.form.setFieldsValue(rec ? { ...patch, batch: rec.batch } : patch)
    } catch {
      props.form.setFieldValue('presetId', 'custom')
    }
  }
  const availablePresets = [
    { label: '流程验证', value: 'smoke' },
    { label: 'CPU 均衡', value: 'cpu-balanced' },
    { label: 'GPU 高质量', value: 'gpu-quality', disabled: props.activeDevice === 'cpu' },
    { label: '自定义', value: 'custom' },
  ]

  return <div className="training-wizard-body">
    <Steps className="training-wizard-steps" current={props.step} responsive={false} items={trainingCreationSteps.map(({ title }) => ({ title }))} />
    <div className="training-wizard-layout">
    <div className="training-wizard-step-content">
      <div className="training-wizard-current">第 {props.step + 1} / {trainingCreationSteps.length} 步 · {trainingCreationSteps[props.step].title}</div>
      {props.step === 0 && <>
        <section className="training-wizard-form-group">
        <SectionHeading title="先选这次要训练的数据" hint="选一个已发布的数据集版本，任务类型和类别会自动带出；名称留空时会按数据集自动生成。" />
        <div className="form-grid">
          <Form.Item name="name" label="这次训练叫什么" rules={[{ required: true, message: '给这次训练起个名字，方便以后查找' }]}><Input placeholder="例如：门板缺陷检测 v4" /></Form.Item>
          <Form.Item name="datasetReleaseId" label="数据集版本" rules={[{ required: true, message: '先选择一个已发布的数据集版本' }]} extra={`任务类型：${props.activeTask === 'segment' ? '实例分割' : '目标检测'}（随数据集自动确定）`}><Select popupMatchSelectWidth={520} placeholder="选择已发布的数据集版本" options={props.releases.map((item) => ({ value: item.id, label: item.label }))} onChange={props.onDatasetChange} /></Form.Item>
        </div>
        </section>
        <section className="training-wizard-form-group">
        <SectionHeading title="训练哪些类别" hint="默认选中数据集里的全部类别。取消勾选会把该类从本次训练中排除，不会修改数据集本身。" />
        <Form.Item name="selectedClasses" rules={[{ required: true, message: '至少选择一个已标注的类别' }]}>
          <Select mode="multiple" placeholder={classOptions.length ? '选择要训练的类别' : '先选择数据集版本'} options={classOptions} maxTagCount="responsive" />
        </Form.Item>
        {props.coverageContent}
        {classOptions.length > 0 && <div className="training-class-select-actions">
          <span>已选 {props.selectedClasses.length} / {classOptions.length} 个类别</span>
          <Button type="link" size="small" onClick={() => props.form.setFieldValue('selectedClasses', classOptions.map((item) => item.value))}>全选</Button>
          <Button type="link" size="small" onClick={() => props.form.setFieldValue('selectedClasses', [])}>清空</Button>
        </div>}
        {props.selectedClasses.length > 0 && <Collapse ghost className="training-wizard-advanced" items={[{
          key: 'aliases',
          label: '高级：给类别起一个显示别名（可选）',
          children: <>
            <Alert type="info" showIcon message="别名只影响界面显示，不会修改数据集标签或 Class ID。" />
            <div className="class-alias-grid">{props.selectedClasses.map((name) => <Form.Item key={name} name={['classAliases', name]} label={`${name} 的显示别名`}><Input placeholder="例如：门板划伤" /></Form.Item>)}</div>
          </>,
        }]} />}
        </section>
        <section className="training-wizard-form-group">
        <SectionHeading title="从哪个权重开始训练" hint="官方预训练权重最省心；只有需要接着自己的模型继续训练时才上传 .pt。" />
        <p>选择权重会开启新训练（微调），不同于训练历史中的断点续训（last.pt）。</p>
        <Form.Item label="权重来源"><Segmented block value={props.weightMode ?? (props.useCustomWeight ? 'upload' : 'official')} onChange={(value) => props.onWeightSourceChange ? props.onWeightSourceChange(value as 'official' | 'history' | 'upload') : props.onWeightModeChange(value === 'upload')} options={[{ label: '官方 YOLO 预训练权重', value: 'official' }, { label: '本任务历史权重', value: 'history' }, { label: '上传自己的 .pt', value: 'upload', disabled: props.canUploadWeight === false }]} /></Form.Item>
        {props.canUploadWeight === false && <Alert type="info" message="仅超级管理员可上传外部权重" />}
        {(props.weightMode === 'upload' || props.useCustomWeight) && <Alert type="warning" showIcon message="外来 .pt 会在服务端反序列化加载，请仅使用可信来源" />}
        {(props.weightMode ?? (props.useCustomWeight ? 'upload' : 'official')) === 'official' ? <Form.Item name="baseModel" label="官方基础模型" rules={[{ required: true, message: '请选择官方基础模型' }]} extra="n 最轻最快，s/m/l 依次更准也更慢；先用 n 跑通流程通常最划算。"><AutoComplete allowClear placeholder="输入或选择，例如 yolo11n.pt" options={modelPresets[props.activeTask as 'detect' | 'segment'].map((value) => ({ value }))} /></Form.Item> : props.weightMode === 'history' ? <>
          {props.candidateError && <Alert type="error" showIcon message={props.candidateError} />}
          <Select style={{ width: '100%' }} value={props.weightRef || undefined} placeholder={props.form.getFieldValue('datasetReleaseId') ? '选择本任务历史权重' : '请先选择数据集版本'} onChange={props.onWeightRefChange} options={(props.candidates ?? []).map((item) => ({ value: `${item.source}:${item.id}`, label: `${item.source === 'history_run' ? '历史训练' : '模型版本'} · ${item.label} · ${item.id} · ${item.dataset_release_id} · ${item.sha256.slice(0, 12)} · ${item.class_names?.join('、') || '类别未知'} · ${formatBeijingDateTime(item.created_at)} · ${JSON.stringify(item.metrics)}` }))} loading={props.candidatesLoading} notFoundContent={props.candidatesLoading ? '正在加载权重…' : '没有可用的历史权重'} />
          {props.candidates?.filter((item) => `${item.source}:${item.id}` === props.weightRef).map((item) => <div key={item.id} style={{ marginTop: 10, overflowWrap: 'anywhere' }}><strong>{item.source === 'history_run' ? '历史训练' : '模型版本'} · {item.label}</strong><div>ID：{item.id} · 数据集：{item.dataset_release_id}</div><div>时间：{formatBeijingDateTime(item.created_at)} · SHA-256：{item.sha256.slice(0, 12)}</div><div>类别：{item.class_names?.join('、') || '未知'}</div><div>指标：{Object.keys(item.metrics ?? {}).length ? JSON.stringify(item.metrics) : '暂无'}</div></div>)}
        </> : <Form.Item label="自定义 PyTorch 权重" required><AntUpload.Dragger accept=".pt" maxCount={1} beforeUpload={(file) => { props.onWeightFileChange(file); return false }} onRemove={() => { props.onWeightFileChange(null); return true }} fileList={props.customWeightFile ? [props.customWeightFile as any] : []}><p><Upload size={24} /></p><p>点击或拖拽一个 .pt 权重文件</p></AntUpload.Dragger>{props.weightUploadProgress > 0 && props.weightUploadProgress < 100 && <Progress percent={props.weightUploadProgress} size="small" />}</Form.Item>}
        {props.weightMode !== 'official' && props.weightMode && (props.mappingError ? <Alert type="error" showIcon message={props.mappingError} /> : props.mapping ? <>
          <Alert type={props.mapping.status === 'compatible' ? 'success' : 'warning'} showIcon message={props.mapping.status === 'compatible' ? '类别完全匹配' : '请确认类别映射'} description={<><div>权重类别：{props.mapping.weight_classes?.join('、') || '未知'}</div><div>本次训练：{props.mapping.training_classes.join('、')}</div>{props.mapping.weight_classes == null ? <div>权重类别未知，无法判断匹配或重新初始化情况。</div> : <div>名称匹配：{props.mapping.matched.join('、') || '无'}；目标中未匹配：{props.mapping.new_classes.join('、') || '无'}；权重中未使用：{props.mapping.unused_classes.join('、') || '无'}</div>}</>} />
          {(props.mapping.status !== 'compatible' || props.mapping.requires_confirmation) && props.mapping.status !== 'blocked' && <Checkbox checked={props.mappingConfirmed} onChange={(event) => props.onMappingConfirmedChange?.(event.target.checked)}>我已确认上述类别映射，继续用该权重开启新训练</Checkbox>}
        </> : (props.weightRef || props.customWeightFile) ? <Alert type="info" message="正在检查类别映射…" /> : null)}
        </section>
      </>}

      {props.step === 1 && <>
        <section className="training-wizard-form-group">
        <SectionHeading title="训练设置" hint="不确定就用推荐方案，它会自动带好下面的参数；需要精细控制时再切到「自定义」。" />
        {props.storageFailure && <Alert type="error" showIcon closable onClose={props.onStorageFailureClose} message="训练磁盘空间不足" description={props.storageFailure.message} />}
        <Form.Item name="device" label="训练设备" extra={props.activeDevice === 'cpu' ? `CPU 安全模式：Batch 上限 ${policy.maxBatch}，图像尺寸上限 ${policy.maxImageSize}。` : '使用本机显卡训练，通常比 CPU 快一到两个数量级。'}>
          <Select options={[{ value: 'cpu', label: 'CPU（安全，但慢）' }, { value: 'cuda:0', label: 'GPU 0（推荐）' }]} />
        </Form.Item>
        {isGpu && props.gpuMemoryGb ? (recommendation
          ? <Alert
            className="training-vram-hint"
            type={recommendation.fits ? 'info' : 'warning'}
            showIcon
            message={`按本机显存推荐：${recommendation.model} · batch ${recommendation.batch}${recommendation.fits ? '' : '（可能超出显存）'}`}
            description={`${props.gpuName ?? '本机显卡'} 显存 ${props.gpuMemoryGb.toFixed(1)} GB，该配置实测峰值 ${recommendation.peakGb} GB。依据：${VRAM_MEASUREMENT_BASIS}。`}
            action={<Button size="small" onClick={() => props.form.setFieldsValue({ baseModel: recommendation.model, batch: recommendation.batch })}>应用建议</Button>}
          />
          : <Alert type="info" showIcon message="当前输入尺寸没有实测显存数据" description="已实测 640 和 1280 两种输入尺寸，其他尺寸请参考实测值保守设置 batch。" />) : null}
        <Form.Item name="presetId" label="训练方案"><Segmented block onChange={(value) => applyPreset(value as PresetId)} options={availablePresets} /></Form.Item>
        <p className="training-preset-hint">{presetHints[props.activePreset]}</p>
        <div className="form-grid">
          <Form.Item name="epochs" label="训练轮数（Epochs）" rules={[{ required: true }]} extra="模型完整看一遍训练集的次数。太少学不充分，太多容易过拟合。"><InputNumber min={1} max={1000} /></Form.Item>
          <Form.Item name="batch" label="每批图片数（Batch）" rules={[{ required: true }]} extra="一次同时处理多少张图；显存不够时先调小这个值。"><InputNumber min={1} max={props.activeDevice === 'cpu' ? policy.maxBatch : 128} /></Form.Item>
          <Form.Item name="imageSize" label="输入图像尺寸" rules={[{ required: true }]} extra="训练时缩放到这个边长。小目标多时适当调大，但更占显存。"><InputNumber min={320} max={props.activeDevice === 'cpu' ? policy.maxImageSize : 2048} step={32} /></Form.Item>
        </div>
        <Collapse ghost className="training-wizard-advanced" items={[{
          key: 'advanced',
          label: '高级训练设置（提前停止、优化器、Mosaic 收尾）',
          children: <div className="form-grid">
            <Form.Item name="patience" label="提前停止耐心值" extra="指标连续多少轮没有改善就停止；0 表示关闭，会一直跑满轮次。"><InputNumber min={0} max={300} /></Form.Item>
            <Form.Item name="optimizer" label="优化器" extra="不清楚就保持「自动选择」。"><Select options={['auto', 'SGD', 'Adam', 'AdamW'].map((value) => ({ value, label: value === 'auto' ? '自动选择' : value }))} /></Form.Item>
            <Form.Item name="closeMosaic" label="最后几轮关闭 Mosaic" dependencies={['epochs']} extra="收尾阶段关闭组合增强，让模型适应真实图片；0 表示全程开启。" rules={[({ getFieldValue }) => ({ validator(_, value) { const error = validateCloseMosaic(getFieldValue('epochs'), value); return error ? Promise.reject(new Error(error)) : Promise.resolve() } })]}><InputNumber min={0} max={epochs ?? 1000} /></Form.Item>
          </div>,
        }]} />
        </section>
      </>}

      {props.step === 2 && <>
        <SectionHeading title="数据增强" hint="增强在训练时临时生成变体，不会修改已发布的数据集。数据越接近现场、越单一，增强越要保守。" />
        <Form.Item name="augmentProfile" label="增强策略"><Segmented onChange={(value) => { const profile = value as 'conservative' | 'standard'; props.form.setFieldsValue({ augmentProfile: profile, augmentation: augmentationPatchForProfile(profile) }) }} options={[{ value: 'conservative', label: '保守（贴近现场）' }, { value: 'standard', label: '标准（更通用）' }]} /></Form.Item>
        <p className="training-preset-hint">{(props.activeAugmentProfile ?? 'conservative') === 'conservative' ? '保守策略只做轻微扰动，适合固定机位、光照稳定的产线数据。' : '标准策略增强幅度更大，适合拍摄条件变化多的场景，但可能需要更多轮次。'}</p>
        {augmentationGroups.map((group) => <section key={group.key} className="training-augment-group">
          <SectionHeading title={group.title} hint={group.hint} />
          <div className="form-grid">
            {group.fields.map(([key, label, step, max]) => <Form.Item key={String(key)} name={['augmentation', key]} label={label}><InputNumber min={0} max={Number(max)} step={Number(step)} /></Form.Item>)}
          </div>
        </section>)}
      </>}

      {props.step === 3 && <Form.Item noStyle shouldUpdate>{({ getFieldsValue }) => {
        const values = getFieldsValue(true) as Partial<CreateTrainingRunInput>
        const release = props.releases.find((item) => item.id === values.datasetReleaseId)
        return <section className="training-wizard-confirm">
          <h3>启动前确认</h3>
          <p>加入队列后开始排队；训练期间可以离开页面。提前停止属于正常完成，候选模型始终使用 best.pt。</p>
          {[['数据与模型', 0, 4], ['训练设置', 4, 12], ['数据增强', 12, 13]].map(([title, start, end]) => <section className="training-confirm-group" key={title}><h4>{title}</h4><dl>{buildConfirmationRows(values, release?.label).map((row) => row.label === '基础模型' ? { ...row, value: props.weightMode === 'history' ? `历史权重：${props.candidates?.find((item) => `${item.source}:${item.id}` === props.weightRef)?.label ?? '未选择'}` : props.weightMode === 'upload' ? `上传 ${props.customWeightFile?.name ?? '未选择'}` : `官方权重：${values.baseModel || '未选择'}` } : row).slice(Number(start), Number(end)).map((row) => <div key={row.label}><dt>{row.label}</dt><dd>{row.value}</dd></div>)}</dl></section>)}
          <div className="training-confirm-note"><Tag color="blue">下一步</Tag><span>训练完成后回到列表点「注册模型」，再在模型中心通过门禁后发布。</span></div>
        </section>
      }}</Form.Item>}
    </div>
    <aside className="training-wizard-summary" aria-label="本次训练摘要">
      <h3>本次训练摘要</h3>
      <p>填写时随设置更新，启动前可再次核对。</p>
      <Form.Item noStyle shouldUpdate>{({ getFieldsValue }) => {
        const values = getFieldsValue(true) as Partial<CreateTrainingRunInput>
        const release = props.releases.find((item) => item.id === values.datasetReleaseId)
        return <dl>{buildConfirmationRows(values, release?.label).map((row) => row.label === '基础模型' ? { ...row, value: props.weightMode === 'history' ? `历史权重：${props.candidates?.find((item) => `${item.source}:${item.id}` === props.weightRef)?.label ?? '未选择'}` : props.weightMode === 'upload' ? `上传 ${props.customWeightFile?.name ?? '未选择'}` : `官方权重：${values.baseModel || '未选择'}` } : row).slice(0, 9).map((row) => <div key={row.label}><dt>{row.label}</dt><dd>{row.value}</dd></div>)}</dl>
      }}</Form.Item>
      {props.gpuMemoryGb && isGpu ? <p className="training-summary-vram">{props.gpuName ?? '本机显卡'} · 显存 {props.gpuMemoryGb.toFixed(1)} GB{recommendation ? ` · 推荐 ${recommendation.model} / batch ${recommendation.batch}${recommendation.fits ? '' : '（可能超出显存）'}` : ' · 当前输入尺寸没有实测显存数据'}</p> : null}
    </aside>
    </div>
  </div>
}

interface DrawerProps extends Omit<ContentProps, 'step' | 'form' | 'activeAugmentProfile'> {
  form: FormInstance<CreateTrainingRunInput>
  open: boolean
  mobile: boolean
  submitting?: boolean
  onClose: () => void
  onSubmit: (values: CreateTrainingRunInput) => void
}

const nextLabels = ['下一步：训练设置', '下一步：数据增强', '下一步：确认', '加入训练队列']

export async function collectTrainingFormValues(form: FormInstance<CreateTrainingRunInput>): Promise<CreateTrainingRunInput> {
  await form.validateFields()
  return form.getFieldsValue(true) as CreateTrainingRunInput
}

export function TrainingCreationDrawer(props: DrawerProps) {
  const [step, setStep] = useState(0)
  const activeAugmentProfile = Form.useWatch('augmentProfile', { form: props.form, preserve: true }) ?? 'conservative'
  useEffect(() => { if (props.open) setStep(0) }, [props.open])
  const next = async () => {
    await props.form.validateFields([...trainingCreationSteps[step].fields])
    setStep((current) => moveWizardStep(current, 1))
  }
  const submit = async () => props.onSubmit(await collectTrainingFormValues(props.form))
  return <Drawer className="training-creation-drawer mobile-fullscreen-drawer" width={props.mobile ? '100%' : 'min(1060px, 94vw)'} title="创建训练" open={props.open} onClose={props.onClose} footer={<div className="training-wizard-footer"><Button disabled={step === 0} onClick={() => setStep((current) => moveWizardStep(current, -1))}>上一步</Button><Space><Button type="primary" loading={props.submitting} onClick={() => step < 3 ? void next() : void submit()}>{nextLabels[step]}</Button></Space></div>}>
    <Form form={props.form} layout="vertical" initialValues={trainingFormInitialValues} onValuesChange={(changed) => { const root = Object.keys(changed)[0]; if (root && root !== 'presetId' && isStrategyField([root]) && props.form.getFieldValue('presetId') !== 'custom') props.form.setFieldValue('presetId', 'custom') }}>
      <TrainingCreationWizardContent {...props} step={step} activeAugmentProfile={activeAugmentProfile} />
    </Form>
  </Drawer>
}
