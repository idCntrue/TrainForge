import { Alert, Button, Empty, Select, Tag, Tooltip } from 'antd'
import { Check, CheckCheck, ChevronRight, LockKeyhole, Pencil, RotateCcw, ScanLine, Trash2, X } from 'lucide-react'

import type { AnnotationImageApiResponse, AnnotationStatus } from '../../api'
import { api } from '../../api'
import { formatClassLabel } from './classLabels'
import { ClassExampleTrigger, type ClassExampleGuideContext } from './ClassExampleGuide'
import type { AnnotationInteractionState } from './annotationInteraction'
import { classColor, type AnnotationObjectPresentation } from './annotationPresentation'
import { exampleDisabledReason } from './classExampleFromAnnotation'

export interface AnnotationInspectorProps {
  image: AnnotationImageApiResponse
  displayNames?: Record<string, string>
  exampleContext?: ClassExampleGuideContext
  interaction: AnnotationInteractionState
  objects: AnnotationObjectPresentation[]
  busy: boolean
  positionLabel?: string
  onNewClassChange: (classId: number) => void
  onSelectObject: (shapeId: string) => void
  onBeginClassEdit: (classId: number) => void
  onClassDraftChange: (classId: number) => void
  onSaveClass: () => void
  onCancelClassEdit: () => void
  onDeleteObject: () => void
  onStatusChange: (status: AnnotationStatus) => void
  onSetShapeStatus: (shapeId: string, status: 'confirmed' | 'rejected') => void
  onConfirmAllDrafts: () => void
  onNext: () => void
  onSetExample?: () => void
  draftCount: number
  createControls?: React.ReactNode
}

// A reviewed negative sample has no shapes, so back it always goes to the
// annotation queue: "annotated" is reserved for images that carry objects.
export function returnStatusForObjects(objectCount: number): AnnotationStatus {
  return objectCount === 0 ? 'pending' : 'annotated'
}

export function AnnotationInspector(props: AnnotationInspectorProps) {
  const { image, interaction, objects, busy } = props
  const selected = objects.find((object) => object.id === interaction.selectedShapeId)
  const classOptions = image.classes.map((name, index) => {
    const example = props.exampleContext?.examplesByClass[name]?.[0]
    return {
      value: index,
      label: <span className="annotation-class-option">
        <i style={{ backgroundColor: classColor(index) }} /> <b>{index + 1}</b> {formatClassLabel(name, props.displayNames)}
        {example && <span className="annotation-class-option-example">
          <img loading="lazy" src={apiAssetUrl(example.id)} alt="" />
          <span>示例</span>
        </span>}
      </span>,
    }
  })
  const createClassName = image.classes[interaction.newClassId] ?? ''
  const readonly = image.status === 'reviewed' || interaction.readonly
  const exampleReason = exampleDisabledReason(image)

  return <>
    <div className="annotation-pane-heading">
      <div><strong>对象与审核</strong>{props.positionLabel && <span>{props.positionLabel}</span>}</div>
      <Tag>{image.task_type === 'segment' ? '分割' : '检测'}</Tag>
    </div>

    <div className="annotation-inspector-scroll">
      <div className={`annotation-image-state ${image.status}`}>
        <span className="annotation-image-state-dot" />
        <div>
          <strong>{statusLabel(image.status)}</strong>
          <small>版本 {image.revision} · {objects.length} 个对象</small>
        </div>
      </div>

      {readonly ? <ReadonlyContext selected={selected} />
        : interaction.tool !== 'select' ? <CreateContext {...props} classOptions={classOptions} createClassName={createClassName} />
          : selected && interaction.classDraft !== undefined ? <EditClassContext {...props} selected={selected} classOptions={classOptions} />
            : selected ? <SelectedContext {...props} selected={selected} />
              : objects.length === 0 ? <EmptyReviewContext />
                : <IdleContext />}

      <div className="annotation-section-head">
        <strong>对象 <span>{objects.length}</span></strong>
        {props.draftCount > 0 && !readonly && <Button
          size="small"
          type="text"
          icon={<CheckCheck size={14} />}
          disabled={busy}
          onClick={props.onConfirmAllDrafts}
        >采纳全部草稿 ({props.draftCount})</Button>}
      </div>
      {objects.length ? <div className="annotation-shape-list">
        {objects.map((object) => <button
          key={object.id}
          type="button"
          className={object.id === interaction.selectedShapeId ? 'active' : ''}
          onClick={() => props.onSelectObject(object.id)}
          disabled={busy}
        >
          <span className="annotation-object-number" style={{ backgroundColor: object.color }}>#{object.number}</span>
          <span className="annotation-object-main">
            <strong>{object.label}</strong>
            <small>{shapeTypeLabel(object.shape.shape_type)} · {sourceLabel(object.shape.source)}{object.shape.confidence != null ? ` · ${Math.round(object.shape.confidence * 100)}%` : ''}</small>
          </span>
          {object.shape.status === 'draft' && <em className="annotation-draft-flag">待确认</em>}
          <ChevronRight size={14} className="annotation-object-arrow" />
        </button>)}
      </div> : <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description={readonly ? '这张图没有标注对象（作为负样本审核）' : '还没有对象。用画布上方的工具画一个。'} />}
    </div>

    <div className="annotation-inspector-footer" data-tour="review">
      <Tooltip title={exampleReason}><span style={{ display: 'block' }}><Button block disabled={busy || !!exampleReason || !props.onSetExample} onClick={props.onSetExample}>设为示例图</Button></span></Tooltip>
      {readonly ? <>
        <Button block type="primary" icon={<ChevronRight size={15} />} disabled={busy} onClick={props.onNext}>下一张</Button>
        <Button block icon={<RotateCcw size={14} />} disabled={busy} onClick={() => props.onStatusChange(returnStatusForObjects(objects.length))}>{objects.length === 0 ? '退回待标注' : '退回修改'}</Button>
      </> : <>
        <Button
          block
          type="primary"
          size="large"
          icon={<Check size={16} />}
          disabled={busy}
          onClick={() => props.onStatusChange('reviewed')}
        >{objects.length === 0 ? '确认无目标并审核' : '审核通过'}</Button>
        <div className="annotation-footer-secondary">
          {objects.length > 0 && image.status === 'pending' && <button type="button" disabled={busy} onClick={() => props.onStatusChange('annotated')}>先存为待审核</button>}
          <button type="button" disabled={busy} onClick={props.onNext}>跳过这张</button>
        </div>
      </>}
    </div>
  </>
}

function EmptyReviewContext() {
  return <Alert
    className="annotation-empty-review-banner"
    type="info"
    showIcon
    message="这张图没有对象"
    description="画面里确实没有目标时，直接审核通过——这张图会作为负样本保留，导出时生成空标签。"
  />
}

function IdleContext() {
  return <div className="annotation-inspector-context">
    <ScanLine size={18} />
    <div><strong>选中一个对象</strong><p>点击画面里的框/多边形，或点下方列表，查看并修改它。</p></div>
  </div>
}

function CreateContext(props: AnnotationInspectorProps & { classOptions: Array<{ value: number; label: React.ReactNode }>; createClassName: string }) {
  return <section className="annotation-inspector-section">
    <h3>新建对象</h3>
    <label>这个对象属于哪一类</label>
    <Select
      value={props.interaction.newClassId >= 0 ? props.interaction.newClassId : undefined}
      options={props.classOptions}
      onChange={props.onNewClassChange}
      disabled={props.busy || props.image.classes.length === 0}
      placeholder="请选择类别"
    />
    <p className="annotation-context-hint">画出来的新对象用这个类别；已有对象不受影响。{props.createClassName ? `当前：${formatClassLabel(props.createClassName, props.displayNames)}` : ''}</p>
    {props.exampleContext && props.createClassName && <ClassExampleTrigger classKey={props.createClassName} context={props.exampleContext} />}
    {props.createControls}
  </section>
}

function SelectedContext(props: AnnotationInspectorProps & { selected: AnnotationObjectPresentation }) {
  const { selected } = props
  return <section className="annotation-selected-card">
    <header>
      <span className="annotation-object-number" style={{ backgroundColor: selected.color }}>#{selected.number}</span>
      <div><h3>{selected.label}</h3><p>对象 #{selected.number} · {shapeTypeLabel(selected.shape.shape_type)}</p></div>
    </header>
    <dl>
      <div><dt>来源</dt><dd>{sourceLabel(selected.shape.source)}</dd></div>
      <div><dt>状态</dt><dd>{selected.shape.status === 'draft' ? '模型草稿' : '已确认'}</dd></div>
      {selected.shape.confidence != null && <div><dt>置信度</dt><dd>{Math.round(selected.shape.confidence * 100)}%</dd></div>}
      <div><dt>编号</dt><dd>#{selected.number}</dd></div>
    </dl>
    {selected.shape.status === 'draft' ? <div className="annotation-selected-actions">
      <Button type="primary" icon={<Check size={14} />} onClick={() => props.onSetShapeStatus(selected.shape.id, 'confirmed')} disabled={props.busy}>采纳此对象</Button>
      <Button icon={<Pencil size={14} />} onClick={() => props.onBeginClassEdit(selected.shape.class_id)} disabled={props.busy}>改类别</Button>
      <Button danger icon={<Trash2 size={14} />} onClick={() => props.onSetShapeStatus(selected.shape.id, 'rejected')} disabled={props.busy}>拒绝</Button>
    </div> : <div className="annotation-selected-actions">
      <Button icon={<Pencil size={14} />} onClick={() => props.onBeginClassEdit(selected.shape.class_id)} disabled={props.busy}>改类别</Button>
      <Button danger icon={<Trash2 size={14} />} onClick={props.onDeleteObject} disabled={props.busy}>删除对象</Button>
    </div>}
  </section>
}

function EditClassContext(props: AnnotationInspectorProps & { selected: AnnotationObjectPresentation; classOptions: Array<{ value: number; label: React.ReactNode }> }) {
  const { selected } = props
  return <section className="annotation-selected-card editing">
    <header>
      <span className="annotation-object-number" style={{ backgroundColor: selected.color }}>#{selected.number}</span>
      <div><h3>修改对象 #{selected.number} 的类别</h3><p>保存后才会写入。</p></div>
    </header>
    <label>目标类别</label>
    <Select value={props.interaction.classDraft} options={props.classOptions} onChange={props.onClassDraftChange} disabled={props.busy} />
    {props.exampleContext && props.interaction.classDraft !== undefined && props.image.classes[props.interaction.classDraft] && <ClassExampleTrigger classKey={props.image.classes[props.interaction.classDraft]} context={props.exampleContext} />}
    <div className="annotation-selected-actions">
      <Button type="primary" icon={<Check size={14} />} onClick={props.onSaveClass} loading={props.busy}>保存</Button>
      <Button icon={<X size={14} />} onClick={props.onCancelClassEdit} disabled={props.busy}>取消</Button>
    </div>
  </section>
}

function ReadonlyContext({ selected }: { selected?: AnnotationObjectPresentation }) {
  return <div className="annotation-inspector-context readonly">
    <LockKeyhole size={18} />
    <div><strong>已审核，只读</strong><p>{selected ? `正在检查 ${selected.label}（#${selected.number}）。` : '可以查看对象；要修改请点下方「退回修改」。'}</p></div>
  </div>
}

function statusLabel(status: AnnotationStatus) {
  return { pending: '待标注', annotated: '待审核', reviewed: '已审核' }[status]
}

function shapeTypeLabel(shapeType: 'box' | 'polygon') {
  return shapeType === 'box' ? '矩形' : '多边形'
}

function sourceLabel(source: 'manual' | 'sam2' | 'model') {
  if (source === 'sam2') return '智能分割'
  if (source === 'model') return '模型预标注'
  return '手动'
}

function apiAssetUrl(exampleId: string): string {
  return api.getTaskClassExampleThumbnailUrl(exampleId)
}
