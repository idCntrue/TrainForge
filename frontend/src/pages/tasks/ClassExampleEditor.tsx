import { useEffect, useMemo, useRef, useState } from 'react'
import { Alert, Button, Input, Modal, Space, message } from 'antd'
import { ImagePlus, Trash2, Undo2 } from 'lucide-react'

import { api, type TaskClassExample, type TaskClassExampleShape } from '../../api'
import { ClassExampleOverlay } from './ClassExampleOverlay'
import { ClassExampleDatasetPicker, type DatasetExampleSelection } from './ClassExampleDatasetPicker'
import {
  boxRect,
  cleanPolygonPoints,
  MAX_CAPTION_LENGTH,
  normalizedBoxFromPoints,
  normalizedPointFromClient,
  polygonAttribute,
  validateExampleDraft,
  validateExampleFile,
} from './classExamplePresentation'

export interface ClassExampleEditorProps {
  open: boolean
  taskId: string
  taskType: 'detect' | 'segment'
  classKey: string
  classLabel: string
  existing?: TaskClassExample
  onCancel: () => void
  onSaved: (example: TaskClassExample) => void
}

export function ClassExampleEditor(props: ClassExampleEditorProps) {
  const { open, taskId, taskType, classKey, classLabel, existing } = props
  const [file, setFile] = useState<File>()
  const [dataset, setDataset] = useState<DatasetExampleSelection>()
  const [datasetPickerOpen, setDatasetPickerOpen] = useState(false)
  const [localUrl, setLocalUrl] = useState<string>()
  const [shapes, setShapes] = useState<TaskClassExampleShape[]>([])
  const [caption, setCaption] = useState('')
  const [draftPoints, setDraftPoints] = useState<number[]>([])
  const [dragStart, setDragStart] = useState<[number, number]>()
  const [dragCurrent, setDragCurrent] = useState<[number, number]>()
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const stageRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (!open) return
    setFile(undefined)
    setDataset(undefined)
    setDatasetPickerOpen(false)
    setShapes(existing?.shapes ?? [])
    setCaption(existing?.caption ?? '')
    setDraftPoints([])
    setDragStart(undefined)
    setDragCurrent(undefined)
    setSaving(false)
    setError('')
  }, [open, existing?.id])

  useEffect(() => {
    if (!file) {
      setLocalUrl(undefined)
      return
    }
    const url = URL.createObjectURL(file)
    setLocalUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const imageUrl = localUrl ?? (dataset ? api.getDatasetReleaseImageUrl(dataset.releaseId, dataset.imagePath) : existing ? api.getTaskClassExampleImageUrl(existing.id) : undefined)
  const hasImage = Boolean(file || dataset || existing)

  const closeDraft = () => {
    const cleaned = cleanPolygonPoints(draftPoints)
    if (cleaned.length < 6) {
      setError('多边形至少需要 3 个点')
      return
    }
    setShapes((items) => [...items, { shape_type: 'polygon', points: cleaned }])
    setDraftPoints([])
    setError('')
  }

  useEffect(() => {
    if (!open || taskType !== 'segment') return
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target
      if (target instanceof HTMLElement && target.matches('input, textarea, [contenteditable="true"]')) return
      if (event.key === 'Enter' && draftPoints.length > 0) {
        event.preventDefault()
        closeDraft()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [open, taskType, draftPoints])

  const pointerPoint = (event: React.PointerEvent<HTMLDivElement>): [number, number] | undefined => {
    const rect = stageRef.current?.getBoundingClientRect()
    if (!rect) return undefined
    return normalizedPointFromClient(event.clientX, event.clientY, rect)
  }

  const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!hasImage) return
    const point = pointerPoint(event)
    if (!point) return
    if (taskType === 'detect') {
      event.currentTarget.setPointerCapture(event.pointerId)
      setDragStart(point)
      setDragCurrent(point)
      setError('')
    } else {
      setDraftPoints((points) => [...points, point[0], point[1]])
      setError('')
    }
  }

  const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    if (taskType !== 'detect' || !dragStart) return
    const point = pointerPoint(event)
    if (point) setDragCurrent(point)
  }

  const onPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
    if (taskType !== 'detect' || !dragStart) return
    const point = pointerPoint(event) ?? dragStart
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
    const box = normalizedBoxFromPoints(dragStart, point)
    setDragStart(undefined)
    setDragCurrent(undefined)
    if (box[2] - box[0] < 0.01 || box[3] - box[1] < 0.01) {
      setError('矩形框太小，请拖拽出一个框')
      return
    }
    setShapes((items) => [...items, { shape_type: 'box', points: box }])
    setError('')
  }

  const undo = () => {
    if (draftPoints.length > 0) {
      setDraftPoints((points) => points.slice(0, -2))
      return
    }
    setShapes((items) => items.slice(0, -1))
    setError('')
  }

  const clearAll = () => {
    setShapes([])
    setDraftPoints([])
    setDragStart(undefined)
    setDragCurrent(undefined)
    setError('')
  }

  const pickFile = (next: File | undefined) => {
    if (!next) return
    const issue = validateExampleFile(next)
    if (issue) {
      setError(issue)
      return
    }
    setFile(next)
    setDataset(undefined)
    setShapes([])
    setDraftPoints([])
    setDragStart(undefined)
    setDragCurrent(undefined)
    setError('')
  }

  const draftBox = dragStart && dragCurrent ? boxRect(normalizedBoxFromPoints(dragStart, dragCurrent)) : undefined
  const validation = useMemo(() => validateExampleDraft({
    shapes,
    taskType,
    hasImage,
    caption: caption.trim(),
  }), [shapes, taskType, hasImage, caption])

  const canSave = Boolean(hasImage) && shapes.length > 0 && !saving

  const save = async () => {
    if (!hasImage) {
      setError('请先选择一张示例图片')
      return
    }
    if (!shapes.length) {
      setError('请先在示例图上画出要标注的物体')
      return
    }
    const issue = validateExampleDraft({ shapes, taskType, hasImage, caption: caption.trim() })
    if (issue) {
      setError(issue)
      return
    }
    if (dataset && !caption.trim()) {
      setError('请填写示例图说明')
      return
    }
    const form = new FormData()
    if (file) form.append('file', file)
    form.append('caption', caption.trim())
    form.append('shapes_json', JSON.stringify(shapes))
    setSaving(true)
    setError('')
    try {
      let saved: TaskClassExample
      if (dataset && existing) {
        saved = await api.updateTaskClassExampleFromDataset(taskId, existing.id, { release_id: dataset.releaseId, image_path: dataset.imagePath, shapes_json: shapes, caption: caption.trim() })
      } else if (dataset) {
        saved = await api.createTaskClassExampleFromDataset(taskId, { release_id: dataset.releaseId, image_path: dataset.imagePath, class_key: classKey, shapes_json: shapes, caption: caption.trim() })
      } else if (existing) {
        saved = await api.updateTaskClassExample(taskId, existing.id, form)
      } else {
        form.append('class_key', classKey)
        saved = await api.createTaskClassExample(taskId, form)
      }
      message.success(existing ? '示例图已更新' : '示例图已保存')
      props.onSaved(saved)
    } catch (reason) {
      const text = reason instanceof Error ? reason.message : '保存示例图失败'
      setError(text)
      message.error(text)
    } finally {
      setSaving(false)
    }
  }

  return <Modal
    title={`${existing ? '编辑示例图' : '添加示例图'} · ${classLabel}`}
    open={open}
    width={760}
    okText="保存示例"
    cancelText="取消"
    destroyOnHidden
    confirmLoading={saving}
    okButtonProps={{ disabled: !canSave }}
    onOk={() => void save()}
    onCancel={props.onCancel}
  >
    <div className="class-example-editor">
      <Alert
        type="info"
        showIcon
        message={taskType === 'detect'
          ? '选择示例图片后，在图上拖拽画矩形框，框出要标注的物体；可以画多个框。'
          : '选择示例图片后，逐点点击画出多边形，双击或按 Enter 闭合；至少 3 个点，可以画多个轮廓。'}
      />
      <Space wrap>
        <Button icon={<ImagePlus size={15} />} onClick={() => fileInputRef.current?.click()} disabled={saving}>
          {file ? '更换图片' : existing ? '替换图片' : '选择图片'}
        </Button>
        <Button disabled={saving} onClick={() => setDatasetPickerOpen(true)}>从数据集选择</Button>
        <input
          ref={fileInputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          style={{ display: 'none' }}
          onChange={(event) => {
            pickFile(event.target.files?.[0])
            event.target.value = ''
          }}
        />
        <Button icon={<Undo2 size={15} />} disabled={saving || (!draftPoints.length && !shapes.length)} onClick={undo}>撤销</Button>
        <Button danger icon={<Trash2 size={15} />} disabled={saving || (!draftPoints.length && !shapes.length)} onClick={clearAll}>清空</Button>
        {taskType === 'segment' && draftPoints.length > 0 && <Button
          type="primary"
          ghost
          disabled={saving || draftPoints.length < 6}
          onClick={closeDraft}
        >闭合当前多边形（{draftPoints.length / 2} 点）</Button>}
        <span className="class-example-editor-count">已画 {shapes.length} 个轮廓</span>
      </Space>
      {dataset && <Alert type="info" showIcon message="保存时会复制为任务示例图，不引用、不修改原数据集文件。请重新绘制轮廓并填写说明。" />}

      <div className="class-example-editor-canvas">
        {imageUrl
          ? <div
            ref={stageRef}
            className="class-example-editor-stage"
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            onDoubleClick={(event) => {
              if (taskType !== 'segment') return
              event.preventDefault()
              closeDraft()
            }}
          >
            <img src={imageUrl} alt="示例图" draggable={false} onError={() => setError('图片加载失败，请更换图片')} />
            <ClassExampleOverlay shapes={shapes} color="#2f7a5a" />
            <svg className="class-example-overlay" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
              {draftBox && <rect
                x={draftBox.x}
                y={draftBox.y}
                width={draftBox.width}
                height={draftBox.height}
                fill="#f59e0b"
                fillOpacity={0.16}
                stroke="#f59e0b"
                strokeWidth={2}
                strokeDasharray="6 4"
                vectorEffect="non-scaling-stroke"
              />}
              {draftPoints.length >= 4 && <polyline
                points={polygonAttribute(draftPoints)}
                fill="rgba(245, 158, 11, .12)"
                stroke="#f59e0b"
                strokeWidth={2}
                vectorEffect="non-scaling-stroke"
              />}
              {Array.from({ length: draftPoints.length / 2 }, (_, index) => <circle
                key={index}
                cx={draftPoints[index * 2]}
                cy={draftPoints[index * 2 + 1]}
                r={0.012}
                fill="#f59e0b"
                stroke="#fff"
                strokeWidth={1}
                vectorEffect="non-scaling-stroke"
              />)}
            </svg>
          </div>
          : <div className="class-example-editor-empty">
            <ImagePlus size={26} />
            <span>还没有图片，先点「选择图片」</span>
          </div>}
      </div>

      <label className="class-example-editor-caption">
        <span>说明（{dataset ? '必填' : '可选'}，最多 {MAX_CAPTION_LENGTH} 字）</span>
        <Input.TextArea
          value={caption}
          maxLength={MAX_CAPTION_LENGTH}
          showCount
          autoSize={{ minRows: 2, maxRows: 4 }}
          placeholder="例如：只标物体主体，阴影和反光不标"
          onChange={(event) => setCaption(event.target.value)}
        />
      </label>

      {!shapes.length && <div className="class-example-editor-hint">{hasImage ? '请先在示例图上画出要标注的物体' : '选择图片后，在图上画出要标注的物体'}</div>}
      {(error || (validation && hasImage)) && <Alert type="error" showIcon message={error || validation} />}
    </div>
    <ClassExampleDatasetPicker open={datasetPickerOpen} taskId={taskId} onCancel={() => setDatasetPickerOpen(false)} onSelect={(selection) => {
      setFile(undefined); setDataset(selection); setShapes([]); setDraftPoints([]); setDragStart(undefined); setDragCurrent(undefined); setError(''); setDatasetPickerOpen(false)
    }} />
  </Modal>
}
