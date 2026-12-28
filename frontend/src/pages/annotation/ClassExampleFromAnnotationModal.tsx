import { useEffect, useMemo, useState } from 'react'
import { Alert, Checkbox, Input, Modal, Radio, Spin, message } from 'antd'
import { api, type AnnotationImageApiResponse, type TaskClassExample } from '../../api'
import { canSaveAnnotationExample, confirmedShapesByClass, exampleCount, saveAnnotationExample, shapeIdsForClass } from './classExampleFromAnnotation'
import { imageContextTitle } from './annotationQueuePresentation'

export function ClassExampleFromAnnotationModal({ open, image, displayNames, onCancel, onSaved }: {
  open: boolean; image: AnnotationImageApiResponse; displayNames: Record<string, string>
  onCancel: () => void; onSaved: (example: TaskClassExample) => void
}) {
  const groups = useMemo(() => confirmedShapesByClass(image), [image])
  const keys = Object.keys(groups)
  const [classKey, setClassKey] = useState('')
  const [shapeIds, setShapeIds] = useState<string[]>([])
  const [caption, setCaption] = useState('')
  const [examples, setExamples] = useState<TaskClassExample[]>([])
  const [loading, setLoading] = useState(false)
  const [loadFailed, setLoadFailed] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    if (!open) return
    let active = true
    const first = Object.keys(groups)[0] ?? ''
    setClassKey(first); setShapeIds(shapeIdsForClass(groups, first))
    setCaption(first ? `来自标注审核：${displayNames[first] || first}`.slice(0, 200) : '')
    setError(''); setLoadFailed(false); setLoading(true)
    api.listTaskClassExamples(image.task_id).then((data) => { if (active) setExamples(data) })
      .catch((reason) => { if (active) { setLoadFailed(true); setError(reason instanceof Error ? reason.message : '示例图数量加载失败') } })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [open, image.frame_id, image.task_id])
  const count = exampleCount(examples, classKey)
  const selectClass = (next: string) => {
    setClassKey(next); setShapeIds(shapeIdsForClass(groups, next))
    setCaption(`来自标注审核：${displayNames[next] || next}`.slice(0, 200)); if (!loadFailed) setError('')
  }
  const save = async () => {
    if (!classKey || !shapeIds.length || !caption.trim() || count >= 3) return
    setSaving(true); setError('')
    try {
      const error = await saveAnnotationExample(
        () => api.createTaskClassExampleFromAnnotation(image.task_id, { frame_id: image.frame_id, class_key: classKey, shape_ids: shapeIds, caption: caption.trim() }),
        (example) => { message.success('已设为类别示例图'); onSaved(example) },
      )
      if (error) setError(error)
    }
    finally { setSaving(false) }
  }
  return <Modal title="设为任务类别示例图" open={open} onCancel={() => { if (!saving) onCancel() }} onOk={() => void save()} okText="保存示例图" confirmLoading={saving} okButtonProps={{ disabled: saving || !canSaveAnnotationExample({ loading, loadFailed, classKey, shapeIds, caption, count }) }} width="min(640px, calc(100vw - 24px))" destroyOnHidden>
    <p>将复制当前图片和所选轮廓为任务类别示例图，不影响标注和已发布数据集；以后修改标注不会同步到示例图。</p>
    <div style={{ display: 'flex', gap: 12, minWidth: 0, alignItems: 'center' }}><img src={api.getAnnotationThumbnailUrl(image.frame_id)} alt="当前图片缩略图" style={{ width: 100, height: 75, objectFit: 'contain', flexShrink: 0 }} /><strong style={{ minWidth: 0, overflowWrap: 'anywhere' }}>{imageContextTitle(image)}</strong></div>
    {loading ? <Spin /> : !keys.length ? <Alert type="info" showIcon message="暂无已确认标注" /> : <>
      <p>选择示例类别</p><Radio.Group value={classKey} onChange={(event) => selectClass(event.target.value)} disabled={saving} style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
        {keys.map((key) => <Radio key={key} value={key}>{displayNames[key] || key}（{groups[key].length} 个轮廓）</Radio>)}
      </Radio.Group>
      <p>已保存 {count}/3 张示例图</p>{count >= 3 && <Alert type="warning" showIcon message="该类别已有 3 张示例图，请先删除已有示例图" />}
      <p>选择要复制的已确认轮廓（至少一个）</p><Checkbox.Group value={shapeIds} onChange={(values) => setShapeIds(values.map(String))} disabled={saving} style={{ display: 'flex', flexDirection: 'column', gap: 6 }} options={(groups[classKey] ?? []).map((shape, index) => ({ value: shape.id, label: `轮廓 ${index + 1} · ${shape.shape_type === 'box' ? '矩形' : '多边形'}` }))} />
      <p>示例说明（必填，最多 200 字）</p><Input.TextArea value={caption} onChange={(event) => setCaption(event.target.value)} disabled={saving} maxLength={200} showCount autoSize={{ minRows: 2, maxRows: 4 }} />
    </>}
    {error && <Alert type="error" showIcon message={error} />}
  </Modal>
}
