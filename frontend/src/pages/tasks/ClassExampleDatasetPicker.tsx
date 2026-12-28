import { parseServerTime } from '../../time'
import { useEffect, useState } from 'react'
import { Alert, Empty, Input, Modal, Select, Spin } from 'antd'
import { api, type DatasetReleaseSummary } from '../../api'
import { EXAMPLE_IMAGE_EXTENSIONS, MAX_EXAMPLE_FILE_BYTES } from './classExamplePresentation'

export type DatasetExampleSelection = { releaseId: string; imagePath: string }
export type DatasetImage = { path: string; name: string; size_bytes: number }
export function allowedDatasetImage(image: DatasetImage): boolean {
  return image.size_bytes > 0 && image.size_bytes <= MAX_EXAMPLE_FILE_BYTES && EXAMPLE_IMAGE_EXTENSIONS.some((extension) => image.path.toLowerCase().endsWith(extension))
}
export function publishedTaskReleases(releases: DatasetReleaseSummary[], taskId: string): DatasetReleaseSummary[] {
  return releases.filter((release) => release.task_id === taskId && release.status === 'published').sort((a, b) => parseServerTime(b.created_at) - parseServerTime(a.created_at))
}

function Preview({ releaseId, image }: { releaseId: string; image: DatasetImage }) {
  const [failed, setFailed] = useState(false)
  return failed ? <span>图片加载失败</span> : <img src={api.getDatasetReleaseImageUrl(releaseId, image.path)} alt="" loading="lazy" onError={() => setFailed(true)} />
}

export function ClassExampleDatasetPicker({ open, taskId, onCancel, onSelect }: { open: boolean; taskId: string; onCancel: () => void; onSelect: (selection: DatasetExampleSelection) => void }) {
  const [releases, setReleases] = useState<DatasetReleaseSummary[]>([])
  const [releaseId, setReleaseId] = useState<string>()
  const [images, setImages] = useState<DatasetImage[]>([])
  const [selected, setSelected] = useState<string>()
  const [query, setQuery] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    if (!open) return
    let active = true
    setLoading(true); setError(''); setImages([]); setSelected(undefined); setQuery(''); setReleaseId(undefined)
    api.releases().then((value) => { if (!active) return; const available = publishedTaskReleases(value, taskId); setReleases(available); setReleaseId(available[0]?.id) })
      .catch((reason) => { if (active) setError(reason instanceof Error ? reason.message : '数据集加载失败') })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [open, taskId])
  useEffect(() => {
    if (!open || !releaseId) return
    let active = true
    setLoading(true); setImages([]); setSelected(undefined); setError('')
    api.listDatasetReleaseImages(releaseId).then((value) => { if (active) setImages(value.filter(allowedDatasetImage)) })
      .catch((reason) => { if (active) setError(reason instanceof Error ? reason.message : '图片加载失败') })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [open, releaseId])
  const visible = images.filter((image) => image.path.toLocaleLowerCase().includes(query.toLocaleLowerCase()))
  return <Modal title="从数据集选择图片" open={open} onCancel={onCancel} okText="使用所选图片" okButtonProps={{ disabled: !selected || !releaseId }} onOk={() => { if (releaseId && selected) onSelect({ releaseId, imagePath: selected }) }} width={800} destroyOnHidden>
    <p>保存时会复制为任务示例图，不引用、不修改原数据集文件。</p>
    <Select style={{ width: '100%' }} placeholder="选择数据集版本" value={releaseId} onChange={setReleaseId} options={releases.map((release) => ({ value: release.id, label: `${release.version} · ${release.display_name || release.id}` }))} />
    <Input.Search style={{ margin: '12px 0' }} placeholder="按文件名或路径搜索" value={query} onChange={(event) => setQuery(event.target.value)} allowClear />
    {error && <Alert type="error" showIcon message={error} />}
    {loading ? <Spin /> : !releases.length ? <Empty description="当前任务没有已发布的数据集版本" /> : !visible.length ? <Empty description="没有符合条件的图片（支持 JPG、PNG、WebP，最大 5 MB）" /> : <div className="class-example-dataset-grid">{visible.map((image) => <button type="button" className={selected === image.path ? 'is-selected' : ''} key={`${releaseId}-${image.path}`} onClick={() => setSelected(image.path)} aria-pressed={selected === image.path} title={image.path}><Preview releaseId={releaseId!} image={image} /><span>{image.path}</span></button>)}</div>}
  </Modal>
}
