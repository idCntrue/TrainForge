import { useEffect, useRef, useState } from 'react'
import { Button, message, Tag } from 'antd'
import { FileVideo, Trash2, Upload } from 'lucide-react'
import { fileKind, formatFileSize, inferenceAccept, sourceSummary, validateCandidate, validateVideoDuration } from './inferenceFiles'

function videoDuration(file: File): Promise<number> {
  return new Promise((resolve, reject) => {
    const video = document.createElement('video')
    const url = URL.createObjectURL(file)
    const timer = window.setTimeout(() => done(), 10000)
    function done(duration?: number) {
      window.clearTimeout(timer)
      video.removeAttribute('src'); video.load(); URL.revokeObjectURL(url)
      if (duration != null && Number.isFinite(duration)) resolve(duration)
      else reject(new Error('无法读取视频时长'))
    }
    video.preload = 'metadata'
    video.onloadedmetadata = () => done(video.duration)
    video.onerror = () => done()
    video.src = url
  })
}

function SourcePreview({ file }: { file: File }) {
  const [url, setUrl] = useState('')
  useEffect(() => {
    if (fileKind(file.name) !== 'image') return
    const next = URL.createObjectURL(file); setUrl(next)
    return () => URL.revokeObjectURL(next)
  }, [file])
  return url ? <img src={url} alt="" /> : <FileVideo size={19} />
}

export function InferenceSourcePicker({ files, onChange, disabled, onPendingChange }: { files: File[]; onChange: (files: File[]) => void; disabled: boolean; onPendingChange: (pending: boolean) => void }) {
  const current = useRef(files)
  const queue = useRef(Promise.resolve())
  const pendingCount = useRef(0)
  const generation = useRef(0)
  const input = useRef<HTMLInputElement>(null)
  const [durations, setDurations] = useState<Map<File, number>>(() => new Map())
  useEffect(() => { current.current = files }, [files])
  const replace = (next: File[]) => { current.current = next; onChange(next) }
  const add = (incoming: File[]) => {
    const ticket = generation.current
    pendingCount.current += 1; onPendingChange(true)
    queue.current = queue.current.then(async () => {
      for (const file of incoming) {
        if (ticket !== generation.current) return
        let error = validateCandidate(file, current.current)
        if (!error && fileKind(file.name) === 'video') {
          try { const duration = await videoDuration(file); error = validateVideoDuration(duration); if (!error) setDurations((current) => new Map(current).set(file, duration)) }
          catch { error = '无法读取视频时长' }
        }
        if (ticket !== generation.current) return
        if (error) { void message.warning(`${file.name}：${error}`); continue }
        replace([...current.current, file])
      }
    }).finally(() => { pendingCount.current -= 1; if (!pendingCount.current) onPendingChange(false) })
  }
  return <div className="inference-source-picker">
    <div className="inference-source-drop" onDragOver={(event) => event.preventDefault()} onDrop={(event) => { event.preventDefault(); if (!disabled) add(Array.from(event.dataTransfer.files)) }}>
      <input ref={input} type="file" multiple accept={inferenceAccept} disabled={disabled} hidden onChange={(event) => { add(Array.from(event.target.files ?? [])); event.target.value = '' }} />
      <Upload size={17} /><span>拖入图片或视频，支持多次追加</span><Button size="small" disabled={disabled} onClick={() => input.current?.click()}>选择文件</Button>
    </div>
    <div className="inference-source-summary"><span>共 {sourceSummary(files.map((file) => file.name))} · 总大小 {formatFileSize(files.reduce((sum, file) => sum + file.size, 0))}</span><Button type="link" size="small" disabled={disabled || !files.length} onClick={() => { generation.current += 1; replace([]) }}>清空</Button></div>
    {files.length > 0 && <div className="inference-source-list">{files.map((file, index) => <div className="inference-source-row" key={`${file.name}-${file.size}-${index}`}>
      <span className="inference-source-thumb"><SourcePreview file={file} /></span><span className="inference-source-name" title={file.name}>{file.name}</span><Tag>{fileKind(file.name) === 'video' ? `视频 ${Math.round(durations.get(file) ?? 0)} 秒` : '图片'}</Tag><small>{formatFileSize(file.size)}</small><Button type="text" size="small" disabled={disabled} aria-label={`移除 ${file.name}`} icon={<Trash2 size={14} />} onClick={() => replace(current.current.filter((_, i) => i !== index))} />
    </div>)}</div>}
  </div>
}
