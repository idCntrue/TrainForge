import { useEffect, useRef, useState } from 'react'
import { Button, message } from 'antd'
import { FileVideo, Trash2, Upload } from 'lucide-react'
import { fileKind, formatFileSize, inferenceAccept, validateCandidate } from './inferenceFiles'

function SourcePreview({ file }: { file: File }) {
  const [url, setUrl] = useState('')
  useEffect(() => {
    if (fileKind(file.name) !== 'image') return
    const next = URL.createObjectURL(file); setUrl(next)
    return () => URL.revokeObjectURL(next)
  }, [file])
  return url ? <img src={url} alt="" /> : <FileVideo size={19} />
}

export function InferenceSourcePicker({ files, onChange, disabled }: { files: File[]; onChange: (files: File[]) => void; disabled: boolean }) {
  const current = useRef(files)
  const input = useRef<HTMLInputElement>(null)
  const dragDepth = useRef(0)
  const [dragging, setDragging] = useState(false)
  useEffect(() => { current.current = files }, [files])
  const replace = (next: File[]) => { current.current = next; onChange(next) }
  const add = (incoming: File[]) => {
    for (const file of incoming) {
      const error = validateCandidate(file, current.current)
      if (error) { void message.warning(`${file.name}：${error}`); continue }
      replace([...current.current, file])
    }
  }
  const imageCount = files.filter((file) => fileKind(file.name) === 'image').length
  const videoCount = files.length - imageCount
  return <div className="inference-source-picker">
    <input className="inference-source-input" ref={input} type="file" multiple accept={inferenceAccept} disabled={disabled} aria-label="选择图片或视频素材" tabIndex={-1} onChange={(event) => { add(Array.from(event.target.files ?? [])); event.target.value = '' }} />
    <button type="button" className={`inference-source-drop${dragging ? ' is-dragging' : ''}`} disabled={disabled} aria-label="选择或拖入图片和视频素材" onClick={() => input.current?.click()}
      onDragEnter={(event) => { event.preventDefault(); if (!disabled) { dragDepth.current += 1; setDragging(true) } }}
      onDragOver={(event) => event.preventDefault()}
      onDragLeave={(event) => { event.preventDefault(); dragDepth.current = Math.max(0, dragDepth.current - 1); if (!dragDepth.current) setDragging(false) }}
      onDrop={(event) => { event.preventDefault(); dragDepth.current = 0; setDragging(false); if (!disabled) add(Array.from(event.dataTransfer.files)) }}>
      <span className="inference-source-upload-icon"><Upload size={18} /></span>
      <span className="inference-source-drop-copy"><strong>拖入图片或视频，或点击选择文件</strong><small>支持多选、可多次追加 · 图片最多 200 张 · 视频最多 10 个</small></span>
    </button>
    <div className={`inference-source-summary${files.length ? '' : ' is-empty'}`}><span>共 {files.length} 个素材 · {imageCount} 张图片 · {videoCount} 个视频 · 总大小 {formatFileSize(files.reduce((sum, file) => sum + file.size, 0))}</span><Button type="link" size="small" disabled={disabled || !files.length} onClick={() => replace([])}>清空</Button></div>
    {files.length > 0 && <div className="inference-source-list">{files.map((file, index) => <div className="inference-source-row" key={`${file.name}-${file.size}-${index}`}>
      <span className="inference-source-thumb"><SourcePreview file={file} />{fileKind(file.name) === 'video' && <span className="inference-source-video-badge">视频</span>}</span>
      <span className="inference-source-details"><strong className="inference-source-name" title={file.name}>{file.name}</strong><span className="inference-source-meta"><span className="inference-source-type">{fileKind(file.name) === 'video' ? '视频' : '图片'}</span><small>{formatFileSize(file.size)}</small></span></span>
      <Button className="inference-source-remove" type="text" size="small" disabled={disabled} aria-label={`移除 ${file.name}`} icon={<Trash2 size={14} />} onClick={() => replace(current.current.filter((_, i) => i !== index))} />
    </div>)}</div>}
  </div>
}
