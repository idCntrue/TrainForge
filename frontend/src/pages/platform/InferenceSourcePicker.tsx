import { useEffect, useRef, useState } from 'react'
import { Button, message, Tag } from 'antd'
import { FileVideo, Trash2, Upload } from 'lucide-react'
import { fileKind, formatFileSize, inferenceAccept, sourceSummary, validateCandidate } from './inferenceFiles'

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
  useEffect(() => { current.current = files }, [files])
  const replace = (next: File[]) => { current.current = next; onChange(next) }
  const add = (incoming: File[]) => {
    for (const file of incoming) {
      const error = validateCandidate(file, current.current)
      if (error) { void message.warning(`${file.name}：${error}`); continue }
      replace([...current.current, file])
    }
  }
  return <div className="inference-source-picker">
    <div className="inference-source-drop" onDragOver={(event) => event.preventDefault()} onDrop={(event) => { event.preventDefault(); if (!disabled) add(Array.from(event.dataTransfer.files)) }}>
      <input ref={input} type="file" multiple accept={inferenceAccept} disabled={disabled} hidden onChange={(event) => { add(Array.from(event.target.files ?? [])); event.target.value = '' }} />
      <Upload size={17} /><span>拖入图片或视频，支持多次追加</span><Button size="small" disabled={disabled} onClick={() => input.current?.click()}>选择文件</Button>
    </div>
    <div className="inference-source-summary"><span>共 {sourceSummary(files.map((file) => file.name))} · 总大小 {formatFileSize(files.reduce((sum, file) => sum + file.size, 0))}</span><Button type="link" size="small" disabled={disabled || !files.length} onClick={() => replace([])}>清空</Button></div>
    {files.length > 0 && <div className="inference-source-list">{files.map((file, index) => <div className="inference-source-row" key={`${file.name}-${file.size}-${index}`}>
      <span className="inference-source-thumb"><SourcePreview file={file} /></span><span className="inference-source-name" title={file.name}>{file.name}</span><Tag>{fileKind(file.name) === 'video' ? '视频' : '图片'}</Tag><small>{formatFileSize(file.size)}</small><Button type="text" size="small" disabled={disabled} aria-label={`移除 ${file.name}`} icon={<Trash2 size={14} />} onClick={() => replace(current.current.filter((_, i) => i !== index))} />
    </div>)}</div>}
  </div>
}
