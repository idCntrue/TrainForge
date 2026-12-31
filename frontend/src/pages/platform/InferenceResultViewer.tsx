import { useEffect, useRef, useState } from 'react'
import { Button, Drawer, Empty, Switch, Tabs, Tooltip, Typography, message } from 'antd'
import { Braces, ChevronLeft, ChevronRight, Download } from 'lucide-react'

import { api, type FalseAlarmResult } from '../../api'
import type { InferenceRun } from '../../platform/types'
import { HardExampleActions } from './HardExampleActions'
import { estimateVideoFrame } from './inferenceFramePosition'
import { buildArtifactDownloads, downloadFilename, fileKind } from './inferenceFiles'
import {
  canNavigateInferenceResults,
  canInspectInferenceRawOutput,
  clampInferenceResultIndex,
  getInferencePreviewKind,
  frameDetailsTitle,
} from './inferencePresentation'

export interface InferenceResultViewerProps {
  run: InferenceRun
  showStructuredMasks: boolean
  onStructuredMasksChange: (checked: boolean) => void
}

function resultFilename(sourceName: string) {
  return sourceName.split(/[\\/]/).pop() || sourceName
}

function downloadJson(filename: string, value: unknown) {
  const blob = new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.click()
  URL.revokeObjectURL(url)
}

export function InferenceResultViewer({
  run,
  showStructuredMasks,
  onStructuredMasksChange,
}: InferenceResultViewerProps) {
  const [falseAlarm, setFalseAlarm] = useState<FalseAlarmResult | null>(null)
  useEffect(() => {
    let cancelled = false
    setFalseAlarm(null)
    void api.listEvaluations({ kind: 'false_alarm', status: 'completed', inference_run_id: run.id, limit: 1 }).then((runs) => {
      const result = runs[0]?.result
      if (!cancelled && result?.kind === 'false_alarm') setFalseAlarm(result as FalseAlarmResult)
    }).catch(() => {})
    return () => { cancelled = true }
  }, [run.id])
  const [activeIndex, setActiveIndex] = useState(0)
  const [activeFrameIndex, setActiveFrameIndex] = useState<number | null>(null)
  const [manualFrame, setManualFrame] = useState(false)
  const [inspectorOpen, setInspectorOpen] = useState(false)
  const [pageOffset, setPageOffset] = useState(0)
  const [itemPage, setItemPage] = useState<(Awaited<ReturnType<typeof api.getInferenceRunItems>> & { runId: string }) | null>(null)
  const [pageError, setPageError] = useState('')
  const [pageLoading, setPageLoading] = useState(false)
  const [pageRetry, setPageRetry] = useState(0)
  const touchStartX = useRef<number | null>(null)
  const thumbnailRefs = useRef<Array<HTMLButtonElement | null>>([])
  const resultCount = run.results.length
  const navigable = run.mode === 'mixed' ? resultCount > 1 : canNavigateInferenceResults(run.mode, resultCount)
  const safeIndex = clampInferenceResultIndex(activeIndex, resultCount)
  const baseResult = run.results[safeIndex]

  useEffect(() => setActiveIndex(0), [run.id])
  useEffect(() => { setActiveFrameIndex(null); setManualFrame(false) }, [run.id, activeIndex])
  useEffect(() => { setPageOffset(0); setItemPage(null); setPageError('') }, [run.id, safeIndex])
  useEffect(() => {
    if (!baseResult?.itemsTruncated || baseResult.status === 'failed' || baseResult.sourceIndex == null) return
    let cancelled = false
    setPageLoading(true); setPageError(''); setItemPage(null)
    api.getInferenceRunItems(run.id, baseResult.sourceIndex, pageOffset, 50)
      .then((result) => { if (!cancelled) setItemPage({ ...result, runId: run.id }) })
      .catch((error) => { if (!cancelled) setPageError(error instanceof Error ? error.message : '逐素材结果加载失败') })
      .finally(() => { if (!cancelled) setPageLoading(false) })
    return () => { cancelled = true }
  }, [run.id, safeIndex, baseResult?.sourceIndex, baseResult?.itemsTruncated, baseResult?.status, pageOffset, pageRetry])
  useEffect(() => {
    setActiveIndex((current) => clampInferenceResultIndex(current, resultCount))
  }, [resultCount])
  useEffect(() => {
    if (!navigable) return
    thumbnailRefs.current[safeIndex]?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }, [navigable, safeIndex])

  if (!baseResult) {
    return <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="推理完成，当前阈值下未产生结果项" />
  }

  const page = itemPage?.runId === run.id && itemPage.source_index === baseResult.sourceIndex ? itemPage : null
  const first = page?.items[0]
  const activeResult = page ? {
    ...baseResult,
    frames: baseResult.kind === 'video' ? page.items.map((item, index) => ({ index: page.offset + index, detections: item.detections.length })) : undefined,
    rawItems: page.items,
    detectionItems: baseResult.kind === 'image' ? (first?.detections ?? []).map((detection) => ({ classId: detection.class_id, className: detection.class_name, confidence: detection.confidence, box: detection.box, polygon: detection.polygon })) : [],
    rawOnnxOutput: first?.raw_onnx_output && { input: first.raw_onnx_output.input, outputs: first.raw_onnx_output.outputs, previewLimit: first.raw_onnx_output.preview_limit },
    rawOnnxOutputError: first?.raw_onnx_output_error,
  } : baseResult

  const selectResult = (index: number) => setActiveIndex(clampInferenceResultIndex(index, resultCount))
  const previewKind = activeResult.kind ? (activeResult.mediaPath ? activeResult.kind : 'none') : getInferencePreviewKind(run.mode, activeResult.mediaPath)
  const mediaUrl = activeResult.mediaPath ? api.getArtifactUrl(activeResult.mediaPath) : undefined
  const sourceUrl = api.getArtifactUrl(activeResult.sourceName)
  const polygons = activeResult.detectionItems.filter((detection) => detection.polygon && detection.polygon.length >= 6)
  const filename = resultFilename(activeResult.sourceName)
  const rawOutputAvailable = canInspectInferenceRawOutput(activeResult.rawOnnxOutput, activeResult.rawOnnxOutputError)
  const parsedPayload = {
    source: activeResult.sourceName,
    detections: activeResult.detectionItems,
    inference_ms: activeResult.durationMs,
    media_path: activeResult.mediaPath ?? null,
    status: activeResult.status,
    error: activeResult.error,
    frames: activeResult.frames,
    items: activeResult.rawItems,
  }
  const imageCount = run.results.filter((result) => (result.kind ?? (run.mode === 'video' ? 'video' : fileKind(result.sourceName))) === 'image').length
  const videoCount = run.results.filter((result) => (result.kind ?? (run.mode === 'video' ? 'video' : fileKind(result.sourceName))) === 'video').length
  const failedCount = run.results.filter((result) => result.status === 'failed').length
  const downloads = buildArtifactDownloads(run.results, run.confidence)
  const downloadAll = () => {
    downloads.forEach((item, index) => {
      window.setTimeout(() => {
        const link = document.createElement('a')
        link.href = api.getArtifactUrl(item.path)
        link.download = item.filename
        document.body.appendChild(link); link.click(); link.remove()
        if (index === downloads.length - 1) message.info(`已发起 ${downloads.length} 个文件下载；浏览器若询问是否允许下载多个文件请选择允许`, 8)
      }, index * 400)
    })
  }
  const downloadMedia = async () => {
    if (!mediaUrl || !activeResult.mediaPath) return
    try {
      const response = await fetch(mediaUrl)
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      const url = URL.createObjectURL(await response.blob())
      const link = document.createElement('a')
      link.href = url; link.download = downloadFilename(activeResult.sourceName, run.confidence, activeResult.mediaPath); link.click()
      URL.revokeObjectURL(url)
    } catch (error) { window.alert(`下载失败：${error instanceof Error ? error.message : '无法读取文件'}`) }
  }

  const handleKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (!navigable) return
    if (event.key === 'ArrowLeft') {
      event.preventDefault()
      selectResult(safeIndex - 1)
    }
    if (event.key === 'ArrowRight') {
      event.preventDefault()
      selectResult(safeIndex + 1)
    }
  }

  const handleTouchEnd = (event: React.TouchEvent<HTMLDivElement>) => {
    if (!navigable || touchStartX.current === null) return
    const distance = event.changedTouches[0].clientX - touchStartX.current
    touchStartX.current = null
    if (Math.abs(distance) < 48) return
    selectResult(distance > 0 ? safeIndex - 1 : safeIndex + 1)
  }

  return <div
    className="inference-result-viewer"
    tabIndex={navigable ? 0 : -1}
    aria-label={navigable ? `批量推理结果，当前第 ${safeIndex + 1} 张，共 ${resultCount} 张` : '推理结果'}
    onKeyDown={handleKeyDown}
  >
    {falseAlarm && <p>视频误报测试：每小时 {falseAlarm.totals.alarms_per_hour ?? '—'} 次 · 每千帧 {falseAlarm.totals.alarms_per_1000_frames ?? '—'} 次（实际处理 {falseAlarm.totals.processed_frames ?? '—'} 帧）</p>}
    <div className="inference-result-summary"><span>共 {resultCount} 个素材（{imageCount} 图片 · {videoCount} 视频）｜总检出 {run.results.reduce((sum, item) => sum + item.detections, 0)} 个｜失败 {failedCount} 个</span><Button size="small" icon={<Download size={14} />} disabled={!downloads.length} onClick={downloadAll}>下载全部标注产物 ({downloads.length})</Button></div>
    <div
      className="inference-result-media"
      onTouchStart={(event) => { touchStartX.current = event.touches[0].clientX }}
      onTouchEnd={handleTouchEnd}
      onTouchCancel={() => { touchStartX.current = null }}
    >
      {previewKind === 'image' && mediaUrl && (showStructuredMasks && polygons.length ? <div className="inference-image-stage">
        <img src={sourceUrl} alt={`${filename} 原图`} />
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-label="结构化分割掩膜">
          {polygons.map((detection, index) => <polygon
            key={`${detection.classId}-${index}`}
            points={detection.polygon!.reduce<string[]>((points, value, pointIndex) => pointIndex % 2 === 0
              ? [...points, `${value * 100},${detection.polygon![pointIndex + 1] * 100}`]
              : points, []).join(' ')}
          />)}
        </svg>
      </div> : <img src={mediaUrl} alt={`${filename} 推理结果预览`} />)}
      {previewKind === 'video' && mediaUrl && <video src={mediaUrl} controls preload="metadata" playsInline onTimeUpdate={(event) => { if (!manualFrame) setActiveFrameIndex(estimateVideoFrame(event.currentTarget.currentTime, event.currentTarget.duration, activeResult.frameCount)) }} />}
      {previewKind === 'none' && <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description={activeResult.status === 'failed' ? `素材处理失败：${activeResult.error ?? '未知错误'}` : '本次结果没有可预览媒体'} />}
    </div>

    <div className="inference-result-toolbar">
      <div className="inference-result-meta">
        <strong title={filename}>{filename}</strong>
        <span>{activeResult.summary} · 推理 {activeResult.durationMs.toFixed(1)} ms</span>
      </div>
      <div className="inference-result-actions">
        <HardExampleActions run={run} result={activeResult} frameIndex={activeFrameIndex} frameSource={manualFrame ? 'manual' : activeFrameIndex === null ? 'unavailable' : 'estimated'} />
        {previewKind !== 'video' && activeResult.kind !== 'video' && run.mode !== 'video' && <label className="inference-mask-toggle">
          <Switch size="small" checked={showStructuredMasks} onChange={onStructuredMasksChange} />
          <span>结构化掩膜</span>
        </label>}
        {navigable && <div className="inference-result-pagination" aria-label="结果切换">
          <span>{safeIndex + 1} / {resultCount}</span>
          <Tooltip title="上一张">
            <Button
              icon={<ChevronLeft size={16} />}
              aria-label="上一张结果"
              disabled={safeIndex === 0}
              onClick={() => selectResult(safeIndex - 1)}
            />
          </Tooltip>
          <Tooltip title="下一张">
            <Button
              icon={<ChevronRight size={16} />}
              aria-label="下一张结果"
              disabled={safeIndex === resultCount - 1}
              onClick={() => selectResult(safeIndex + 1)}
            />
          </Tooltip>
        </div>}
        {mediaUrl && <Button icon={<Download size={15} />} href={mediaUrl} target="_blank">打开当前标注产物</Button>}
        {mediaUrl && <Button icon={<Download size={15} />} onClick={() => void downloadMedia()}>下载当前标注产物</Button>}
        <Button icon={<Braces size={15} />} onClick={() => setInspectorOpen(true)}>查看原始结构</Button>
      </div>
    </div>

    {navigable && <div className="inference-thumbnail-rail" aria-label="推理结果缩略图">
      {run.results.map((result, index) => {
        const thumbnailUrl = result.mediaPath ? api.getArtifactUrl(result.mediaPath) : undefined
        const thumbnailName = resultFilename(result.sourceName)
        const isVideo = result.kind === 'video' || (run.mode === 'video')
        return <Tooltip key={`${result.sourceName}-${index}`} title={thumbnailName}>
          <button
            ref={(element) => { thumbnailRefs.current[index] = element }}
            type="button"
            className={`inference-thumbnail${result.status === 'failed' ? ' is-failed' : ''}`}
            aria-label={`查看第 ${index + 1} 张结果：${thumbnailName}`}
            aria-current={index === safeIndex ? 'true' : undefined}
            onClick={() => selectResult(index)}
          >
            {isVideo ? <span className="inference-thumbnail-empty">视频 {result.frameCount != null ? `· ${result.frameCount} 帧` : ''}</span> : thumbnailUrl ? <img src={thumbnailUrl} alt="" loading="lazy" /> : <span className="inference-thumbnail-empty">无预览</span>}
            <span className="inference-thumbnail-result">{result.status === 'failed' ? '失败' : result.detections ? `检出 ${result.detections}` : '未检出'}</span>
            <span className="inference-thumbnail-index">{index + 1}</span>
          </button>
        </Tooltip>
      })}
    </div>}
    {baseResult.itemsTruncated && baseResult.status !== 'failed' && <div className="inference-frame-details" aria-live="polite">{pageLoading ? '正在加载素材明细…' : pageError ? <span>明细加载失败：{pageError} <Button size="small" onClick={() => setPageRetry((value) => value + 1)}>重试</Button></span> : page && <>明细 {page.total ? page.offset + 1 : 0}–{page.offset + page.items.length} / {page.total} <Button size="small" disabled={page.offset === 0} onClick={() => setPageOffset(Math.max(0, page.offset - 50))}>上一页</Button> <Button size="small" disabled={page.offset + page.items.length >= page.total} onClick={() => setPageOffset(page.offset + page.items.length)}>下一页</Button></>}</div>}
    {activeResult.kind === 'video' && !!activeResult.frames?.length && <details className="inference-frame-details"><summary>{frameDetailsTitle(activeResult.frames.length, page?.total ?? activeResult.frameCount, !!baseResult.itemsTruncated)}</summary><div>{manualFrame && <Button size="small" onClick={() => { setManualFrame(false); setActiveFrameIndex(null) }}>跟随播放位置</Button>}{activeResult.frames.map((frame) => <div key={frame.index}><Button size="small" type={activeFrameIndex === frame.index ? 'primary' : 'text'} onClick={() => { setManualFrame(true); setActiveFrameIndex(frame.index) }}>第 {frame.index + 1} 帧 · 检出 {frame.detections}</Button></div>)}</div></details>}
    {activeResult.kind !== 'video' && activeResult.detectionItems.length > 0 && <div className="inference-detection-list">{activeResult.detectionItems.map((item, index) => <div key={index}>{item.className} · {(item.confidence * 100).toFixed(1)}%</div>)}</div>}
    <Drawer title="推理原始结构" open={inspectorOpen} onClose={() => setInspectorOpen(false)} width={640} destroyOnHidden>
      <Tabs items={[
        {
          key: 'parsed',
          label: '解析后数据',
          children: <>
            <Typography.Paragraph type="secondary">平台用于绘制框、掩膜和统计信息的标准化结果。</Typography.Paragraph>
            <Button icon={<Download size={15} />} onClick={() => downloadJson(`${filename}.parsed.json`, parsedPayload)}>下载 JSON</Button>
            <Typography.Paragraph copyable={{ text: JSON.stringify(parsedPayload, null, 2) }}>
              <pre>{JSON.stringify(parsedPayload, null, 2)}</pre>
            </Typography.Paragraph>
          </>,
        },
        {
          key: 'raw-onnx',
          label: '原始 ONNX 输出',
          children: rawOutputAvailable && activeResult.rawOnnxOutput ? <>
            <Typography.Paragraph type="secondary">每个输出节点保留形状、范围和前 {activeResult.rawOnnxOutput.previewLimit} 个原始数值；完整张量不会写入结果文件。</Typography.Paragraph>
            <Button icon={<Download size={15} />} onClick={() => downloadJson(`${filename}.raw-onnx.json`, activeResult.rawOnnxOutput)}>下载 JSON</Button>
            <Typography.Paragraph copyable={{ text: JSON.stringify(activeResult.rawOnnxOutput, null, 2) }}>
              <pre>{JSON.stringify(activeResult.rawOnnxOutput, null, 2)}</pre>
            </Typography.Paragraph>
          </> : <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description={activeResult.rawOnnxOutputError ?? '该历史推理记录未保存原始 ONNX 输出。'} />,
        },
      ]} />
    </Drawer>
  </div>
}
