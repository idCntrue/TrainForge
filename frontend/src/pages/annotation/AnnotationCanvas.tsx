import { useEffect, useMemo, useRef, useState } from 'react'
import { Circle, Image as KonvaImage, Layer, Line, Rect, Stage, Text } from 'react-konva'
import { Maximize, Minus, Plus } from 'lucide-react'

import type { AnnotationImageApiResponse, AnnotationShapeApiResponse, AnnotationTool } from '../../api'
import { boxFromDrag, denormalizePoints, isPolygonClosingPoint, isShapeEditable, normalizeCanvasPoint, normalizePoints, updatePolygonVertex, type Point } from './annotationGeometry'
import { applyAnnotationImageEnhancementToPixels, isDefaultAnnotationImageEnhancement, type AnnotationImageEnhancement } from './annotationImageEnhancement'
import { shapeLabelText, shapeVisualStyle, type AnnotationObjectPresentation } from './annotationPresentation'

const MAX_ZOOM_FACTOR = 8

interface Props {
  image: AnnotationImageApiResponse
  imageUrl: string
  tool: AnnotationTool
  selectedShapeId?: string
  objects: AnnotationObjectPresentation[]
  disabled: boolean
  onSelect: (shapeId?: string) => void
  onCreate: (shapeType: 'box' | 'polygon', coordinates: number[]) => void
  onUpdate: (shape: AnnotationShapeApiResponse, coordinates: number[]) => void
  onSamPoint: (point: [number, number]) => void
  samPendingPoint?: [number, number]
  samPrompts?: Array<{ point: [number, number]; label: 0 | 1 }>
  samPreviewPolygon?: number[]
  samPreviewMode?: 'polygon' | 'pixels'
  imageEnhancement: Readonly<AnnotationImageEnhancement>
}

function clampAxis(value: number, contentSize: number, canvasSize: number): number {
  if (contentSize <= canvasSize) return (canvasSize - contentSize) / 2
  return Math.min(0, Math.max(canvasSize - contentSize, value))
}

export default function AnnotationCanvas(props: Props) {
  const containerRef = useRef<HTMLDivElement>(null)
  const [canvasSize, setCanvasSize] = useState({ width: 900, height: 600 })
  const [bitmap, setBitmap] = useState<HTMLImageElement>()
  const [displayBitmap, setDisplayBitmap] = useState<CanvasImageSource>()
  const [dragStart, setDragStart] = useState<Point>()
  const [dragEnd, setDragEnd] = useState<Point>()
  const [polygon, setPolygon] = useState<number[]>([])
  const [zoom, setZoom] = useState<'fit' | number>('fit')
  const [pan, setPan] = useState<Point>({ x: 0, y: 0 })
  const [spaceHeld, setSpaceHeld] = useState(false)
  const [panning, setPanning] = useState(false)
  const panOrigin = useRef<{ pointer: Point; pan: Point } | undefined>(undefined)

  useEffect(() => {
    const node = containerRef.current
    if (!node) return
    const update = () => setCanvasSize({ width: Math.max(320, node.clientWidth), height: Math.max(260, node.clientHeight) })
    update()
    const observer = new ResizeObserver(update)
    observer.observe(node)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const down = (event: KeyboardEvent) => {
      if (event.code !== 'Space') return
      const target = event.target as HTMLElement | null
      if (target instanceof HTMLElement && target.matches('input, textarea, [contenteditable="true"]')) return
      setSpaceHeld(true)
    }
    const up = (event: KeyboardEvent) => { if (event.code === 'Space') setSpaceHeld(false) }
    window.addEventListener('keydown', down)
    window.addEventListener('keyup', up)
    return () => { window.removeEventListener('keydown', down); window.removeEventListener('keyup', up) }
  }, [])

  useEffect(() => {
    const next = new Image()
    next.onload = () => setBitmap(next)
    next.src = props.imageUrl
    return () => { next.onload = null }
  }, [props.imageUrl])

  useEffect(() => {
    setPolygon([])
    setDragStart(undefined)
    setDragEnd(undefined)
  }, [props.image.frame_id, props.tool])

  useEffect(() => {
    setZoom('fit')
    setPan({ x: 0, y: 0 })
  }, [props.image.frame_id])

  const fitScale = useMemo(
    () => Math.min(canvasSize.width / props.image.width, canvasSize.height / props.image.height),
    [canvasSize, props.image.height, props.image.width],
  )
  const scale = zoom === 'fit' ? fitScale : zoom
  const maxScale = Math.max(fitScale * MAX_ZOOM_FACTOR, 1)
  const viewport = useMemo(() => {
    const width = props.image.width * scale
    const height = props.image.height * scale
    return {
      x: clampAxis(pan.x, width, canvasSize.width),
      y: clampAxis(pan.y, height, canvasSize.height),
      width,
      height,
      scale,
    }
  }, [canvasSize.height, canvasSize.width, pan.x, pan.y, props.image.height, props.image.width, scale])

  const zoomTo = (nextScale: number, anchor?: Point) => {
    const bounded = Math.min(maxScale, Math.max(fitScale, nextScale))
    const anchorPoint = anchor ?? { x: canvasSize.width / 2, y: canvasSize.height / 2 }
    const imageX = (anchorPoint.x - viewport.x) / viewport.width
    const imageY = (anchorPoint.y - viewport.y) / viewport.height
    setZoom(bounded)
    setPan({
      x: anchorPoint.x - imageX * props.image.width * bounded,
      y: anchorPoint.y - imageY * props.image.height * bounded,
    })
  }

  const resetZoom = () => { setZoom('fit'); setPan({ x: 0, y: 0 }) }

  const viewportRef = useRef(viewport)
  viewportRef.current = viewport

  useEffect(() => {
    const node = containerRef.current
    if (!node) return
    const wheelHandler = (event: WheelEvent) => {
      if (!bitmap) return
      event.preventDefault()
      const current = viewportRef.current
      const rect = node.getBoundingClientRect()
      const anchor = { x: event.clientX - rect.left, y: event.clientY - rect.top }
      const factor = event.deltaY < 0 ? 1.15 : 1 / 1.15
      const bounded = Math.min(maxScale, Math.max(fitScale, current.scale * factor))
      const imageX = (anchor.x - current.x) / current.width
      const imageY = (anchor.y - current.y) / current.height
      setZoom(bounded)
      setPan({
        x: anchor.x - imageX * props.image.width * bounded,
        y: anchor.y - imageY * props.image.height * bounded,
      })
    }
    node.addEventListener('wheel', wheelHandler, { passive: false })
    return () => node.removeEventListener('wheel', wheelHandler)
  }, [bitmap, fitScale, maxScale, props.image.height, props.image.width])

  useEffect(() => {
    const node = containerRef.current
    if (!node) return
    let origin: { pointer: Point; pan: Point } | undefined
    const move = (event: MouseEvent) => {
      if (!origin) return
      setPan({
        x: origin.pan.x + event.clientX - origin.pointer.x,
        y: origin.pan.y + event.clientY - origin.pointer.y,
      })
    }
    const up = () => {
      if (!origin) return
      origin = undefined
      setPanning(false)
      window.removeEventListener('mousemove', move)
      window.removeEventListener('mouseup', up)
    }
    const down = (event: MouseEvent) => {
      if (event.button !== 1) return
      event.preventDefault()
      event.stopPropagation()
      origin = {
        pointer: { x: event.clientX, y: event.clientY },
        pan: { x: viewportRef.current.x, y: viewportRef.current.y },
      }
      setPanning(true)
      window.addEventListener('mousemove', move)
      window.addEventListener('mouseup', up)
    }
    node.addEventListener('mousedown', down, true)
    return () => {
      node.removeEventListener('mousedown', down, true)
      window.removeEventListener('mousemove', move)
      window.removeEventListener('mouseup', up)
    }
  }, [])

  useEffect(() => {
    if (!bitmap) {
      setDisplayBitmap(undefined)
      return
    }
    if (isDefaultAnnotationImageEnhancement(props.imageEnhancement)) {
      setDisplayBitmap(bitmap)
      return
    }

    const timer = window.setTimeout(() => {
      const width = Math.max(1, Math.round(viewport.width))
      const height = Math.max(1, Math.round(viewport.height))
      const canvas = document.createElement('canvas')
      canvas.width = width
      canvas.height = height
      const context = canvas.getContext('2d', { willReadFrequently: true })
      if (!context) {
        setDisplayBitmap(bitmap)
        return
      }

      try {
        context.drawImage(bitmap, 0, 0, width, height)
        const imageData = context.getImageData(0, 0, width, height)
        imageData.data.set(applyAnnotationImageEnhancementToPixels(imageData.data, props.imageEnhancement))
        context.putImageData(imageData, 0, 0)
        setDisplayBitmap(canvas)
      } catch {
        setDisplayBitmap(bitmap)
      }
    }, 50)

    return () => window.clearTimeout(timer)
  }, [bitmap, props.imageEnhancement, viewport.height, viewport.width])

  const localPoint = (event: any): Point | undefined => {
    const point = event.target.getStage()?.getPointerPosition()
    if (!point) return undefined
    const local = { x: point.x - viewport.x, y: point.y - viewport.y }
    if (local.x < 0 || local.y < 0 || local.x > viewport.width || local.y > viewport.height) return undefined
    return local
  }

  const startPan = (event: any) => {
    const pointer = event.target.getStage()?.getPointerPosition()
    if (!pointer) return
    event.evt?.preventDefault?.()
    panOrigin.current = { pointer, pan: { x: viewport.x, y: viewport.y } }
    setPanning(true)
  }

  const pointerDown = (event: any) => {
    if (spaceHeld) {
      startPan(event)
      return
    }
    if (props.disabled) return
    const point = localPoint(event)
    if (!point) return
    if (props.tool === 'box') {
      setDragStart(point)
      setDragEnd(point)
    } else if (props.tool === 'polygon') {
      if (isPolygonClosingPoint(polygon, point, 10)) {
        props.onCreate('polygon', normalizePoints(polygon, viewport.width, viewport.height))
        setPolygon([])
      } else {
        setPolygon((current) => [...current, point.x, point.y])
      }
    } else if (props.tool === 'sam') {
      props.onSamPoint(normalizeCanvasPoint(point, viewport.width, viewport.height))
    } else {
      props.onSelect(undefined)
    }
  }

  const pointerMove = (event: any) => {
    if (panning && panOrigin.current) {
      const pointer = event.target.getStage()?.getPointerPosition()
      if (!pointer) return
      setPan({
        x: panOrigin.current.pan.x + pointer.x - panOrigin.current.pointer.x,
        y: panOrigin.current.pan.y + pointer.y - panOrigin.current.pointer.y,
      })
      return
    }
    if (props.tool !== 'box' || !dragStart) return
    const point = localPoint(event)
    if (point) setDragEnd(point)
  }

  const pointerUp = () => {
    if (panning) {
      setPanning(false)
      panOrigin.current = undefined
      return
    }
    if (props.tool === 'box' && dragStart && dragEnd && Math.hypot(dragEnd.x - dragStart.x, dragEnd.y - dragStart.y) >= 4) {
      props.onCreate('box', boxFromDrag(dragStart, dragEnd, viewport.width, viewport.height))
    }
    setDragStart(undefined)
    setDragEnd(undefined)
  }

  return (
    <div className={`annotation-canvas-host${panning ? ' panning' : ''}${spaceHeld ? ' pan-ready' : ''}`} ref={containerRef} style={{ aspectRatio: `${props.image.width} / ${props.image.height}` }} onContextMenu={(event) => event.preventDefault()}>
      <Stage width={canvasSize.width} height={canvasSize.height} onMouseDown={pointerDown} onMouseMove={pointerMove} onMouseUp={pointerUp}>
        <Layer>
          <Rect x={0} y={0} width={canvasSize.width} height={canvasSize.height} fill="#101715" />
          {displayBitmap && <KonvaImage image={displayBitmap} x={viewport.x} y={viewport.y} width={viewport.width} height={viewport.height} listening={false} />}
          {props.objects.map((object) => (
            <PersistedShape key={object.id} object={object} viewport={viewport} selected={object.id === props.selectedShapeId} editable={isShapeEditable(props.tool, props.disabled) && !spaceHeld} listening={!spaceHeld} onSelect={props.onSelect} onUpdate={props.onUpdate} />
          ))}
          {dragStart && dragEnd && <Rect x={viewport.x + Math.min(dragStart.x, dragEnd.x)} y={viewport.y + Math.min(dragStart.y, dragEnd.y)} width={Math.abs(dragEnd.x - dragStart.x)} height={Math.abs(dragEnd.y - dragStart.y)} stroke="#53d6b4" strokeWidth={2} dash={[6, 4]} />}
          {polygon.length > 0 && <>
            <Line points={polygon.map((value, index) => value + (index % 2 === 0 ? viewport.x : viewport.y))} stroke="#f4c75b" strokeWidth={2} />
            {Array.from({ length: polygon.length / 2 }, (_, index) => <Circle key={index} x={viewport.x + polygon[index * 2]} y={viewport.y + polygon[index * 2 + 1]} radius={index === 0 ? 6 : 4} fill={index === 0 ? '#f4c75b' : '#fff'} />)}
          </>}
          {props.samPendingPoint && <>
            <Circle x={viewport.x + props.samPendingPoint[0] * viewport.width} y={viewport.y + props.samPendingPoint[1] * viewport.height} radius={9} fill="rgba(22,119,255,.22)" stroke="#58a6ff" strokeWidth={2} listening={false} />
            <Circle x={viewport.x + props.samPendingPoint[0] * viewport.width} y={viewport.y + props.samPendingPoint[1] * viewport.height} radius={3} fill="#fff" listening={false} />
          </>}
          {props.samPreviewPolygon && <Line points={denormalizePoints(props.samPreviewPolygon, viewport.width, viewport.height).map((value, index) => value + (index % 2 === 0 ? viewport.x : viewport.y))} closed fill={props.samPreviewMode === 'pixels' ? 'rgba(123,92,255,.38)' : 'rgba(123,92,255,.18)'} stroke="#7b5cff" strokeWidth={2} listening={false} />}
          {props.samPrompts?.map((prompt, index) => <Circle key={`${prompt.label}-${index}`} x={viewport.x + prompt.point[0] * viewport.width} y={viewport.y + prompt.point[1] * viewport.height} radius={6} fill={prompt.label === 1 ? '#22a06b' : '#e5484d'} stroke="#fff" strokeWidth={2} listening={false} />)}
        </Layer>
      </Stage>
      {bitmap && <div className="annotation-zoom-controls">
        <button type="button" onClick={() => zoomTo(viewport.scale / 1.25)} disabled={viewport.scale <= fitScale + 0.001} aria-label="缩小"><Minus size={14} /></button>
        <span>{Math.round((viewport.scale / fitScale) * 100)}%</span>
        <button type="button" onClick={() => zoomTo(viewport.scale * 1.25)} disabled={viewport.scale >= maxScale - 0.001} aria-label="放大"><Plus size={14} /></button>
        <button type="button" onClick={resetZoom} aria-label="适应窗口" title="适应窗口 (F)"><Maximize size={14} /></button>
      </div>}
    </div>
  )
}

function PersistedShape({ object, viewport, selected, editable, listening, onSelect, onUpdate }: { object: AnnotationObjectPresentation; viewport: { x: number; y: number; width: number; height: number }; selected: boolean; editable: boolean; listening: boolean; onSelect: (id?: string) => void; onUpdate: (shape: AnnotationShapeApiResponse, coordinates: number[]) => void }) {
  const { shape } = object
  const draft = shape.status === 'draft'
  const visual = shapeVisualStyle(object.color, selected, draft)
  const label = shapeLabelText(object)
  const selectShape = (event: any) => { event.cancelBubble = true; onSelect(shape.id) }
  if (shape.shape_type === 'box') {
    const [cx, cy, width, height] = shape.coordinates
    return <>
      <Rect
        x={viewport.x + (cx - width / 2) * viewport.width}
        y={viewport.y + (cy - height / 2) * viewport.height}
        width={width * viewport.width}
        height={height * viewport.height}
        stroke={visual.classStroke}
        fill={visual.fill}
        strokeWidth={visual.strokeWidth}
        dash={visual.dash}
        listening={listening}
        draggable={editable}
        onMouseDown={selectShape}
        onClick={selectShape}
        onDragEnd={(event) => onUpdate(shape, [
          (event.target.x() - viewport.x + event.target.width() / 2) / viewport.width,
          (event.target.y() - viewport.y + event.target.height() / 2) / viewport.height,
          width,
          height,
        ])}
      />
      {selected && <Rect
        x={viewport.x + (cx - width / 2) * viewport.width - 3}
        y={viewport.y + (cy - height / 2) * viewport.height - 3}
        width={width * viewport.width + 6}
        height={height * viewport.height + 6}
        stroke={visual.selectionStroke}
        strokeWidth={2}
        dash={[7, 4]}
        listening={false}
      />}
      <ShapeLabel x={viewport.x + (cx - width / 2) * viewport.width} y={viewport.y + (cy - height / 2) * viewport.height} text={label} color={object.color} dashed={draft} minX={viewport.x + 2} maxX={viewport.x + viewport.width - 2} />
    </>
  }

  const points = denormalizePoints(shape.coordinates, viewport.width, viewport.height)
  const stagePoints = points.map((value, index) => value + (index % 2 === 0 ? viewport.x : viewport.y))
  return <>
    <Line points={stagePoints} closed fill={visual.fill} stroke={visual.classStroke} strokeWidth={visual.strokeWidth} dash={visual.dash} listening={listening} onMouseDown={selectShape} onClick={selectShape} />
    {selected && <Line points={stagePoints} closed stroke={visual.selectionStroke} strokeWidth={2} dash={[7, 4]} listening={false} />}
    <ShapeLabel x={Math.min(...stagePoints.filter((_, index) => index % 2 === 0))} y={Math.min(...stagePoints.filter((_, index) => index % 2 === 1))} text={label} color={object.color} dashed={draft} minX={viewport.x + 2} maxX={viewport.x + viewport.width - 2} />
    {selected && editable && Array.from({ length: points.length / 2 }, (_, index) => (
      <Circle key={index} x={viewport.x + points[index * 2]} y={viewport.y + points[index * 2 + 1]} radius={6} fill="#fff" stroke={visual.selectionStroke} strokeWidth={2} draggable onMouseDown={selectShape} onDragStart={selectShape} onDragEnd={(event) => {
        event.cancelBubble = true
        const updated = updatePolygonVertex(points, index, { x: event.target.x() - viewport.x, y: event.target.y() - viewport.y })
        onUpdate(shape, normalizePoints(updated, viewport.width, viewport.height))
      }} />
    ))}
  </>
}

function ShapeLabel({ x, y, text, color, dashed = false, minX, maxX }: { x: number; y: number; text: string; color: string; dashed?: boolean; minX: number; maxX: number }) {
  const width = Math.max(58, Math.min(260, text.length * 7 + 12))
  const left = Math.max(minX, Math.min(x, maxX - width))
  return <>
    <Rect x={left} y={Math.max(2, y - 22)} width={width} height={20} fill={color} opacity={dashed ? 0.72 : 1} cornerRadius={2} listening={false} />
    <Text x={left + 6} y={Math.max(5, y - 19)} width={width - 12} height={14} text={text} fill="#fff" fontSize={12} wrap="none" ellipsis listening={false} />
  </>
}
