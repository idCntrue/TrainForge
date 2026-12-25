import { useState } from 'react'
import { Button, Drawer, Empty, Modal, Popover, Select, Tag, Tooltip } from 'antd'
import { BookOpen, Pin, PinOff, X, ZoomIn } from 'lucide-react'

import { api, type TaskClassExample } from '../../api'
import { ClassExampleOverlay } from '../tasks/ClassExampleOverlay'
import { formatClassLabel } from './classLabels'
import { classColor } from './annotationPresentation'

export interface ClassExampleGuideContext {
  classes: string[]
  examplesByClass: Record<string, TaskClassExample[]>
  displayNames: Record<string, string>
  pinnedClassKey?: string
  onPin: (classKey: string | undefined) => void
}

function colorForClass(context: ClassExampleGuideContext, classKey: string): string {
  return classColor(Math.max(0, context.classes.indexOf(classKey)))
}

function ExampleFigure({ example, color, compact = false }: {
  example: TaskClassExample
  color: string
  compact?: boolean
}) {
  const [large, setLarge] = useState(false)
  return <figure className={`class-example-figure${compact ? ' compact' : ''}`}>
    <button type="button" className="class-example-figure-image" onClick={() => setLarge(true)} aria-label="查看大图">
      <img loading="lazy" src={api.getTaskClassExampleThumbnailUrl(example.id)} alt={example.caption ?? '类别示例'} />
      <ClassExampleOverlay shapes={example.shapes} color={color} />
      <span className="class-example-zoom"><ZoomIn size={13} />大图</span>
    </button>
    {example.caption && <figcaption>{example.caption}</figcaption>}
    <Modal
      open={large}
      footer={null}
      onCancel={() => setLarge(false)}
      width="min(920px, 96vw)"
      title={example.caption ?? '类别示例'}
      destroyOnHidden
    >
      <div className="class-example-large">
        <img src={api.getTaskClassExampleImageUrl(example.id)} alt={example.caption ?? '类别示例'} />
        <ClassExampleOverlay shapes={example.shapes} color={color} />
      </div>
    </Modal>
  </figure>
}

function ExampleCard({ classKey, context, compact = false }: {
  classKey: string
  context: ClassExampleGuideContext
  compact?: boolean
}) {
  const examples = context.examplesByClass[classKey] ?? []
  if (!examples.length) return null
  const color = colorForClass(context, classKey)
  const pinned = context.pinnedClassKey === classKey
  return <div className="class-example-card">
    <header>
      <span className="class-example-card-title">
        <i style={{ backgroundColor: color }} />
        <strong>{formatClassLabel(classKey, context.displayNames)}</strong>
        <code>{classKey}</code>
      </span>
      <Tooltip title={pinned ? '取消钉住' : '钉住示例，画框时一直可见'}>
        <Button
          size="small"
          type={pinned ? 'primary' : 'text'}
          icon={pinned ? <PinOff size={13} /> : <Pin size={13} />}
          onClick={(event) => {
            event.stopPropagation()
            context.onPin(pinned ? undefined : classKey)
          }}
        >{pinned ? '已钉住' : '钉住'}</Button>
      </Tooltip>
    </header>
    <div className="class-example-card-figures">
      {examples.map((example) => <ExampleFigure key={example.id} example={example} color={color} compact={compact} />)}
    </div>
  </div>
}

/** Small "有示例" indicator used next to class selectors and palette buttons. */
export function ClassExampleTrigger({ classKey, context, variant = 'icon' }: {
  classKey: string
  context: ClassExampleGuideContext
  variant?: 'icon' | 'palette'
}) {
  const examples = context.examplesByClass[classKey] ?? []
  const [open, setOpen] = useState(false)
  if (!examples.length) return null
  const color = colorForClass(context, classKey)
  const label = formatClassLabel(classKey, context.displayNames)
  const trigger = variant === 'palette'
    ? <button
      type="button"
      className="class-example-palette-trigger"
      aria-label={`查看 ${label} 的标注示例`}
      title="查看标注示例"
    >?</button>
    : <button
      type="button"
      className="class-example-trigger"
      aria-label={`查看 ${label} 的标注示例`}
    >
      <span className="class-example-trigger-thumb">
        <img loading="lazy" src={api.getTaskClassExampleThumbnailUrl(examples[0].id)} alt="" />
        <ClassExampleOverlay shapes={examples[0].shapes} color={color} />
      </span>
      <span className="class-example-trigger-label">示例</span>
    </button>
  return <Popover
    open={open}
    onOpenChange={(next) => setOpen(next)}
    trigger={['hover', 'click']}
    placement="leftTop"
    overlayClassName="class-example-popover"
    content={<div className="class-example-popover-body" onClick={(event) => event.stopPropagation()}><ExampleCard classKey={classKey} context={context} /></div>}
  >
    {trigger}
  </Popover>
}

export function ClassExamplesDrawer({ open, onClose, mobile, context }: {
  open: boolean
  onClose: () => void
  mobile: boolean
  context: ClassExampleGuideContext
}) {
  const classes = context.classes.filter((name) => (context.examplesByClass[name] ?? []).length > 0)
  return <Drawer
    title={`标注示例${classes.length ? `（${classes.length} 类）` : ''}`}
    open={open}
    onClose={onClose}
    width={mobile ? '100%' : 'min(760px, 94vw)'}
    height={mobile ? '82vh' : undefined}
    placement={mobile ? 'bottom' : 'right'}
    className="class-examples-drawer"
  >
    {!classes.length
      ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="当前任务还没有配置类别示例" />
      : <div className="class-examples-gallery">
        <p className="class-examples-gallery-tip">示例图里的轮廓是手工画出的标注范围，照着标同样位置的物体。按 <kbd>?</kbd> 可随时开关本面板。</p>
        {classes.map((classKey) => <section key={classKey} className="class-examples-gallery-section">
          <h3><i style={{ backgroundColor: colorForClass(context, classKey) }} />{formatClassLabel(classKey, context.displayNames)} <code>{classKey}</code></h3>
          <ExampleCard classKey={classKey} context={context} />
        </section>)}
      </div>}
  </Drawer>
}

/** Floating reference panel pinned to the canvas corner while drawing. */
export function ClassExamplePin({ context, onClose }: {
  context: ClassExampleGuideContext
  onClose: () => void
}) {
  const available = context.classes.filter((name) => (context.examplesByClass[name] ?? []).length > 0)
  const active = context.pinnedClassKey && available.includes(context.pinnedClassKey)
    ? context.pinnedClassKey
    : available[0]
  if (!active) return null
  return <aside className="class-example-pin" aria-label="钉住的标注示例">
    <div className="class-example-pin-head">
      <span><Pin size={13} />标注示例</span>
      <Select
        size="small"
        value={active}
        onChange={(value) => context.onPin(value)}
        options={available.map((name) => ({ value: name, label: formatClassLabel(name, context.displayNames) }))}
        popupMatchSelectWidth={false}
      />
      <Button size="small" type="text" icon={<X size={14} />} aria-label="关闭钉住的示例" onClick={onClose} />
    </div>
    <div className="class-example-pin-body">
      <ExampleCard classKey={active} context={context} compact />
    </div>
  </aside>
}

/** Header entry button; hidden when the task has no examples. */
export function ClassExamplesEntryButton({ context, onClick, small }: {
  context: ClassExampleGuideContext
  onClick: () => void
  small?: boolean
}) {
  const count = context.classes.filter((name) => (context.examplesByClass[name] ?? []).length > 0).length
  if (!count) return null
  return <Tooltip title="查看各类别的标注示例 (?)">
    <Button icon={<BookOpen size={15} />} onClick={onClick} size={small ? 'small' : 'middle'}>
      标注示例<Tag className="class-examples-entry-count">{count}</Tag>
    </Button>
  </Tooltip>
}
