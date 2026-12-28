import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import './annotationOnboardingTour.css'

export const ANNOTATION_TOUR_KEY = 'trainforge.annotationTour.v1'
export function shouldShowAnnotationTour(): boolean {
  try { return window.localStorage.getItem(ANNOTATION_TOUR_KEY) !== 'done' } catch { return true }
}
export function rememberAnnotationTour(remember: boolean): void {
  try {
    if (remember) window.localStorage.setItem(ANNOTATION_TOUR_KEY, 'done')
    else window.localStorage.removeItem(ANNOTATION_TOUR_KEY)
  } catch { /* Storage may be unavailable in private browsing. */ }
}
export function annotationTourSteps(taskType?: string) {
  const tools = taskType === 'detect'
    ? '检测任务用矩形（B）拖拽画框。模型预标注生成草稿后，记得逐条核对。'
    : taskType === 'segment'
      ? '分割任务用多边形（P）逐点画，或用智能分割（S）辅助。模型预标注生成草稿后，记得逐条核对。'
      : '检测任务用矩形（B）拖拽画框；分割任务用多边形（P）逐点画或智能分割（S）辅助。模型预标注生成草稿后需核对。'
  return [
    { title: '欢迎来到标注工作台', text: '一张图片要经过待标注 → 待审核 → 已审核，审核通过后才会进入导出数据集。跟着 6 步，30 秒学会画框和审核。', tip: '先标注，再审核', target: '' },
    { title: '挑选要标注的图片', text: '按待标注、待审核、已审核筛选，点一张图片切换画布。', tip: '左侧图片列表', target: 'queue' },
    { title: '使用标注工具', text: tools, tip: '选择工具后在画布操作', target: 'tools' },
    { title: '核对对象与属性', text: '核对类别和轮廓，可改类别、删除；预标注草稿要逐条确认或拒绝。', tip: '对象列表与属性', target: 'inspector' },
    { title: '审核图片', text: '确认无误点「审核通过」，审核后图片只读；画错可「退回修改」。', tip: '审核通过后才能导出', target: 'review' },
    { title: '参考类别示例', text: '拿不准时点顶部「类别示例」查看真实示例和轮廓；审核后的典型图可点「设为示例图」复用，只复制选中的类别和轮廓。', tip: '示例帮助保持标注一致', target: 'examples' },
  ]
}

type Rect = { top: number; left: number; width: number; height: number }
export function visibleTourRect(rect: Rect, width: number, height: number): Rect | null {
  const left = Math.max(0, rect.left), top = Math.max(0, rect.top)
  const right = Math.min(width, rect.left + rect.width), bottom = Math.min(height, rect.top + rect.height)
  return right > left && bottom > top ? { left, top, width: right - left, height: bottom - top } : null
}

export function AnnotationOnboardingTour({ taskType, onClose }: { taskType?: string; onClose: () => void }) {
  const [step, setStep] = useState(0)
  const [remember, setRemember] = useState(true)
  const [rect, setRect] = useState<Rect | null>(null)
  const [viewport, setViewport] = useState(() => ({ width: window.innerWidth, height: window.innerHeight }))
  const card = useRef<HTMLDivElement>(null)
  const titleId = useId()
  const steps = annotationTourSteps(taskType)
  const current = steps[step]
  const finish = (save: boolean) => { rememberAnnotationTour(save); onClose() }

  useEffect(() => {
    card.current?.focus()
    const key = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); finish(true) }
    }
    window.addEventListener('keydown', key, true)
    return () => window.removeEventListener('keydown', key, true)
  // The parent closes the tour; the escape handler intentionally always remembers a skip.
  }, [])

  useLayoutEffect(() => {
    let frame = 0
    const update = () => {
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(() => {
        const width = window.innerWidth, height = window.innerHeight
        setViewport({ width, height })
        const target = current.target ? document.querySelector(`[data-tour="${current.target}"]`) : null
        setRect(target ? visibleTourRect(target.getBoundingClientRect(), width, height) : null)
      })
    }
    update()
    window.addEventListener('resize', update)
    window.addEventListener('scroll', update, true)
    return () => { cancelAnimationFrame(frame); window.removeEventListener('resize', update); window.removeEventListener('scroll', update, true) }
  }, [current.target])

  const cardWidth = Math.min(380, viewport.width - 32)
  const left = rect ? Math.max(16, Math.min(viewport.width - cardWidth - 16, rect.left + rect.width / 2 - cardWidth / 2)) : (viewport.width - cardWidth) / 2
  // Use actual card height so the explanation stays inside short viewports too.
  const cardHeight = card.current?.offsetHeight || 310
  const below = rect && rect.top + rect.height + 16 + cardHeight <= viewport.height - 16
  const top = rect ? Math.max(16, Math.min(viewport.height - cardHeight - 16, below ? rect.top + rect.height + 16 : rect.top - cardHeight - 16)) : Math.max(16, (viewport.height - cardHeight) / 2)

  return createPortal(<div className="annotation-tour-layer">
    {rect ? <div className="annotation-tour-spotlight" style={{ left: rect.left, top: rect.top, width: rect.width, height: rect.height }} /> : <div className="annotation-tour-dim" />}
    <div ref={card} tabIndex={-1} role="dialog" aria-modal="true" aria-labelledby={titleId} className="annotation-tour-card" style={{ left, top, width: cardWidth }}>
      <span className="annotation-tour-badge">新手引导 · {step + 1}/6</span>
      <h2 id={titleId}>{current.title}</h2>
      <p>{current.text}</p>
      <span className="annotation-tour-tip">{current.tip}</span>
      <div className="annotation-tour-progress" aria-live="polite" aria-label={`第 ${step + 1} 步，共 6 步`}>
        {steps.map((item, index) => <span key={item.title} className={index === step ? 'active' : ''} />)}
        <span className="annotation-tour-sr">第 {step + 1} 步，共 6 步</span>
      </div>
      {(step === 0 || step === steps.length - 1) && <label className="annotation-tour-remember"><input type="checkbox" checked={remember} onChange={(event) => setRemember(event.target.checked)} />下次不再自动显示</label>}
      <div className="annotation-tour-actions">
        <button type="button" className="annotation-tour-skip" onClick={() => finish(true)}>跳过引导</button>
        <span />
        {step > 0 && <button type="button" onClick={() => setStep(step - 1)}>上一步</button>}
        <button type="button" className="annotation-tour-primary" onClick={() => step === steps.length - 1 ? finish(remember) : setStep(step + 1)}>{step === steps.length - 1 ? '开始标注' : '下一步'}</button>
      </div>
    </div>
  </div>, document.body)
}
