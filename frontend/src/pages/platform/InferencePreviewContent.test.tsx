import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { InferencePreviewContent } from './InferencePreviewContent'
import { createPreviewRequestTracker } from './inferencePreviewState'

describe('inference detail preview', () => {
  const props = { running: false, onRetry: vi.fn(), showStructuredMasks: false, onStructuredMasksChange: vi.fn() }
  it('shows loading before the empty state, then an error with retry', () => {
    const loading = renderToStaticMarkup(<InferencePreviewContent {...props} loading />)
    expect(loading).toContain('正在加载推理结果')
    expect(loading).not.toContain('提交推理后在此查看真实结果')
    const failed = renderToStaticMarkup(<InferencePreviewContent {...props} loading={false} error="网络错误" />)
    expect(failed).toContain('推理结果加载失败')
    expect(failed).toContain('网络错误')
    expect(failed).toMatch(/重\s*试/)
    const retry = renderToStaticMarkup(<InferencePreviewContent {...props} loading error="网络错误" />)
    expect(retry).toContain('正在加载推理结果')
    expect(retry).not.toContain('推理结果加载失败')
  })
  it('rejects older replies after a new selection or invalidation', () => {
    const tracker = createPreviewRequestTracker()
    const old = tracker.start()
    const current = tracker.start()
    expect(tracker.isCurrent(old)).toBe(false)
    expect(tracker.isCurrent(current)).toBe(true)
    tracker.invalidate()
    expect(tracker.isCurrent(current)).toBe(false)
  })
  it('connects the error retry control to the retry handler', () => {
    const retry = vi.fn()
    const element = InferencePreviewContent({ ...props, loading: false, error: '网络错误', onRetry: retry })
    const action = (element.props as { action: { props: { onClick: () => void } } }).action
    action.props.onClick()
    expect(retry).toHaveBeenCalledOnce()
  })
})
