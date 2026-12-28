import { afterEach, describe, expect, it, vi } from 'vitest'
import { readFileSync } from 'node:fs'
import { annotationTourSteps, ANNOTATION_TOUR_KEY, rememberAnnotationTour, shouldShowAnnotationTour, visibleTourRect } from './AnnotationOnboardingTour'
afterEach(() => vi.unstubAllGlobals())
describe('annotation onboarding', () => {
  it('opens on first visit and respects completion and checkbox', () => {
    const data = new Map<string, string>()
    vi.stubGlobal('window', { localStorage: { getItem: (key: string) => data.get(key) ?? null, setItem: (key: string, value: string) => data.set(key, value), removeItem: (key: string) => data.delete(key) } })
    expect(shouldShowAnnotationTour()).toBe(true)
    rememberAnnotationTour(true)
    expect(data.get(ANNOTATION_TOUR_KEY)).toBe('done')
    expect(shouldShowAnnotationTour()).toBe(false)
    rememberAnnotationTour(false)
    expect(shouldShowAnnotationTour()).toBe(true)
  })
  it('handles unavailable storage', () => {
    vi.stubGlobal('window', { get localStorage() { throw new Error('blocked') } })
    expect(shouldShowAnnotationTour()).toBe(true)
    expect(() => rememberAnnotationTour(true)).not.toThrow()
  })
  it('has six steps with task-specific instructions', () => {
    const detect = annotationTourSteps('detect'), segment = annotationTourSteps('segment')
    expect(detect).toHaveLength(6)
    expect(detect[2].text).toContain('矩形（B）')
    expect(detect[2].text).not.toContain('多边形（P）')
    expect(segment[2].text).toContain('多边形（P）')
    expect(segment[2].text).toContain('智能分割（S）')
    expect(detect.map((step) => step.target)).toEqual(['', 'queue', 'tools', 'inspector', 'review', 'examples'])
  })
  it('falls back for offscreen targets and clips partially visible ones', () => {
    expect(visibleTourRect({ left: 400, top: 0, width: 50, height: 50 }, 300, 500)).toBeNull()
    expect(visibleTourRect({ left: -10, top: 10, width: 40, height: 50 }, 300, 500)).toEqual({ left: 0, top: 10, width: 30, height: 50 })
  })
  it('wires replay, accessible controls and navigation', () => {
    const component = readFileSync('src/pages/annotation/AnnotationOnboardingTour.tsx', 'utf8')
    const page = readFileSync('src/pages/annotation/AnnotationPage.tsx', 'utf8')
    expect(page).toContain('useState(shouldShowAnnotationTour)')
    expect(page).toContain('onClick={() => setTourOpen(true)}>新手引导')
    expect(component).toContain('role="dialog" aria-modal="true"')
    expect(component).toContain('aria-live="polite"')
    expect(component).toContain("event.key === 'Escape'")
    expect(component).toContain('setStep(step - 1)')
    expect(component).toContain('setStep(step + 1)')
    expect(component).toContain('finish(remember)')
    expect(component).toContain('finish(true)')
    expect(component).toContain('开始标注')
    expect(component).toContain('下次不再自动显示')
  })
})
