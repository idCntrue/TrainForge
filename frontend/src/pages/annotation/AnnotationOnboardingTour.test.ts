import { afterEach, describe, expect, it, vi } from 'vitest'
import { readFileSync } from 'node:fs'
import { annotationTourSteps, annotationTourStorageKey, finishAnnotationTour, measureTourTarget, rememberAnnotationTour, sameTourRect, shouldShowAnnotationTour, visibleTourRect } from './AnnotationOnboardingTour'
afterEach(() => vi.unstubAllGlobals())
describe('annotation onboarding', () => {
  it('opens on first visit and respects completion and checkbox', () => {
    const data = new Map<string, string>()
    vi.stubGlobal('window', { localStorage: { getItem: (key: string) => data.get(key) ?? null, setItem: (key: string, value: string) => data.set(key, value), removeItem: (key: string) => data.delete(key) } })
    expect(shouldShowAnnotationTour()).toBe(true)
    rememberAnnotationTour(true)
    expect(data.get(annotationTourStorageKey())).toBe('done')
    expect(shouldShowAnnotationTour()).toBe(false)
    rememberAnnotationTour(false)
    expect(shouldShowAnnotationTour()).toBe(true)
  })
  it('isolates users and falls back to local when no user is available', () => {
    const data = new Map<string, string>()
    vi.stubGlobal('window', { localStorage: { getItem: (key: string) => data.get(key) ?? null, setItem: (key: string, value: string) => data.set(key, value), removeItem: (key: string) => data.delete(key) } })
    rememberAnnotationTour(true, 'A')
    expect(shouldShowAnnotationTour('A')).toBe(false)
    expect(shouldShowAnnotationTour('B')).toBe(true)
    expect(shouldShowAnnotationTour()).toBe(true)
    rememberAnnotationTour(true)
    expect(annotationTourStorageKey()).toMatch(/:local$/)
    expect(shouldShowAnnotationTour()).toBe(false)
    expect(shouldShowAnnotationTour('B')).toBe(true)
  })
  it.each(['skip', 'escape', 'finish'])('%s closes and respects the remembered checkbox', () => {
    const data = new Map<string, string>()
    vi.stubGlobal('window', { localStorage: { getItem: (key: string) => data.get(key) ?? null, setItem: (key: string, value: string) => data.set(key, value), removeItem: (key: string) => data.delete(key) } })
    const close = vi.fn()
    finishAnnotationTour(true, 'A', close)
    expect(close).toHaveBeenCalledTimes(1)
    expect(shouldShowAnnotationTour('A')).toBe(false)
    finishAnnotationTour(false, 'A', close)
    expect(close).toHaveBeenCalledTimes(2)
    expect(shouldShowAnnotationTour('A')).toBe(true)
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
  it('detects targets appearing, moving, resizing and disappearing', () => {
    let rect: { left: number; top: number; width: number; height: number } | null = null
    const root = { querySelector: () => rect ? { getBoundingClientRect: () => rect } : null } as unknown as Pick<Document, 'querySelector'>
    expect(measureTourTarget('review', root, 800, 600)).toBeNull()
    rect = { left: 10, top: 20, width: 100, height: 50 }
    const first = measureTourTarget('review', root, 800, 600)
    expect(first).toEqual(rect)
    rect = { ...rect, left: 30, width: 150 }
    const moved = measureTourTarget('review', root, 800, 600)
    expect(sameTourRect(first, moved)).toBe(false)
    expect(sameTourRect(moved, { ...rect })).toBe(true)
    rect = null
    expect(measureTourTarget('review', root, 800, 600)).toBeNull()
  })
  it('wires replay, accessible controls and navigation', () => {
    const component = readFileSync('src/pages/annotation/AnnotationOnboardingTour.tsx', 'utf8')
    const page = readFileSync('src/pages/annotation/AnnotationPage.tsx', 'utf8')
    expect(page).toContain('shouldShowAnnotationTour(tourUserKey)')
    expect(page).toContain('onClick={() => setTourOpen(true)}>新手引导')
    expect(component).toContain('role="dialog"')
    expect(component).not.toContain('aria-modal="true"')
    expect(component).toContain('aria-live="polite"')
    expect(component).toContain("event.key === 'Escape'")
    expect(component).toContain('setStep(step - 1)')
    expect(component).toContain('setStep(step + 1)')
    expect(component).toContain('finish(remember)')
    expect(component).toContain('finishAnnotationTour(remember, userKey, onClose)')
    expect(component).toContain('window.setInterval(update, 250)')
    expect(component).toContain('window.clearInterval(timer)')
    expect(component).toContain('开始标注')
    expect(component).toContain('下次不再自动显示')
  })
})
