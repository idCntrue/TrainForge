import { describe, expect, it } from 'vitest'
import type { EvaluationErrorImage } from '../../api'
import { errorJumpNote, matchesErrorFilter } from './thresholdErrorPresentation'

const image = (overrides: Partial<EvaluationErrorImage>): EvaluationErrorImage => ({
  image_name: 'frame.jpg',
  image_relpath: 'val/images/frame.jpg',
  frame_id: 'frame-1',
  width: 640,
  height: 480,
  true_positive: 0,
  false_positive: 0,
  false_negative: 0,
  wrong_class: 0,
  false_positives: [],
  false_negatives: [],
  ...overrides,
})

describe('matchesErrorFilter', () => {
  it('shows every error image under "all"', () => {
    expect(matchesErrorFilter(image({ false_negative: 1 }), 'all')).toBe(true)
    expect(matchesErrorFilter(image({ false_positive: 1 }), 'all')).toBe(true)
  })

  it('separates missing labels from false alarms', () => {
    const missed = image({ false_negative: 2, false_positive: 0 })
    expect(matchesErrorFilter(missed, 'missing')).toBe(true)
    expect(matchesErrorFilter(missed, 'false_positive')).toBe(false)
    expect(matchesErrorFilter(image({ false_positive: 1 }), 'false_positive')).toBe(true)
  })

  it('requires a wrong-class overlap for the wrong_class filter', () => {
    const wrong = image({ false_positive: 1, wrong_class: 1 })
    expect(matchesErrorFilter(wrong, 'wrong_class')).toBe(true)
    expect(matchesErrorFilter(image({ false_positive: 1, wrong_class: 0 }), 'wrong_class')).toBe(false)
  })
})

describe('errorJumpNote', () => {
  it('offers no note when the frame can still be opened', () => {
    expect(errorJumpNote(image({ frame_available: true }), true)).toBe('')
  })

  it('says why a frame cannot be opened', () => {
    expect(errorJumpNote(image({ frame_id: null }), true)).toBe('该版本未记录帧 ID，无法跳转')
    expect(errorJumpNote(image({ frame_available: false }), true)).toBe('该帧已不在标注队列，无法跳转')
    expect(errorJumpNote(image({ frame_available: true }), false)).toBe('缺少任务信息，无法跳转')
  })
})
