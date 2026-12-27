import { describe, expect, it } from 'vitest'
import { estimateVideoFrame } from './inferenceFramePosition'

describe('video playback frame estimate', () => {
  it('maps playback position to a bounded zero-based frame', () => {
    expect(estimateVideoFrame(5, 10, 100)).toBe(50)
    expect(estimateVideoFrame(10, 10, 100)).toBe(99)
    expect(estimateVideoFrame(-1, 10, 100)).toBe(0)
  })
  it('does not silently choose frame one without duration or frame count', () => {
    expect(estimateVideoFrame(0, 0, 100)).toBeNull()
    expect(estimateVideoFrame(0, 10, null)).toBeNull()
    expect(estimateVideoFrame(0, Infinity, 100)).toBeNull()
  })
})
