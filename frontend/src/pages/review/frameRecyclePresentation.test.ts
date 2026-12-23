import { describe, expect, it } from 'vitest'

import {
  formatRecycleBytes,
  formatRecycleExpiry,
  recyclePurgeConfirmation,
  recycleTrashConfirmation,
  rejectedPurgeConfirmation,
} from './frameRecyclePresentation'

describe('frame recycle presentation', () => {
  it('explains the seven-day retention period and selected count in Chinese', () => {
    expect(recycleTrashConfirmation(12)).toContain('12 张')
    expect(recycleTrashConfirmation(12)).toContain('7 天')
  })

  it('makes permanent deletion consequences explicit', () => {
    expect(recyclePurgeConfirmation(3)).toBe('将永久删除 3 张图片及其原标注，删除后无法恢复。')
  })

  it('formats storage size for ordinary users', () => {
    expect(formatRecycleBytes(0)).toBe('0 B')
    expect(formatRecycleBytes(1536)).toBe('1.5 KB')
    expect(formatRecycleBytes(2 * 1024 * 1024)).toBe('2 MB')
  })

  it('formats expiry as a concrete local time', () => {
    expect(formatRecycleExpiry('2026-07-23T04:30:00Z')).toContain('2026-07-23')
    expect(formatRecycleExpiry(null)).toBe('--')
  })


  it('explains rejected-image purge consequences and annotations', () => {
    const text = rejectedPurgeConfirmation(12, 2 * 1024 * 1024, 0)
    expect(text).toContain('12 张已排除图片')
    expect(text).toContain('2 MB')
    expect(text).toContain('原始视频保留')
    expect(text).toContain('数据集版本不受影响')
    expect(text).not.toContain('标注记录，将一并删除')
    expect(rejectedPurgeConfirmation(3, 1024, 1)).toContain('其中 1 张图片有标注记录，将一并删除')
  })
})
