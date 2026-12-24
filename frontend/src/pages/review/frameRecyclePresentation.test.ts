import { describe, expect, it } from 'vitest'

import {
  formatRecycleBytes,
  formatRecycleExpiry,
  recyclePurgeConfirmation,
  recycleTrashConfirmation,
  rejectedPurgeConfirmation,
  rejectedPurgeTooltip,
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


  it('explains rejected-image purge consequences and retained annotated images', () => {
    const text = rejectedPurgeConfirmation(12, 2 * 1024 * 1024, 0)
    expect(text).toContain('不经过回收站')
    expect(text).toContain('立即从磁盘永久删除')
    expect(text).toContain('12 张未带标注的已排除图片')
    expect(text).toContain('2 MB')
    expect(text).toContain('删除后无法恢复')
    expect(text).toContain('原始视频保留')
    expect(text).toContain('数据集版本不受影响')
    expect(text).not.toContain('将保留')
    expect(rejectedPurgeConfirmation(3, 1024, 2)).toContain('另有 2 张带标注的已排除图片将保留，不会被删除')
  })

  it('describes retained annotated images in the purge button tooltip', () => {
    const tip = rejectedPurgeTooltip(5, 2)
    expect(tip).toContain('未带标注')
    expect(tip).toContain('不经过回收站')
    expect(tip).toContain('带标注的会保留')
    expect(tip).toContain('另有 2 张带标注的已排除图片将保留')
    expect(rejectedPurgeTooltip(0, 3)).toBe('还有 3 张带标注的已排除图片已保留，不会被删除')
  })
})
