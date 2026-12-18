import { describe, expect, it } from 'vitest'
import { downloadFilename, inferMode, modeLabel, sourceSummary, validateCandidate, validateVideoDuration } from './inferenceFiles'

describe('inference files', () => {
  it('selects modes from media types', () => {
    expect(inferMode([{ name: 'a.jpg' }])).toBe('image')
    expect(inferMode([{ name: 'a.jpg' }, { name: 'b.png' }])).toBe('batch')
    expect(inferMode([{ name: 'a.mp4' }])).toBe('video')
    expect(inferMode([{ name: 'a.mp4' }, { name: 'b.mov' }])).toBe('mixed')
    expect(inferMode([{ name: 'a.jpg' }, { name: 'b.mp4' }])).toBe('mixed')
    expect(modeLabel('mixed', ['a.mp4', 'b.mov'])).toBe('视频批量')
    expect(sourceSummary(['a.jpg', 'b.mp4'])).toBe('2 个素材（1 张图片 · 1 个视频）')
  })
  it('rejects duplicate, unsupported, oversized and excess media', () => {
    expect(validateCandidate({ name: 'a.jpg', size: 1 }, [{ name: 'a.jpg', size: 1 }])).toContain('重复')
    expect(validateCandidate({ name: 'x.exe', size: 1 }, [])).toContain('不支持')
    expect(validateCandidate({ name: 'x.mp4', size: 201 * 1024 * 1024 }, [])).toContain('200 MB')
    expect(validateCandidate({ name: 'x.jpg', size: 1 }, Array.from({ length: 200 }, (_, i) => ({ name: `${i}.jpg`, size: 1 })))).toContain('200')
    expect(validateCandidate({ name: 'x.mp4', size: 1 }, Array.from({ length: 10 }, (_, i) => ({ name: `${i}.mp4`, size: 1 })))).toContain('10')
    expect(validateVideoDuration(301)).toContain('5 分钟')
    expect(validateVideoDuration(Number.NaN)).toContain('无法读取')
    expect(validateVideoDuration(300)).toBeUndefined()
  })
  it('names downloads from source, actual confidence and output extension', () => {
    expect(downloadFilename('C:\\素材\\踏板缺失-3块.mp4', 0.25, 'a/result.mp4')).toBe('踏板缺失-3块_0.25_result.mp4')
    expect(downloadFilename('a<b>.jpg', 0.5, 'a/result.png')).toBe('a_b__0.5_result.png')
  })
})
