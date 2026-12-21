import { describe, expect, it } from 'vitest'
import { buildArtifactDownloads, downloadFilename, inferMode, modeLabel, sourceSummary, validateCandidate } from './inferenceFiles'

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
  it('rejects duplicate, unsupported and excess media without a video size limit', () => {
    expect(validateCandidate({ name: 'a.jpg', size: 1 }, [{ name: 'a.jpg', size: 1 }])).toContain('重复')
    expect(validateCandidate({ name: 'x.exe', size: 1 }, [])).toContain('不支持')
    expect(validateCandidate({ name: 'x.mp4', size: 201 * 1024 * 1024 }, [])).toBeUndefined()
    expect(validateCandidate({ name: 'x.jpg', size: 1 }, Array.from({ length: 200 }, (_, i) => ({ name: `${i}.jpg`, size: 1 })))).toContain('200')
    expect(validateCandidate({ name: 'x.mp4', size: 1 }, Array.from({ length: 10 }, (_, i) => ({ name: `${i}.mp4`, size: 1 })))).toContain('10')
  })
  it('names downloads from source, actual confidence and output extension', () => {
    expect(downloadFilename('C:\\素材\\踏板缺失-3块.mp4', 0.25, 'a/result.mp4')).toBe('踏板缺失-3块_0.25_result.mp4')
    expect(downloadFilename('a<b>.jpg', 0.5, 'a/result.png')).toBe('a_b__0.5_result.png')
  })
  it('builds unique download names for mixed and legacy results and skips failures', () => {
    const result = buildArtifactDownloads([
      { sourceName: 'a/踏板.jpg', mediaPath: 'out/one.jpg' },
      { sourceName: 'b/踏板.jpg', mediaPath: 'out/two.jpg' },
      { sourceName: 'clip.mp4', mediaPath: 'out/clip.mp4' },
      { sourceName: 'bad.mp4', mediaPath: 'out/bad.mp4', status: 'failed' },
      { sourceName: 'missing.jpg' },
    ], 0.25)
    expect(result.map((item) => item.filename)).toEqual(['踏板_0.25_result.jpg', '踏板_0.25_result (2).jpg', 'clip_0.25_result.mp4'])
    expect(buildArtifactDownloads([{ sourceName: 'a<b>.jpg', mediaPath: 'out/a.png' }], 0.5)[0].filename).toBe('a_b__0.5_result.png')
    expect(buildArtifactDownloads([], 0.25)).toEqual([])
  })
})
