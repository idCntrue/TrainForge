import { describe, expect, it } from 'vitest'

import { formatFrameTimestamp, imageContextMeta, queueItemLabel, queueItemMeta, queueItemNumber, shortFrameId } from './annotationQueuePresentation'

describe('annotation queue presentation', () => {
  it('labels a video frame with its source file name', () => {
    expect(queueItemLabel({ frame_id: 'frame-abc', source_name: 'LINE-A-01.mp4' })).toBe('LINE-A-01')
    expect(queueItemLabel({ frame_id: 'frame-abc', source_name: '现场照片_003.jpeg' })).toBe('现场照片_003')
  })

  it('falls back to a short hash when the source name is missing', () => {
    expect(queueItemLabel({ frame_id: 'frame-0123456789abcdef0123456789abcdef' })).toBe('图片 …89abcdef')
    expect(shortFrameId('frame-0123456789abcdef0123456789abcdef')).toBe('…89abcdef')
  })

  it('describes frame position and timestamp', () => {
    expect(queueItemMeta({ frame_id: 'f', frame_index: 11, timestamp_ms: 2000 })).toBe('第 12 帧 · 0:02')
    expect(queueItemMeta({ frame_id: 'f', frame_index: 0, timestamp_ms: 0 })).toBe('第 1 帧 · 0:00')
    expect(queueItemMeta({ frame_id: 'f' })).toBe('')
  })

  it('formats timestamps with hours only when needed', () => {
    expect(formatFrameTimestamp(65000)).toBe('1:05')
    expect(formatFrameTimestamp(3_725_000)).toBe('1:02:05')
    expect(formatFrameTimestamp(undefined)).toBe('')
  })

  it('numbers items across pages and includes image dimensions in the header meta', () => {
    expect(queueItemNumber(2, 30, 3)).toBe(34)
    expect(imageContextMeta({ frame_id: 'f', source_name: 'clip.mp4', frame_index: 4, timestamp_ms: 8000, width: 1280, height: 720 })).toBe('第 5 帧 · 0:08 · 1280 × 720')
  })
})
