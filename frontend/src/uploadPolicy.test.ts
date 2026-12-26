import { describe, expect, it } from 'vitest'

import {
  GATEWAY_UPLOAD_LIMIT_BYTES,
  IMAGE_UPLOAD_GUIDANCE,
  IMAGE_UPLOAD_LIMIT_BYTES,
  splitImageUploadBatches,
  uploadLimitError,
  partitionImageUploads,
} from './uploadPolicy'

describe('upload preflight policy', () => {
  it('keeps valid files when other selected images are empty or oversized', () => {
    const files = [{ name: 'good.jpg', size: 32 }, { name: 'empty.png', size: 0 }, { name: 'large.jpg', size: IMAGE_UPLOAD_LIMIT_BYTES + 1 }]
    const result = partitionImageUploads(files)
    expect(result.accepted).toEqual([files[0]])
    expect(result.failures).toEqual([{ filename: 'empty.png', reason: '文件为空' }, { filename: 'large.jpg', reason: '文件超过 50 MB 上限' }])
  })
  it('matches the backend single-image limit', () => {
    expect(IMAGE_UPLOAD_LIMIT_BYTES).toBe(50 * 1024 * 1024)
    expect(uploadLimitError([{ name: 'large.jpg', size: IMAGE_UPLOAD_LIMIT_BYTES + 1 }], 'image')).toContain('large.jpg')
  })

  it('matches the nginx total request limit', () => {
    expect(GATEWAY_UPLOAD_LIMIT_BYTES).toBe(20 * 1024 * 1024 * 1024)
    expect(uploadLimitError([{ name: 'archive.zip', size: GATEWAY_UPLOAD_LIMIT_BYTES + 1 }], 'archive')).toContain('20 GB')
  })

  it('accepts files within established limits', () => {
    expect(uploadLimitError([{ name: 'ok.jpg', size: 1024 }], 'image')).toBeNull()
  })

  it('states both image and request limits before selection', () => {
    expect(IMAGE_UPLOAD_GUIDANCE).toContain('单张不超过 50 MB')
    expect(IMAGE_UPLOAD_GUIDANCE).toContain('总计不超过 20 GB')
  })

  it('splits hundreds of images into bounded sequential requests', () => {
    const files = Array.from({ length: 101 }, (_, index) => ({ name: `${index}.jpg`, size: 1024 }))

    const batches = splitImageUploadBatches(files)

    expect(batches.map((batch) => batch.length)).toEqual([50, 50, 1])
    expect(batches.flat()).toEqual(files)
  })

  it('starts a new request before a batch exceeds the byte budget', () => {
    const mib = 1024 * 1024
    const files = [
      { name: 'one.jpg', size: 200 * mib },
      { name: 'two.jpg', size: 100 * mib },
      { name: 'three.jpg', size: 1 * mib },
    ]

    expect(splitImageUploadBatches(files).map((batch) => batch.map((file) => file.name))).toEqual([
      ['one.jpg'],
      ['two.jpg', 'three.jpg'],
    ])
  })
})
