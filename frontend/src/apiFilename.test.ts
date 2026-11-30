import { describe, expect, it } from 'vitest'

import { filenameFromContentDisposition } from './api'

describe('filenameFromContentDisposition', () => {
  it('prefers the UTF-8 filename* over the ASCII fallback', () => {
    const header =
      "attachment; filename=\"delivery-report.zip\"; filename*=UTF-8''%E4%BA%A4%E4%BB%98%E6%8A%A5%E5%91%8A-floor-slab-v0.1.1.zip"
    expect(filenameFromContentDisposition(header)).toBe('交付报告-floor-slab-v0.1.1.zip')
  })

  it('falls back to the plain filename when filename* is absent or malformed', () => {
    expect(filenameFromContentDisposition('attachment; filename="model.zip"')).toBe('model.zip')
    expect(filenameFromContentDisposition("attachment; filename=\"model.zip\"; filename*=UTF-8''%E4%ZZ")).toBe('model.zip')
    expect(filenameFromContentDisposition(null)).toBeUndefined()
  })
})
