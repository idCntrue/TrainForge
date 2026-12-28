import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { ImageUploadStatus, imageUploadPhaseText } from './ImageUploadStatus'

describe('image upload feedback', () => {
  it('shows count, progress, renewal and server processing', () => {
    const html = renderToStaticMarkup(<ImageUploadStatus files={[{ size: 1024 * 1024 }, { size: 1024 * 1024 }]} uploading percent={25} phase="uploading" />)
    expect(html).toContain('已选择 2 张图片')
    expect(html).toContain('2.00 MB')
    expect(html).toContain('正在上传 25%')
    expect(imageUploadPhaseText('renewing', 0)).toContain('正在续期并重新上传')
    expect(imageUploadPhaseText('processing', 100)).toContain('正在校验并导入图片')
  })
  it('keeps errors visible after loading ends', () => {
    const html = renderToStaticMarkup(<ImageUploadStatus files={[{ size: 1 }]} uploading={false} percent={0} phase="uploading" error="登录已过期，请重新登录" />)
    expect(html).toContain('登录已过期，请重新登录')
    expect(html).not.toContain('正在上传')
    expect(html).toContain('已选择 1 张图片')
  })
})
