import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { ImageImportFailures } from './ImageImportFailures'

describe('image import failure details', () => {
  it('shows every failed filename and reason', () => {
    const html = renderToStaticMarkup(<ImageImportFailures failures={[
      { filename: '损坏.jpg', reason: '图片损坏、截断或无法解码' },
      { filename: '空.png', reason: '文件为空' },
    ]} />)
    expect(html).toContain('损坏.jpg')
    expect(html).toContain('图片损坏、截断或无法解码')
    expect(html).toContain('空.png')
    expect(html).toContain('文件为空')
  })
})
