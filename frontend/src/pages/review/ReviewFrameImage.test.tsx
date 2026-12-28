import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { ReviewFrameImage } from './ReviewFrameImage'

describe('review frame image', () => {
  it('renders an accessible image and retains the error placeholder', () => {
    const html = renderToStaticMarkup(<ReviewFrameImage src="/broken" name="long-filename.jpg" />)
    expect(html).toContain('alt="long-filename.jpg"')
    const source = readFileSync('src/pages/review/ReviewFrameImage.tsx', 'utf8')
    expect(source).toContain('图片加载失败')
    expect(source).toContain('onError=')
  })
  it('limits card and title widths to prevent overlap', () => {
    const css = readFileSync('src/styles.css', 'utf8')
    expect(css).toContain('.image-card { min-width: 0;')
    expect(css).toContain('.image-card-title { display: block; min-width: 0; max-width: 100%;')
  })
})
