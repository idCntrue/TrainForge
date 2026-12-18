import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { InferenceSourcePicker } from './InferenceSourcePicker'

describe('InferenceSourcePicker', () => {
  it('renders an accessible custom drop target and an empty summary', () => {
    const html = renderToStaticMarkup(<InferenceSourcePicker files={[]} onChange={vi.fn()} disabled={false} />)
    expect(html).toContain('inference-source-input')
    expect(html).toContain('aria-label="选择或拖入图片和视频素材"')
    expect(html).toContain('拖入图片或视频，或点击选择文件')
    expect(html).toContain('图片最多 200 张')
    expect(html).toContain('共 0 个素材')
    expect(html).not.toContain('未选择任何文件')
    expect(html).not.toContain('inference-source-list')
  })
})
