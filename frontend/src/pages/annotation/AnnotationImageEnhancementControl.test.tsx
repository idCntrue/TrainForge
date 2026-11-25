import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'

import {
  AnnotationImageEnhancementPanel,
  type AnnotationImageEnhancementControlProps,
} from './AnnotationImageEnhancementControl'
import { ANNOTATION_IMAGE_ENHANCEMENT_PRESETS } from './annotationImageEnhancement'

function render(overrides: Partial<AnnotationImageEnhancementControlProps> = {}) {
  const props: AnnotationImageEnhancementControlProps = {
    preset: 'backlight',
    value: ANNOTATION_IMAGE_ENHANCEMENT_PRESETS.backlight,
    disabled: false,
    onPresetChange: vi.fn(),
    onValueChange: vi.fn(),
    onReset: vi.fn(),
    onPreviewOriginalChange: vi.fn(),
    ...overrides,
  }

  return renderToStaticMarkup(<AnnotationImageEnhancementPanel {...props} />)
}

describe('AnnotationImageEnhancementPanel', () => {
  it('explains that enhancement never changes source images or annotation data', () => {
    const html = render()

    expect(html).toContain('仅影响标注页面显示')
    expect(html).toContain('不修改原图、标注和导出数据')
  })

  it('offers presets and individual brightness, contrast, and gamma controls', () => {
    const html = render()

    expect(html).toContain('原图')
    expect(html).toContain('背光提亮')
    expect(html).toContain('暗部增强')
    expect(html).toContain('亮度')
    expect(html).toContain('对比度')
    expect(html).toContain('Gamma')
    expect(html).toContain('按住查看原图')
    expect(html).toContain('重置')
  })
})
