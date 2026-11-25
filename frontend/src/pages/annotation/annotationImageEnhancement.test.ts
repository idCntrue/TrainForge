import { describe, expect, it } from 'vitest'

import {
  ANNOTATION_IMAGE_ENHANCEMENT_PRESETS,
  applyAnnotationImageEnhancementToPixels,
  DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT,
  normalizeAnnotationImageEnhancement,
  resolveAnnotationImageEnhancement,
} from './annotationImageEnhancement'

describe('annotation image display enhancement', () => {
  it('keeps the original image as the neutral default', () => {
    expect(DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT).toEqual({
      brightness: 100,
      contrast: 100,
      gamma: 1,
    })
  })

  it('provides useful non-destructive presets for backlit and dark images', () => {
    expect(ANNOTATION_IMAGE_ENHANCEMENT_PRESETS.backlight.brightness).toBeGreaterThan(100)
    expect(ANNOTATION_IMAGE_ENHANCEMENT_PRESETS.backlight.gamma).toBeLessThan(1)
    expect(ANNOTATION_IMAGE_ENHANCEMENT_PRESETS.shadows.gamma).toBeLessThan(
      ANNOTATION_IMAGE_ENHANCEMENT_PRESETS.backlight.gamma,
    )
  })

  it('clamps custom values to the supported display-only range', () => {
    expect(normalizeAnnotationImageEnhancement({
      brightness: 999,
      contrast: -20,
      gamma: 0,
    })).toEqual({
      brightness: 200,
      contrast: 50,
      gamma: 0.35,
    })
  })

  it('temporarily resolves to the original view without mutating the selected settings', () => {
    const selected = ANNOTATION_IMAGE_ENHANCEMENT_PRESETS.backlight

    expect(resolveAnnotationImageEnhancement(selected, true)).toBe(DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT)
    expect(resolveAnnotationImageEnhancement(selected, false)).toBe(selected)
    expect(selected).toEqual(ANNOTATION_IMAGE_ENHANCEMENT_PRESETS.backlight)
  })

  it('enhances only RGB display pixels while preserving alpha', () => {
    const source = new Uint8ClampedArray([24, 48, 72, 153])

    const original = applyAnnotationImageEnhancementToPixels(
      source,
      DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT,
    )
    const enhanced = applyAnnotationImageEnhancementToPixels(
      source,
      ANNOTATION_IMAGE_ENHANCEMENT_PRESETS.backlight,
    )

    expect(Array.from(original)).toEqual([24, 48, 72, 153])
    expect(enhanced[0]).toBeGreaterThan(source[0])
    expect(enhanced[1]).toBeGreaterThan(source[1])
    expect(enhanced[2]).toBeGreaterThan(source[2])
    expect(enhanced[3]).toBe(153)
    expect(Array.from(source)).toEqual([24, 48, 72, 153])
  })
})
