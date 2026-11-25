export interface AnnotationImageEnhancement {
  brightness: number
  contrast: number
  gamma: number
}

export type AnnotationImageEnhancementPreset = 'original' | 'backlight' | 'shadows' | 'custom'

export const DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT: Readonly<AnnotationImageEnhancement> = Object.freeze({
  brightness: 100,
  contrast: 100,
  gamma: 1,
})

export const ANNOTATION_IMAGE_ENHANCEMENT_PRESETS: Readonly<Record<Exclude<AnnotationImageEnhancementPreset, 'custom'>, Readonly<AnnotationImageEnhancement>>> = Object.freeze({
  original: DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT,
  backlight: Object.freeze({ brightness: 128, contrast: 112, gamma: 0.78 }),
  shadows: Object.freeze({ brightness: 116, contrast: 108, gamma: 0.58 }),
})

const clamp = (value: number, minimum: number, maximum: number) => Math.min(maximum, Math.max(minimum, value))

export function normalizeAnnotationImageEnhancement(value: AnnotationImageEnhancement): AnnotationImageEnhancement {
  return {
    brightness: clamp(value.brightness, 50, 200),
    contrast: clamp(value.contrast, 50, 200),
    gamma: clamp(value.gamma, 0.35, 2),
  }
}

export function resolveAnnotationImageEnhancement(
  selected: Readonly<AnnotationImageEnhancement>,
  previewOriginal: boolean,
): Readonly<AnnotationImageEnhancement> {
  return previewOriginal ? DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT : selected
}

export function isDefaultAnnotationImageEnhancement(value: Readonly<AnnotationImageEnhancement>): boolean {
  return value.brightness === DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT.brightness
    && value.contrast === DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT.contrast
    && value.gamma === DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT.gamma
}

export function applyAnnotationImageEnhancementToPixels(
  source: Uint8ClampedArray,
  value: Readonly<AnnotationImageEnhancement>,
): Uint8ClampedArray {
  if (isDefaultAnnotationImageEnhancement(value)) return new Uint8ClampedArray(source)

  const normalized = normalizeAnnotationImageEnhancement({ ...value })
  const brightness = normalized.brightness / 100
  const contrast = normalized.contrast / 100
  const lookup = new Uint8ClampedArray(256)
  for (let channel = 0; channel < lookup.length; channel += 1) {
    const gammaAdjusted = 255 * Math.pow(channel / 255, normalized.gamma)
    lookup[channel] = (gammaAdjusted * brightness - 128) * contrast + 128
  }

  const output = new Uint8ClampedArray(source)
  for (let index = 0; index < output.length; index += 4) {
    output[index] = lookup[output[index]]
    output[index + 1] = lookup[output[index + 1]]
    output[index + 2] = lookup[output[index + 2]]
  }
  return output
}
