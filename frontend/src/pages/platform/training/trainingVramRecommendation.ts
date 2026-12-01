import type { TaskType } from '../../../platform/types'

export type VramMeasurement = {
  task: TaskType
  /** Model file name exactly as the training form accepts it. */
  model: string
  imgsz: number
  batch: number
  /** Peak reserved-by-torch memory, in GB, measured with torch.cuda.max_memory_allocated(). */
  peakGb: number
}

/**
 * Measured on 2026-12-01 with RTX 4060 Laptop GPU (8 GB), ultralytics 8.4.95,
 * torch 2.11.0+cu128, AMP on, 1 epoch over a 48-image synthetic dataset.
 * The exact commands are in docs/training-vram-benchmark-2026-12-01.md.
 *
 * Only measured combinations are listed: the UI must not quote a VRAM number
 * that was never observed. Unmeasured image sizes fall back to "no suggestion".
 */
export const VRAM_MEASUREMENTS: VramMeasurement[] = [
  { task: 'detect', model: 'yolo26n.pt', imgsz: 640, batch: 8, peakGb: 1.18 },
  { task: 'detect', model: 'yolo26n.pt', imgsz: 640, batch: 16, peakGb: 2.25 },
  { task: 'detect', model: 'yolo26s.pt', imgsz: 640, batch: 8, peakGb: 2.21 },
  { task: 'detect', model: 'yolo26s.pt', imgsz: 640, batch: 16, peakGb: 4.26 },
  { task: 'detect', model: 'yolo11n.pt', imgsz: 640, batch: 8, peakGb: 1.07 },
  { task: 'detect', model: 'yolo11s.pt', imgsz: 640, batch: 8, peakGb: 1.9 },
  { task: 'detect', model: 'yolo26n.pt', imgsz: 1280, batch: 4, peakGb: 2.45 },
  { task: 'detect', model: 'yolo26n.pt', imgsz: 1280, batch: 8, peakGb: 4.79 },
  { task: 'detect', model: 'yolo26s.pt', imgsz: 1280, batch: 4, peakGb: 4.65 },
  // 9.02 GB on an 8 GB card went through Windows' shared-memory fallback and
  // was extremely slow; it is listed as a measurement, not as a recommendation.
  { task: 'detect', model: 'yolo26s.pt', imgsz: 1280, batch: 8, peakGb: 9.02 },
  { task: 'segment', model: 'yolo26n-seg.pt', imgsz: 640, batch: 8, peakGb: 1.56 },
  { task: 'segment', model: 'yolo26s-seg.pt', imgsz: 640, batch: 8, peakGb: 2.78 },
]

/** Share of total VRAM a suggestion may use; the rest covers CUDA context, OS and other apps. */
export const VRAM_HEADROOM = 0.65

export const VRAM_MEASUREMENT_BASIS = 'RTX 4060 Laptop 8 GB · ultralytics 8.4.95 · AMP · 1 epoch · 48 张合成图'

const MEASURED_IMAGE_SIZES = [...new Set(VRAM_MEASUREMENTS.map((item) => item.imgsz))].sort((a, b) => a - b)

export function measuredImageSizes(): number[] {
  return MEASURED_IMAGE_SIZES
}

// Variant first, then generation: an s model is worth more than a bigger batch
// on the same card as long as its measured peak fits, and among equally sized
// variants the newer generation wins.
const modelRank = (model: string): number => {
  const stem = model.replace(/\.pt$/, '').replace(/-seg$/, '')
  const size = stem.endsWith('s') ? 2 : 1
  const generation = stem.includes('26') ? 2 : 1
  return size * 10 + generation
}

export type TrainingRecommendation = {
  model: string
  batch: number
  peakGb: number
  vramGb: number
  /** False when even the smallest measured setting exceeds the headroom budget. */
  fits: boolean
}

export function recommendTrainingSettings(input: {
  vramGb: number | null | undefined
  task: TaskType
  imageSize: number
  headroom?: number
}): TrainingRecommendation | null {
  const { vramGb, task, imageSize } = input
  if (!vramGb || vramGb <= 0) return null
  const candidates = VRAM_MEASUREMENTS.filter((item) => item.task === task && item.imgsz === imageSize)
  if (candidates.length === 0) return null
  const headroom = input.headroom ?? VRAM_HEADROOM
  const fitting = candidates.filter((item) => item.peakGb <= vramGb * headroom)
  const pool = fitting.length > 0 ? fitting : [candidates.reduce((a, b) => (a.peakGb <= b.peakGb ? a : b))]
  const pick = [...pool].sort((a, b) =>
    modelRank(b.model) - modelRank(a.model) || b.batch - a.batch || a.peakGb - b.peakGb,
  )[0]
  return {
    model: pick.model,
    batch: pick.batch,
    peakGb: pick.peakGb,
    vramGb,
    fits: pick.peakGb <= vramGb * headroom,
  }
}
