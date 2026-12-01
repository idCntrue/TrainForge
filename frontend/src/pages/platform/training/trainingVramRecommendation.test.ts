import { describe, expect, it } from 'vitest'

import { recommendTrainingSettings, VRAM_MEASUREMENTS } from './trainingVramRecommendation'

describe('VRAM training recommendation', () => {
  it('picks the largest measured model that fits an 8 GB card at 640', () => {
    expect(recommendTrainingSettings({ vramGb: 8, task: 'detect', imageSize: 640 })).toMatchObject({
      model: 'yolo26s.pt',
      batch: 16,
      peakGb: 4.26,
      fits: true,
    })
  })

  it('drops to a smaller model instead of a bigger batch on a 4 GB card', () => {
    expect(recommendTrainingSettings({ vramGb: 4, task: 'detect', imageSize: 640 })).toMatchObject({
      model: 'yolo26s.pt',
      batch: 8,
      peakGb: 2.21,
    })
  })

  it('prefers the newer nano model on a 2 GB card', () => {
    expect(recommendTrainingSettings({ vramGb: 2, task: 'detect', imageSize: 640 })).toMatchObject({
      model: 'yolo26n.pt',
      batch: 8,
      peakGb: 1.18,
    })
  })

  it('recommends a smaller batch at 1280 and prefers the small model over a nano batch 8', () => {
    expect(recommendTrainingSettings({ vramGb: 8, task: 'detect', imageSize: 1280 })).toMatchObject({
      model: 'yolo26s.pt',
      batch: 4,
      peakGb: 4.65,
    })
  })

  it('recommends segment models from their own measurements', () => {
    expect(recommendTrainingSettings({ vramGb: 8, task: 'segment', imageSize: 640 })).toMatchObject({
      model: 'yolo26s-seg.pt',
      batch: 8,
      peakGb: 2.78,
    })
  })

  it('says the smallest measured setting does not fit when even that exceeds the card', () => {
    const rec = recommendTrainingSettings({ vramGb: 1, task: 'detect', imageSize: 640 })
    expect(rec).toMatchObject({ model: 'yolo11n.pt', batch: 8, peakGb: 1.07, fits: false })
  })

  it('returns nothing for an image size that was never measured', () => {
    expect(recommendTrainingSettings({ vramGb: 8, task: 'detect', imageSize: 960 })).toBeNull()
  })

  it('returns nothing without a VRAM reading', () => {
    expect(recommendTrainingSettings({ vramGb: null, task: 'detect', imageSize: 640 })).toBeNull()
  })

  it('only recommends combinations that were actually measured', () => {
    const cases = [
      { vramGb: 8, task: 'detect' as const, imageSize: 640 },
      { vramGb: 8, task: 'detect' as const, imageSize: 1280 },
      { vramGb: 8, task: 'segment' as const, imageSize: 640 },
    ]
    for (const item of cases) {
      const rec = recommendTrainingSettings(item)
      expect(VRAM_MEASUREMENTS).toContainEqual({
        task: item.task,
        model: rec?.model,
        imgsz: item.imageSize,
        batch: rec?.batch,
        peakGb: rec?.peakGb,
      })
    }
  })
})
