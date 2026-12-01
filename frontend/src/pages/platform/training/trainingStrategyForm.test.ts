import { describe, expect, it } from 'vitest'
import { augmentationPatchForProfile, isStrategyField, strategyPatchForPreset, validateCloseMosaic } from './trainingStrategyForm'
import { trainingFormInitialValues } from './trainingFormDefaults'

describe('training strategy form', () => {
  it('matches the server presets and chooses a resource-safe batch', () => {
    expect(strategyPatchForPreset('smoke', 'detect', 'cpu')).toMatchObject({ epochs: 10, batch: 1, imageSize: 320, patience: 5, optimizer: 'auto', closeMosaic: 2, augmentProfile: 'conservative' })
    expect(strategyPatchForPreset('cpu-balanced', 'detect', 'cpu').batch).toBe(2)
    expect(strategyPatchForPreset('cpu-balanced', 'segment', 'cpu').batch).toBe(1)
    expect(strategyPatchForPreset('gpu-quality', 'segment', '0')).toMatchObject({ epochs: 200, batch: 8, imageSize: 640, patience: 30, closeMosaic: 10, augmentProfile: 'standard' })
  })

  it('uses a measured VRAM batch for the GPU preset when one is supplied', () => {
    expect(strategyPatchForPreset('gpu-quality', 'detect', 'cuda:0', {}, 16).batch).toBe(16)
    expect(strategyPatchForPreset('gpu-quality', 'detect', 'cuda:0').batch).toBe(8)
    expect(strategyPatchForPreset('smoke', 'detect', 'cuda:0', {}, 16).batch).toBe(1)
  })

  it('starts with values matching the CPU balanced preset', () => {
    expect(trainingFormInitialValues).toMatchObject(strategyPatchForPreset('cpu-balanced', 'detect', 'cpu'))
  })

  it('rejects the GPU quality preset on CPU', () => {
    expect(() => strategyPatchForPreset('gpu-quality', 'detect', 'cpu')).toThrow('GPU')
  })

  it('identifies fields whose manual edits make a preset custom', () => {
    expect(isStrategyField(['patience'])).toBe(true)
    expect(isStrategyField(['augmentation', 'mosaic'])).toBe(true)
    expect(isStrategyField(['name'])).toBe(false)
  })

  it('allows disabled early stopping and validates close mosaic against epochs', () => {
    expect(strategyPatchForPreset('custom', 'detect', 'cpu', { patience: 0 }).patience).toBe(0)
    expect(validateCloseMosaic(5, 6)).toBe('关闭 Mosaic 轮次不能大于总轮次')
    expect(validateCloseMosaic(5, 5)).toBeUndefined()
    expect(validateCloseMosaic(5, 0)).toBeUndefined()
  })

  it('maps enhancement profiles to visible augmentation parameters', () => {
    expect(augmentationPatchForProfile('conservative')).toMatchObject({ mosaic: 0.5, degrees: 5, fliplr: 0 })
    expect(augmentationPatchForProfile('standard')).toMatchObject({ mosaic: 1, degrees: 0, fliplr: 0.5 })
  })
})
