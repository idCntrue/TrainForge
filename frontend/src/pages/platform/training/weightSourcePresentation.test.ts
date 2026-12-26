import { describe, expect, it } from 'vitest'
import type { TrainingWeightMapping } from '../../../api'
import { weightMappingError, weightMappingKey } from './weightSourcePresentation'

const compatible: TrainingWeightMapping = { status: 'compatible', requires_confirmation: false, weight_classes: ['a'], training_classes: ['a'], matched: ['a'], new_classes: [], unused_classes: [] }
const uncertain: TrainingWeightMapping = { ...compatible, status: 'needs_confirmation', requires_confirmation: true, weight_classes: null }

describe('training weight mapping', () => {
  it('accepts official and exact matches, requires explicit confirmation for unknown metadata', () => {
    expect(weightMappingError('official', '', null, undefined, false, '', '')).toBeNull()
    expect(weightMappingError('history', 'id', null, compatible, false, 'key', 'key')).toBeNull()
    expect(weightMappingError('history', 'id', null, uncertain, false, 'key', 'key')).toContain('确认')
    expect(weightMappingError('history', 'id', null, uncertain, true, 'key', 'key')).toBeNull()
    expect(weightMappingError('history', 'id', null, uncertain, true, 'old', 'new')).toContain('检查')
    expect(weightMappingError('upload', '', null, undefined, false, '', '')).toContain('.pt')
  })
  it('invalidates checks when release or classes change', () => {
    expect(weightMappingKey('r', ['a'], {}, 'history', 'id', null)).not.toBe(weightMappingKey('r', ['b'], {}, 'history', 'id', null))
  })
  it('requires a new check when the uploaded file changes', () => {
    const first = new File(['a'], 'one.pt', { lastModified: 1 })
    const second = new File(['b'], 'two.pt', { lastModified: 2 })
    const checked = weightMappingKey('r', ['a'], {}, 'upload', '', first)
    const current = weightMappingKey('r', ['a'], {}, 'upload', '', second)
    expect(weightMappingError('upload', '', second, compatible, false, checked, current)).toContain('检查')
    expect(weightMappingError('upload', '', second, compatible, false, current, current)).toBeNull()
    expect(weightMappingError('upload', '', second, uncertain, false, current, current)).toContain('确认')
    expect(weightMappingError('upload', '', second, uncertain, true, current, current)).toBeNull()
  })

})
