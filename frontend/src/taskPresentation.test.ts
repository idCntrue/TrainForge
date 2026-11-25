import { describe, expect, it } from 'vitest'

import { taskDisplayName, taskOptionLabel, taskQualifiedName } from './taskPresentation'

const base = { id: 'surface-defects', task_type: 'detect' as const }

describe('task presentation', () => {
  it('uses the human readable name when one is set', () => {
    expect(taskDisplayName({ ...base, display_name: '表面缺陷检测' })).toBe('表面缺陷检测')
  })

  it('falls back to the system identifier when the name is missing or blank', () => {
    expect(taskDisplayName({ ...base, display_name: null })).toBe('surface-defects')
    expect(taskDisplayName({ ...base, display_name: '   ' })).toBe('surface-defects')
  })

  it('keeps the identifier next to the name so data directories stay traceable', () => {
    expect(taskQualifiedName({ ...base, display_name: '表面缺陷检测' })).toBe('表面缺陷检测（surface-defects）')
    expect(taskQualifiedName({ ...base, display_name: null })).toBe('surface-defects')
  })

  it('labels select options with the name and task type', () => {
    expect(taskOptionLabel({ ...base, display_name: '表面缺陷检测' })).toBe('表面缺陷检测 · 检测')
    expect(taskOptionLabel({ id: 'lights', display_name: null, task_type: 'segment' })).toBe('lights · 分割')
  })
})
