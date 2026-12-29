import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'

import { buildDisplayNamePayload, taskDisplayNameRows, addAppendClassRow, removeAppendClassRow, validateAppendClasses, buildTaskUpdatePayload, appendClassNotice, appendDatasetNotice, appendModelNotice } from './taskDisplayNames'

describe('task type edit payload', () => {
  it('only sends task_type when it changes', () => {
    expect(buildTaskUpdatePayload([], '', [], 'detect', 'detect')).not.toHaveProperty('task_type')
    expect(buildTaskUpdatePayload([], '', [], 'detect', 'segment')).toMatchObject({ task_type: 'segment' })
    expect(buildTaskUpdatePayload([], '', [], 'segment', 'detect')).toMatchObject({ task_type: 'detect' })
  })
  it('connects the edit type control, refresh and persistent failure message', () => {
    const page = readFileSync('src/pages/tasks/TasksPage.tsx', 'utf8')
    expect(page).toContain("task_type: task.task_type")
    expect(page).toContain('检测（画矩形）')
    expect(page).toContain('分割（画多边形）')
    expect(page).toContain('仅在没有标注形状、类别示例图、数据集版本、训练和模型时才能切换')
    expect(page).toContain('editingTask.task_type, values.task_type')
    expect(page).toContain('setEditError(error.message)')
    expect(page).toMatch(/setEditingTask\(undefined\)\r?\n\s*await reloadAll\(\)/)
  })
})

describe('task display name editing', () => {
  it('preserves stable class IDs and order in edit rows', () => {
    expect(taskDisplayNameRows(['elevator-id-tag', 'safety-certificate'], {
      'elevator-id-tag': '电梯编号标签',
    })).toEqual([
      { classId: 0, className: 'elevator-id-tag', displayName: '电梯编号标签' },
      { classId: 1, className: 'safety-certificate', displayName: '' },
    ])
  })

  it('trims names and omits blank mappings from the API payload', () => {
    expect(buildDisplayNamePayload([
      { classId: 0, className: 'elevator-id-tag', displayName: '  电梯编号标签 ' },
      { classId: 1, className: 'safety-certificate', displayName: ' ' },
    ])).toEqual({ 'elevator-id-tag': '电梯编号标签' })
  })
})


describe('appending task classes', () => {
  it('adds and removes rows without changing the remaining drafts', () => {
    const first = addAppendClassRow([])
    const two = addAppendClassRow([{ ...first[0], name: 'rust' }])
    expect(two).toEqual([{ name: 'rust', display_name: '' }, { name: '', display_name: '' }])
    expect(removeAppendClassRow(two, 0)).toEqual([{ name: '', display_name: '' }])
    expect(removeAppendClassRow(two, 1)).toEqual([{ name: 'rust', display_name: '' }])
  })
  it('rejects blank and case insensitive duplicates against existing and new classes', () => {
    expect(validateAppendClasses([], ['dent'])).toBeNull()
    expect(validateAppendClasses([{ name: '  ' }], [])).toContain('不能为空')
    expect(validateAppendClasses([{ name: ' DENT ' }], ['dent'])).toContain('重复')
    expect(validateAppendClasses([{ name: 'rust' }, { name: ' RUST ' }], [])).toContain('重复')
    expect(validateAppendClasses([{ name: ' rust ' }], ['dent'])).toBeNull()
  })
  it('constructs one trimmed update payload with existing names and additions', () => {
    expect(buildTaskUpdatePayload([{ classId: 0, className: 'dent', displayName: ' 凹痕 ' }], ' 表面 ', [
      { name: ' rust ', display_name: ' 锈蚀 ' }, { name: ' chip ', display_name: ' ' },
    ])).toEqual({ display_name: '表面', class_display_names: { dent: '凹痕' }, append_classes: [
      { name: 'rust', display_name: '锈蚀' }, { name: 'chip' },
    ] })
  })
  it('explains class IDs and dataset and model consequences', () => {
    expect(appendClassNotice).toContain('已有类别和 Class ID 不变')
    expect(appendDatasetNotice).toContain('已发布的数据集版本不会变化')
    expect(appendDatasetNotice).toContain('标注新类别样本并发布新的数据集版本')
    expect(appendModelNotice).toContain('旧模型不认识新类别')
    expect(appendModelNotice).toContain('重新训练并发布新模型')
  })
})
