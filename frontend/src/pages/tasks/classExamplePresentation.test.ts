import { describe, expect, it } from 'vitest'

import type { TaskClassExample } from '../../api'
import {
  boxRect,
  cleanPolygonPoints,
  groupExamplesByClass,
  normalizedBoxFromPoints,
  normalizedPointFromClient,
  polygonAttribute,
  validateExampleDraft,
  validateExampleFile,
} from './classExamplePresentation'

function example(id: string, classKey: string, sortOrder: number): TaskClassExample {
  return {
    id,
    task_id: 'task',
    class_key: classKey,
    caption: null,
    shapes: [{ shape_type: 'box', points: [0, 0, 1, 1] }],
    sort_order: sortOrder,
    created_at: '2026-01-01T00:00:00Z',
    thumbnail_url: `/api/task-class-examples/${id}/thumbnail`,
    image_url: `/api/task-class-examples/${id}/image`,
  }
}

describe('class example presentation', () => {
  it('converts pointer coordinates to clamped normalized image coordinates', () => {
    const rect = { left: 100, top: 50, width: 400, height: 200 }
    expect(normalizedPointFromClient(300, 150, rect)).toEqual([0.5, 0.5])
    expect(normalizedPointFromClient(50, 400, rect)).toEqual([0, 1])
    expect(normalizedPointFromClient(600, -50, rect)).toEqual([1, 0])
    expect(normalizedPointFromClient(10, 10, { left: 0, top: 0, width: 0, height: 0 })).toEqual([0, 0])
  })

  it('normalizes drag direction into a positive box', () => {
    expect(normalizedBoxFromPoints([0.7, 0.8], [0.2, 0.1])).toEqual([0.2, 0.1, 0.7, 0.8])
    const rect = boxRect([0.7, 0.8, 0.2, 0.1])
    expect(rect.x).toBeCloseTo(0.2)
    expect(rect.y).toBeCloseTo(0.1)
    expect(rect.width).toBeCloseTo(0.5)
    expect(rect.height).toBeCloseTo(0.7)
  })

  it('cleans double-click duplicates and closing vertices from polygons', () => {
    expect(cleanPolygonPoints([0.1, 0.1, 0.5, 0.1, 0.5, 0.1, 0.5, 0.6, 0.1, 0.1])).toEqual([0.1, 0.1, 0.5, 0.1, 0.5, 0.6])
    expect(polygonAttribute([0.1, 0.2, 0.3, 0.4])).toBe('0.1,0.2 0.3,0.4')
  })

  it('validates drafts against task type and requires outlines', () => {
    expect(validateExampleDraft({ shapes: [], taskType: 'detect', hasImage: true, caption: '' })).toBe('请先在示例图上画出要标注的物体')
    expect(validateExampleDraft({ shapes: [], taskType: 'detect', hasImage: false, caption: '' })).toBe('请先选择一张示例图片')
    expect(validateExampleDraft({
      shapes: [{ shape_type: 'box', points: [0.1, 0.1, 0.5, 0.5] }],
      taskType: 'segment',
      hasImage: true,
      caption: '',
    })).toBe('分割任务只能画多边形')
    expect(validateExampleDraft({
      shapes: [{ shape_type: 'polygon', points: [0.1, 0.1, 0.5, 0.1, 0.5, 0.5] }],
      taskType: 'detect',
      hasImage: true,
      caption: '',
    })).toBe('检测任务只能画矩形框')
    expect(validateExampleDraft({
      shapes: [{ shape_type: 'box', points: [0.1, 0.1, 1.2, 0.5] }],
      taskType: 'detect',
      hasImage: true,
      caption: '',
    })).toBe('轮廓坐标必须在图片范围内')
    expect(validateExampleDraft({
      shapes: [{ shape_type: 'box', points: [0.1, 0.1, 0.1, 0.5] }],
      taskType: 'detect',
      hasImage: true,
      caption: '',
    })).toBe('矩形框太小，请重新画')
    expect(validateExampleDraft({
      shapes: [{ shape_type: 'polygon', points: [0.1, 0.1, 0.5, 0.5] }],
      taskType: 'segment',
      hasImage: true,
      caption: '',
    })).toBe('多边形至少需要 3 个点')
    expect(validateExampleDraft({
      shapes: [{ shape_type: 'box', points: [0.1, 0.1, 0.5, 0.5] }],
      taskType: 'detect',
      hasImage: true,
      caption: 'x'.repeat(201),
    })).toBe('说明文字不能超过 200 字')
    expect(validateExampleDraft({
      shapes: [{ shape_type: 'box', points: [0.1, 0.1, 0.5, 0.5] }],
      taskType: 'detect',
      hasImage: true,
      caption: '只标主体',
    })).toBeUndefined()
  })

  it('rejects unsupported or oversized example files', () => {
    expect(validateExampleFile(new File([new Uint8Array([1])], 'example.gif'))).toBe('仅支持 JPG、PNG、WebP 图片')
    expect(validateExampleFile(new File([], 'example.png'))).toBe('图片文件是空的')
    expect(validateExampleFile(new File([new Uint8Array(5 * 1024 * 1024 + 1)], 'example.png'))).toBe('示例图片不能超过 5 MB')
    expect(validateExampleFile(new File([new Uint8Array([1])], 'example.webp'))).toBeUndefined()
  })

  it('groups and sorts examples by class name', () => {
    const grouped = groupExamplesByClass([example('b', 'scratch', 2), example('a', 'scratch', 1), example('c', 'dent', 0)])
    expect(grouped.scratch.map((item) => item.id)).toEqual(['a', 'b'])
    expect(grouped.dent.map((item) => item.id)).toEqual(['c'])
  })
})
