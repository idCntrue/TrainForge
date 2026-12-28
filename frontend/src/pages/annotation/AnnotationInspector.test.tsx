import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'

import type { AnnotationImageApiResponse } from '../../api'
import { AnnotationInspector, returnStatusForObjects, type AnnotationInspectorProps } from './AnnotationInspector'
import { createAnnotationInteraction } from './annotationInteraction'
import { buildObjectPresentation } from './annotationPresentation'

const image: AnnotationImageApiResponse = {
  frame_id: 'frame-1', task_id: 'task-1', task_type: 'segment', image_path: 'frame.jpg',
  width: 1280, height: 720, status: 'annotated', revision: 3,
  classes: ['entry-light', 'safety-sign'],
  shapes: [
    { id: 'shape-1', class_id: 0, class_name: 'entry-light', shape_type: 'polygon', coordinates: [0, 0, 1, 0, 1, 1], source: 'manual', status: 'confirmed', created_at: '', updated_at: '' },
    { id: 'shape-2', class_id: 1, class_name: 'safety-sign', shape_type: 'polygon', coordinates: [0, 0, 1, 0, 1, 1], source: 'sam2', status: 'confirmed', created_at: '', updated_at: '' },
  ],
  created_at: '', updated_at: '',
}

const displayNames = { 'entry-light': '入口指示灯', 'safety-sign': '乘梯注意事项' }
const objects = buildObjectPresentation(image.shapes, displayNames)

function render(overrides: Partial<AnnotationInspectorProps> = {}) {
  const props: AnnotationInspectorProps = {
    image,
    displayNames,
    interaction: createAnnotationInteraction(0),
    objects,
    busy: false,
    onNewClassChange: vi.fn(),
    onSelectObject: vi.fn(),
    onBeginClassEdit: vi.fn(),
    onClassDraftChange: vi.fn(),
    onSaveClass: vi.fn(),
    onCancelClassEdit: vi.fn(),
    onDeleteObject: vi.fn(),
    onStatusChange: vi.fn(),
    onSetShapeStatus: vi.fn(),
    onConfirmAllDrafts: vi.fn(),
    onNext: vi.fn(),
    draftCount: 0,
    ...overrides,
  }
  return renderToStaticMarkup(<AnnotationInspector {...props} />)
}

describe('AnnotationInspector', () => {
  it('enables the example action only for reviewed images with confirmed shapes', () => {
    const action = (html: string) => (html.match(/<button\b[^>]*>[\s\S]*?<\/button>/g) ?? []).find((button) => button.includes('设为示例图')) ?? ''
    const callback = vi.fn()
    const reviewed = { ...image, status: 'reviewed' as const }
    expect(action(render({ image: reviewed, onSetExample: callback }))).not.toContain('disabled')
    expect(action(render({ image, onSetExample: callback }))).toContain('disabled')
    expect(action(render({ image: { ...reviewed, shapes: [] }, objects: [], onSetExample: callback }))).toContain('disabled')
  })
  it('shows only the create context while a drawing tool is active', () => {
    const html = render({ interaction: { ...createAnnotationInteraction(0), tool: 'polygon' } })
    expect(html).toContain('新建对象')
    expect(html).toContain('这个对象属于哪一类')
    expect(html).not.toContain('改类别')
  })

  it('shows the selected object context without a create-class control', () => {
    const html = render({ interaction: { ...createAnnotationInteraction(0), selectedShapeId: 'shape-2' } })
    expect(html).toContain('对象 #2')
    expect(html).toContain('改类别')
    expect(html).not.toContain('这个对象属于哪一类')
  })

  it('keeps class changes in an explicit edit context', () => {
    const html = render({ interaction: { ...createAnnotationInteraction(0), selectedShapeId: 'shape-2', classDraft: 0 } })
    expect(html).toContain('修改对象 #2 的类别')
    expect(html).toContain('取消')
    expect(html).not.toContain('这个对象属于哪一类')
  })

  it('shows a prominent reviewed lock context', () => {
    const html = render({ interaction: { ...createAnnotationInteraction(0, true), selectedShapeId: 'shape-2' } })
    expect(html).toContain('已审核，只读')
    expect(html).not.toContain('改类别')
    expect(html).not.toContain('这个对象属于哪一类')
  })

  it('shows guidance in idle selection mode', () => {
    const html = render()
    expect(html).toContain('选中一个对象')
    expect(html).not.toContain('这个对象属于哪一类')
  })

  it('allows an empty image to be explicitly reviewed as a negative sample', () => {
    const emptyImage = { ...image, status: 'pending' as const, shapes: [] }
    const html = render({
      image: emptyImage,
      objects: [],
      interaction: createAnnotationInteraction(emptyImage.classes.length),
    })

    expect(html).toContain('这张图没有对象')
    expect(html).toContain('负样本')
    expect(html).toContain('确认无目标并审核')
    expect(html).not.toContain('选中一个对象')
    expect(html).not.toMatch(/<button[^>]*disabled[^>]*>[^<]*确认无目标并审核/)
  })

  it('reviews the current image without promising to advance', () => {
    const html = render()
    expect(html).toContain('>审核通过<')
    expect(html).not.toContain('下一张')
  })

  it('sends a reviewed negative sample back to pending instead of annotated', () => {
    const negative = { ...image, status: 'reviewed' as const, shapes: [] }
    const html = render({ image: negative, objects: [] })

    expect(html).toContain('退回待标注')
    expect(html).not.toContain('退回修改<')
    expect(returnStatusForObjects(0)).toBe('pending')
    expect(returnStatusForObjects(2)).toBe('annotated')
  })

  it('keeps the image summary above tall create-tool controls', () => {
    const html = render({
      interaction: { ...createAnnotationInteraction(0), tool: 'sam' },
      createControls: <div>SMART_CONTROLS</div>,
    })

    expect(html.indexOf('对象与审核')).toBeLessThan(html.indexOf('SMART_CONTROLS'))
  })
})
