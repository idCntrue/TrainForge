import { describe, expect, it } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { ClassCoverage, coverageText, zeroInstanceCoverageMessage } from './ClassCoverage'

const empty = { instance_count: 0, image_count: 0, source_group_count: null, zero_instances: true }
const positive = { instance_count: 3, image_count: 2, source_group_count: 1, zero_instances: false }

describe('class coverage', () => {
  it('distinguishes unknown groups and zero evidence', () => {
    expect(coverageText(empty)).toContain('不覆盖（无实例）')
    expect(coverageText(empty)).toContain('来源未知')
    expect(coverageText(positive)).toContain('3 个实例 / 2 张图片')
  })
  it('shows coverage and missing evaluation warning', () => {
    const html = renderToStaticMarkup(<ClassCoverage selected={['cat']} coverage={{ release_id: 'r', split_available: { train: true, val: true, test: false }, classes: [{ class_id: 0, class_name: 'cat', splits: { train: empty, val: positive, test: empty } }] }} />)
    expect(html).toContain('验证/测试集不覆盖该类别')
    expect(html).toContain('来源未知')
  })
  it('explains zero training instances for continued vs scratch training', () => {
    expect(zeroInstanceCoverageMessage('cat', ['cat'])).toBe('训练集无实例，续训将沿用基础权重能力')
    expect(zeroInstanceCoverageMessage('cat', ['dog'])).toBe('训练集无实例，从零训练该类别学不到')
    expect(zeroInstanceCoverageMessage('cat', null)).toBe('训练集无实例，从零训练该类别学不到')
    const coverage = { release_id: 'r', split_available: { train: true, val: true, test: false }, classes: [{ class_id: 0, class_name: 'cat', splits: { train: empty, val: positive, test: empty } }] }
    expect(renderToStaticMarkup(<ClassCoverage selected={['cat']} weightClasses={['cat']} coverage={coverage} />)).toContain('续训将沿用基础权重能力')
    expect(renderToStaticMarkup(<ClassCoverage selected={['cat']} weightClasses={['dog']} coverage={coverage} />)).toContain('从零训练该类别学不到')
  })
})
