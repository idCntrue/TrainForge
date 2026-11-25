import fs from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'

describe('annotation inspector narrow layout', () => {
  it('keeps the inspector scrolling independently from its pinned review footer', () => {
    const css = fs.readFileSync(path.resolve('src/styles.css'), 'utf8')

    expect(css).toContain('.annotation-inspector-scroll { flex: 1; min-height: 0; overflow-y: auto; overflow-x: hidden;')
    expect(css).toContain('.annotation-inspector-footer { flex: 0 0 auto;')
    expect(css).toContain('.smart-select-actions .ant-btn { flex: 1; }')
  })
})
