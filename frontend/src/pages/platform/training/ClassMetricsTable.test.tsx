import { describe, expect, it } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { ClassMetricsTable } from './ClassMetricsTable'

describe('class metrics coverage', () => {
  it('labels zero test instances as not covered', () => {
    const html = renderToStaticMarkup(<ClassMetricsTable rows={[{ class_id: 0, class_name: 'cat', precision: 0, recall: 0, map50: 0, map50_95: 0 }]} testCounts={{ cat: { test: 0 } }} />)
    expect(html).toContain('不覆盖（无实例）')
    expect(html).not.toContain('需关注')
  })
})
