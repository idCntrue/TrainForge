import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { TrainingResultsTab } from './TrainingResultsTab'
import type { TrainingRunDetailsApiResponse } from '../../../api'

describe('training reproducibility', () => {
  it('offers replay even when there are no result images', () => {
    const details = { run_id: 'a', artifacts: [], related_runs: [] } as unknown as TrainingRunDetailsApiResponse
    const html = renderToStaticMarkup(<TrainingResultsTab details={details} />)
    expect(html).toContain('复跑验证')
    expect(html).toContain('GPU 运算不保证位级一致')
  })
})
