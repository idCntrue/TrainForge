export type HardExampleSourceKind = 'inference' | 'evaluation'

export function hardExampleSourceSearch(kind: HardExampleSourceKind, id: string): string {
  const key = kind === 'inference' ? 'inference_run_id' : 'evaluation_id'
  return `?${new URLSearchParams({ [key]: id })}`
}

export function hardExampleSourceId(kind: HardExampleSourceKind, search: string): string | null {
  return new URLSearchParams(search).get(kind === 'inference' ? 'inference_run_id' : 'evaluation_id')
}
