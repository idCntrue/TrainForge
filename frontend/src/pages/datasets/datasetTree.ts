import { parseServerTime } from '../../time'
import type { DatasetReleaseSummary } from '../../api'

/**
 * A dataset is the stable grouping of releases that share a display name.
 * Versions are the immutable releases inside it.
 */
export interface DatasetGroup {
  key: string
  name: string
  taskIds: string[]
  releases: DatasetReleaseSummary[]
  latest: DatasetReleaseSummary
  versionCount: number
  imageCount: number | null
  lastPublishedAt: string
}

/**
 * Display names sometimes already carry the version ("OTIS 外観巡検 0.1.7"),
 * so a trailing version token is stripped before grouping. Otherwise every
 * release of a dataset would become its own group.
 */
export function datasetGroupName(release: DatasetReleaseSummary): string {
  const name = (release.display_name?.trim() || release.task_id?.trim() || release.id).trim()
  const version = release.version?.trim()
  if (!version) return name
  const escaped = version.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const stripped = name
    .replace(new RegExp(`(?:[\\s·•\\-_–—/]*v?${escaped})$`, 'i'), '')
    .trim()
  return stripped || name
}

/** Numeric-aware comparison so 0.1.10 sorts above 0.1.9. */
export function compareReleaseVersions(left: string, right: string): number {
  const toParts = (value: string) => value.trim().replace(/^v/i, '').split(/[.+-]/)
  const leftParts = toParts(left)
  const rightParts = toParts(right)
  const length = Math.max(leftParts.length, rightParts.length)
  for (let index = 0; index < length; index += 1) {
    const leftPart = leftParts[index] ?? '0'
    const rightPart = rightParts[index] ?? '0'
    const leftNumber = Number(leftPart)
    const rightNumber = Number(rightPart)
    if (Number.isFinite(leftNumber) && Number.isFinite(rightNumber)) {
      if (leftNumber !== rightNumber) return leftNumber - rightNumber
    } else if (leftPart !== rightPart) {
      return leftPart < rightPart ? -1 : 1
    }
  }
  return 0
}

export function releaseImageCount(release: DatasetReleaseSummary): number | null {
  if (typeof release.sample_count === 'number' && release.sample_count >= 0) return release.sample_count
  const counts = Object.values(release.split_counts ?? {})
  if (!counts.length) return null
  return counts.reduce((sum, value) => sum + (Number.isFinite(value) ? value : 0), 0)
}

/** Groups releases by dataset name, newest dataset first, newest version first. */
export function buildDatasetGroups(releases: DatasetReleaseSummary[]): DatasetGroup[] {
  const groups = new Map<string, DatasetReleaseSummary[]>()
  for (const release of releases) {
    const key = datasetGroupName(release)
    const bucket = groups.get(key)
    if (bucket) bucket.push(release)
    else groups.set(key, [release])
  }
  const result: DatasetGroup[] = []
  for (const [key, bucket] of groups) {
    const sorted = [...bucket].sort((left, right) => {
      const byVersion = compareReleaseVersions(right.version, left.version)
      if (byVersion !== 0) return byVersion
      return parseServerTime(right.created_at) - parseServerTime(left.created_at)
    })
    const latest = sorted[0]
    const lastPublishedAt = bucket.reduce(
      (newest, release) => (parseServerTime(release.created_at) > parseServerTime(newest) ? release.created_at : newest),
      bucket[0].created_at,
    )
    result.push({
      key,
      name: key,
      taskIds: Array.from(new Set(bucket.map((release) => release.task_id))),
      releases: sorted,
      latest,
      versionCount: sorted.length,
      imageCount: releaseImageCount(latest),
      lastPublishedAt,
    })
  }
  return result.sort((left, right) => parseServerTime(right.lastPublishedAt) - parseServerTime(left.lastPublishedAt))
}
