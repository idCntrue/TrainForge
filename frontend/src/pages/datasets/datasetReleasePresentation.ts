import type { DatasetReleaseSummary } from '../../api'

export function formatDatasetReleaseLabel(release: DatasetReleaseSummary): string {
  const displayName = release.display_name?.trim() || release.task_id
  const parts = [displayName]
  const version = release.version?.trim()
  // Display names often already carry the version ("OTIS 外観巡検 0.1.7"); avoid repeating it.
  if (version && !displayName.includes(version)) parts.push(`v${version}`)
  if (release.task_id && release.task_id !== displayName && !displayName.includes(release.task_id)) {
    parts.push(release.task_id)
  }
  return parts.join(' · ')
}

export function resolveDatasetReleaseLabel(
  releaseId: string,
  releases: DatasetReleaseSummary[],
): string {
  const release = releases.find((candidate) => candidate.id === releaseId)
  return release ? formatDatasetReleaseLabel(release) : releaseId
}
