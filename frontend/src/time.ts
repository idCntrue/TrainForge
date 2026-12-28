import dayjs, { type Dayjs } from 'dayjs'
import utc from 'dayjs/plugin/utc'
import timezone from 'dayjs/plugin/timezone'

dayjs.extend(utc)
dayjs.extend(timezone)

/** Server timestamps without an explicit offset are UTC, not browser local time. */
export function parseServerTime(value: string | null | undefined): number {
  if (!value?.trim()) return Number.NaN
  const normalized = value.trim().replace(' ', 'T')
  const withZone = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(normalized) ? normalized : `${normalized}Z`
  return Date.parse(withZone)
}

export function toBeijingDayjs(value: string | null | undefined): Dayjs | undefined {
  const timestamp = parseServerTime(value)
  return Number.isFinite(timestamp) ? dayjs(timestamp).tz('Asia/Shanghai') : undefined
}

export function formatBeijingDateTime(value: string | null | undefined, pattern = 'YYYY-MM-DD HH:mm:ss'): string {
  return toBeijingDayjs(value)?.format(pattern) ?? '—'
}

export function formatBeijingDate(value: string | null | undefined): string {
  return formatBeijingDateTime(value, 'YYYY-MM-DD')
}
