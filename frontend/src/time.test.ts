import { describe, expect, it } from 'vitest'
import { formatBeijingDate, formatBeijingDateTime, parseServerTime, toBeijingDayjs } from './time'

describe('server UTC and Beijing display', () => {
  it('interprets naive ISO and space-separated timestamps as UTC, including microseconds', () => {
    expect(formatBeijingDateTime('2026-12-28T08:47:00')).toBe('2026-12-28 16:47:00')
    expect(formatBeijingDateTime('2026-12-28 08:47:00.123456', 'YYYY-MM-DD HH:mm:ss.SSS')).toBe('2026-12-28 16:47:00.123')
  })
  it('honors Z and explicit offsets', () => {
    expect(formatBeijingDateTime('2026-12-28T08:47:00Z')).toBe('2026-12-28 16:47:00')
    expect(formatBeijingDateTime('2026-12-28T10:47:00+02:00')).toBe('2026-12-28 16:47:00')
    expect(formatBeijingDateTime('2026-12-28T03:47:00-05:00')).toBe('2026-12-28 16:47:00')
    expect(formatBeijingDate('2026-12-28T20:00:00Z')).toBe('2026-12-29')
  })
  it('handles empty, missing, invalid values without rendering invalid dates', () => {
    expect(toBeijingDayjs(null)).toBeUndefined()
    expect(formatBeijingDateTime('')).toBe('—')
    expect(formatBeijingDateTime('invalid')).toBe('—')
  })
  it('compares naive and offset times as instants', () => {
    const values = ['2026-12-28T08:47:00', '2026-12-28T16:46:00+08:00', '2026-12-28T08:48:00Z']
    expect(values.sort((a, b) => parseServerTime(a) - parseServerTime(b))).toEqual(['2026-12-28T16:46:00+08:00', '2026-12-28T08:47:00', '2026-12-28T08:48:00Z'])
  })
})
