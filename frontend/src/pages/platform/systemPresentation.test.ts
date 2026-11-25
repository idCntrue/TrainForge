import { describe, expect, it } from 'vitest'
import type { HealthDetails, HealthStatus } from '../../api'
import {
  buildDiagnosticText,
  buildDiagnostics,
  classifyWarnings,
  containerMemory,
  diagnosticSummary,
  formatBytes,
  usagePercent,
} from './systemPresentation'

const health: HealthStatus = {
  status: 'ok',
  storage_root: '/srv/yolo-factory',
  disk: { total: 100 * 1024 ** 3, used: 70 * 1024 ** 3, free: 30 * 1024 ** 3 },
  gpu: { available: false, device: null, memory_bytes: null, cuda_version: null },
  versions: { python: '3.10.12', torch: '2.5.1', ultralytics: '8.3.0', cuda: null },
  active_jobs: { training: 1, inference: 0 },
  database: { path: '/srv/yolo-factory/registry/factory.db', size_bytes: 12 * 1024 ** 2 },
}

const details: HealthDetails = {
  sampled_at: '2026-11-20T01:00:00+00:00',
  api_process_rss_bytes: 180 * 1024 ** 2,
  memory: {
    cgroup_memory_limit_bytes: 900 * 1024 ** 2,
    cgroup_memory_current_bytes: 600 * 1024 ** 2,
    cgroup_memory_peak_bytes: 720 * 1024 ** 2,
    cgroup_memory_oom_kill: 0,
  },
  storage: {
    total_bytes: 100 * 1024 ** 3,
    used_bytes: 70 * 1024 ** 3,
    free_bytes: 30 * 1024 ** 3,
    free_percent: 30,
  },
  gpu: null,
  sqlite: { quick_check: 'ok', database_bytes: 12 * 1024 ** 2, wal_bytes: 512 * 1024 },
  active_work: { training: 1, inference: 0, background_jobs: 2, heavy_operation: null },
  warnings: [],
}

describe('system presentation', () => {
  it('formats byte sizes across units', () => {
    expect(formatBytes(512)).toBe('512 B')
    expect(formatBytes(1536)).toBe('1.5 KB')
    expect(formatBytes(5 * 1024 ** 2)).toBe('5.0 MB')
    expect(formatBytes(2.5 * 1024 ** 3)).toBe('2.5 GB')
    expect(formatBytes(null)).toBe('-')
    expect(formatBytes(0)).toBe('0 B')
  })

  it('computes usage percentages without dividing by zero', () => {
    expect(usagePercent(70, 100)).toBe(70)
    expect(usagePercent(0, 0)).toBe(0)
    expect(usagePercent(null, 100)).toBe(0)
    expect(usagePercent(150, 100)).toBe(100)
  })

  it('reads cgroup memory and tolerates missing fields', () => {
    expect(containerMemory(details)).toEqual({
      used: 600 * 1024 ** 2,
      limit: 900 * 1024 ** 2,
      peak: 720 * 1024 ** 2,
      oomKills: 0,
    })
    expect(containerMemory(null)).toEqual({ used: null, limit: null, peak: null, oomKills: null })
  })

  it('reports all checks passing on a healthy container', () => {
    const items = buildDiagnostics(health, details)
    expect(diagnosticSummary(items)).toEqual({ state: 'ok', text: '全部检查通过' })
    // GPU 不可用在这台机器上是部署方式，不是错误
    expect(items.find((item) => item.key === 'gpu')?.state).toBe('info')
    expect(items.find((item) => item.key === 'disk')?.detail).toBe('已用 70%，剩余 30.0 GB')
  })

  it('warns on low disk, memory pressure and a failed integrity check', () => {
    const tight: HealthDetails = {
      ...details,
      storage: { total_bytes: 100 * 1024 ** 3, used_bytes: 96 * 1024 ** 3, free_bytes: 4 * 1024 ** 3, free_percent: 4 },
      sqlite: { ...details.sqlite, quick_check: 'database disk image is malformed' },
      memory: { ...details.memory, cgroup_memory_current_bytes: 800 * 1024 ** 2 },
      warnings: ['SQLite check unavailable: disk I/O error'],
    }
    const items = buildDiagnostics(health, tight)
    const byKey = Object.fromEntries(items.map((item) => [item.key, item]))
    expect(byKey.disk.state).toBe('warn')
    expect(byKey.sqlite.state).toBe('error')
    expect(byKey.memory.state).toBe('warn')
    expect(byKey.warnings.state).toBe('warn')
    expect(diagnosticSummary(items).state).toBe('error')
  })

  it('treats a missing GPU probe as expected, not as a warning', () => {
    const cpuOnly: HealthDetails = { ...details, warnings: ['GPU metrics unavailable: [WinError 2]'] }
    const items = buildDiagnostics(health, cpuOnly)
    expect(items.find((item) => item.key === 'warnings')?.state).toBe('ok')
    expect(diagnosticSummary(items).state).toBe('ok')
    expect(classifyWarnings(['GPU metrics unavailable: x'])).toEqual({ expected: ['GPU metrics unavailable: x'], unexpected: [] })
    expect(classifyWarnings(['SQLite check unavailable: x']).unexpected).toHaveLength(1)
  })

  it('degrades to unknown checks when details are unavailable', () => {
    const items = buildDiagnostics(health, null)
    expect(items.find((item) => item.key === 'sqlite')?.state).toBe('unknown')
    expect(diagnosticSummary(items).state).toBe('unknown')
  })

  it('builds a copyable diagnostic report', () => {
    const text = buildDiagnosticText(health, details, buildDiagnostics(health, details))
    expect(text).toContain('TrainForge 系统状态')
    expect(text).toContain('Python 3.10.12 · Torch 2.5.1 · Ultralytics 8.3.0')
    expect(text).toContain('训练 1 · 推理 0 · 后台任务 2')
    expect(text).toContain('quick_check=ok')
  })
})
