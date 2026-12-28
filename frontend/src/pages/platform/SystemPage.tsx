import { formatBeijingDateTime } from '../../time'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { Alert, Button, Progress, Select, Skeleton, Space, Tag, Tooltip, message } from 'antd'
import {
  Activity,
  Archive,
  ArrowRight,
  Check,
  Copy,
  Cpu,
  Database,
  Gauge,
  HardDrive,
  Info,
  RefreshCw,
  ShieldCheck,
  TriangleAlert,
  X,
} from 'lucide-react'

import { api } from '../../api'
import type { DatabaseBackupInfo, HealthDetails, HealthStatus } from '../../api'
import { PageHeader } from '../../components/platform/PageHeader'
import type { ViewKey } from '../../navigation'
import {
  buildDiagnosticText,
  buildDiagnostics,
  classifyWarnings,
  containerMemory,
  diagnosticSummary,
  formatBytes,
  usagePercent,
} from './systemPresentation'
import type { DiagnosticState } from './systemPresentation'
import './systemPage.css'

const AUTO_REFRESH_KEY = 'trainforge.system.autoRefresh'
const AUTO_REFRESH_OPTIONS = [
  { value: 0, label: '自动刷新：关闭' },
  { value: 15, label: '自动刷新：15 秒' },
  { value: 30, label: '自动刷新：30 秒' },
  { value: 60, label: '自动刷新：60 秒' },
]

const readStoredInterval = (): number => {
  const raw = Number(window.localStorage.getItem(AUTO_REFRESH_KEY))
  return AUTO_REFRESH_OPTIONS.some((option) => option.value === raw && raw > 0) ? raw : 0
}

const stateLabel: Record<DiagnosticState, string> = { ok: '正常', warn: '留意', error: '异常', info: '说明', unknown: '未知' }

function StateIcon({ state }: { state: DiagnosticState }) {
  if (state === 'ok') return <Check size={14} />
  if (state === 'warn') return <TriangleAlert size={14} />
  if (state === 'error') return <X size={14} />
  return <Info size={14} />
}

function MetricTile({ icon, tone, label, value, detail }: {
  icon: React.ReactNode
  tone: 'green' | 'blue' | 'amber' | 'teal' | 'red'
  label: string
  value: React.ReactNode
  detail: React.ReactNode
}) {
  return (
    <div className="platform-metric system-tile">
      <span className={`platform-metric-icon ${tone}`}>{icon}</span>
      <div>
        <span>{label}</span>
        <strong>{value}</strong>
        <small>{detail}</small>
      </div>
    </div>
  )
}

function KeyValue({ label, children, mono }: { label: string; children: React.ReactNode; mono?: boolean }) {
  return (
    <div className="system-kv">
      <span>{label}</span>
      <div className={mono ? 'system-mono' : undefined}>{children}</div>
    </div>
  )
}

export default function SystemPage({ health, onRefresh, onNavigate }: {
  health: HealthStatus | null
  onRefresh: () => void
  onNavigate?: (view: ViewKey) => void
}) {
  const [details, setDetails] = useState<HealthDetails | null>(null)
  const [detailsError, setDetailsError] = useState('')
  const [backups, setBackups] = useState<DatabaseBackupInfo[]>([])
  const [backupBusy, setBackupBusy] = useState(false)
  const [loading, setLoading] = useState(false)
  const [intervalSeconds, setIntervalSeconds] = useState(readStoredInterval)

  const loadDetails = useCallback(async () => {
    setLoading(true)
    try {
      setDetails(await api.healthDetails())
      setDetailsError('')
    } catch (error) {
      setDetailsError(error instanceof Error ? error.message : '无法读取系统详情')
    } finally {
      setLoading(false)
    }
  }, [])

  const loadBackups = useCallback(async () => {
    try {
      setBackups(await api.listDatabaseBackups())
    } catch {
      setBackups([])
    }
  }, [])

  useEffect(() => {
    void loadDetails()
    void loadBackups()
  }, [loadDetails, loadBackups])

  const refresh = useCallback(() => {
    onRefresh()
    void loadDetails()
    void loadBackups()
  }, [onRefresh, loadDetails, loadBackups])

  useEffect(() => {
    if (!intervalSeconds) return
    const timer = window.setInterval(refresh, intervalSeconds * 1000)
    return () => window.clearInterval(timer)
  }, [intervalSeconds, refresh])

  const diagnostics = useMemo(() => buildDiagnostics(health, details), [health, details])
  const summary = useMemo(() => diagnosticSummary(diagnostics), [diagnostics])
  const unexpectedWarnings = useMemo(() => classifyWarnings(details?.warnings ?? []).unexpected, [details])

  const runBackup = async () => {
    setBackupBusy(true)
    try {
      const created = await api.createDatabaseBackup()
      message.success(`已备份：${formatBytes(created.size_bytes)}，完整性 ${created.integrity_check}`)
      await loadBackups()
      void loadDetails()
    } catch (error) {
      message.error(error instanceof Error ? error.message : '备份失败')
    } finally {
      setBackupBusy(false)
    }
  }

  const copyDiagnostics = async () => {
    const text = buildDiagnosticText(health, details, diagnostics)
    try {
      await navigator.clipboard.writeText(text)
      message.success('诊断信息已复制')
    } catch {
      message.error('浏览器未允许写剪贴板，请手动复制')
    }
  }

  const changeInterval = (value: number) => {
    setIntervalSeconds(value)
    if (value) window.localStorage.setItem(AUTO_REFRESH_KEY, String(value))
    else window.localStorage.removeItem(AUTO_REFRESH_KEY)
  }

  if (!health && !details) return <Skeleton active paragraph={{ rows: 10 }} />

  const memory = containerMemory(details)
  const memoryPercent = usagePercent(memory.used, memory.limit)
  const diskUsedPercent = details ? usagePercent(details.storage.used_bytes, details.storage.total_bytes) : health?.disk ? usagePercent(health.disk.used, health.disk.total) : 0
  const freeBytes = details?.storage.free_bytes ?? health?.disk.free ?? null
  const activeTraining = details?.active_work.training ?? health?.active_jobs.training ?? 0
  const activeInference = details?.active_work.inference ?? health?.active_jobs.inference ?? 0
  const gpu = health?.gpu
  const gpuRuntime = details?.gpu
  const sampledAt = details?.sampled_at ?? null

  return (
    <div className="platform-stack system-page">
      <PageHeader
        title="系统状态"
        description="存储、计算资源与运行环境。数据来自后端健康检查，可开启自动刷新。"
        actions={<Space wrap>
          <Select
            size="middle"
            value={intervalSeconds}
            options={AUTO_REFRESH_OPTIONS}
            onChange={changeInterval}
            style={{ width: 150 }}
          />
          <Button icon={<RefreshCw size={15} />} loading={loading} onClick={refresh}>刷新</Button>
          <Button icon={<Copy size={15} />} onClick={copyDiagnostics}>复制诊断</Button>
        </Space>}
      />

      {detailsError && (
        <Alert type="warning" showIcon message="系统详情读取失败" description={`${detailsError}。下方只展示基础健康数据。`} />
      )}
      {unexpectedWarnings.length > 0 && (
        <Alert
          type="warning"
          showIcon
          message="后端采样有告警"
          description={<ul className="system-warning-list">{unexpectedWarnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>}
        />
      )}

      <section className={`system-summary ${summary.state}`}>
        <div className="system-summary-main">
          <span className={`system-dot ${summary.state}`} />
          <div>
            <strong>{summary.text}</strong>
            <small>{sampledAt ? `后端采样于 ${formatBeijingDateTime(sampledAt)}` : '尚未取到后端采样时间'}</small>
          </div>
        </div>
        <div className="system-summary-checks">
          {diagnostics.map((item) => (
            <Tooltip key={item.key} title={item.detail}>
              <span className={`system-chip ${item.state}`}>
                <StateIcon state={item.state} />
                {item.label}
              </span>
            </Tooltip>
          ))}
        </div>
      </section>

      <section className="platform-metric-grid system-metric-grid">
        <MetricTile
          icon={<HardDrive size={20} />}
          tone={diskUsedPercent >= 90 ? 'red' : diskUsedPercent >= 75 ? 'amber' : 'teal'}
          label="磁盘可用"
          value={formatBytes(freeBytes)}
          detail={`总 ${formatBytes(details?.storage.total_bytes ?? health?.disk.total)}，已用 ${diskUsedPercent}%`}
        />
        <MetricTile
          icon={<Gauge size={20} />}
          tone={memoryPercent >= 90 ? 'red' : memoryPercent >= 75 ? 'amber' : 'blue'}
          label="容器内存"
          value={memory.used != null && memory.limit != null ? `${memoryPercent}%` : '-'}
          detail={memory.used != null && memory.limit != null
            ? `${formatBytes(memory.used)} / ${formatBytes(memory.limit)}`
            : '非容器环境或未取到 cgroup'}
        />
        <MetricTile
          icon={<Cpu size={20} />}
          tone={gpu?.available ? 'green' : 'blue'}
          label="GPU"
          value={gpu?.available ? `${Math.round(gpuRuntime?.utilization_percent ?? 0)}%` : 'CPU'}
          detail={gpu?.available ? (gpuRuntime?.name ?? gpu.device ?? '可用') : '无 GPU，CPU 推理'}
        />
        <MetricTile
          icon={<Activity size={20} />}
          tone={activeTraining + activeInference > 0 ? 'amber' : 'green'}
          label="活跃任务"
          value={activeTraining + activeInference}
          detail={`训练 ${activeTraining} · 推理 ${activeInference}`}
        />
      </section>

      <div className="system-dashboard-grid">
        <section className="platform-panel system-dashboard-panel" tabIndex={0} aria-labelledby="system-storage-heading">
          <div className="platform-panel-heading">
            <div>
              <h3 id="system-storage-heading">存储与数据库</h3>
              <p>训练产物、数据集与注册表都落在同一块盘上</p>
            </div>
          </div>
          <div className="system-bar">
            <div className="system-bar-label">
              <span>磁盘使用</span>
              <strong>{diskUsedPercent}%</strong>
            </div>
            <Progress
              percent={diskUsedPercent}
              showInfo={false}
              status={diskUsedPercent >= 90 ? 'exception' : 'normal'}
              strokeColor={diskUsedPercent >= 90 ? '#c53b32' : diskUsedPercent >= 75 ? '#d18b1f' : '#1b9077'}
            />
            <small>{formatBytes(details?.storage.used_bytes ?? health?.disk.used)} 已用 · {formatBytes(freeBytes)} 可用 · {formatBytes(details?.storage.total_bytes ?? health?.disk.total)} 总计</small>
          </div>

          <div className="system-kv-list">
            <KeyValue label="存储根目录" mono>{health?.storage_root ?? '-'}</KeyValue>
            <KeyValue label="数据库大小" mono>
              {formatBytes(details?.sqlite.database_bytes ?? health?.database.size_bytes)}
              {details && <span className="system-inline-note">WAL {formatBytes(details.sqlite.wal_bytes)}</span>}
            </KeyValue>
            <KeyValue label="数据库路径" mono>{health?.database.path ?? '-'}</KeyValue>
            <KeyValue label="完整性检查">
              {details?.sqlite.quick_check
                ? <Tag color={details.sqlite.quick_check === 'ok' ? 'green' : 'red'}>{details.sqlite.quick_check}</Tag>
                : <span className="platform-muted">未取到</span>}
            </KeyValue>
          </div>

          <div className="system-backup">
            <div className="system-backup-heading">
              <div>
                <strong><Archive size={14} /> 数据库备份</strong>
                <small>备份文件落在存储根目录，可离线拷走</small>
              </div>
              <Button size="small" loading={backupBusy} onClick={runBackup}>立即备份</Button>
            </div>
            {backups.length === 0
              ? <p className="system-empty">还没有备份记录</p>
              : <ul className="system-backup-list">
                  {backups.slice(0, 3).map((backup) => (
                    <li key={backup.id}>
                      <div>
                        <strong>{formatBeijingDateTime(backup.created_at)}</strong>
                        <small title={backup.relative_path}>{backup.relative_path}</small>
                      </div>
                      <div className="system-backup-meta">
                        <span>{formatBytes(backup.size_bytes)}</span>
                        <Tooltip title={`sha256: ${backup.sha256}`}>
                          <Tag color={backup.integrity_check === 'ok' ? 'green' : 'orange'}>
                            <ShieldCheck size={11} /> {backup.integrity_check}
                          </Tag>
                        </Tooltip>
                      </div>
                    </li>
                  ))}
                </ul>}
          </div>
        </section>

        <section className="platform-panel system-dashboard-panel" tabIndex={0} aria-labelledby="system-compute-heading">
          <div className="platform-panel-heading">
            <div>
              <h3 id="system-compute-heading">计算资源</h3>
              <p>推理与训练共享这台机器的 CPU 和内存</p>
            </div>
          </div>

          <div className="system-bar">
            <div className="system-bar-label">
              <span>容器内存</span>
              <strong>{memory.used != null && memory.limit != null ? `${memoryPercent}%` : '-'}</strong>
            </div>
            <Progress
              percent={memoryPercent}
              showInfo={false}
              status={memoryPercent >= 95 ? 'exception' : 'normal'}
              strokeColor={memoryPercent >= 90 ? '#c53b32' : memoryPercent >= 75 ? '#d18b1f' : '#2f6fb3'}
            />
            <small>
              {memory.used != null && memory.limit != null
                ? `${formatBytes(memory.used)} 已用 · 上限 ${formatBytes(memory.limit)}${memory.peak != null ? ` · 峰值 ${formatBytes(memory.peak)}` : ''}`
                : '未运行在容器内，或未读取到 cgroup 数据'}
            </small>
          </div>

          <div className="system-kv-list">
            <KeyValue label="API 进程内存">{formatBytes(details?.api_process_rss_bytes)}</KeyValue>
            <KeyValue label="OOM 次数">
              {memory.oomKills == null
                ? <span className="platform-muted">-</span>
                : <Tag color={memory.oomKills > 0 ? 'red' : 'green'}>{memory.oomKills}</Tag>}
            </KeyValue>
            <KeyValue label="GPU 设备">{gpu?.available ? (gpu.device ?? '可用') : '无（CPU 推理）'}</KeyValue>
            {gpu?.available && (
              <KeyValue label="显存">
                {gpuRuntime
                  ? <span>{formatBytes(gpuRuntime.memory_used_bytes)} / {formatBytes(gpuRuntime.memory_total_bytes)}<span className="system-inline-note">利用率 {Math.round(gpuRuntime.utilization_percent)}%</span></span>
                  : gpu.memory_bytes != null ? formatBytes(gpu.memory_bytes) : <span className="platform-muted">-</span>}
              </KeyValue>
            )}
          </div>

          <div className="system-jobs">
            <div className="system-job" data-active={activeTraining > 0}>
              <div><span>训练中</span><strong>{activeTraining}</strong></div>
              {onNavigate && <Button size="small" type="text" onClick={() => onNavigate('training')}>查看<ArrowRight size={13} /></Button>}
            </div>
            <div className="system-job" data-active={activeInference > 0}>
              <div><span>推理中</span><strong>{activeInference}</strong></div>
              {onNavigate && <Button size="small" type="text" onClick={() => onNavigate('inference')}>查看<ArrowRight size={13} /></Button>}
            </div>
            <div className="system-job" data-active={(details?.active_work.background_jobs ?? 0) > 0}>
              <div><span>后台任务</span><strong>{details?.active_work.background_jobs ?? 0}</strong></div>
              <small>{details?.active_work.heavy_operation ? `重操作：${details.active_work.heavy_operation}` : '无进行中的重操作'}</small>
            </div>
          </div>
        </section>
        <section className="platform-panel system-dashboard-panel" tabIndex={0} aria-labelledby="system-checks-heading">
          <div className="platform-panel-heading">
            <div>
              <h3 id="system-checks-heading">体检清单</h3>
              <p>一眼看出哪一项需要处理</p>
            </div>
          </div>
          <ul className="system-check-list">
            {diagnostics.map((item) => (
              <li key={item.key} className={item.state}>
                <span className="system-check-icon"><StateIcon state={item.state} /></span>
                <div>
                  <strong>{item.label}</strong>
                  <small>{item.detail}</small>
                </div>
                <span className="system-check-state">{stateLabel[item.state]}</span>
              </li>
            ))}
          </ul>
        </section>

        <section className="platform-panel system-dashboard-panel" tabIndex={0} aria-labelledby="system-environment-heading">
          <div className="platform-panel-heading">
            <div>
              <h3 id="system-environment-heading">运行环境</h3>
              <p>{`${window.location.origin}/api`}</p>
            </div>
          </div>
          <div className="system-kv-list">
            <KeyValue label="Python" mono>{health?.versions.python ?? '-'}</KeyValue>
            <KeyValue label="PyTorch" mono>{health?.versions.torch ?? '-'}</KeyValue>
            <KeyValue label="Ultralytics" mono>{health?.versions.ultralytics ?? '-'}</KeyValue>
            <KeyValue label="CUDA" mono>{health?.versions.cuda ?? '-'}</KeyValue>
            <KeyValue label="许可"><a href="https://github.com/idCntrue/TrainForge" target="_blank" rel="noreferrer">AGPL-3.0</a></KeyValue>
          </div>
          <p className="system-footnote">
            <Database size={12} /> 采样时间 {sampledAt ? formatBeijingDateTime(sampledAt) : '未知'}
            {intervalSeconds > 0 && <> · 每 {intervalSeconds} 秒自动刷新</>}
          </p>
        </section>
      </div>
    </div>
  )
}
