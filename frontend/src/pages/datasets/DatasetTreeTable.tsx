import { formatBeijingDateTime } from '../../time'
import { useState } from 'react'
import { Button, Dropdown, Empty, Modal, Pagination, Space, Table, Tag, Tooltip, message } from 'antd'
import type { ColumnsType } from 'antd/es/table'
import { Database, Eye, GitCompare, MoreHorizontal, Trash2 } from 'lucide-react'
import { api, type DatasetReleaseSummary, type TaskSummary } from '../../api'
import { MobileRecordCard } from '../../components/mobile/MobileRecordCard'
import { useMobileViewport } from '../../responsive/useMobileViewport'
import { taskDisplayName } from '../../taskPresentation'
import { formatReleaseSplit } from './releaseSplit'
import { buildDatasetGroups, releaseImageCount, type DatasetGroup } from './datasetTree'

type DeleteMode = 'record' | 'artifacts' | 'cascade'

type DatasetVersionRow = { key: string; rowType: 'release'; release: DatasetReleaseSummary; latest: boolean }
type DatasetRow = { key: string; rowType: 'dataset'; group: DatasetGroup; children: DatasetVersionRow[] }
type DatasetTreeRow = DatasetRow | DatasetVersionRow

interface DatasetTreeTableProps {
  data: DatasetReleaseSummary[]
  tasks?: TaskSummary[]
  refreshDashboard?: () => void
  onBrowse?: (release: DatasetReleaseSummary) => void
  onCompare?: (release: DatasetReleaseSummary) => void
}

function statusColor(status: string): string {
  if (status === 'published') return 'green'
  if (status === 'dvc_failed') return 'red'
  return 'orange'
}

function statusLabel(status: string): string {
  if (status === 'published') return '已发布'
  if (status === 'dvc_failed') return 'DVC 失败'
  return status
}

function imageCountLabel(release: DatasetReleaseSummary): string {
  const count = releaseImageCount(release)
  return count === null ? '—' : `${count.toLocaleString('zh-CN')} 张`
}

const PAGE_SIZE = 10

export default function DatasetTreeTable({ data, tasks = [], refreshDashboard, onBrowse, onCompare }: DatasetTreeTableProps) {
  const isMobile = useMobileViewport()
  const [page, setPage] = useState(1)
  const groups = buildDatasetGroups(data)
  const pageCount = Math.max(1, Math.ceil(groups.length / PAGE_SIZE))
  const currentPage = Math.min(page, pageCount)
  const pagedGroups = groups.slice((currentPage - 1) * PAGE_SIZE, currentPage * PAGE_SIZE)
  const taskLabel = (taskId: string) => {
    const task = tasks.find((item) => item.id === taskId)
    return task ? taskDisplayName(task) : taskId
  }

  const deleteRelease = (record: DatasetReleaseSummary, mode: DeleteMode) => {
    const cascade = mode === 'cascade'
    const deleteArtifacts = mode !== 'record'
    Modal.confirm({
      title: cascade ? '级联删除整个数据链路？' : deleteArtifacts ? '永久删除数据集版本？' : '删除数据集版本？',
      content: cascade
        ? '将永久删除该版本及其训练、模型、推理历史和全部产物。此操作不可恢复。'
        : deleteArtifacts
          ? '数据集发布目录会被永久清理；存在下游引用时操作会被阻止。'
          : '被训练或模型引用时会拒绝删除。',
      okText: cascade ? '确认级联删除' : '确认删除',
      okButtonProps: { danger: true },
      onOk: async () => {
        try {
          await api.deleteDatasetRelease(record.id, deleteArtifacts, cascade)
          refreshDashboard?.()
          message.success(cascade ? '数据集及全部下游已删除' : deleteArtifacts ? '数据集版本和文件已删除' : '数据集版本已删除')
        } catch (error) {
          message.error(error instanceof Error ? error.message : '删除版本失败')
          throw error
        }
      },
    })
  }

  if (!data.length) {
    return <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="还没有已发布的数据集版本" />
  }

  if (isMobile) {
    return <div className="mobile-dataset-groups">
      {pagedGroups.map((group) => <details className="mobile-dataset-group" key={group.key}>
        <summary className="mobile-dataset-group-heading">
          <strong>{group.name}</strong>
          <span>{group.versionCount} 个版本 · 最近 {formatBeijingDateTime(group.lastPublishedAt, 'YYYY-MM-DD')}</span>
        </summary>
        <div className="mobile-release-list mobile-record-list">
          {group.releases.map((release) => <MobileRecordCard
            key={release.id}
            title={<>v{release.version}{release.id === group.latest.id && <Tag color="green" bordered={false}>最新</Tag>}</>}
            subtitle={taskLabel(release.task_id)}
            status={<Tag color={statusColor(release.status)}>{statusLabel(release.status)}</Tag>}
            metadata={[['数据划分', formatReleaseSplit(release)], ['图片数', imageCountLabel(release)], ['发布时间', formatBeijingDateTime(release.created_at, 'YYYY-MM-DD')]]}
            metric={release.release_path}
            onClick={() => onBrowse?.(release)}
            actions={<><Button size="small" icon={<Eye size={13} />} disabled={!onBrowse} onClick={() => onBrowse?.(release)}>查看图片</Button><Button size="small" icon={<GitCompare size={13} />} disabled={!onCompare} onClick={() => onCompare?.(release)}>对比</Button><Dropdown trigger={['click']} menu={{ items: [{ key: 'record', label: '删除版本记录', danger: true }, { key: 'artifacts', label: '删除版本和目录', danger: true }, { key: 'cascade', label: '级联删除全部下游', danger: true }], onClick: ({ key }) => deleteRelease(release, key as DeleteMode) }}><Button size="small" danger icon={<MoreHorizontal size={13} />}>删除与清理</Button></Dropdown></>}
          />)}
        </div>
      </details>)}
      {groups.length > PAGE_SIZE && <Pagination
        size="small"
        current={currentPage}
        pageSize={PAGE_SIZE}
        total={groups.length}
        showSizeChanger={false}
        onChange={setPage}
      />}
    </div>
  }

  const rows: DatasetRow[] = groups.map((group) => ({
    key: `dataset:${group.key}`,
    rowType: 'dataset',
    group,
    // antd renders nested rows when the record exposes `children`.
    children: group.releases.map((release) => ({
      key: release.id,
      rowType: 'release',
      release,
      latest: release.id === group.latest.id,
    })),
  }))

  const abnormalCount = (group: DatasetGroup) => group.releases.filter((release) => release.status !== 'published').length

  const columns: ColumnsType<DatasetTreeRow> = [
    {
      title: '数据集 / 版本',
      key: 'name',
      width: 280,
      render: (_, row) => row.rowType === 'dataset'
        ? <div className="dataset-tree-title">
            <span className="dataset-tree-icon"><Database size={15} /></span>
            <div><strong title={row.group.name}>{row.group.name}</strong><small>{row.group.versionCount} 个版本</small></div>
          </div>
        : <div className="dataset-tree-version"><strong>v{row.release.version}</strong>{row.latest && <Tag color="green" bordered={false}>最新</Tag>}</div>,
    },
    {
      title: '任务',
      key: 'task',
      width: 160,
      render: (_, row) => row.rowType === 'dataset'
        ? <span>{row.group.taskIds.map(taskLabel).join(' / ')}</span>
        : <span title={row.release.task_id}>{taskLabel(row.release.task_id)}</span>,
    },
    {
      title: '状态',
      key: 'status',
      width: 110,
      render: (_, row) => row.rowType === 'dataset'
        ? (abnormalCount(row.group) === 0
            ? <Tag color="green">全部已发布</Tag>
            : <Tag color="orange">{abnormalCount(row.group)} 个版本异常</Tag>)
        : <Tag color={statusColor(row.release.status)}>{statusLabel(row.release.status)}</Tag>,
    },
    {
      title: '数据划分',
      key: 'split',
      render: (_, row) => <span className="release-split-summary">{formatReleaseSplit(row.rowType === 'dataset' ? row.group.latest : row.release)}</span>,
    },
    {
      title: '图片数',
      key: 'images',
      width: 96,
      render: (_, row) => <span className="dataset-tree-metric">{imageCountLabel(row.rowType === 'dataset' ? row.group.latest : row.release)}</span>,
    },
    {
      title: '发布时间',
      key: 'created',
      width: 116,
      render: (_, row) => <span className="dataset-tree-metric">{formatBeijingDateTime(row.rowType === 'dataset' ? row.group.lastPublishedAt : row.release.created_at, 'YYYY-MM-DD')}</span>,
    },
    {
      title: '操作',
      key: 'actions',
      render: (_, row) => row.rowType === 'dataset'
        ? <Button size="small" icon={<Eye size={13} />} disabled={!onBrowse} onClick={() => onBrowse?.(row.group.latest)}>查看最新</Button>
        : <Space>
            {onBrowse && <Button size="small" icon={<Eye size={13} />} onClick={() => onBrowse(row.release)}>查看图片</Button>}
            {onCompare && <Button size="small" icon={<GitCompare size={13} />} onClick={() => onCompare(row.release)}>对比</Button>}
            <Tooltip title="删除版本记录，保留数据文件"><Button danger size="small" icon={<Trash2 size={13} />} onClick={() => deleteRelease(row.release, 'record')} /></Tooltip>
            <Tooltip title="删除版本并清理发布目录"><Button danger size="small" icon={<Trash2 size={13} />} onClick={() => deleteRelease(row.release, 'artifacts')} /></Tooltip>
            <Tooltip title="删除该版本及其训练、模型、推理历史和全部产物"><Button danger size="small" type="primary" icon={<Trash2 size={13} />} onClick={() => deleteRelease(row.release, 'cascade')} /></Tooltip>
          </Space>,
    },
  ]

  return <Table<DatasetTreeRow>
    rowKey="key"
    size="small"
    columns={columns}
    dataSource={rows}
    pagination={{ pageSize: PAGE_SIZE, current: currentPage, total: groups.length, showSizeChanger: false, hideOnSinglePage: true, onChange: setPage }}
    rowClassName={(row) => row.rowType === 'dataset' ? 'dataset-tree-group-row' : 'dataset-tree-release-row'}
  />
}
