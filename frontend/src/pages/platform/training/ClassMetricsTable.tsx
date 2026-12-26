import { Table, Tag } from 'antd'
import type { TestMetricsReport } from '../../../api'
import { metricText } from './trainingDetails'

export function ClassMetricsTable({ rows, testCounts }: { rows: TestMetricsReport['per_class']; testCounts?: Record<string, Record<string, number>> }) {
  const weakest = [...rows].filter((row) => row.map50_95 != null && testCounts?.[row.class_name]?.test !== 0).sort((a, b) => (a.map50_95 ?? 0) - (b.map50_95 ?? 0))[0]?.class_id
  const display = (value: number | null, row: TestMetricsReport['per_class'][number]) => testCounts?.[row.class_name]?.test === 0 ? '不覆盖（无实例）' : metricText(value)
  return <Table size="small" pagination={false} rowKey="class_id" dataSource={rows} columns={[
    { title: '类别', dataIndex: 'class_name', render: (value, row) => <span>{value} {row.class_id === weakest && <Tag color="warning">需关注</Tag>}</span> },
    { title: 'Precision', dataIndex: 'precision', render: display },
    { title: 'Recall', dataIndex: 'recall', render: display },
    { title: 'mAP50', dataIndex: 'map50', render: display },
    { title: '严格 mAP50-95', dataIndex: 'map50_95', render: display },
  ]} />
}
