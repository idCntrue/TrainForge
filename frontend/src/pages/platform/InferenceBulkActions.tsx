import { Button } from 'antd'

export function InferenceBulkActions({ count, archived, onAction, onClear }: {
  count: number
  archived: boolean
  onAction: (action: 'archive' | 'unarchive' | 'delete') => void
  onClear: () => void
}) {
  if (!count) return null
  return <div className="inference-bulk-actions"><span>已选 {count} 条</span>
    <Button size="small" onClick={() => onAction(archived ? 'unarchive' : 'archive')}>{archived ? '取消归档' : '归档'}</Button>
    <Button size="small" danger onClick={() => onAction('delete')}>删除</Button>
    <Button size="small" type="text" onClick={onClear}>取消选择</Button>
  </div>
}
