import { Modal } from 'antd'
import type { ImageImportFailure } from '../api'

export function ImageImportFailures({ failures }: { failures: ImageImportFailure[] }) {
  return <div style={{ maxHeight: 320, overflowY: 'auto', overflowWrap: 'anywhere' }}>
    {failures.map((failure, index) => <p key={`${failure.filename}-${index}`}>
      <strong>{failure.filename}</strong>：{failure.reason}
    </p>)}
  </div>
}

export function showImageImportFailures(failures: ImageImportFailure[], importedCount: number) {
  Modal.warning({
    title: importedCount ? `已导入 ${importedCount} 张，${failures.length} 张未导入` : '所有图片校验失败，未导入任何文件',
    content: <ImageImportFailures failures={failures} />,
    okText: '知道了',
  })
}

export function showImageSelectionFailures(failures: ImageImportFailure[]) {
  Modal.warning({
    title: `${failures.length} 张图片无法加入上传列表`,
    content: <ImageImportFailures failures={failures} />,
    okText: '知道了',
  })
}
