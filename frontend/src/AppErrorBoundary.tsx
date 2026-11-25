import { Button, Result } from 'antd'
import { Component, type ErrorInfo, type ReactNode } from 'react'

import { isChunkLoadError } from './chunkRecovery'

type Props = { children: ReactNode }
type State = { error: Error | null }

/**
 * Last resort for render/import failures. Without it an uncaught error unmounts
 * the whole React tree and the user sees a bare white page with no way forward.
 */
export class AppErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('页面渲染失败', error, info)
  }

  render(): ReactNode {
    const { error } = this.state
    if (!error) return this.props.children
    const chunkFailure = isChunkLoadError(error)
    return (
      <div style={{ padding: '48px 24px' }}>
        <Result
          status="warning"
          title={chunkFailure ? '页面资源已更新' : '页面加载出错'}
          subTitle={
            chunkFailure
              ? '系统刚发布过新版本，当前标签页仍在使用旧文件。重新加载即可恢复正常。'
              : error.message
          }
          extra={
            <Button type="primary" onClick={() => window.location.reload()}>
              重新加载
            </Button>
          }
        />
      </div>
    )
  }
}
