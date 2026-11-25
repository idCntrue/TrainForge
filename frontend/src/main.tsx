import '@ant-design/v5-patch-for-react-19'
import React from 'react'
import ReactDOM from 'react-dom/client'
import { ConfigProvider } from 'antd'
import zhCN from 'antd/locale/zh_CN'
import App from './App'
import { AppErrorBoundary } from './AppErrorBoundary'
import { AuthGate } from './auth/AuthGate'
import { AuthProvider } from './auth/AuthContext'
import { installChunkReloadHandler } from './chunkRecovery'
import './styles.css'

installChunkReloadHandler()

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <ConfigProvider
      locale={zhCN}
      theme={{
        token: {
          colorPrimary: '#126e5b',
          colorInfo: '#2563a6',
          colorSuccess: '#2f7d4a',
          colorWarning: '#a86616',
          colorError: '#b43b3b',
          borderRadius: 6,
          fontFamily: 'Inter, "Microsoft YaHei", system-ui, sans-serif',
        },
      }}
    >
      <AppErrorBoundary>
        <AuthProvider>
          <AuthGate>
            <App />
          </AuthGate>
        </AuthProvider>
      </AppErrorBoundary>
    </ConfigProvider>
  </React.StrictMode>,
)
