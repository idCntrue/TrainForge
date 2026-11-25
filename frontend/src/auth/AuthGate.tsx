import { Spin } from 'antd'
import type { ReactNode } from 'react'
import ChangePasswordPage from '../pages/auth/ChangePasswordPage'
import LoginPage from '../pages/auth/LoginPage'
import { useAuth } from './AuthContext'

export function AuthGate({ children }: { children: ReactNode }) {
  const { status, user } = useAuth()

  if (status === 'loading') {
    return (
      <div className="auth-screen auth-screen--center">
        <Spin size="large" />
        <p className="auth-muted">正在校验登录状态…</p>
      </div>
    )
  }

  if (status === 'anonymous' || !user) {
    return <LoginPage />
  }

  if (user.must_change_password) {
    return <ChangePasswordPage />
  }

  return <>{children}</>
}
