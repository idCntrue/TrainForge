import { Alert, Button, Card, Form, Input } from 'antd'
import { useState } from 'react'
import { useAuth } from '../../auth/AuthContext'

interface LoginFormValues {
  username: string
  password: string
}

export default function LoginPage() {
  const { login, notice, clearNotice } = useAuth()
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')

  const handleFinish = async (values: LoginFormValues) => {
    setSubmitting(true)
    setError('')
    try {
      await login(values.username.trim(), values.password)
    } catch (failure) {
      setError((failure as Error)?.message || '登录失败，请重试')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="auth-screen">
      <Card className="auth-card" variant="borderless">
        <div className="auth-brand">
          <div className="brand-mark">TF</div>
          <div>
            <strong>TrainForge</strong>
            <span>模型工程平台</span>
          </div>
        </div>

        {notice && (
          <Alert
            type="warning"
            showIcon
            message={notice}
            closable
            onClose={clearNotice}
            style={{ marginBottom: 16 }}
          />
        )}
        {error && (
          <Alert type="error" showIcon message={error} style={{ marginBottom: 16 }} />
        )}

        <Form<LoginFormValues>
          layout="vertical"
          onFinish={handleFinish}
          requiredMark={false}
          autoComplete="on"
        >
          <Form.Item
            label="用户名"
            name="username"
            rules={[{ required: true, message: '请输入用户名' }]}
          >
            <Input
              size="large"
              autoFocus
              autoComplete="username"
              placeholder="请输入用户名"
            />
          </Form.Item>
          <Form.Item
            label="密码"
            name="password"
            rules={[{ required: true, message: '请输入密码' }]}
          >
            <Input.Password
              size="large"
              autoComplete="current-password"
              placeholder="请输入密码"
            />
          </Form.Item>
          <Button
            type="primary"
            htmlType="submit"
            size="large"
            block
            loading={submitting}
          >
            登录
          </Button>
        </Form>

        <p className="auth-hint">
          账号由管理员创建。忘记密码请联系超级管理员重置。
        </p>
      </Card>
    </div>
  )
}
