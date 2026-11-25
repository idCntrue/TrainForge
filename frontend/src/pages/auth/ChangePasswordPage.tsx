import { Alert, Button, Card, Form, Input } from 'antd'
import { useState } from 'react'
import { authApi } from '../../api/auth'
import { useAuth } from '../../auth/AuthContext'

interface PasswordFormValues {
  current_password: string
  new_password: string
  confirm_password: string
}

export default function ChangePasswordPage() {
  const { user, reload, logout } = useAuth()
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')

  const handleFinish = async (values: PasswordFormValues) => {
    setSubmitting(true)
    setError('')
    try {
      await authApi.changePassword(values.current_password, values.new_password)
      await reload()
    } catch (failure) {
      setError((failure as Error)?.message || '修改密码失败')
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
            <strong>修改初始密码</strong>
            <span>{user?.display_name || user?.username}</span>
          </div>
        </div>

        <Alert
          type="info"
          showIcon
          message="首次登录必须先修改密码"
          description="初始密码由管理员设置，修改后才能进入系统。"
          style={{ marginBottom: 16 }}
        />
        {error && (
          <Alert type="error" showIcon message={error} style={{ marginBottom: 16 }} />
        )}

        <Form<PasswordFormValues> layout="vertical" onFinish={handleFinish} requiredMark={false}>
          <Form.Item
            label="当前密码"
            name="current_password"
            rules={[{ required: true, message: '请输入当前密码' }]}
          >
            <Input.Password size="large" autoComplete="current-password" />
          </Form.Item>
          <Form.Item
            label="新密码"
            name="new_password"
            rules={[
              { required: true, message: '请输入新密码' },
              { min: 8, message: '至少 8 位' },
              {
                validator: (_rule, value: string) =>
                  !value || (/[A-Za-z]/.test(value) && /\d/.test(value))
                    ? Promise.resolve()
                    : Promise.reject(new Error('需同时包含字母和数字')),
              },
            ]}
          >
            <Input.Password size="large" autoComplete="new-password" />
          </Form.Item>
          <Form.Item
            label="确认新密码"
            name="confirm_password"
            dependencies={['new_password']}
            rules={[
              { required: true, message: '请再次输入新密码' },
              ({ getFieldValue }) => ({
                validator: (_rule, value: string) =>
                  !value || getFieldValue('new_password') === value
                    ? Promise.resolve()
                    : Promise.reject(new Error('两次输入的密码不一致')),
              }),
            ]}
          >
            <Input.Password size="large" autoComplete="new-password" />
          </Form.Item>
          <Button type="primary" htmlType="submit" size="large" block loading={submitting}>
            保存并进入系统
          </Button>
          <Button type="link" block onClick={() => void logout()}>
            退出登录
          </Button>
        </Form>
      </Card>
    </div>
  )
}
