import { Alert, Form, Input, Modal, message } from 'antd'
import { useState } from 'react'
import { authApi } from '../api/auth'

interface PasswordFormValues {
  current_password: string
  new_password: string
  confirm_password: string
}

interface ChangePasswordModalProps {
  open: boolean
  onClose: () => void
}

/**
 * Self-service password change for the signed-in user.
 *
 * The server keeps the current session alive and revokes every other session,
 * so the person stays logged in here and is signed out everywhere else.
 */
export default function ChangePasswordModal({ open, onClose }: ChangePasswordModalProps) {
  const [form] = Form.useForm<PasswordFormValues>()
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')

  const handleFinish = async (values: PasswordFormValues) => {
    setSubmitting(true)
    setError('')
    try {
      await authApi.changePassword(values.current_password, values.new_password)
      message.success('密码已修改，其他设备上的登录已退出')
      form.resetFields()
      onClose()
    } catch (failure) {
      setError((failure as Error)?.message || '修改密码失败')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <Modal
      title="修改密码"
      open={open}
      okText="保存新密码"
      cancelText="取消"
      confirmLoading={submitting}
      onOk={() => form.submit()}
      onCancel={() => {
        if (submitting) return
        setError('')
        form.resetFields()
        onClose()
      }}
      afterClose={() => setError('')}
      destroyOnHidden
      width={460}
    >
      {error && <Alert type="error" showIcon message={error} style={{ marginBottom: 16 }} />}
      <Form<PasswordFormValues>
        form={form}
        layout="vertical"
        onFinish={handleFinish}
        requiredMark={false}
      >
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
      </Form>
      <Alert
        type="info"
        showIcon
        message="修改后其他设备上的登录会立即失效，当前页面保持登录。"
      />
    </Modal>
  )
}
