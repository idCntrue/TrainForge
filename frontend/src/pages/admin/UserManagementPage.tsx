import { formatBeijingDateTime, parseServerTime } from '../../time'
import {
  Alert,
  Button,
  Card,
  Descriptions,
  DatePicker,
  Form,
  Input,
  Modal,
  Select,
  Space,
  Table,
  Tabs,
  Tag,
  Tooltip,
  Typography,
  message,
} from 'antd'
import type { ColumnsType } from 'antd/es/table'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { authApi, type AuditEvent, type AuthUser } from '../../api/auth'

const { Text } = Typography

const PAGE_SIZE = 20

const formatTime = (value: string | null | undefined) =>
  formatBeijingDateTime(value)

const roleTag = (user: AuthUser) =>
  user.role === 'super_admin' ? <Tag color="gold">超级管理员</Tag> : <Tag>成员</Tag>

const statusTag = (user: AuthUser) =>
  user.status === 'active' ? <Tag color="green">启用</Tag> : <Tag color="red">禁用</Tag>

export default function UserManagementPage() {
  const [users, setUsers] = useState<AuthUser[]>([])
  const [total, setTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [query, setQuery] = useState('')
  const [statusFilter, setStatusFilter] = useState<string | undefined>()
  const [loading, setLoading] = useState(false)

  const [createOpen, setCreateOpen] = useState(false)
  const [editing, setEditing] = useState<AuthUser | null>(null)
  const [deleting, setDeleting] = useState<AuthUser | null>(null)
  const [temporaryPassword, setTemporaryPassword] = useState<{
    username: string
    password: string
  } | null>(null)
  const [audit, setAudit] = useState<AuditEvent[]>([])
  const [auditTotal, setAuditTotal] = useState(0)
  const [auditPage, setAuditPage] = useState(1)
  const [auditLoading, setAuditLoading] = useState(false)
  const [auditAction, setAuditAction] = useState('')
  const [auditActor, setAuditActor] = useState('')
  const [auditStart, setAuditStart] = useState<string>()
  const [auditEnd, setAuditEnd] = useState<string>()

  const [createForm] = Form.useForm()
  const [editForm] = Form.useForm()
  const [deleteForm] = Form.useForm()

  // Only the newest request may write state: fast page/filter switches can
  // otherwise land an older response on top of a newer one.
  const userRequestSeq = useRef(0)
  const auditRequestSeq = useRef(0)

  const loadUsers = useCallback(async () => {
    const seq = ++userRequestSeq.current
    setLoading(true)
    try {
      const data = await authApi.listUsers({
        query: query || undefined,
        status: statusFilter,
        page,
        pageSize: PAGE_SIZE,
      })
      if (seq !== userRequestSeq.current) return
      setUsers(data.items)
      setTotal(data.total)
    } catch (error) {
      if (seq !== userRequestSeq.current) return
      message.error((error as Error).message || '加载用户失败')
    } finally {
      if (seq === userRequestSeq.current) setLoading(false)
    }
  }, [query, statusFilter, page])

  const loadAudit = useCallback(async () => {
    const seq = ++auditRequestSeq.current
    setAuditLoading(true)
    try {
      const data = await authApi.listAuditEvents({ page: auditPage, pageSize: 50, action: auditAction || undefined, actor: auditActor || undefined, start: auditStart, end: auditEnd })
      if (seq !== auditRequestSeq.current) return
      setAudit(data.items)
      setAuditTotal(data.total)
    } catch (error) {
      if (seq !== auditRequestSeq.current) return
      message.error((error as Error).message || '加载审计日志失败')
    } finally {
      if (seq === auditRequestSeq.current) setAuditLoading(false)
    }
  }, [auditPage, auditAction, auditActor, auditStart, auditEnd])

  useEffect(() => {
    void loadUsers()
  }, [loadUsers])

  useEffect(() => {
    void loadAudit()
  }, [loadAudit])

  const handleCreate = async () => {
    const values = await createForm.validateFields()
    try {
      await authApi.createUser(values)
      message.success('用户已创建，首次登录需要修改密码')
      setCreateOpen(false)
      createForm.resetFields()
      await loadUsers()
    } catch (error) {
      message.error((error as Error).message || '创建失败')
    }
  }

  const handleEdit = async () => {
    if (!editing) return
    const values = await editForm.validateFields()
    try {
      await authApi.updateUser(editing.id, values)
      message.success('已保存')
      setEditing(null)
      await loadUsers()
    } catch (error) {
      message.error((error as Error).message || '保存失败')
    }
  }

  const handleToggleStatus = async (user: AuthUser) => {
    try {
      await authApi.updateUser(user.id, {
        status: user.status === 'active' ? 'disabled' : 'active',
      })
      message.success(user.status === 'active' ? '已禁用，该用户会话立即失效' : '已启用')
      await loadUsers()
    } catch (error) {
      message.error((error as Error).message || '操作失败')
    }
  }

  const handleResetPassword = (user: AuthUser) => {
    Modal.confirm({
      title: `重置 ${user.username} 的密码？`,
      content: '系统会生成一次性临时密码，该用户所有会话将立即失效，下次登录必须修改密码。',
      okText: '重置',
      okButtonProps: { danger: true },
      onOk: async () => {
        try {
          const result = await authApi.resetPassword(user.id)
          setTemporaryPassword({
            username: user.username,
            password: result.temporary_password,
          })
          await loadUsers()
          await loadAudit()
        } catch (error) {
          message.error((error as Error).message || '重置失败')
          throw error
        }
      },
    })
  }

  const handleDelete = async () => {
    if (!deleting) return
    const values = await deleteForm.validateFields()
    if (values.confirm !== deleting.username) {
      message.error('用户名不匹配')
      return
    }
    try {
      await authApi.deleteUser(deleting.id)
      message.success('用户已删除，用户名将永久保留')
      setDeleting(null)
      deleteForm.resetFields()
      if (users.length <= 1 && page > 1) {
        // The deleted row was the last one on this page: step back instead of
        // showing an empty page.
        setPage(page - 1)
      } else {
        await loadUsers()
      }
      await loadAudit()
    } catch (error) {
      message.error((error as Error).message || '删除失败')
    }
  }

  const handleUnlock = async (user: AuthUser) => {
    try {
      await authApi.unlockUser(user.id)
      message.success('已解锁')
      await loadUsers()
    } catch (error) {
      message.error((error as Error).message || '解锁失败')
    }
  }

  const columns: ColumnsType<AuthUser> = useMemo(
    () => [
      {
        title: '用户名',
        dataIndex: 'username',
        render: (value: string, record) => (
          <Space size={6}>
            <Text strong>{value}</Text>
            {roleTag(record)}
          </Space>
        ),
      },
      { title: '显示名', dataIndex: 'display_name' },
      { title: '状态', dataIndex: 'status', render: (_value, record) => statusTag(record) },
      {
        title: '最近登录',
        dataIndex: 'last_login_at',
        render: (_value, record) => (
          <Space direction="vertical" size={0}>
            <Text>{formatTime(record.last_login_at)}</Text>
            <Text type="secondary" style={{ fontSize: 12 }}>
              {record.last_login_ip || '—'}
            </Text>
          </Space>
        ),
      },
      {
        title: '锁定',
        dataIndex: 'locked_until',
        render: (value: string | null) =>
          value && parseServerTime(value) > Date.now() ? (
            <Tag color="orange">锁定至 {formatBeijingDateTime(value, 'HH:mm')}</Tag>
          ) : (
            <Text type="secondary">—</Text>
          ),
      },
      { title: '创建时间', dataIndex: 'created_at', render: (value: string) => formatTime(value) },
      {
        title: '操作',
        key: 'actions',
        render: (_value, record) => {
          if (record.role === 'super_admin') {
            return (
              <Tooltip title="超级管理员不可禁用或删除">
                <Button type="link" onClick={() => { setEditing(record); editForm.setFieldsValue({ display_name: record.display_name }) }}>
                  编辑
                </Button>
              </Tooltip>
            )
          }
          const locked = record.locked_until ? parseServerTime(record.locked_until) > Date.now() : false
          return (
            <Space size={0} wrap>
              <Button type="link" onClick={() => { setEditing(record); editForm.setFieldsValue({ display_name: record.display_name }) }}>
                编辑
              </Button>
              <Button type="link" onClick={() => handleResetPassword(record)}>
                重置密码
              </Button>
              {locked && (
                <Button type="link" onClick={() => void handleUnlock(record)}>
                  解锁
                </Button>
              )}
              <Button type="link" onClick={() => void handleToggleStatus(record)}>
                {record.status === 'active' ? '禁用' : '启用'}
              </Button>
              <Button type="link" danger onClick={() => { setDeleting(record); deleteForm.resetFields() }}>
                删除
              </Button>
            </Space>
          )
        },
      },
    ],
    [deleteForm, editForm],
  )

  const auditColumns: ColumnsType<AuditEvent> = [
    { title: '时间', dataIndex: 'created_at', width: 180, render: (value: string) => formatTime(value) },
    { title: '操作者', dataIndex: 'actor_username', width: 140, render: (value: string) => value || 'system' },
    { title: '动作', dataIndex: 'action', width: 220, render: (value: string, record) => <Space direction="vertical" size={0}><Text>{typeof record.detail?.summary === 'string' ? record.detail.summary : value}</Text><Text type="secondary" code>{value}</Text></Space> },
    {
      title: '对象',
      key: 'target',
      width: 200,
      render: (_value, record) => (
        <Space direction="vertical" size={0}>
          <Text>{record.target_id || '—'}</Text>
          <Text type="secondary" style={{ fontSize: 12 }}>
            {record.target_type || ''}
          </Text>
        </Space>
      ),
    },
    {
      title: '详情',
      dataIndex: 'detail',
      render: (value: Record<string, unknown>) => (
        <Text style={{ fontSize: 12 }} code>
          {JSON.stringify(value)}
        </Text>
      ),
    },
    { title: 'IP', dataIndex: 'ip', width: 140, render: (value: string) => value || '—' },
  ]

  return (
    <Space direction="vertical" size={16} style={{ width: '100%' }}>
      <Alert
        type="info"
        showIcon
        message="账号只由超级管理员创建；每个账号同一时间只能在一个地方登录，新登录会挤掉旧会话。"
      />
      <Card>
        <Tabs
          items={[
            {
              key: 'users',
              label: '用户列表',
              children: (
                <Space direction="vertical" size={12} style={{ width: '100%' }}>
                  <Space wrap>
                    <Input.Search
                      allowClear
                      placeholder="搜索用户名或显示名"
                      style={{ width: 260 }}
                      onSearch={(value) => {
                        setPage(1)
                        setQuery(value.trim())
                      }}
                    />
                    <Select
                      allowClear
                      placeholder="状态"
                      style={{ width: 140 }}
                      value={statusFilter}
                      onChange={(value) => {
                        setPage(1)
                        setStatusFilter(value)
                      }}
                      options={[
                        { value: 'active', label: '启用' },
                        { value: 'disabled', label: '禁用' },
                      ]}
                    />
                    <Button type="primary" onClick={() => setCreateOpen(true)}>
                      新建用户
                    </Button>
                  </Space>
                  <Table
                    rowKey="id"
                    size="middle"
                    loading={loading}
                    columns={columns}
                    dataSource={users}
                    pagination={{
                      current: page,
                      pageSize: PAGE_SIZE,
                      total,
                      showSizeChanger: false,
                      onChange: setPage,
                    }}
                  />
                </Space>
              ),
            },
            {
              key: 'audit',
              label: '审计日志',
              children: (
                <Space direction="vertical" style={{ width: '100%' }}>
                <Space wrap>
                  <Input.Search allowClear placeholder="动作代码" onSearch={(value) => { setAuditPage(1); setAuditAction(value.trim()) }} />
                  <Input.Search allowClear placeholder="操作者" onSearch={(value) => { setAuditPage(1); setAuditActor(value.trim()) }} />
                  <DatePicker.RangePicker showTime placeholder={['开始时间', '结束时间']} onChange={(values) => { setAuditPage(1); setAuditStart(values?.[0]?.toISOString()); setAuditEnd(values?.[1]?.toISOString()) }} />
                </Space>
                <Table
                  rowKey="id"
                  size="middle"
                  loading={auditLoading}
                  columns={auditColumns}
                  dataSource={audit}
                  pagination={{
                    current: auditPage,
                    pageSize: 50,
                    total: auditTotal,
                    showSizeChanger: false,
                    onChange: setAuditPage,
                  }}
                />
                </Space>
              ),
            },
          ]}
        />
      </Card>

      <Modal
        title="新建用户"
        open={createOpen}
        onCancel={() => setCreateOpen(false)}
        onOk={() => void handleCreate()}
        okText="创建"
        destroyOnHidden
      >
        <Form form={createForm} layout="vertical" requiredMark={false}>
          <Form.Item
            label="用户名"
            name="username"
            rules={[
              { required: true, message: '请输入用户名' },
              { min: 3, max: 32, message: '长度 3-32 位' },
              { pattern: /^[A-Za-z0-9._-]+$/, message: '只能包含字母、数字、点、下划线和中划线' },
            ]}
          >
            <Input autoComplete="off" />
          </Form.Item>
          <Form.Item label="显示名" name="display_name" rules={[{ required: true, message: '请输入显示名' }]}>
            <Input autoComplete="off" />
          </Form.Item>
          <Form.Item
            label="初始密码"
            name="password"
            rules={[
              { required: true, message: '请输入初始密码' },
              { min: 8, message: '至少 8 位' },
              {
                validator: (_rule, value: string) =>
                  !value || (/[A-Za-z]/.test(value) && /\d/.test(value))
                    ? Promise.resolve()
                    : Promise.reject(new Error('需同时包含字母和数字')),
              },
            ]}
          >
            <Input.Password autoComplete="new-password" />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title={`编辑 ${editing?.username ?? ''}`}
        open={!!editing}
        onCancel={() => setEditing(null)}
        onOk={() => void handleEdit()}
        okText="保存"
        destroyOnHidden
      >
        <Form form={editForm} layout="vertical" requiredMark={false}>
          <Form.Item label="显示名" name="display_name" rules={[{ required: true, message: '请输入显示名' }]}>
            <Input />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title={`删除 ${deleting?.username ?? ''}`}
        open={!!deleting}
        onCancel={() => setDeleting(null)}
        onOk={() => void handleDelete()}
        okText="确认删除"
        okButtonProps={{ danger: true }}
        destroyOnHidden
      >
        <Alert
          type="warning"
          showIcon
          message="删除后该账号立即失效，用户名永久保留，审计记录不受影响。"
          style={{ marginBottom: 12 }}
        />
        <Form form={deleteForm} layout="vertical">
          <Form.Item
            label={`请输入用户名 ${deleting?.username ?? ''} 确认`}
            name="confirm"
            rules={[{ required: true, message: '请输入用户名' }]}
          >
            <Input autoComplete="off" />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title="一次性临时密码"
        open={!!temporaryPassword}
        onCancel={() => setTemporaryPassword(null)}
        footer={
          <Button type="primary" onClick={() => setTemporaryPassword(null)}>
            我已记录
          </Button>
        }
        destroyOnHidden
      >
        <Alert
          type="warning"
          showIcon
          message="关闭后无法再次查看"
          description="请通过安全渠道转交给对方，对方首次登录必须修改密码。"
          style={{ marginBottom: 12 }}
        />
        <Descriptions column={1} size="small" bordered>
          <Descriptions.Item label="用户名">{temporaryPassword?.username}</Descriptions.Item>
          <Descriptions.Item label="临时密码">
            <Text copyable code>
              {temporaryPassword?.password}
            </Text>
          </Descriptions.Item>
        </Descriptions>
      </Modal>
    </Space>
  )
}
