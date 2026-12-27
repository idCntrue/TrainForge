import { apiRequest } from './client'

export interface AuthUser {
  id: string
  username: string
  display_name: string
  role: 'super_admin' | 'member'
  status: 'active' | 'disabled'
  must_change_password: boolean
  last_login_at: string | null
  last_login_ip: string | null
  locked_until: string | null
  created_at: string | null
}

export interface AuthSessionInfo {
  ip: string | null
  user_agent: string | null
  created_at: string
  expires_at: string
}

export interface CurrentUserResponse {
  user: AuthUser
  session: AuthSessionInfo
}

export interface UserPage {
  items: AuthUser[]
  total: number
  page: number
  page_size: number
}

export interface AuditEvent {
  id: string
  actor_username: string | null
  action: string
  target_type: string | null
  target_id: string | null
  detail: Record<string, unknown>
  ip: string | null
  created_at: string | null
}

export interface AuditEventPage {
  items: AuditEvent[]
  total: number
  page: number
  page_size: number
}

async function request<T>(path: string, init: RequestInit = {}, authFlow = false): Promise<T> {
  const response = await apiRequest(path, init, { authFlow })
  if (!response.ok) {
    let message = `API 请求失败：HTTP ${response.status}`
    let detail: any = null
    try {
      const payload = await response.json()
      detail = payload?.detail
      if (typeof detail === 'string') message = detail
      else if (detail?.message) message = detail.message
    } catch {
      /* keep the fallback message */
    }
    const error = new Error(message) as Error & { status?: number; detail?: unknown }
    error.status = response.status
    error.detail = detail
    throw error
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

const jsonInit = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const authApi = {
  login(username: string, password: string): Promise<CurrentUserResponse> {
    return request('/auth/login', jsonInit('POST', { username, password }), true)
  },
  logout(): Promise<void> {
    return request('/auth/logout', { method: 'POST' }, true)
  },
  me(): Promise<CurrentUserResponse> {
    return request('/auth/me')
  },
  changePassword(currentPassword: string, newPassword: string): Promise<AuthUser> {
    return request(
      '/auth/password',
      jsonInit('POST', {
        current_password: currentPassword,
        new_password: newPassword,
      }),
    )
  },
  listUsers(params: {
    query?: string
    status?: string
    page?: number
    pageSize?: number
  }): Promise<UserPage> {
    const search = new URLSearchParams()
    if (params.query) search.set('q', params.query)
    if (params.status) search.set('status', params.status)
    search.set('page', String(params.page ?? 1))
    search.set('page_size', String(params.pageSize ?? 20))
    return request(`/admin/users?${search.toString()}`)
  },
  createUser(payload: {
    username: string
    display_name: string
    password: string
  }): Promise<AuthUser> {
    return request('/admin/users', jsonInit('POST', payload))
  },
  updateUser(
    userId: string,
    payload: { display_name?: string; status?: 'active' | 'disabled' },
  ): Promise<AuthUser> {
    return request(`/admin/users/${userId}`, jsonInit('PATCH', payload))
  },
  resetPassword(userId: string): Promise<{ temporary_password: string }> {
    return request(`/admin/users/${userId}/reset-password`, { method: 'POST' })
  },
  unlockUser(userId: string): Promise<AuthUser> {
    return request(`/admin/users/${userId}/unlock`, { method: 'POST' })
  },
  deleteUser(userId: string): Promise<void> {
    return request(`/admin/users/${userId}`, { method: 'DELETE' })
  },
  listAuditEvents(params: {
    action?: string
    actor?: string
    start?: string
    end?: string
    page?: number
    pageSize?: number
  }): Promise<AuditEventPage> {
    const search = new URLSearchParams()
    if (params.action) search.set('action', params.action)
    if (params.actor) search.set('actor', params.actor)
    if (params.start) search.set('start', params.start)
    if (params.end) search.set('end', params.end)
    search.set('page', String(params.page ?? 1))
    search.set('page_size', String(params.pageSize ?? 50))
    return request(`/admin/audit-events?${search.toString()}`)
  },
}
