const API_BASE_URL = (import.meta as any).env?.VITE_API_BASE_URL ?? '/api'

export interface ApiErrorDetail {
  code?: string
  message?: string
  reason?: string
  replaced_by_ip?: string | null
}

let refreshInFlight: Promise<boolean> | null = null

export const AUTH_EXPIRED_EVENT = 'auth:expired'

export function dispatchAuthExpired(detail: ApiErrorDetail | null): void {
  window.dispatchEvent(new CustomEvent(AUTH_EXPIRED_EVENT, { detail }))
}

/**
 * Single-flight refresh: concurrent 401s from several widgets share one
 * request, and the rotated cookies are picked up by every caller.
 */
export function refreshSession(): Promise<boolean> {
  if (!refreshInFlight) {
    refreshInFlight = fetch(`${API_BASE_URL}/auth/refresh`, {
      method: 'POST',
      credentials: 'same-origin',
    })
      .then((response) => response.ok)
      .catch(() => false)
      .finally(() => {
        refreshInFlight = null
      })
  }
  return refreshInFlight
}

async function readDetail(response: Response): Promise<ApiErrorDetail | null> {
  try {
    const payload = await response.clone().json()
    return (payload?.detail ?? null) as ApiErrorDetail | null
  } catch {
    return null
  }
}

export interface ApiRequestOptions {
  /** Login/refresh/logout manage their own error handling. */
  authFlow?: boolean
}

export async function apiRequest(
  path: string,
  init: RequestInit = {},
  options: ApiRequestOptions = {},
): Promise<Response> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    credentials: 'same-origin',
    ...init,
  })
  if (response.status !== 401 || options.authFlow) return response

  const detail = await readDetail(response)
  const code = detail?.code
  if (code === 'session_revoked' || code === 'account_disabled' || code === 'session_expired') {
    dispatchAuthExpired(detail)
    return response
  }
  if (code === 'password_change_required') return response

  const refreshed = await refreshSession()
  if (!refreshed) {
    dispatchAuthExpired(detail)
    return response
  }
  const retried = await fetch(`${API_BASE_URL}${path}`, {
    credentials: 'same-origin',
    ...init,
  })
  if (retried.status === 401) {
    const retryDetail = await readDetail(retried)
    if (retryDetail?.code !== 'password_change_required') {
      dispatchAuthExpired(retryDetail ?? detail)
    }
  }
  return retried
}

export { API_BASE_URL }
