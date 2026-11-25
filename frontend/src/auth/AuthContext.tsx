import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import { authApi, type AuthSessionInfo, type AuthUser } from '../api/auth'
import { AUTH_EXPIRED_EVENT, type ApiErrorDetail } from '../api/client'

export type AuthStatus = 'loading' | 'anonymous' | 'authenticated'

interface AuthContextValue {
  status: AuthStatus
  user: AuthUser | null
  session: AuthSessionInfo | null
  notice: string | null
  login: (username: string, password: string) => Promise<void>
  logout: () => Promise<void>
  reload: () => Promise<void>
  clearNotice: () => void
}

const AuthContext = createContext<AuthContextValue | null>(null)

export function useAuth(): AuthContextValue {
  const value = useContext(AuthContext)
  if (!value) throw new Error('useAuth must be used inside AuthProvider')
  return value
}

const HEARTBEAT_MS = 30_000

export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<AuthStatus>('loading')
  const [user, setUser] = useState<AuthUser | null>(null)
  const [session, setSession] = useState<AuthSessionInfo | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  // Bumped synchronously whenever the local session ends, so a heartbeat that
  // is already in flight cannot restore an authenticated state after logout.
  const sessionEpoch = useRef(0)

  const endSession = useCallback(() => {
    sessionEpoch.current += 1
    setUser(null)
    setSession(null)
    setStatus('anonymous')
  }, [])

  const apply = useCallback((payload: { user: AuthUser; session: AuthSessionInfo }) => {
    setUser(payload.user)
    setSession(payload.session)
    setStatus('authenticated')
  }, [])

  const reload = useCallback(async () => {
    try {
      apply(await authApi.me())
    } catch {
      setUser(null)
      setSession(null)
      setStatus('anonymous')
    }
  }, [apply])

  useEffect(() => {
    void reload()
  }, [reload])

  useEffect(() => {
    const handler = (event: Event) => {
      const detail = (event as CustomEvent<ApiErrorDetail | null>).detail
      if (detail?.code === 'session_revoked') {
        setNotice(
          detail.replaced_by_ip
            ? `账号已在 ${detail.replaced_by_ip} 登录，当前会话已退出。`
            : '账号已在其他位置登录，当前会话已退出。',
        )
      } else if (detail?.code === 'account_disabled') {
        setNotice('账号已被禁用，请联系管理员。')
      } else if (detail?.code === 'session_expired') {
        setNotice('登录已超时，请重新登录。')
      } else {
        setNotice(null)
      }
      endSession()
    }
    window.addEventListener(AUTH_EXPIRED_EVENT, handler)
    return () => window.removeEventListener(AUTH_EXPIRED_EVENT, handler)
  }, [endSession])

  useEffect(() => {
    if (status !== 'authenticated') return
    let stopped = false
    const epoch = sessionEpoch.current
    const tick = async () => {
      if (document.visibilityState !== 'visible') return
      try {
        const payload = await authApi.me()
        if (!stopped && epoch === sessionEpoch.current) apply(payload)
      } catch {
        // Network hiccup: keep the session; the next API call decides.
      }
    }
    const timer = window.setInterval(() => void tick(), HEARTBEAT_MS)
    const onVisible = () => {
      if (document.visibilityState === 'visible') void tick()
    }
    document.addEventListener('visibilitychange', onVisible)
    return () => {
      stopped = true
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisible)
    }
  }, [status, apply])

  const login = useCallback(
    async (username: string, password: string) => {
      const payload = await authApi.login(username, password)
      setNotice(null)
      apply(payload)
    },
    [apply],
  )

  const logout = useCallback(async () => {
    endSession()
    setNotice(null)
    try {
      await authApi.logout()
    } catch {
      // Local state is already anonymous; the server-side session expires on its own.
    }
  }, [endSession])

  const clearNotice = useCallback(() => setNotice(null), [])

  const value = useMemo<AuthContextValue>(
    () => ({ status, user, session, notice, login, logout, reload, clearNotice }),
    [status, user, session, notice, login, logout, reload, clearNotice],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
