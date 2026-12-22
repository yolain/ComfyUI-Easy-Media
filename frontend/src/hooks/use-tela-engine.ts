import { useCallback, useEffect, useRef, useState } from 'react'
import type { ComfyApp } from '@comfyorg/comfyui-frontend-types'

type Action = 'start' | 'stop' | 'free' | 'install' | 'configure'
interface EngineStatus {
  state: 'ready' | 'busy' | 'starting' | 'stopped' | 'unavailable'
  operation: Action | ''
  percent: number
  installed: boolean
  executable?: string
  installed_version?: string
  pid?: number
  version?: string
  free?: number
  total?: number
}

async function request(app: ComfyApp, signal: AbortSignal, body?: object): Promise<EngineStatus> {
  const response = await app.api.fetchApi(body ? '/easy-media/tela/control' : '/easy-media/tela/status',
    body ? {
      method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    } : { signal })
  const result = await response.json()
  if (!response.ok || !result?.state) throw new Error(result?.error ?? response.statusText)
  return result
}

export function useTelaEngine(app: ComfyApp) {
  const [status, setStatus] = useState<EngineStatus>()
  const [pending, setPending] = useState<Action>()
  const [error, setError] = useState('')
  const [offline, setOffline] = useState('')
  const action = useRef<AbortController | null>(null)
  const revision = useRef(0)

  useEffect(() => {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function poll() {
      const id = revision.current
      try {
        const next = await request(app, controller.signal)
        if (id === revision.current && !controller.signal.aborted) {
          setStatus(next)
          setOffline('')
        }
      } catch (cause) {
        if (!controller.signal.aborted) setOffline(String(cause))
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(poll, action.current ? 1000 : 5000)
      }
    }
    void poll()
    return () => {
      controller.abort()
      action.current?.abort()
      clearTimeout(timer)
    }
  }, [app])

  const run = useCallback(async (name: Action, data: object = {}) => {
    if (action.current) return
    const controller = new AbortController()
    action.current = controller
    setPending(name)
    setError('')
    try {
      const result = await request(app, controller.signal, { ...data, action: name })
      if (!controller.signal.aborted) {
        setStatus(result)
        setOffline('')
        return true
      }
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : String(cause))
    } finally {
      revision.current++
      action.current = null
      if (!controller.signal.aborted) setPending(undefined)
    }
  }, [app])

  return { status, operation: pending || status?.operation, error: offline || error, run }
}
