import { useCallback, useEffect, useRef, useState } from 'react'
import type { ComfyApp } from '@comfyorg/comfyui-frontend-types'

import { useT } from '@/lib/i18n'

type Action = 'start' | 'stop' | 'free' | 'install' | 'configure' | 'cancel'
interface EngineStatus {
  state: 'ready' | 'busy' | 'starting' | 'stopped' | 'unavailable'
  operation: Action | ''
  percent: number
  install_id?: string
  install_dir?: string
  release_files?: Record<string, string>
  confirmation?: { current: string; latest: string; downgrade: boolean }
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
  const t = useT()
  const [status, setStatus] = useState<EngineStatus>()
  const [pending, setPending] = useState<Action>()
  const [error, setError] = useState('')
  const [installError, setInstallError] = useState('')
  const [offline, setOffline] = useState('')
  const action = useRef<AbortController | null>(null)
  const revision = useRef(0)
  const cancelling = useRef<AbortController | null>(null)
  const [cancelPending, setCancelPending] = useState(false)
  const beforeInstall = useRef<string | undefined>(undefined)
  const installing = pending === 'install'

  useEffect(() => () => {
    action.current?.abort()
    cancelling.current?.abort()
  }, [app])

  useEffect(() => {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    let activeDownload = false
    let failures = 0
    async function poll() {
      const id = revision.current
      try {
        const next = await request(app, controller.signal)
        if (id === revision.current && !controller.signal.aborted) {
          activeDownload = next.operation === 'install'
          failures = 0
          setStatus(next)
          setOffline('')
          // The long-running POST can time out while the host continues downloading.
          if (next.operation === 'install' || (next.executable && next.executable !== beforeInstall.current)) {
            setInstallError('')
          }
        }
      } catch (cause) {
        if (id !== revision.current || controller.signal.aborted) return
        // Keep the last progress through brief network interruptions.
        failures++
        if (!installing || !(cause instanceof TypeError) || failures >= 3) setOffline(String(cause))
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(poll, action.current || activeDownload ? 1000 : 5000)
      }
    }
    // Get the server-issued install ID promptly, then refresh once cleanup ends.
    if (installing) timer = setTimeout(poll, 250)
    else void poll()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [app, installing])

  const cancelInstall = useCallback(async () => {
    if (!status?.install_id || cancelling.current) return
    const controller = new AbortController()
    cancelling.current = controller
    setCancelPending(true)
    setError('')
    const id = revision.current
    try {
      const next = await request(app, controller.signal, { action: 'cancel', install_id: status.install_id })
      if (!controller.signal.aborted && id === revision.current) {
        revision.current++
        setStatus(next)
      }
    } catch (cause) {
      if (!controller.signal.aborted && id === revision.current) setError(String(cause))
    } finally {
      cancelling.current = null
      if (!controller.signal.aborted) setCancelPending(false)
    }
  }, [app, status?.install_id])

  const run = useCallback(async (name: Action, data: object = {}) => {
    if (action.current) return
    const controller = new AbortController()
    action.current = controller
    if (name === 'install') beforeInstall.current = status?.executable
    setPending(name)
    setError('')
    setInstallError('')
    setOffline('')
    try {
      const body = { ...data, action: name }
      let result = await request(app, controller.signal, body)
      if (name === 'install' && result.confirmation && !controller.signal.aborted) {
        const { current, latest, downgrade } = result.confirmation
        setStatus(result)
        const confirmed = await app.extensionManager.dialog.confirm({
          title: t('tela.reinstallTitle'),
          message: t(downgrade ? 'tela.downgrade' : 'tela.reinstall', { current, latest }),
        })
        if (!confirmed || controller.signal.aborted) return false
        result = await request(app, controller.signal, { ...body, confirmation: result.confirmation })
        if (result.confirmation) throw new Error(t('tela.versionChanged'))
      }
      if (!controller.signal.aborted) {
        setStatus(result)
        setOffline('')
        return true
      }
    } catch (cause) {
      if (!controller.signal.aborted) {
        const message = cause instanceof Error ? cause.message : String(cause)
        if (name === 'install') setInstallError(message)
        else setError(message)
      }
    } finally {
      revision.current++
      action.current = null
      if (!controller.signal.aborted) setPending(undefined)
    }
  }, [app, t, status?.executable])

  const operation = cancelPending || status?.operation === 'cancel' ? 'cancel' : pending || status?.operation
  return { status, operation, error: error || installError || offline, run, cancelInstall }
}
