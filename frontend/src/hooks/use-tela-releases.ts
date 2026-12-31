import { useEffect, useState } from 'react'
import type { ComfyApp } from '@comfyorg/comfyui-frontend-types'

interface Catalog {
  sm: string
  driver: string
  stale?: boolean
  releases: {
    tag: string
    stable: boolean
    date: string
    recommended: string
    packages: { name: string; size: number; url: string }[]
  }[]
}

export function useTelaReleases(app: ComfyApp, source: string) {
  const [catalog, setCatalog] = useState<Catalog>()
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    async function load() {
      setCatalog(undefined)
      setError('')
      try {
        const response = await app.api.fetchApi('/easy-media/tela/control', {
          method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action: 'releases', source, refresh: revision > 0 }),
        })
        const data = await response.json()
        if (!response.ok || !Array.isArray(data.releases)) throw new Error(data.error || response.statusText)
        if (!signal.aborted) setCatalog(data)
      } catch (cause) {
        if (!signal.aborted) setError(String(cause))
      }
    }
    void load()
    return () => controller.abort()
  }, [app, source, revision])
  return { catalog, error, retry: () => setRevision(value => value + 1) }
}
