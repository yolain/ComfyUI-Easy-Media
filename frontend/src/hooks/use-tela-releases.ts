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

function validCatalog(data: Catalog): boolean {
  return Array.isArray(data?.releases) &&
    data.releases.every(row => typeof row?.tag === 'string' && Array.isArray(row.packages) &&
      row.packages.every(pkg => typeof pkg?.name === 'string' && typeof pkg.url === 'string'))
}

function readCatalog(key: string): Catalog | undefined {
  try {
    const raw = sessionStorage.getItem(key)
    if (!raw) return
    const data: Catalog = JSON.parse(raw)
    if (validCatalog(data) && data.releases.length) return data
  } catch (cause) {
    console.warn('Cannot read cached Tela releases', cause)
  }
}

export function useTelaReleases(app: ComfyApp, source: string) {
  // TelaReleases is keyed by source, so switching tabs initializes from that source's cache.
  const key = `easy-media:tela:releases:v1:${source}`
  const [initial] = useState(() => readCatalog(key))
  const [catalog, setCatalog] = useState(initial)
  const [loading, setLoading] = useState(!catalog)
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)
  useEffect(() => {
    if (!revision && initial) return
    const controller = new AbortController()
    const { signal } = controller
    async function load() {
      setLoading(true)
      setError('')
      try {
        const response = await app.api.fetchApi('/easy-media/tela/control', {
          method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action: 'releases', source, refresh: revision > 0 }),
        })
        const data = await response.json()
        if (!response.ok || !validCatalog(data)) throw new Error(data?.error || response.statusText || "Invalid Tela catalog")
        if (signal.aborted) return
        if (data.stale || !data.releases.length) {
          setCatalog(previous => previous ? { ...previous, stale: true } : data)
          return
        }
        setCatalog(data)
        try {
          sessionStorage.setItem(key, JSON.stringify(data))
        } catch (cause) {
          console.warn('Cannot cache Tela releases', cause)
        }
      } catch (cause) {
        if (!signal.aborted) setError(String(cause))
      } finally {
        if (!signal.aborted) setLoading(false)
      }
    }
    void load()
    return () => controller.abort()
  }, [app, source, key, initial, revision])
  return { catalog, error, loading, retry: () => setRevision(value => value + 1) }
}
