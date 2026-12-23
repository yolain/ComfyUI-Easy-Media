import { useEffect, useState } from 'react'
import type { ComfyApp } from '@comfyorg/comfyui-frontend-types'

interface FolderListing {
  path: string
  parent: string | null
  folders: { name: string; path: string }[]
}

export function useTelaFolders(app: ComfyApp, initialPath: string) {
  const [path, setPath] = useState(initialPath)
  const [listing, setListing] = useState<FolderListing>()
  const [error, setError] = useState('')

  function navigate(next: string) {
    setListing(undefined)
    setError('')
    setPath(next)
  }

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    async function load() {
      try {
        const response = await app.api.fetchApi('/easy-media/tela/control', {
          method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action: 'browse', path }),
        })
        const data = await response.json()
        if (!response.ok || !Array.isArray(data?.folders)) throw new Error(data?.error || response.statusText)
        if (!signal.aborted) setListing(data)
      } catch (cause) {
        if (!signal.aborted) setError(cause instanceof Error ? cause.message : String(cause))
      }
    }
    void load()
    return () => controller.abort()
  }, [app, path])

  return { path, listing, error, navigate }
}
