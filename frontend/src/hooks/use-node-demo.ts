import { useCallback, useEffect, useMemo, useState } from 'react'
import type { ComfyApp } from '@comfyorg/comfyui-frontend-types'
import { loadLegacyProjectDemo, readDemoClips, type ProjectDemoClip } from '@/lib/project-demo'

interface DemoNode {
  properties: { easyMediaDemoClips?: unknown }
  setDirtyCanvas: (fg: boolean, bg: boolean) => void
  graph?: { beforeChange?: () => void; afterChange?: () => void }
}

export function useNodeDemo(node: DemoNode, api: ComfyApp['api'], projectName: string) {
  const [originalProject] = useState(projectName)
  const [revision, setRevision] = useState<number>()
  const [failed, setFailed] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const stored = node.properties.easyMediaDemoClips
  const clips = useMemo(() => stored === undefined ? null : readDemoClips(stored), [stored])

  const save = useCallback((playlist: ProjectDemoClip[], version: number) => {
    node.graph?.beforeChange?.()
    try {
      node.properties.easyMediaDemoClips = playlist
    } finally {
      node.graph?.afterChange?.()
    }
    node.setDirtyCanvas(true, true)
    setRevision(version)
    setFailed(false)
  }, [node])

  useEffect(() => {
    if (stored !== undefined) return
    const controller = new AbortController()
    setFailed(false)
    async function migrate() {
      try {
        const playlist = await loadLegacyProjectDemo(api, originalProject, controller.signal)
        if (controller.signal.aborted || node.properties.easyMediaDemoClips !== undefined) return
        save(playlist, Date.now())
      } catch (error) {
        if (controller.signal.aborted) return
        console.error('[ProjectVideoCombineWidget] failed to import legacy demo:', error)
        setFailed(true)
      }
    }
    void migrate()
    return () => controller.abort()
  }, [api, attempt, node, originalProject, save, stored])

  return { clips, revision, failed, save, retry: () => setAttempt((n) => n + 1) }
}
