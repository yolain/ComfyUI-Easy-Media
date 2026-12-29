import { addMediaRevision, mediaPathToViewUrl } from '@/lib/media-url'
import type { ComfyApp, ComfyExtension } from '@comfyorg/comfyui-frontend-types'

export interface ProjectDemoClip {
  url: string
  duration: number
}

type NodeType = Parameters<NonNullable<ComfyExtension['beforeRegisterNodeDef']>>[0]

export function installNodeDemo(nodeType: NodeType) {
  // A restored node without the property predates node-local playlists. An empty
  // array is intentional, including when a user clears a migrated playlist.
  const { onNodeCreated, onConfigure } = nodeType.prototype
  nodeType.prototype.onNodeCreated = function () {
    onNodeCreated?.call(this)
    this.properties.easyMediaDemoClips ??= []
  }
  nodeType.prototype.onConfigure = function (saved) {
    onConfigure?.call(this, saved)
    if (saved.properties?.easyMediaDemoClips === undefined) delete this.properties.easyMediaDemoClips
  }
}

export function projectDemoVideoUrl(address: string): string | null {
  const local = /^(input|output)[/\\](.+)$/i.exec(address)
  if (local) {
    const path = local[2].replaceAll('\\', '/')
    if (path.split('/').some((part) => !part || part === '.' || part === '..')) return null
    const source = local[1].toLowerCase() === 'input' ? 'input' : 'output'
    return mediaPathToViewUrl(path, source)
  }
  if (/[\\\s]/u.test(address)) return null
  if (address.startsWith('/') && !address.startsWith('//')) return address
  if (!/^https?:\/\//i.test(address)) return null
  return URL.canParse(address) ? address : null
}

// Only revise ComfyUI's local media URLs; external URLs might be signed.
export function projectDemoMediaUrl(url: string, revision?: number): string {
  if (!url.startsWith('/view?') || revision === undefined) return url
  const hashIndex = url.indexOf('#')
  if (hashIndex < 0) return addMediaRevision(url, revision)
  return addMediaRevision(url.slice(0, hashIndex), revision) + url.slice(hashIndex)
}

export function readDemoClips(value: unknown): ProjectDemoClip[] {
  if (!Array.isArray(value)) return []
  return value.flatMap((clip: unknown) => {
    if (!clip || typeof clip !== 'object' || !('url' in clip) || !('duration' in clip)) return []
    const { url, duration } = clip
    if (typeof url !== 'string' || projectDemoVideoUrl(url) !== url
      || typeof duration !== 'number' || !Number.isFinite(duration) || duration <= 0) return []
    return [{ url, duration }]
  })
}

export async function loadLegacyProjectDemo(
  api: ComfyApp['api'],
  project: string,
  signal: AbortSignal,
): Promise<ProjectDemoClip[]> {
  const response = await api.fetchApi(`/easy-media/project/demo?project_name=${encodeURIComponent(project)}`, { signal })
  const payload: unknown = await response.json()
  if (!response.ok || !payload || typeof payload !== 'object' || !('clips' in payload) || !Array.isArray(payload.clips)) {
    throw new Error('Invalid project demo response')
  }
  return readDemoClips(payload.clips)
}
