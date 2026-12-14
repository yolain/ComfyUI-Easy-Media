import { addMediaRevision, mediaPathToViewUrl } from '@/lib/media-url'
import type { ComfyApp } from '@comfyorg/comfyui-frontend-types'

export interface ProjectDemoClip {
  url: string
  duration: number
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

export async function requestProjectDemo(
  api: ComfyApp['api'],
  project: string,
  clips?: ProjectDemoClip[],
  signal?: AbortSignal,
): Promise<ProjectDemoClip[]> {
  const response = await api.fetchApi(`/easy-media/project/demo?project_name=${encodeURIComponent(project)}`, {
    signal,
    ...(clips && {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ clips }),
    }),
  })
  const payload: unknown = await response.json()
  if (!response.ok || !payload || typeof payload !== 'object' || !('clips' in payload) || !Array.isArray(payload.clips)) {
    throw new Error('Invalid project demo response')
  }
  return payload.clips.filter((clip): clip is ProjectDemoClip =>
    clip && typeof clip.url === 'string' && projectDemoVideoUrl(clip.url) === clip.url
    && Number.isFinite(clip.duration) && clip.duration > 0,
  )
}
