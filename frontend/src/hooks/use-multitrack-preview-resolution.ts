import { useEffect, useState } from 'react'
import { mediaContentToViewUrl } from '@/lib/media-url'
import {
  type ActivePreviewVideoSegment,
  type MultiTrackPreviewResolution,
  type MultiTrackPreviewResolutionInput,
  type MultiTrackVideoMetadata,
  parseMultiTrackPreviewResolution,
} from '@/lib/multitrack-utils'
import { loadBrowserVideoMetadata } from '@/lib/video-utils'
import type { MultiTrack } from '@/types/multitrack'

export function useMultiTrackPreviewResolution(
  tracks: MultiTrack[],
  activeVideo: ActivePreviewVideoSegment | null,
  input: MultiTrackPreviewResolutionInput,
): MultiTrackPreviewResolution {
  const primary = tracks.find((track) => track.type === 'video')
  const secondary = activeVideo !== null && activeVideo.trackId !== primary?.id
  const content = secondary
    ? activeVideo.segment.content
    : primary?.segments.find((segment) => segment.content.media_type === 'video')?.content
  const url = content ? mediaContentToViewUrl({ ...content, source_type: content.source_type ?? 'input' }) : null
  const [metadata, setMetadata] = useState<(MultiTrackVideoMetadata & { url: string }) | null>(null)

  useEffect(() => {
    if (!url) return
    let cancelled = false
    loadBrowserVideoMetadata(url)
      .then(({ width, height }) => {
        if (!cancelled) setMetadata({ url, width, height })
      })
      .catch((error: unknown) => {
        if (cancelled) return
        console.error('[PreviewArea] failed to read video metadata:', error)
        setMetadata(null)
      })
    return () => { cancelled = true }
  }, [url])

  return parseMultiTrackPreviewResolution(
    secondary ? { resolution: 'auto', resize_method: 'pad' } : input,
    metadata?.url === url ? metadata : null,
  )
}
