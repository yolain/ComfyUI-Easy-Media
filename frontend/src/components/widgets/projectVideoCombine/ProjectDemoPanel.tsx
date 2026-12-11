import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import { FolderOpen } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import { MediaSelector } from '@/components/widgets/mediaSelector/MediaSelector'
import { useT } from '@/lib/i18n'
import { projectDemoMediaUrl, projectDemoVideoUrl, type ProjectDemoClip } from '@/lib/project-demo'
import { splitSelectedTaskMedia } from '@/lib/task-image-utils'
import { loadBrowserVideoMetadata } from '@/lib/video-utils'

interface ProjectDemoPanelProps {
  id: string
  project: string
  clips: ProjectDemoClip[] | null
  loadFailed: boolean
  onClose: () => void
  onRetry: () => void
  onSave: (clips: ProjectDemoClip[], signal: AbortSignal, revision: number) => Promise<void>
}

export function ProjectDemoPanel({ id, project, clips, loadFailed, onClose, onRetry, onSave }: Readonly<ProjectDemoPanelProps>) {
  const t = useT()
  const titleId = useId()
  const addressesId = useId()
  const hintId = useId()
  const [draft, setDraft] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [browsing, setBrowsing] = useState(false)
  const request = useRef<AbortController | null>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const savedAddresses = clips?.map((clip) => clip.url).join('\n') ?? ''
  const addresses = draft ?? savedAddresses

  useEffect(() => () => request.current?.abort(), [])
  useLayoutEffect(() => inputRef.current?.focus({ preventScroll: true }), [])
  useLayoutEffect(() => {
    const scroll = scrollRef.current
    if (browsing && scroll) scroll.scrollTop = scroll.scrollHeight
  }, [browsing])

  async function save() {
    if (!clips || request.current) return
    const controller = new AbortController()
    request.current = controller
    setSaving(true)
    setBrowsing(false)
    setError('')
    const revision = Date.now()
    // Re-probe each unique URL on every explicit save, including unchanged addresses.
    const known = new Map<string, number>()
    try {
      const entries = addresses.split('\n').map((line) => line.trim()).filter(Boolean)
      const urls = entries.map((entry, index) => {
        const url = projectDemoVideoUrl(entry)
        if (!url) throw new Error(t('projectDemo.invalidAddress', { n: index + 1 }))
        return url
      })
      const playlist: ProjectDemoClip[] = []
      for (const [index, url] of urls.entries()) {
        let duration = known.get(url)
        if (duration === undefined) {
          try {
            const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(12000)])
            const metadata = await loadBrowserVideoMetadata(projectDemoMediaUrl(url, revision), signal)
            if (!metadata.width || !metadata.height || metadata.duration <= 0) {
              throw new Error('Unsupported video metadata')
            }
            duration = metadata.duration
            known.set(url, duration)
          } catch (error) {
            if (controller.signal.aborted) throw error
            throw new Error(t('projectDemo.invalidVideo', { n: index + 1 }), { cause: error })
          }
        }
        playlist.push({ url, duration })
      }
      try {
        await onSave(playlist, controller.signal, revision)
      } catch (error) {
        throw new Error(t('projectDemo.saveFailed'), { cause: error })
      }
    } catch (error) {
      if (!controller.signal.aborted) setError(error instanceof Error ? error.message : String(error))
    } finally {
      request.current = null
      if (!controller.signal.aborted) setSaving(false)
    }
  }

  return (
    <section
      id={id}
      aria-labelledby={titleId}
      className="absolute top-11 left-2 z-40 flex max-h-[calc(100%-3.25rem)] w-96 max-w-[calc(100%-1rem)] flex-col overflow-hidden rounded-lg border border-border bg-popover text-popover-foreground shadow-lg"
      onPointerDown={(event) => event.stopPropagation()}
      onClick={(event) => event.stopPropagation()}
      onWheel={(event) => event.stopPropagation()}
      onKeyDown={(event) => {
        event.stopPropagation()
        if (event.key === 'Escape') onClose()
      }}
    >
      <h3 id={titleId} className="px-3 pt-3 text-sm font-semibold">{t('projectDemo.configure')}</h3>
      <div ref={scrollRef} className="min-h-0 space-y-2 overflow-y-auto overscroll-contain px-3 pt-2 pb-3">
        <label htmlFor={addressesId} className="text-xs font-medium">{t('projectDemo.addresses')}</label>
        <Textarea
          id={addressesId}
          ref={inputRef}
          aria-describedby={hintId}
          className="min-h-24 resize-y bg-background font-mono text-xs"
          spellCheck={false}
          value={addresses}
          onChange={(event) => {
            setDraft(event.target.value)
            setError('')
          }}
          disabled={saving}
          placeholder={'https://example.com/intro.mp4\ninput/examples/ending.webm'}
        />
        <p id={hintId} className="text-xs leading-relaxed text-muted-foreground">{t('projectDemo.addressHint', { project })}</p>
        {!clips && (
          <p role={loadFailed ? 'alert' : 'status'} className="text-xs text-muted-foreground">
            {t(loadFailed ? 'projectDemo.loadFailed' : 'projectDemo.loading')}
          </p>
        )}
        {error && <p role="alert" className="text-xs text-destructive">{error}</p>}
        {browsing && (
          <div className="max-w-full overflow-x-auto rounded border border-border">
            <MediaSelector comfyFoldersOnly mediaType="video" value="" onChange={(paths, source = 'input') => {
              const added = splitSelectedTaskMedia(paths).map((path) => `${source}/${path}`)
              setDraft((current) => [(current ?? savedAddresses).trimEnd(), ...added].filter(Boolean).join('\n'))
              setBrowsing(false)
              inputRef.current?.focus({ preventScroll: true })
            }} />
          </div>
        )}
      </div>
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-1.5 border-t border-border px-3 py-2">
        <Button type="button" size="sm" variant="outline" disabled={saving || !clips} aria-expanded={browsing} onClick={() => setBrowsing((value) => !value)}>
          <FolderOpen />
          {t('projectDemo.browse')}
        </Button>
        <div className="ml-auto flex items-center gap-1">
          <Button type="button" size="sm" variant="ghost" onClick={onClose}>{t('common.cancel')}</Button>
          {loadFailed
            ? <Button type="button" size="sm" onClick={onRetry}>{t('projectVideoCombine.refresh')}</Button>
            : <Button type="button" size="sm" onClick={() => void save()} disabled={saving || !clips}>
                {t(saving ? 'projectDemo.saving' : 'common.save')}
              </Button>}
        </div>
      </div>
    </section>
  )
}
