import { useState, useSyncExternalStore } from 'react'
import { ArrowLeft, Crosshair, LoaderCircle, Minus, PersonStanding, Plus, Search, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import type { ReactWidgetProps } from '@/lib/create-react-widget'
import { useStreetMap } from '@/hooks/use-street-map'
import { usePlaceSearch } from '@/hooks/use-place-search'
import { translate } from '@/lib/i18n'
import { readPoint, streetViewEmbedUrl } from '@/lib/street-view'

export function StreetViewWidget({ value, onChange, app }: ReactWidgetProps<string>) {
  const settings = app.ui?.settings
  const locale = useSyncExternalStore(listener => {
    settings?.addEventListener?.('Comfy.Locale.change', listener)
    return () => settings?.removeEventListener?.('Comfy.Locale.change', listener)
  }, () => settings?.settingsValues?.['Comfy.Locale'] || 'en')
  const t = (name: string) => translate(locale, 'streetView.' + name)
  // The widget factory can parse a partially typed coordinate as a JSON number.
  const location = String(value ?? '')
  const point = readPoint(location)
  const [preview, setPreview] = useState(false)
  const street = preview ? streetViewEmbedUrl(location) : null
  const { query, changeQuery, results, status, search } = usePlaceSearch(locale)
  function selectLocation(next: string, showStreet: boolean) {
    changeQuery('')
    onChange(next)
    setPreview(showStreet)
  }
  const { container, failed, focus, zoomIn, zoomOut } = useStreetMap(location, selectLocation, locale)
  function selectPlace(next: string) {
    focus(next)
    selectLocation(next, false)
  }

  return (
    <div className="flex h-full min-h-72 flex-col gap-2 p-1" onPointerDown={event => event.stopPropagation()}>
      {!street && (
        <div className="relative flex gap-1">
          <Input className="min-w-0 flex-1 pr-9" value={query} placeholder={t('search')} aria-label={t('search')}
            onChange={event => changeQuery(event.target.value)}
            onKeyDown={event => {
              event.stopPropagation()
              if (event.key === 'Escape') changeQuery('')
              if (event.key === 'Enter' && !event.nativeEvent.isComposing) void search(selectPlace)
            }} />
          {query && (
            <Button className="absolute right-10" variant="ghost" size="icon" aria-label={t('clear')}
              onClick={() => changeQuery('')}><X /></Button>
          )}
          <Button variant="secondary" size="icon" aria-label={t('submit')} disabled={!query.trim() || status === 'loading'}
            onClick={() => void search(selectPlace)}>
            {status === 'loading' ? <LoaderCircle className="animate-spin" /> : <Search />}
          </Button>
          {(results.length > 0 || status === 'empty' || status === 'failed') && (
            <div className="absolute inset-x-0 top-full z-10 mt-1 flex flex-col rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-md">
              {results.length > 0 ? (
                <>
                  <div className="max-h-44 overflow-y-auto" onWheel={event => event.stopPropagation()}>
                    {results.map(place => (
                      <Button key={place.location + place.label} variant="ghost"
                        className="flex h-auto w-full flex-col items-start gap-0 px-2 py-1 text-left"
                        onClick={() => selectPlace(place.location)}>
                        <span className="w-full truncate">{place.label}</span>
                        <span className="w-full truncate text-xs text-muted-foreground">{place.address || place.location}</span>
                      </Button>
                    ))}
                  </div>
                  <Button size="sm" variant="link" className="h-6 self-end text-xs text-muted-foreground"
                    onClick={() => window.open('https://www.openstreetmap.org/copyright', '_blank', 'noopener,noreferrer')}>
                    Photon · © OpenStreetMap contributors
                  </Button>
                </>
              ) : <span className="p-2 text-sm" role="status">{t(status)}</span>}
            </div>
          )}
        </div>
      )}
      <div className="relative isolate min-h-56 flex-1 overflow-hidden rounded-md border border-border">
        <div className="absolute inset-0" style={{ visibility: street ? 'hidden' : 'visible' }}>
          <div ref={container} className="absolute inset-0 isolate" role="region" aria-label={t('map')}
            onMouseDown={event => event.stopPropagation()} onWheel={event => event.stopPropagation()} />
          {failed ? <span className="absolute inset-0 grid place-items-center bg-background p-4" role="alert">{t('mapFailed')}</span> : <Crosshair className="pointer-events-none absolute left-1/2 top-1/2 size-5 -translate-1/2 rounded-full bg-background text-primary" />}
          <div className="absolute right-2 top-2 flex flex-col gap-1">
            <Button variant="secondary" size="icon" aria-label={t('in')} onClick={zoomIn}><Plus /></Button>
            <Button variant="secondary" size="icon" aria-label={t('out')} onClick={zoomOut}><Minus /></Button>
          </div>
        </div>
        {street && <iframe className="absolute inset-0 size-full border-0" src={street} title={t('street')} />}
      </div>
      <div className="flex gap-1">
        <Input className="min-w-0 flex-1" value={location} placeholder={t('placeholder')} aria-label={t('placeholder')}
          aria-invalid={Boolean(location && !point)}
          onChange={event => { setPreview(false); onChange(event.target.value) }}
          onKeyDown={event => {
            if (event.key === 'Enter' && point) {
              event.stopPropagation()
              setPreview(true)
            }
          }} />
        <Button variant="secondary" className="shrink-0" disabled={!point} onClick={() => { changeQuery(''); setPreview(!street) }}>
          {street ? <ArrowLeft /> : <PersonStanding />}
          {street ? t('back') : t('open')}
        </Button>
      </div>
    </div>
  )
}
