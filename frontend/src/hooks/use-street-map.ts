import { useEffect, useRef, useState } from 'react'
import type { ExpressionSpecification, LngLat, Map as StreetMap } from 'maplibre-gl'
import { readPoint } from '@/lib/street-view'

function isCentered(center: LngLat, point: { lat: number, lng: number }) {
  return Math.abs(center.lat - point.lat) < 1e-7 && Math.abs(center.lng - point.lng) < 1e-7
}

function coordinates(point: LngLat): string {
  const { lat, lng } = point.wrap()
  return lat.toFixed(7) + ',' + lng.toFixed(7)
}

export function mapLabel(locale: string): ExpressionSpecification {
  const [lang, ...variants] = locale.toLowerCase().split(/[-_]/)
  if (lang === 'zh') {
    const traditional = variants.some(part => ['hant', 'tw', 'hk', 'mo'].includes(part))
    return ['coalesce', ['get', traditional ? 'name:zh-Hant' : 'name:zh-Hans'], ['get', 'name:zh'], ['get', 'name']]
  }
  return ['coalesce', ['get', 'name:' + lang], ['get', 'name']]
}

function localize(view: StreetMap, locale: string) {
  const label = mapLabel(locale)
  for (const layer of view.getStyle().layers) {
    if (layer.type !== 'symbol') continue
    // Preserve route shields and other labels that display reference numbers.
    const field = layer.layout?.['text-field']
    if (field && JSON.stringify(field).includes('"name"')) view.setLayoutProperty(layer.id, 'text-field', label)
  }
}

export function useStreetMap(location: string, onSelect: (location: string, preview: boolean) => void, locale: string) {
  const container = useRef<HTMLDivElement>(null)
  const instance = useRef<StreetMap | null>(null)
  const latest = useRef({ location, onSelect, locale })
  latest.current = { location, onSelect, locale }
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    const element = container.current
    if (!element) return
    let disposed = false
    let observer: ResizeObserver | undefined
    async function initialize(container: HTMLDivElement) {
      const { Map } = await import('maplibre-gl')
      if (disposed) return
      const view = new Map({
        container, style: 'https://tiles.openfreemap.org/styles/liberty',
        center: readPoint(latest.current.location) ?? { lat: 37.8199, lng: -122.4783 },
        zoom: 15, minZoom: 1, maxZoom: 19, doubleClickZoom: false,
        dragRotate: false, touchPitch: false, maxPitch: 0, scrollZoom: { around: 'center' },
        attributionControl: { compact: true },
      })
      instance.current = view
      view.touchZoomRotate.disableRotation()
      view.on('style.load', () => localize(view, latest.current.locale))
      view.on('error', event => {
        console.error('[Easy Media] Map error', event.error)
        if (!view.getStyle()) setFailed(true)
      })
      let firstClick: string | undefined
      view.on('click', event => {
        if (event.originalEvent.detail === 2) return
        firstClick = coordinates(event.lngLat)
        latest.current.onSelect(firstClick, false)
      })
      view.on('dblclick', event => {
        latest.current.onSelect(firstClick ?? coordinates(event.lngLat), true)
        firstClick = undefined
      })
      let dragging = false
      view.on('dragstart', () => { dragging = true })
      view.on('moveend', () => {
        if (!dragging) return
        dragging = false
        const center = view.getCenter().wrap()
        const selected = readPoint(latest.current.location)
        if (selected && isCentered(center, selected)) return
        latest.current.onSelect(coordinates(center), false)
      })
      observer = new ResizeObserver(() => view.resize())
      observer.observe(container)
    }
    void initialize(element).catch(error => {
      console.error('[Easy Media] Could not start map', error)
      if (!disposed) setFailed(true)
    })
    return () => {
      disposed = true
      observer?.disconnect()
      instance.current?.remove()
      instance.current = null
    }
  }, [])

  useEffect(() => {
    const view = instance.current
    if (view?.getStyle()) localize(view, locale)
  }, [locale])

  useEffect(() => {
    const view = instance.current
    const point = readPoint(location)
    if (view && point && !isCentered(view.getCenter().wrap(), point)) {
      view.jumpTo({ center: point })
    }
  }, [location])

  function focus(next: string) {
    const point = readPoint(next)
    if (point) instance.current?.jumpTo({ center: point, zoom: 16 })
  }

  return { container, failed, focus, zoomIn: () => instance.current?.zoomIn(), zoomOut: () => instance.current?.zoomOut() }
}
