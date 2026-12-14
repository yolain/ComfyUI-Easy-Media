import { useEffect, useRef, useState } from 'react'
import { readPoint } from '@/lib/street-view'

interface Place {
  label: string
  address: string
  location: string
}

interface PhotonFeature {
  geometry?: { coordinates?: number[] }
  properties?: Record<string, string>
}

async function findPlaces(query: string, locale: string, signal: AbortSignal): Promise<Place[]> {
  const params = new URLSearchParams({ q: query, limit: '5' })
  const language = locale.toLowerCase().split(/[-_]/)[0]
  // The public Photon instance rejects unsupported language codes.
  params.set('lang', ['en', 'fr', 'de'].includes(language) ? language : 'default')
  const response = await fetch('https://photon.komoot.io/api/?' + params, { signal, referrerPolicy: 'no-referrer' })
  if (!response.ok) throw new Error('Photon HTTP ' + response.status)
  const data: { features: PhotonFeature[] } = await response.json()
  const places: Place[] = []
  for (const feature of data.features) {
    const [lng, lat] = feature.geometry?.coordinates ?? []
    if (!Number.isFinite(lat) || !Number.isFinite(lng) || Math.abs(lat) > 90 || Math.abs(lng) > 180) continue
    const location = lat + ',' + lng
    const info = feature.properties ?? {}
    const street = [info.housenumber, info.street].filter(Boolean).join(' ')
    const parts = [...new Set([info.name, street, info.district, info.city, info.state, info.country].filter(Boolean))]
    const label = parts.shift() || location
    const address = parts.join(', ')
    if (places.some(place => place.label === label && (place.location === location || (address && place.address === address)))) continue
    places.push({ label, address, location })
  }
  return places
}

export function usePlaceSearch(locale: string) {
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<Place[]>([])
  const [status, setStatus] = useState<'idle' | 'loading' | 'empty' | 'failed'>('idle')
  const pending = useRef<AbortController | null>(null)

  useEffect(() => () => pending.current?.abort(), [])

  function changeQuery(value: string) {
    pending.current?.abort()
    setQuery(value)
    setResults([])
    setStatus('idle')
  }

  async function search(select: (location: string) => void) {
    const term = query.trim()
    if (!term || status === 'loading') return
    if (readPoint(term)) {
      select(term)
      return
    }
    if (/^https?:/i.test(term)) {
      setStatus('empty')
      return
    }
    const controller = new AbortController()
    pending.current = controller
    setResults([])
    setStatus('loading')
    try {
      const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(20000)])
      const places = await findPlaces(term, locale, signal)
      if (controller.signal.aborted) return
      setResults(places)
      setStatus(places.length ? 'idle' : 'empty')
    } catch (error) {
      if (controller.signal.aborted) return
      console.error('[Easy Media] Place search failed', error)
      setStatus('failed')
    }
  }

  return { query, changeQuery, results, status, search }
}
