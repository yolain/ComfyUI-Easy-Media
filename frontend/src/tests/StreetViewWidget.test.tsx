import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { StreetViewWidget } from '@/components/widgets/StreetViewWidget'
import type { ReactWidgetProps } from '@/lib/create-react-widget'

import { mapLabel } from '@/hooks/use-street-map'

const calls = vi.hoisted(() => ({
  zoomIn: vi.fn(), jumpTo: vi.fn(), label: vi.fn(), events: new Map<string, (event?: unknown) => void>(),
}))
vi.mock('maplibre-gl', () => ({
  Map: class {
    on(name: string, handler: () => void) { calls.events.set(name, handler) }
    touchZoomRotate = { disableRotation() {} }
    getCenter() { return { wrap: () => ({ lat: 35.1, lng: 121.2 }) } }
    getStyle() { return { layers: [
      { type: 'symbol', id: 'city', layout: { 'text-field': ['get', 'name'] } },
      { type: 'symbol', id: 'road', layout: { 'text-field': ['get', 'ref'] } },
    ] } }
    setLayoutProperty = calls.label
    zoomIn = calls.zoomIn
    jumpTo = calls.jumpTo
    remove() {}
  },
}))

beforeEach(() => {
  calls.events.clear()
  vi.clearAllMocks()
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
})

afterEach(() => vi.unstubAllGlobals())

it('keeps the map centered on the selected coordinates and forwards edits to the workflow', async () => {
  const onChange = vi.fn()
  const props: ReactWidgetProps<string> = {
    value: '35.1,121.2', onChange, inputName: 'location',
    app: {} as ReactWidgetProps<string>['app'], widget: {} as ReactWidgetProps<string>['widget'], node: {},
  }
  const { rerender } = render(<StreetViewWidget {...props} />)
  const map = screen.getByRole('region', { name: 'Location map' })
  await waitFor(() => expect(calls.events.has('click')).toBe(true))
  fireEvent.click(screen.getByRole('button', { name: 'Zoom in' }))
  expect(calls.zoomIn).toHaveBeenCalledOnce()
  expect(onChange).not.toHaveBeenCalled()
  fireEvent.change(screen.getByRole('textbox', { name: 'Coordinates or Street View URL' }), { target: { value: '47,90' } })
  expect(onChange).toHaveBeenCalledWith('47,90')
  rerender(<StreetViewWidget {...props} value="47,90" />)
  expect(calls.jumpTo).toHaveBeenCalledWith({ center: { lat: 47, lng: 90 } })
  const click = (detail: number) => ({ originalEvent: { detail }, lngLat: { wrap: () => ({ lat: 47 + detail, lng: 90 }) } })
  act(() => calls.events.get('click')!(click(1)))
  const selected = onChange.mock.lastCall![0]
  expect(selected).not.toBe('47,90')
  expect(screen.queryByTitle('Google Street View preview')).toBeNull()
  rerender(<StreetViewWidget {...props} value={selected} />)
  act(() => {
    calls.events.get('click')!(click(2))
    calls.events.get('dblclick')!(click(2))
  })
  expect(onChange).toHaveBeenLastCalledWith(selected)
  const street = screen.getByTitle('Google Street View preview') as HTMLIFrameElement
  expect(new URL(street.src).searchParams.get('cbll')).toBeTruthy()
  expect(screen.queryByRole('region', { name: 'Location map' })).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Back to map' }))
  expect(screen.getByRole('region', { name: 'Location map' })).toBe(map)
})

it('selects a search result and accepts coordinates without geocoding', async () => {
  const onChange = vi.fn()
  const props: ReactWidgetProps<string> = {
    value: '35,121', onChange, inputName: 'location',
    app: {} as ReactWidgetProps<string>['app'], widget: {} as ReactWidgetProps<string>['widget'], node: {},
  }
  const feature = { properties: { name: 'Taipei 101', city: 'Taipei' }, geometry: { coordinates: [121.5645, 25.0338] } }
  const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ features: [feature, feature] }) })
  vi.stubGlobal('fetch', fetchMock)
  render(<StreetViewWidget {...props} />)
  const search = screen.getByRole('textbox', { name: 'Search places or addresses' })
  fireEvent.change(search, { target: { value: '台北101' } })
  fireEvent.keyDown(search, { key: 'Enter' })
  fireEvent.click(await screen.findByRole('button', { name: /Taipei 101/ }))
  expect(onChange).toHaveBeenCalledWith('25.0338,121.5645')
  fireEvent.change(search, { target: { value: '37.5,-122' } })
  fireEvent.click(screen.getByRole('button', { name: 'Search' }))
  expect(onChange).toHaveBeenLastCalledWith('37.5,-122')
  expect(fetchMock).toHaveBeenCalledTimes(1)
})

it.each([['zh', 'zh-Hans'], ['zh-CN', 'zh-Hans'], ['zh-TW', 'zh-Hant'], ['zh_Hant', 'zh-Hant']])(
  'prefers the Chinese script for %s before generic Chinese and the native name', (locale, script) => {
    expect(mapLabel(locale)).toEqual(['coalesce', ['get', 'name:' + script], ['get', 'name:zh'], ['get', 'name']])
  },
)

it('updates place names without changing route shields or the camera', async () => {
  const settings = Object.assign(new EventTarget(), { settingsValues: { 'Comfy.Locale': 'zh-TW' } })
  const app = { ui: { settings } } as unknown as ReactWidgetProps<string>['app']
  render(<StreetViewWidget value="35.1,121.2" app={app} inputName="location" widget={{} as never} node={{}} onChange={vi.fn()} />)
  await waitFor(() => expect(calls.events.has('style.load')).toBe(true))
  calls.events.get('style.load')!()
  expect(calls.label).toHaveBeenCalledWith('city', 'text-field', mapLabel('zh-TW'))
  settings.settingsValues['Comfy.Locale'] = 'ja'
  act(() => settings.dispatchEvent(new Event('Comfy.Locale.change')))
  expect(calls.label).toHaveBeenLastCalledWith('city', 'text-field', ['coalesce', ['get', 'name:ja'], ['get', 'name']])
  expect(calls.label).toHaveBeenCalledTimes(2)
  expect(calls.jumpTo).not.toHaveBeenCalled()
})
