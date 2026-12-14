import { describe, expect, it } from 'vitest'
import { migrateStreetViewInputs, streetViewEmbedUrl } from '@/lib/street-view'

describe('Street View location button', () => {
  it.each([
    '35.1, -122.3',
    'https://www.google.com/maps/@35.1,-122.3,3a,75y',
    'https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=35.1%2C-122.3',
  ])('opens the selected panorama for %s', value => {
    const url = new URL(streetViewEmbedUrl(value)!)
    expect(url.origin).toBe('https://maps.google.com')
    expect(url.searchParams.get('output')).toBe('svembed')
    expect(url.searchParams.get('cbll')).toBe('35.1,-122.3')
  })

  it.each(['', '99,100', 'https://example.org'])('rejects invalid input %s', value => {
    expect(streetViewEmbedUrl(value)).toBeNull()
  })
})

it('preserves the selected panorama and heading when reopening Maps', () => {
  const url = new URL(streetViewEmbedUrl('https://www.google.com/maps/@35,121,3a,75y,80h,90t/data=!3m7!1sselected-id!2e0')!)
  expect(url.searchParams.get('panoid')).toBe('selected-id')
  expect(url.searchParams.get('cbp')).toBe('12,80,0,0,0')
})

it('removes legacy source and camera widgets without shifting video settings', () => {
  const node = { type: 'easy streetViewToVideo', widgets_values: ['35,121', 'browser', 50, 1920, 1080, 10, 30, 'counterclockwise', 60, 15, 105] }
  const graph = { definitions: { subgraphs: [{ nodes: [node] }] } }
  migrateStreetViewInputs(graph)
  migrateStreetViewInputs(graph)
  expect(node.widgets_values).toEqual(['35,121', 50, 1920, 1080, 10, 30])
})

it('only removes named camera settings from Street View', () => {
  const saved = { width: 1280, fps: 24, direction: 'clockwise', start_yaw: 55, pitch: 30, hfov: 100 }
  const street = { type: 'easy streetViewToVideo', widgets_values_named: { ...saved } }
  const panorama = { type: 'easy panoramaToVideo', widgets_values: { ...saved } }
  migrateStreetViewInputs({ nodes: [street, panorama] })
  expect(street.widgets_values_named).toEqual({ width: 1280, fps: 24 })
  expect(panorama.widgets_values).toEqual(saved)
})

it('keeps images and fps wired when removing legacy Street View outputs', () => {
  const outputs = ['IMAGE', 'matched_photo', 'report_url', 'fps', 'attribution'].map((name, i) => ({ name, links: [i + 1] }))
  const inputs = [{ link: 2 }, { link: 3 }, { link: 5 }]
  const graph = {
    nodes: [{ type: 'easy streetViewToVideo', outputs }, { type: 'other', inputs }],
    links: [[1, 10, 0], [2, 10, 1], [3, 10, 2], [4, 10, 3], { id: 5, origin_slot: 4 }],
  }
  migrateStreetViewInputs(graph)
  expect(outputs.map(o => o.name)).toEqual(['IMAGE', 'fps'])
  expect(graph.links).toEqual([[1, 10, 0], [4, 10, 1]])
  expect(inputs.map(i => i.link)).toEqual([null, null, null])
})

it('disconnects only the attribution output of a three-output Street View node', () => {
  const outputs = [{ name: 'IMAGE' }, { name: 'fps', links: [7] }, { name: 'attribution', links: [8] }]
  const inputs = [{ link: 7 }, { link: 8 }]
  const graph = {
    nodes: [{ type: 'easy streetViewToVideo', outputs }, { type: 'other', inputs }],
    links: [{ id: 7, origin_slot: 1 }, { id: 8, origin_slot: 2 }],
  }
  migrateStreetViewInputs(graph)
  expect(outputs.map(output => output.name)).toEqual(['IMAGE', 'fps'])
  expect(graph.links).toEqual([{ id: 7, origin_slot: 1 }])
  expect(inputs).toEqual([{ link: 7 }, { link: null }])
})
