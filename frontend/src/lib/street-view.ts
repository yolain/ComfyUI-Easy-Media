export type MapPoint = { lat: number, lng: number }

export function readPoint(location: string): MapPoint | null {
  const pair = location.trim().replace(/%2c/gi, ',').match(/(?:^|@|[?&](?:viewpoint|query|q)=)([+-]?\d+(?:\.\d+)?),\s*([+-]?\d+(?:\.\d+)?)(?:$|[,&])/)
  if (!pair || Math.abs(+pair[1]) > 90 || Math.abs(+pair[2]) > 180) return null
  return { lat: +pair[1], lng: +pair[2] }
}

export function streetViewEmbedUrl(location: string): string | null {
  const point = readPoint(location)
  if (!point) return null
  const value = location.trim().replace(/%2c/gi, ',')
  const pano = value.match(/(?:[?&]pano=|!1s)([\w-]+)(?=[!&#]|$)/)?.[1]
  const heading = value.match(/[?&]heading=(-?\d+(?:\.\d+)?)/)?.[1] ?? value.match(/,(-?\d+(?:\.\d+)?)h\b/)?.[1]
  // Google drops a literal 0 from the redirect, which would choose an arbitrary heading.
  const bearing = Number(heading) % 360 || 0.001
  const url = new URL('https://maps.google.com/maps')
  url.search = new URLSearchParams({
    output: 'svembed',
    layer: 'c',
    cbll: point.lat + ',' + point.lng,
    cbp: '12,' + bearing + ',0,0,0',
    ...(pano ? { panoid: pano } : {}),
  }).toString()
  return url.href
}

interface StreetViewGraph {
  links?: (unknown[] | { id: number; origin_slot: number })[]
  nodes?: {
    type: string
    inputs?: { link?: number | null }[]
    outputs?: { name?: string; links?: number[] | null; slot_index?: number }[]
    widgets_values?: unknown[] | Record<string, unknown>
    widgets_values_named?: Record<string, unknown>
  }[]
  definitions?: { subgraphs?: StreetViewGraph[] }
}

export function migrateStreetViewInputs(graph: StreetViewGraph): void {
  const removed = new Set<number>()
  const moved = new Map<number, number>()
  for (const node of graph.nodes ?? []) {
    if (node.type !== 'easy streetViewToVideo') continue
    const outputs = node.outputs
    if (outputs && outputs.length > 2) {
      for (let i = outputs.length - 1; i >= 0; i--) {
        if (!['matched_photo', 'report_url', 'attribution'].includes(outputs[i].name ?? '')) continue
        for (const id of outputs[i].links ?? []) removed.add(id)
        outputs.splice(i, 1)
      }
      outputs.forEach((output, slot) => {
        if (output.slot_index != null) output.slot_index = slot
        for (const id of output.links ?? []) moved.set(id, slot)
      })
    }
    const values = node.widgets_values
    if (Array.isArray(values)) {
      // Legacy workflows stored source immediately after location, before radius.
      if (['browser', 'google_maps', 'google_publish', 'local'].includes(String(values[1]))) values.splice(1, 1)
      if (values[6] === 'clockwise' || values[6] === 'counterclockwise') values.splice(6, 4)
    }
    for (const named of [values, node.widgets_values_named]) {
      if (!named || Array.isArray(named)) continue
      for (const key of ['source', 'direction', 'start_yaw', 'pitch', 'hfov']) delete named[key]
    }
  }
  if (removed.size || moved.size) {
    graph.links = graph.links?.filter(link => {
      const id = Array.isArray(link) ? Number(link[0]) : link.id
      const slot = moved.get(id)
      if (slot !== undefined) {
        if (Array.isArray(link)) link[2] = slot
        else link.origin_slot = slot
      }
      return !removed.has(id)
    })
    for (const node of graph.nodes ?? []) {
      for (const input of node.inputs ?? []) {
        if (input.link != null && removed.has(input.link)) input.link = null
      }
    }
  }
  for (const subgraph of graph.definitions?.subgraphs ?? []) migrateStreetViewInputs(subgraph)
}
