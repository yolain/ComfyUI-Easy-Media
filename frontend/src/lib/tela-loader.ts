interface TelaGraph {
  links?: (unknown[] | { id: number; origin_slot: number })[]
  nodes?: {
    type: string
    outputs?: { name?: string; type?: string; links?: number[] | null; slot_index?: number }[]
    widgets_values?: unknown[] | Record<string, unknown>
    widgets_values_named?: Record<string, unknown>
  }[]
  definitions?: { subgraphs?: TelaGraph[] }
}

// Spark occupies the former policy slot. Preserve the following Spectral value.
export function migrateTelaLoaderInputs(graph: TelaGraph): void {
  const moved = new Map<number, number>()
  for (const node of graph.nodes ?? []) {
    if (node.type !== 'easy telaLoader') continue
    const outputs = node.outputs
    if (outputs?.[0]?.type === 'FAST_MODEL_LOADER') {
      // Older workflows either had a single output or put the service config last.
      const config = outputs[1] ?? { name: 'Tela service config', type: 'FAST_TELA_CONFIG', links: [] }
      outputs.splice(0, 2, config, outputs[0])
      outputs.forEach((output, slot) => {
        if (output.slot_index != null) output.slot_index = slot
        for (const id of output.links ?? []) moved.set(id, slot)
      })
    }
    const values = node.widgets_values
    if (Array.isArray(values) && (values[5] === 'strict' || values[5] === 'tela_shared')) {
      values[5] = 'off'
    }
    for (const named of [values, node.widgets_values_named]) {
      if (!named || Array.isArray(named) || !('two_stage_policy' in named)) continue
      delete named.two_stage_policy
      named.spark ??= 'off'
    }
  }
  for (const link of graph.links ?? []) {
    const slot = moved.get(Array.isArray(link) ? Number(link[0]) : link.id)
    if (slot === undefined) continue
    if (Array.isArray(link)) link[2] = slot
    else link.origin_slot = slot
  }
  for (const subgraph of graph.definitions?.subgraphs ?? []) migrateTelaLoaderInputs(subgraph)
}
