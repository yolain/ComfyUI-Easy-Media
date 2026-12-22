interface TelaGraph {
  nodes?: {
    type: string
    widgets_values?: unknown[] | Record<string, unknown>
    widgets_values_named?: Record<string, unknown>
  }[]
  definitions?: { subgraphs?: TelaGraph[] }
}

// Spark occupies the former policy slot. Preserve the following Spectral value.
export function migrateTelaLoaderInputs(graph: TelaGraph): void {
  for (const node of graph.nodes ?? []) {
    if (node.type !== 'easy telaLoader') continue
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
  for (const subgraph of graph.definitions?.subgraphs ?? []) migrateTelaLoaderInputs(subgraph)
}
