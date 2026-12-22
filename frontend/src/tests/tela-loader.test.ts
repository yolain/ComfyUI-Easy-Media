import { expect, it } from 'vitest'
import { migrateTelaLoaderInputs } from '@/lib/tela-loader'

it('replaces legacy Tela policy slots without changing Spectral or FastUse nodes', () => {
  const values = ['local', 'h3', 'auto', 'auto', 'auto', 'strict', 'speed']
  const named = { two_stage_policy: 'tela_shared', spectral: 'on' }
  const fast = { two_stage_policy: 'strict' }
  migrateTelaLoaderInputs({
    nodes: [{ type: 'easy telaLoader', widgets_values: values }, { type: 'fast telaConfig', widgets_values: fast }],
    definitions: { subgraphs: [{ nodes: [{ type: 'easy telaLoader', widgets_values_named: named }] }] },
  })
  expect(values.slice(5)).toEqual(['off', 'speed'])
  expect(named).toEqual({ spark: 'off', spectral: 'on' })
  expect(fast).toEqual({ two_stage_policy: 'strict' })
})

it('keeps model and service links attached after upgrading both legacy output layouts', () => {
  const model = { type: 'FAST_MODEL_LOADER', links: [89], slot_index: 0 }
  const config = { type: 'FAST_TELA_CONFIG', links: [90], slot_index: 1 }
  const outputs = [model, config]
  const legacy = [{ type: 'FAST_MODEL_LOADER', links: [42] }]
  const links = [[89, 47, 0, 48, 0], [90, 47, 1, 49, 0]]
  const nested = { id: 42, origin_slot: 0 }
  const graph = {
    nodes: [{ type: 'easy telaLoader', outputs }], links,
    definitions: { subgraphs: [{ nodes: [{ type: 'easy telaLoader', outputs: legacy }], links: [nested] }] },
  }
  migrateTelaLoaderInputs(graph)
  migrateTelaLoaderInputs(graph)
  expect(outputs.map(o => o.type)).toEqual(['FAST_TELA_CONFIG', 'FAST_MODEL_LOADER'])
  expect(outputs.map(o => o.slot_index)).toEqual([0, 1])
  expect(links.map(l => l[2])).toEqual([1, 0])
  expect(legacy.map(o => o.type)).toEqual(['FAST_TELA_CONFIG', 'FAST_MODEL_LOADER'])
  expect(nested.origin_slot).toBe(1)
})
