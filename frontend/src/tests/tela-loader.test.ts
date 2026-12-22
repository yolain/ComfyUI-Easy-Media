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
