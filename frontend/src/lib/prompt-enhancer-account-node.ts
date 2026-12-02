import type { ComfyApp } from '@comfyorg/comfyui-frontend-types'
import { PROMPT_ENHANCER_MODELS } from '@/lib/prompt-enhancer-account'

const promptEnhancerNodeTypes = new Set([
  'easy multiTrackPromptEnhancer',
  'easy multitrackPromptEnhanceToProject',
])
const legacyCustomClipModel = 'Custom CLIP (自定义)'

interface SerializedPromptEnhancerGraph {
  nodes?: {
    type: string
    inputs?: { name: string }[]
    widgets_values?: unknown[] | Record<string, unknown>
    widgets_values_named?: Record<string, unknown>
  }[]
  definitions?: { subgraphs?: SerializedPromptEnhancerGraph[] }
}

export function migratePromptEnhancerInputs(graph: SerializedPromptEnhancerGraph): void {
  for (const node of graph.nodes ?? []) {
    if (!promptEnhancerNodeTypes.has(node.type)) continue
    const input = node.inputs?.find(({ name }) => name === 'llama_model')
    // Keep the saved slot index and let the dynamic combo restore its link.
    if (input && !node.inputs?.some(({ name }) => name === 'model.llama_model')) {
      input.name = 'model.llama_model'
    }
    const savedValues = node.widgets_values
    if (Array.isArray(savedValues)) {
      // The inputs before the model selector are connection-only.
      if (savedValues[0] === legacyCustomClipModel) savedValues[0] = PROMPT_ENHANCER_MODELS.customClip
    } else if (savedValues?.model === legacyCustomClipModel) {
      savedValues.model = PROMPT_ENHANCER_MODELS.customClip
    }
    if (node.widgets_values_named?.model === legacyCustomClipModel) {
      node.widgets_values_named.model = PROMPT_ENHANCER_MODELS.customClip
    }
  }
  for (const subgraph of graph.definitions?.subgraphs ?? []) {
    migratePromptEnhancerInputs(subgraph)
  }
}

type ApiImporter = Pick<ComfyApp, 'loadApiJson'>
type ApiPrompt = Record<string, { class_type: string; inputs: Record<string, unknown> }>

export function installPromptEnhancerApiImport(app: ApiImporter): void {
  const loadApiJson = app.loadApiJson
  app.loadApiJson = function (...args) {
    const prompt: ApiPrompt = args[0]
    for (const { class_type, inputs } of Object.values(prompt)) {
      if (!promptEnhancerNodeTypes.has(class_type)) continue
      if (inputs.model === legacyCustomClipModel) inputs.model = PROMPT_ENHANCER_MODELS.customClip
      if (!Object.hasOwn(inputs, 'llama_model')) continue
      if (inputs.model === PROMPT_ENHANCER_MODELS.local && !Object.hasOwn(inputs, 'model.llama_model')) {
        inputs['model.llama_model'] = inputs.llama_model
      }
      delete inputs.llama_model
    }
    return loadApiJson.apply(this, args)
  }
}

export interface PromptEnhancerNodeWidget {
  name?: string
  value?: unknown
}

export interface PromptEnhancerAccountNode {
  onConfigure?: (serialisedNode: unknown) => void
  onExecuted?: (output: unknown) => void
  onWidgetChanged?: (name: string, value: unknown, oldValue: unknown, widget: unknown) => void
  widgets?: PromptEnhancerNodeWidget[]
}

function unwrapWidgetValue(value: unknown): unknown {
  let current = value
  while (Array.isArray(current) && current.length === 1) current = current[0]
  return current
}

function readObjectString(value: unknown, key: string): string {
  const unwrapped = unwrapWidgetValue(value)
  if (!unwrapped || typeof unwrapped !== 'object') return ''
  const nested = unwrapWidgetValue((unwrapped as Record<string, unknown>)[key])
  return typeof nested === 'string' ? nested : ''
}

export function readPromptEnhancerAccountSelection(
  node: Pick<PromptEnhancerAccountNode, 'widgets'>,
): { apiKey: string; modelName: string } {
  const widgets = node.widgets ?? []
  const rootModelValue = widgets.find((widget) => widget.name === 'model')?.value
  const modelValue = unwrapWidgetValue(
    widgets.find((widget) => widget.name === 'model.model')?.value ?? rootModelValue,
  )
  const apiKeyValue = unwrapWidgetValue(
    widgets.find((widget) => widget.name === 'model.apikey')?.value
      ?? widgets.find((widget) => widget.name === 'apikey')?.value,
  )
  return {
    modelName: typeof modelValue === 'string'
      ? modelValue
      : readObjectString(rootModelValue, 'model') || PROMPT_ENHANCER_MODELS.minimax,
    apiKey: typeof apiKeyValue === 'string'
      ? apiKeyValue
      : readObjectString(rootModelValue, 'apikey'),
  }
}
