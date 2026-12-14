import { describe, expect, it } from 'vitest'
import { installNodeDemo, readDemoClips } from '@/lib/project-demo'

describe('demo playlist persistence', () => {
  it('distinguishes new, legacy, saved and cleared nodes while chaining ComfyUI hooks', () => {
    class Node {
      properties: Record<string, unknown> = {}
      onNodeCreated() { this.properties.created = true }
      onConfigure(saved: { properties: Record<string, unknown> }) {
        Object.assign(this.properties, saved.properties)
      }
    }
    installNodeDemo(Node as unknown as Parameters<typeof installNodeDemo>[0])
    const node = new Node()
    node.onNodeCreated()
    expect(node.properties).toEqual({ created: true, easyMediaDemoClips: [] })
    node.onConfigure({ properties: { height: 700 } })
    expect(node.properties).toEqual({ created: true, height: 700 })

    const clips = [{ url: '/first.mp4', duration: 2 }, { url: '/second.mp4', duration: 3 }]
    node.properties.easyMediaDemoClips = clips
    const restored = new Node()
    restored.onNodeCreated()
    restored.onConfigure(JSON.parse(JSON.stringify({ properties: node.properties })))
    expect(restored.properties.easyMediaDemoClips).toEqual(clips)
    restored.onConfigure({ properties: { easyMediaDemoClips: [] } })
    expect(restored.properties.easyMediaDemoClips).toEqual([])
  })

  it('filters malformed, unsafe and invalid-duration entries from imported workflows', () => {
    const valid = { url: 'https://example.test/clip.mp4?signature=keep', duration: 2 }
    expect(readDemoClips([
      null, {}, { ...valid, duration: 0 }, { ...valid, duration: Infinity },
      { ...valid, url: '//example.test/video' }, { ...valid, url: 'javascript:alert(1)' },
      { ...valid, extra: 'ignored' }, valid,
    ])).toEqual([valid, valid])
  })
})
