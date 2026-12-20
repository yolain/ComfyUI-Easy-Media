import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { useState } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ProjectVideoCombineWidget } from '@/components/widgets/ProjectVideoCombineWidget'
import type { ReactWidgetProps } from '@/lib/create-react-widget'
import { syncPlayNodes } from '@/lib/sync-play'
import { loadBrowserVideoMetadata } from '@/lib/video-utils'
import type { ProjectData } from '@/types/project'

vi.mock('@/hooks/use-canvas-scale', () => ({ useCanvasScale: () => 1 }))
vi.mock('@/hooks/use-element-width', () => ({ useElementWidth: () => 480 }))
vi.mock('@/components/widgets/mediaSelector/MediaSelector', () => ({ MediaSelector: () => null }))
vi.mock('@/lib/video-utils', () => ({ loadBrowserVideoMetadata: vi.fn() }))

const projectData: ProjectData = {
  project_name: 'demo',
  width: 1280,
  height: 720,
  frame_rate: 24,
  auto_combine: true,
  clips: [{
    id: 'segment-0',
    index: 0,
    file_path: 'easy_media/projects/demo/video_0_1.mp4',
    file_name: 'video_0_1.mp4',
    media_revision: '1000000001',
    source_start_frame: 0,
    source_end_frame: 120,
    source_frame_count: 120,
    continuity_mode: 'shot',
    enabled: true,
  }],
}

function widgetProps(overrides: Partial<ReactWidgetProps<ProjectData>> = {}) {
  const toast = { add: vi.fn() }
  const dialog = { confirm: vi.fn().mockResolvedValue(true) }
  const workflow = {
    activeWorkflow: { key: 'workflow-a' },
    $subscribe: vi.fn().mockReturnValue(vi.fn()),
  }
  const events = new EventTarget()
  const api = {
    fetchApi: vi.fn(),
    getQueue: vi.fn().mockResolvedValue({ Running: [], Pending: [] }),
    queuePrompt: vi.fn().mockResolvedValue(undefined),
    addEventListener: events.addEventListener.bind(events),
    removeEventListener: events.removeEventListener.bind(events),
    addCustomEventListener: events.addEventListener.bind(events),
    removeCustomEventListener: events.removeEventListener.bind(events),
  }
  const node = {
    id: 8,
    properties: { easyMediaDemoClips: [] },
    setDirtyCanvas: vi.fn(),
    graph: { id: 'workflow-a', links: { 7: { origin_id: 3, target_id: 8 }, 9: { origin_id: 8, target_id: 10 } } },
  }
  const graphToPrompt = vi.fn().mockResolvedValue({
    workflow: { nodes: [] },
    output: {
      '3': { inputs: { project_name: 'demo' }, class_type: 'easy multitrackProject' },
      '8': {
        inputs: { project_name: ['3', 0], project_data: JSON.stringify(projectData) },
        class_type: 'easy multitrackProjectVideoCombine',
      },
      '10': {
        inputs: { video: ['8', 0], filename_prefix: ['8', 1] },
        class_type: 'easy saveVideo',
      },
    },
  })
  const props = {
    value: projectData,
    onChange: vi.fn(),
    inputName: 'project_data',
    node,
    widget: {},
    app: {
      api,
      queuePrompt: vi.fn(async (number: number, _count: number, partialExecutionTargets: string[]) => {
        await api.queuePrompt(number, structuredClone(await graphToPrompt()), { partialExecutionTargets })
        return true
      }),
      graphToPrompt,
      ui: { settings: { settingsValues: { 'Comfy.Locale': 'en' } } },
      extensionManager: { toast, dialog, workflow },
    },
    ...overrides,
  } as unknown as ReactWidgetProps<ProjectData>
  return { props, api, events, toast, dialog, workflow, graphToPrompt }
}

beforeEach(() => {
  Object.defineProperty(document, 'visibilityState', {
    configurable: true,
    value: 'visible',
  })
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue()
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
})

describe('ProjectVideoCombineWidget', () => {
  it('labels the joint preview while leaving a regular preview unlabeled', () => {
    const { props } = widgetProps()
    const { rerender } = render(<ProjectVideoCombineWidget {...props} />)
    const label = 'Quick preview (decoded on combine)'
    expect(screen.queryByText(label)).toBeNull()
    rerender(<ProjectVideoCombineWidget {...props} value={{
      ...projectData, clips: [{ ...projectData.clips[0], joint_decode: true }],
    }} />)
    expect(screen.getByText(label)).toBeTruthy()
  })

  it('shows scoped decode and merge progress and clears it upon completion', () => {
    const { props, events } = widgetProps()
    render(<ProjectVideoCombineWidget {...props} />)
    const sendProgress = (stage: string, percent: number | null, nodeId = '8') => act(() => {
      events.dispatchEvent(new CustomEvent('easy-media.project.combine-progress', {
        detail: { workflow_id: 'workflow-a', project_name: 'demo', node_id: nodeId, stage, percent },
      }))
    })
    sendProgress('decoding', 25, '9')
    expect(screen.queryByRole('progressbar')).toBeNull()
    sendProgress('audio', null)
    expect(screen.getByRole('progressbar', { name: 'Decoding audio' }).hasAttribute('aria-valuenow')).toBe(false)
    sendProgress('decoding', 25)
    expect(screen.getByRole('progressbar', { name: 'Decoding video' }).getAttribute('aria-valuenow')).toBe('25')
    sendProgress('merging', 75)
    expect(screen.getByRole('progressbar', { name: 'Combining video' }).getAttribute('aria-valuenow')).toBe('75')
    expect((screen.getByRole('button', { name: 'Combine' }) as HTMLButtonElement).disabled).toBe(true)
    sendProgress('finished', null)
    expect(screen.queryByRole('progressbar')).toBeNull()
  })

  it('accepts typed addresses in the node while the saved playlist loads', async () => {
    const { props, api } = widgetProps()
    let finishLoad!: (response: Response) => void
    props.node.properties = {}
    api.fetchApi.mockReturnValue(new Promise<Response>((resolve) => { finishLoad = resolve }))
    vi.mocked(loadBrowserVideoMetadata).mockResolvedValue({ duration: 2, width: 320, height: 180 })
    const { container } = render(<ProjectVideoCombineWidget {...props} />)
    const trigger = screen.getByRole('button', { name: 'Configure demo videos' })
    fireEvent.click(trigger)

    const panel = within(container).getByRole('region', { name: 'Configure demo videos' })
    const addressInput = within(panel).getByRole<HTMLTextAreaElement>('textbox', { name: 'Demo video addresses' })
    expect(screen.queryByRole('dialog')).toBeNull()
    fireEvent.change(addressInput, { target: { value: 'input/intro.mp4\nhttps://example.test/outro.webm' } })

    await act(async () => finishLoad(Response.json({ clips: [] })))
    expect(addressInput.value).toBe('input/intro.mp4\nhttps://example.test/outro.webm')
    fireEvent.click(within(panel).getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(trigger.getAttribute('aria-expanded')).toBe('false'))
    expect(api.fetchApi).toHaveBeenCalledTimes(1)
    expect(props.node.properties.easyMediaDemoClips).toEqual([
      { url: '/view?filename=intro.mp4&type=input&subfolder=', duration: 2 },
      { url: 'https://example.test/outro.webm', duration: 2 },
    ])
    expect(props.onChange).not.toHaveBeenCalled()
    expect(document.activeElement).toBe(trigger)
  })

  it('re-probes an unchanged demo URL on save and uses the replacement duration', async () => {
    const { props, api } = widgetProps({ value: { ...projectData, clips: [] } })
    const intro = '/view?filename=intro.mp4&type=input&subfolder='
    const outro = 'https://example.test/outro.webm?signature=keep'
    props.node.properties.easyMediaDemoClips = [{ url: intro, duration: 2 }, { url: outro, duration: 3 }]
    api.fetchApi.mockResolvedValue(Response.json(props.value))
    const metadata = vi.mocked(loadBrowserVideoMetadata)
    metadata.mockClear().mockResolvedValueOnce({ duration: 4, width: 320, height: 180 })
      .mockResolvedValueOnce({ duration: 3, width: 320, height: 180 })
    const { container } = render(<ProjectVideoCombineWidget {...props} />)
    await screen.findByText('Demo preview')
    const trigger = screen.getByRole('button', { name: 'Configure demo videos' })
    fireEvent.click(trigger)
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(trigger.getAttribute('aria-expanded')).toBe('false'))

    const freshIntro = metadata.mock.calls[0]?.[0]
    expect(freshIntro).toMatch(/^\/view\?filename=intro\.mp4&type=input&subfolder=&v=\d+$/)
    expect(metadata).toHaveBeenNthCalledWith(2, outro, expect.any(AbortSignal))
    expect(container.querySelector('video')?.getAttribute('src')).toBe(freshIntro)
    expect(api.fetchApi).toHaveBeenCalledTimes(1)
    expect(props.node.properties.easyMediaDemoClips).toEqual([{ url: intro, duration: 4 }, { url: outro, duration: 3 }])
    expect(screen.getByRole('button', { name: 'Demo 1' }).style.width).toBe(`${96 / 168 * 100}%`)
  })

  it('keeps playing when refreshing returns an unchanged demo playlist', async () => {
    const data = { ...projectData, clips: [] }
    const { props, api } = widgetProps({ value: data })
    props.node.properties.easyMediaDemoClips = [{ url: '/intro.mp4', duration: 2 }]
    api.fetchApi.mockImplementation(async () => Response.json(data))
    const { container } = render(<ProjectVideoCombineWidget {...props} />)
    await screen.findByText('Demo preview')
    fireEvent.click(screen.getByRole('button', { name: 'Play' }))
    const video = container.querySelector('video')

    fireEvent.click(screen.getByRole('button', { name: 'Refresh project' }))
    await waitFor(() => expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Refresh project' }).disabled).toBe(false))
    expect(container.querySelector('video')).toBe(video)
    expect(screen.getByRole('button', { name: 'Pause' })).toBeTruthy()
  })

  it('imports the original project once even if the node switches projects during migration', async () => {
    const { props, api } = widgetProps()
    props.node.properties = {}
    let finishRead!: (response: Response) => void
    api.fetchApi.mockReturnValue(new Promise<Response>((resolve) => { finishRead = resolve }))
    const { container, rerender } = render(<ProjectVideoCombineWidget {...props} />)
    const empty = { ...projectData, project_name: 'other', clips: [] }
    rerender(<ProjectVideoCombineWidget {...props} value={empty} />)
    const clips = [{ url: '/original.mp4', duration: 2 }]
    await act(async () => finishRead(Response.json({ clips })))
    expect(api.fetchApi).toHaveBeenCalledTimes(1)
    expect(api.fetchApi).toHaveBeenCalledWith('/easy-media/project/demo?project_name=demo', { signal: expect.any(AbortSignal) })
    expect(props.node.properties.easyMediaDemoClips).toEqual(clips)
    expect(container.querySelector('video')?.getAttribute('src')).toBe('/original.mp4')
    expect(props.onChange).not.toHaveBeenCalled()
  })

  it('lets a manual node save win over a delayed legacy response', async () => {
    const { props, api } = widgetProps()
    props.node.properties = {}
    let finishRead!: (response: Response) => void
    api.fetchApi.mockReturnValue(new Promise<Response>((resolve) => { finishRead = resolve }))
    vi.mocked(loadBrowserVideoMetadata).mockResolvedValue({ duration: 2, width: 320, height: 180 })
    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Configure demo videos' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Demo video addresses' }), { target: { value: '/new.mp4' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    const expected = [{ url: '/new.mp4', duration: 2 }]
    await waitFor(() => expect(props.node.properties.easyMediaDemoClips).toEqual(expected))
    await act(async () => finishRead(Response.json({ clips: [{ url: '/old.mp4', duration: 2 }] })))
    expect(props.node.properties.easyMediaDemoClips).toEqual(expected)
    expect(api.fetchApi).toHaveBeenCalledTimes(1)
  })

  it('leaves a restored node playlist untouched when a legacy read resolves late', async () => {
    const { props, api } = widgetProps()
    props.node.properties = {}
    let finishRead!: (response: Response) => void
    api.fetchApi.mockReturnValue(new Promise<Response>((resolve) => { finishRead = resolve }))
    const { rerender } = render(<ProjectVideoCombineWidget {...props} />)
    props.node.properties.easyMediaDemoClips = []
    rerender(<ProjectVideoCombineWidget {...props} />)
    await act(async () => finishRead(Response.json({ clips: [{ url: '/old.mp4', duration: 2 }] })))
    expect(props.node.properties.easyMediaDemoClips).toEqual([])
  })

  it('isolates two nodes sharing a project and preserves an explicit clear on reload', async () => {
    const first = widgetProps()
    const second = widgetProps()
    const clips = [{ url: '/intro.mp4', duration: 2 }]
    first.props.node.properties.easyMediaDemoClips = structuredClone(clips)
    second.props.node.properties.easyMediaDemoClips = structuredClone(clips)
    const one = render(<ProjectVideoCombineWidget {...first.props} />)
    const two = render(<ProjectVideoCombineWidget {...second.props} />)
    const open = (element: HTMLElement) => {
      fireEvent.click(within(element).getByRole('button', { name: 'Configure demo videos' }))
      return within(element).getByRole<HTMLTextAreaElement>('textbox', { name: 'Demo video addresses' })
    }
    fireEvent.change(open(one.container), { target: { value: '' } })
    fireEvent.click(within(one.container).getByRole('button', { name: 'Save' }))
    expect(first.props.node.properties.easyMediaDemoClips).toEqual([])
    expect(open(two.container).value).toBe('/intro.mp4')
    one.unmount()
    const restored = widgetProps()
    restored.props.node.properties = JSON.parse(JSON.stringify(first.props.node.properties))
    const reloaded = render(<ProjectVideoCombineWidget {...restored.props} />)
    expect(open(reloaded.container).value).toBe('')
    for (const instance of [first, second, restored]) expect(instance.api.fetchApi).not.toHaveBeenCalled()
  })

  it('starts and restarts a demo from zero with the shared sync play audio priority', async () => {
    const { props, api } = widgetProps({ value: { ...projectData, clips: [] } })
    const node = Object.assign(props.node, { comfyClass: 'easy multitrackProjectVideoCombine' })
    const save = { comfyClass: 'easy saveVideo', __easyMediaSyncPlay: vi.fn() }
    props.node.properties.easyMediaDemoClips = [{ url: '/intro.mp4', duration: 2 }]
    api.fetchApi.mockResolvedValue(Response.json(props.value))
    const { container } = render(<ProjectVideoCombineWidget {...props} />)
    await screen.findByText('Demo preview')
    const video = container.querySelector('video')!
    Object.defineProperties(video, { readyState: { value: 4 }, duration: { value: 2 } })
    const starts: [number, boolean][] = []
    vi.spyOn(video, 'play').mockImplementation(async () => { starts.push([video.currentTime, video.muted]) })

    video.currentTime = 1
    fireEvent.timeUpdate(video)
    await act(() => syncPlayNodes([node, save]))
    expect(starts).toEqual([[0, true]])
    expect(screen.getByRole('button', { name: 'Pause' })).toBeTruthy()

    video.currentTime = 1.5
    fireEvent.timeUpdate(video)
    await act(() => syncPlayNodes([node]))
    expect(starts).toEqual([[0, true], [0, false]])
    expect(screen.getByRole('button', { name: 'Pause' })).toBeTruthy()
  })

  it('syncs a later demo clip back to the first and continues the playlist', async () => {
    const { props, api } = widgetProps({ value: { ...projectData, clips: [] } })
    const node = Object.assign(props.node, { comfyClass: 'easy multitrackProjectVideoCombine' })
    props.node.properties.easyMediaDemoClips = [{ url: '/intro.mp4', duration: 2 }, { url: '/outro.mp4', duration: 3 }]
    api.fetchApi.mockResolvedValue(Response.json(props.value))
    const { container } = render(<ProjectVideoCombineWidget {...props} />)
    await screen.findByText('Demo preview')
    fireEvent.click(screen.getByRole('button', { name: 'Demo 2' }))
    fireEvent.click(screen.getByRole('button', { name: 'Play' }))
    const second = container.querySelector('video')!
    const pause = vi.spyOn(second, 'pause')

    await act(() => syncPlayNodes([node]))
    const first = container.querySelector('video')!
    expect(first.getAttribute('src')).toBe('/intro.mp4')
    expect(pause).toHaveBeenCalled()
    Object.defineProperty(first, 'duration', { value: 2 })
    const play = vi.spyOn(first, 'play')
    fireEvent.loadedMetadata(first)
    expect(first.currentTime).toBe(0)
    expect(play).toHaveBeenCalled()
    fireEvent.ended(first)
    expect(container.querySelector('video')?.getAttribute('src')).toBe('/outro.mp4')
    expect(screen.getByRole('button', { name: 'Pause' })).toBeTruthy()
  })

  it('plays demo clips in timeline order and switches to generated clips when available', async () => {
    const { props, api } = widgetProps({ value: { ...projectData, clips: [] } })
    const clips = [
      { url: '/examples/intro.mp4', duration: 2 },
      { url: 'https://example.test/outro.webm', duration: 3 },
    ]
    props.node.properties.easyMediaDemoClips = clips
    api.fetchApi.mockResolvedValue(Response.json(props.value))
    const { container, rerender } = render(<ProjectVideoCombineWidget {...props} />)

    expect(await screen.findByText('Demo preview')).toBeTruthy()
    expect((screen.getByRole('button', { name: 'Combine' }) as HTMLButtonElement).disabled).toBe(true)
    const first = container.querySelector('video')!
    expect(first.getAttribute('src')).toBe(clips[0].url)
    fireEvent.click(screen.getByRole('button', { name: 'Play' }))
    expect(first.play).toHaveBeenCalled()
    fireEvent.ended(first)
    const second = container.querySelector('video')!
    expect(second.getAttribute('src')).toBe(clips[1].url)
    expect(screen.getByRole('button', { name: 'Demo 2' }).getAttribute('aria-pressed')).toBe('true')
    fireEvent.click(screen.getByRole('button', { name: 'Demo 1' }))
    expect(container.querySelector('video')?.getAttribute('src')).toBe(clips[0].url)
    expect(props.onChange).not.toHaveBeenCalledWith(expect.objectContaining({ clips }))

    rerender(<ProjectVideoCombineWidget {...props} value={projectData} />)
    expect(screen.queryByText('Demo preview')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Demo 1' })).toBeNull()
    expect(container.querySelector('video')?.getAttribute('src')).toContain('video_0_1.mp4')
  })

  it('searches a long project list and selects a matching project', async () => {
    const { props, api } = widgetProps()
    const names = Array.from({ length: 80 }, (_, index) => `project-${index}`)
    api.fetchApi.mockImplementation(async (url: string) => ({
      ok: true,
      json: async () => url === '/easy-media/projects'
        ? { projects: names }
        : { ...projectData, project_name: 'project-79' },
    }))
    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('combobox', { name: 'Select project' }))
    await screen.findByRole('option', { name: 'project-79' })
    const search = screen.getByRole('textbox', { name: 'Search projects…' })
    fireEvent.change(search, { target: { value: 'PROJECT-79' } })
    expect(screen.getAllByRole('option')).toHaveLength(1)
    fireEvent.click(screen.getByRole('option', { name: 'project-79' }))
    await waitFor(() => expect(api.fetchApi).toHaveBeenCalledWith('/easy-media/project?project_name=project-79'))
    expect(screen.queryByRole('listbox')).toBeNull()
    await act(async () => fireEvent.click(screen.getByRole('combobox', { name: 'Select project' })))
    expect(screen.getByRole('textbox', { name: 'Search projects…' })).toHaveProperty('value', '')
    fireEvent.change(screen.getByRole('textbox', { name: 'Search projects…' }), { target: { value: 'missing' } })
    expect(screen.getByText('No matching projects')).not.toBeNull()
  })

  function renderComparison() {
    let animationFrame: FrameRequestCallback | undefined
    vi.stubGlobal('requestAnimationFrame', vi.fn((callback: FrameRequestCallback) => {
      animationFrame = callback
      return 1
    }))
    vi.stubGlobal('cancelAnimationFrame', vi.fn())
    const clip = {
      ...projectData.clips[0],
      source_start_frame: 24,
      video_files: [projectData.clips[0], {
        file_path: 'easy_media/projects/demo/video_0_2.mp4',
        file_name: 'video_0_2.mp4',
        source_frame_count: 72,
      }],
    }
    const second = {
      ...projectData.clips[0], id: 'segment-1', index: 1,
      file_path: 'easy_media/projects/demo/video_1_1.mp4', file_name: 'video_1_1.mp4',
    }
    const { props } = widgetProps({ value: { ...projectData, clips: [clip, second] } })
    const result = render(<ProjectVideoCombineWidget {...props} />)
    const trigger = screen.getByRole('button', { name: 'Select up to two videos for segment 1' })
    fireEvent.click(trigger)
    fireEvent.click(screen.getByRole('checkbox', { name: 'video_0_2.mp4' }))
    fireEvent.click(trigger)
    const child = within(result.container.querySelector('[data-compare-video-playback]') as HTMLElement)
    const mainPlay = screen.getAllByRole('button', { name: 'Play' }).find((button) => !button.closest('[data-compare-video-playback]')) as HTMLButtonElement
    return { ...result, child, mainPlay, tick: (time: number) => act(() => animationFrame?.(time)) }
  }

  it('plays comparisons from the project trim and continues into the next segment', () => {
    const { container, child, mainPlay, tick } = renderComparison()
    const videos = [...container.querySelectorAll('video')]
    expect(mainPlay.disabled).toBe(false)
    expect(videos[0].currentTime).toBe(1)
    expect(videos[1].currentTime).toBe(1)
    fireEvent.click(mainPlay)
    const started = performance.now()
    expect(child.getByRole('button', { name: 'Pause' })).not.toBeNull()
    expect(videos.every((video) => !video.loop)).toBe(true)
    tick(started + 2000)
    expect(videos[0].currentTime).toBeCloseTo(3, 0)
    expect(videos[1].currentTime).toBeCloseTo(3, 0)

    const pause = vi.spyOn(videos[0], 'pause')
    tick(started + 4200)
    expect(pause).toHaveBeenCalled()
    expect(container.querySelector('[data-compare-video-playback]')).toBeNull()
    const next = container.querySelector('video')!
    expect(next.src).toContain('video_1_1.mp4')
    expect(vi.mocked(next.play).mock.contexts).toContain(next)
    expect(screen.getByRole('button', { name: 'Pause' })).not.toBeNull()
  })

  it('keeps local comparison playback independent while the project is paused', () => {
    const { container, child, mainPlay } = renderComparison()
    const videos = [...container.querySelectorAll('video')]
    fireEvent.click(child.getByRole('button', { name: 'Play' }))
    expect(mainPlay.getAttribute('aria-label')).toBe('Play')
    videos[1].currentTime = 2
    fireEvent.timeUpdate(videos[1])
    expect(videos[0].currentTime).toBe(2)
    expect(container.querySelector('.text-gradient')?.textContent).toBe('00:00:00')
    fireEvent.ended(videos[1])
    expect(container.querySelector('[data-compare-video-playback]')).not.toBeNull()
    expect(mainPlay.getAttribute('aria-label')).toBe('Play')
  })

  it('does not restart a shorter comparison video or rewind the parent timeline when it ends', () => {
    const { container, mainPlay, tick } = renderComparison()
    const videos = [...container.querySelectorAll('video')]
    Object.defineProperty(videos[1], 'duration', { configurable: true, value: 3 })
    fireEvent.click(mainPlay)
    const started = performance.now()
    tick(started + 2500)
    expect(videos[1].currentTime).toBe(3)
    const play = vi.spyOn(videos[1], 'play')
    play.mockClear()
    fireEvent.ended(videos[1])
    expect(play).not.toHaveBeenCalled()
    expect(videos[0].currentTime).toBeGreaterThan(3)
    expect(mainPlay.getAttribute('aria-label')).toBe('Pause')
    fireEvent.keyDown(screen.getByRole('slider', { name: 'Video time' }), { key: 'Home' })
    expect(videos[1].currentTime).toBe(1)
    expect(play).toHaveBeenCalled()
    tick(started + 4200)
    expect(container.querySelector('video')?.src).toContain('video_1_1.mp4')
  })

  it('pauses both clocks from the child during parent playback, then allows local playback', () => {
    const { child, mainPlay } = renderComparison()
    fireEvent.click(mainPlay)
    fireEvent.click(child.getByRole('button', { name: 'Pause' }))
    expect(mainPlay.getAttribute('aria-label')).toBe('Play')
    fireEvent.click(child.getByRole('button', { name: 'Play' }))
    expect(mainPlay.getAttribute('aria-label')).toBe('Play')
    fireEvent.click(mainPlay)
    fireEvent.click(mainPlay)
    expect(child.getByRole('button', { name: 'Play' })).not.toBeNull()
  })

  it('refreshes the selected project and clears the stale preview first', async () => {
    const { props, api } = widgetProps({ value: { ...projectData, clips: [] } })
    api.fetchApi.mockResolvedValue({ ok: true, json: async () => projectData })

    render(<ProjectVideoCombineWidget {...props} />)

    await waitFor(() => expect(props.onChange).toHaveBeenLastCalledWith(projectData))
    expect(api.fetchApi).toHaveBeenCalledWith('/easy-media/project?project_name=demo')
  })

  it('shows an externally assigned project name before the project list is loaded', () => {
    const { props } = widgetProps({ value: { ...projectData, project_name: 'assigned-project' } })

    render(<ProjectVideoCombineWidget {...props} />)

    expect(screen.getByRole('combobox', { name: 'Select project' }).textContent).toContain('assigned-project')
  })

  it('treats a missing default project manifest as an empty project without an error toast', async () => {
    const defaultData = { ...projectData, project_name: 'default' }
    const { props, api, toast } = widgetProps({ value: defaultData })
    api.fetchApi.mockResolvedValue({
      ok: false,
      status: 404,
      json: async () => ({ error: 'H3 project manifest was not found' }),
    })

    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Refresh project' }))

    await waitFor(() => expect(api.fetchApi).toHaveBeenCalledWith(
      '/easy-media/project?project_name=default',
    ))
    await waitFor(() => expect(props.onChange).toHaveBeenCalledWith({
      project_name: 'default',
      width: 0,
      height: 0,
      frame_rate: 24,
      clips: [],
      auto_combine: true,
    }))
    expect(toast.add).not.toHaveBeenCalled()
  })

  it('still reports a missing manifest for a named project', async () => {
    const { props, api, toast } = widgetProps()
    api.fetchApi.mockResolvedValue({
      ok: false,
      status: 404,
      json: async () => ({ error: 'H3 project manifest was not found' }),
    })

    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Refresh project' }))

    await waitFor(() => expect(toast.add).toHaveBeenCalledWith(expect.objectContaining({
      severity: 'error',
      summary: 'Project refresh failed',
    })))
  })

  it('confirms and deletes the selected project through the ComfyUI API', async () => {
    const { props, api, toast, dialog } = widgetProps()
    const demo = [{ url: '/demo.mp4', duration: 2 }]
    props.node.properties.easyMediaDemoClips = demo
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({ project_name: 'demo', deleted: true }),
    })

    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Delete project' }))

    await waitFor(() => expect(dialog.confirm).toHaveBeenCalledWith({
      title: 'Delete project?',
      message: expect.stringContaining('demo'),
    }))
    await waitFor(() => expect(api.fetchApi).toHaveBeenCalledWith(
      '/easy-media/project?project_name=demo',
      { method: 'DELETE' },
    ))
    expect(props.onChange).toHaveBeenCalledWith({
      project_name: 'default',
      width: 0,
      height: 0,
      frame_rate: 24,
      clips: [],
      auto_combine: true,
    })
    expect(props.node.properties.easyMediaDemoClips).toEqual(demo)
    expect(toast.add).toHaveBeenCalledWith(expect.objectContaining({
      severity: 'success',
      summary: 'Project deleted',
    }))
  })

  it('does not call the delete API when confirmation is declined', async () => {
    const { props, api, dialog } = widgetProps()
    dialog.confirm.mockResolvedValue(false)

    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Delete project' }))

    await waitFor(() => expect(dialog.confirm).toHaveBeenCalledTimes(1))
    expect(api.fetchApi).not.toHaveBeenCalled()
  })

  it('explains that deleting default clears its files but keeps the folder', async () => {
    const defaultData = { ...projectData, project_name: 'default' }
    const { props, api, dialog } = widgetProps({ value: defaultData })
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({ project_name: 'default', deleted: true }),
    })

    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Delete project' }))

    await waitFor(() => expect(dialog.confirm).toHaveBeenCalledWith(expect.objectContaining({
      message: expect.stringContaining('default folder will be kept'),
    })))
    await waitFor(() => expect(api.fetchApi).toHaveBeenCalledWith(
      '/easy-media/project?project_name=default',
      { method: 'DELETE' },
    ))
  })

  it.each(['workflow-b', undefined])('ignores project events with workflow ID %s even for matching node IDs and project names', async (workflowId) => {
    const { props, api, events } = widgetProps()
    api.fetchApi.mockResolvedValue({ ok: true, json: async () => projectData })

    render(<ProjectVideoCombineWidget {...props} />)
    await act(async () => {
      const detail = { workflow_id: workflowId, project_name: 'demo', node_id: '8' }
      for (const phase of ['before', 'after_save']) {
        events.dispatchEvent(new CustomEvent('easy_multitrack_project_refresh', { detail: { ...detail, phase } }))
      }
      events.dispatchEvent(new CustomEvent('easy-media.project.selected', { detail }))
      events.dispatchEvent(new CustomEvent('execution_success', { detail }))
    })

    expect(api.fetchApi).not.toHaveBeenCalled()
    expect(props.onChange).not.toHaveBeenCalled()
  })

  it('only selects a project for the addressed node of the root workflow', async () => {
    const { props, api, events } = widgetProps()
    props.node.graph = { id: 'subgraph', rootGraph: { id: 'workflow-a' } }
    api.fetchApi.mockResolvedValue({ ok: true, json: async () => projectData })

    render(<ProjectVideoCombineWidget {...props} />)
    await act(async () => {
      for (const nodeId of [undefined, '9', '8']) {
        events.dispatchEvent(new CustomEvent('easy-media.project.selected', {
          detail: { workflow_id: 'workflow-a', node_id: nodeId, project_name: 'demo' },
        }))
      }
    })
    expect(api.fetchApi).toHaveBeenCalledTimes(1)
    expect(props.onChange).toHaveBeenCalledWith(projectData)
  })

  it('keeps the current preview during same-project refresh and updates its revision', async () => {
    const refreshedData: ProjectData = {
      ...projectData,
      clips: [{ ...projectData.clips[0], media_revision: '1000000002' }],
    }
    const { props, api, events } = widgetProps()
    api.fetchApi.mockResolvedValue({ ok: true, json: async () => refreshedData })

    const { container } = render(<ProjectVideoCombineWidget {...props} />)
    expect(container.querySelector('video')?.getAttribute('src')).toContain('v=1000000001')

    await act(async () => {
      events.dispatchEvent(new CustomEvent('execution_success', { detail: { workflow_id: 'workflow-a' } }))
    })

    expect(props.onChange).not.toHaveBeenCalledWith(expect.objectContaining({ clips: [] }))
    await waitFor(() => expect(props.onChange).toHaveBeenCalledWith(refreshedData))
  })

  it('switches to the project from a sampling refresh event', async () => {
    const refreshedData: ProjectData = {
      ...projectData,
      project_name: 'next-project',
      clips: [{ ...projectData.clips[0], media_revision: '1000000002' }],
    }
    const { props, api, events } = widgetProps()
    api.fetchApi.mockResolvedValue({ ok: true, json: async () => refreshedData })

    render(<ProjectVideoCombineWidget {...props} />)
    await act(async () => {
      events.dispatchEvent(new CustomEvent('easy_multitrack_project_refresh', {
        detail: { workflow_id: 'workflow-a', project_name: 'next-project', phase: 'before', segment_index: 0 },
      }))
    })

    expect(api.fetchApi).toHaveBeenCalledWith('/easy-media/project?project_name=next-project')
    expect(props.onChange).toHaveBeenCalledWith(expect.objectContaining({
      project_name: 'next-project',
      clips: [],
    }))
    await waitFor(() => expect(props.onChange).toHaveBeenCalledWith(refreshedData))
  })

  it('keeps refreshing the saved project when execution completes during the save refresh', async () => {
    const refreshedData: ProjectData = {
      ...projectData,
      project_name: 'saved-project',
      clips: [{
        ...projectData.clips[0],
        file_path: 'easy_media/projects/saved-project/video_0_2.mp4',
        file_name: 'video_0_2.mp4',
        media_revision: '1000000002',
      }],
    }
    const { props, api, events } = widgetProps()
    api.fetchApi.mockImplementation(async (url: string) => ({
      ok: true,
      json: async () => url.endsWith('saved-project') ? refreshedData : projectData,
    }))

    render(<ProjectVideoCombineWidget {...props} />)
    await act(async () => {
      events.dispatchEvent(new CustomEvent('easy_multitrack_project_refresh', {
        detail: { workflow_id: 'workflow-a', project_name: 'saved-project', phase: 'after_save', segment_index: 0 },
      }))
      events.dispatchEvent(new CustomEvent('execution_success', { detail: { workflow_id: 'workflow-a' } }))
    })

    expect(api.fetchApi).toHaveBeenCalledWith('/easy-media/project?project_name=saved-project')
    expect(api.fetchApi).not.toHaveBeenCalledWith('/easy-media/project?project_name=demo')
    expect(props.onChange).toHaveBeenLastCalledWith(refreshedData)
  })

  it('discards a delayed save refresh when the graph has switched workflows', async () => {
    const { props, api, events } = widgetProps()
    let finish!: (response: Response) => void
    api.fetchApi.mockReturnValue(new Promise<Response>((resolve) => { finish = resolve }))
    render(<ProjectVideoCombineWidget {...props} />)
    act(() => {
      events.dispatchEvent(new CustomEvent('easy_multitrack_project_refresh', {
        detail: { workflow_id: 'workflow-a', project_name: 'demo', phase: 'after_save' },
      }))
    })
    expect(api.fetchApi).toHaveBeenCalledTimes(1)

    props.node.graph.id = 'workflow-b'
    await act(async () => { finish(Response.json(projectData)) })
    expect(props.onChange).not.toHaveBeenCalled()
  })

  it('does not queue manual combine while ComfyUI has queued work', async () => {
    const { props, api, toast } = widgetProps()
    api.getQueue.mockResolvedValue({ Running: [{ id: 'running' }], Pending: [] })

    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Combine' }))

    await waitFor(() => expect(toast.add).toHaveBeenCalledWith(expect.objectContaining({
      severity: 'error',
      summary: 'Project combine failed',
    })))
    expect(api.queuePrompt).not.toHaveBeenCalled()
  })

  it('queues only the combine node and downstream save nodes', async () => {
    const { props, api, graphToPrompt } = widgetProps()
    props.node.properties.easyMediaDemoClips = [{ url: '/private-demo.mp4', duration: 3 }]

    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Combine' }))

    await waitFor(() => expect(api.queuePrompt).toHaveBeenCalledTimes(1))
    expect(props.app.queuePrompt).toHaveBeenCalledWith(0, 1, ['10'])
    expect(graphToPrompt).toHaveBeenCalledTimes(1)
    const queued = api.queuePrompt.mock.calls[0][1]
    expect(Object.keys(queued.output)).toEqual(['8', '10'])
    const request = JSON.parse(queued.output['8'].inputs.project_data)
    expect(request).toEqual({ ...projectData, manual_request_id: expect.any(String) })
    fireEvent.click(screen.getByRole('button', { name: 'Combine' }))
    await waitFor(() => expect(api.queuePrompt).toHaveBeenCalledTimes(2))
    expect(JSON.parse(api.queuePrompt.mock.calls[1][1].output['8'].inputs.project_data).manual_request_id)
      .not.toBe(request.manual_request_id)
    expect(queued.output['10'].inputs).toEqual({ video: ['8', 0], filename_prefix: ['8', 1] })
  })

  it('queues downstream nodes after a reloaded graph restores links as a Map', async () => {
    const { props, api } = widgetProps()
    const reloadedNode = {
      ...props.node,
      graph: {
        links: new Map([
          [7, { origin_id: 3, target_id: 8 }],
          [9, { origin_id: 8, target_id: 10 }],
        ]),
      },
    }

    render(<ProjectVideoCombineWidget {...props} node={reloadedNode} />)
    fireEvent.click(screen.getByRole('button', { name: 'Combine' }))

    await waitFor(() => expect(api.queuePrompt).toHaveBeenCalledTimes(1))
    expect(Object.keys(api.queuePrompt.mock.calls[0][1].output)).toEqual(['8', '10'])
  })

  it('removes stale external input links omitted from the API prompt after reload', async () => {
    const { props, api, graphToPrompt } = widgetProps()
    const reloadedNode = {
      ...props.node,
      graph: {
        links: new Map([
          [7, { origin_id: 3, target_id: 8 }],
          [9, { origin_id: 8, target_id: 10 }],
          [11, { origin_id: 11, target_id: 10 }],
        ]),
        _nodes: [{ id: 3 }, { id: 8 }, { id: 10 }, { id: 11 }],
      },
    }
    graphToPrompt.mockResolvedValue({
      workflow: { nodes: [{ id: 3 }, { id: 8 }, { id: 10 }, { id: 11 }] },
      output: {
        '8': {
          inputs: { project_name: ['3', 0], project_data: JSON.stringify(projectData) },
          class_type: 'easy multitrackProjectVideoCombine',
        },
        '10': {
          inputs: {
            input_mode: {
              input_mode: 'video',
              video: ['8', 0],
              audio: ['11', 0],
            },
            filename_prefix: ['8', 1],
          },
          class_type: 'easy saveVideo',
        },
      },
    })

    render(<ProjectVideoCombineWidget {...props} node={reloadedNode} />)
    fireEvent.click(screen.getByRole('button', { name: 'Combine' }))

    await waitFor(() => expect(api.queuePrompt).toHaveBeenCalledTimes(1))
    expect(api.queuePrompt.mock.calls[0][1].output['10'].inputs).toEqual({
      input_mode: { input_mode: 'video', video: ['8', 0] },
      filename_prefix: ['8', 1],
    })
  })

  it('serializes the auto combine checkbox through project data', () => {
    const { props } = widgetProps()
    render(<ProjectVideoCombineWidget {...props} />)

    fireEvent.click(screen.getByRole('checkbox', { name: 'Auto combine' }))

    expect(props.onChange).toHaveBeenCalledWith({ ...projectData, auto_combine: false })
  })

  it('exposes project playback to the shared sync play action', async () => {
    const { props } = widgetProps()
    render(<ProjectVideoCombineWidget {...props} />)

    await act(async () => {
      await (props.node as typeof props.node & { __easyMediaSyncPlay?: (startAt: number) => void })
        .__easyMediaSyncPlay?.(performance.now())
    })

    expect(screen.getByRole('button', { name: 'Pause' })).not.toBeNull()
    expect(HTMLMediaElement.prototype.play).toHaveBeenCalled()
  })

  it('toggles preview audio without changing project data', () => {
    const { props } = widgetProps()
    const { container } = render(<ProjectVideoCombineWidget {...props} />)
    const video = container.querySelector('video') as HTMLVideoElement

    expect(video.muted).toBe(false)
    fireEvent.click(screen.getByRole('button', { name: 'Mute preview audio' }))

    expect(video.muted).toBe(true)
    expect(screen.getByRole('button', { name: 'Unmute preview audio' })).not.toBeNull()
    expect(props.onChange).not.toHaveBeenCalled()
  })

  it('accepts the shared sync play mute decision', async () => {
    const { props } = widgetProps()
    const { container } = render(<ProjectVideoCombineWidget {...props} />)

    await act(async () => {
      await (props.node as typeof props.node & {
        __easyMediaSyncPlay?: (startAt: number, muted?: boolean) => void
      }).__easyMediaSyncPlay?.(performance.now(), true)
    })

    expect((container.querySelector('video') as HTMLVideoElement).muted).toBe(true)
    expect(screen.getByRole('button', { name: 'Unmute preview audio' })).not.toBeNull()
  })

  it('seeks the preview video when the playhead moves within the same clip', () => {
    const { props } = widgetProps()
    const { container } = render(<ProjectVideoCombineWidget {...props} />)
    const video = container.querySelector('video') as HTMLVideoElement
    const ruler = container.querySelector('.cursor-col-resize') as HTMLDivElement
    vi.spyOn(ruler, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      width: 480,
      right: 480,
      top: 0,
      bottom: 24,
      height: 24,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    })

    fireEvent.mouseDown(ruler, { clientX: 230 })

    expect(video.currentTime).toBeGreaterThan(2)
    fireEvent.mouseUp(window)
  })

  it('keeps the preloaded next video element mounted when crossing a clip boundary', () => {
    const secondClip = {
      ...projectData.clips[0],
      id: 'segment-1',
      index: 1,
      file_path: 'easy_media/projects/demo/video_1_1.mp4',
      file_name: 'video_1_1.mp4',
      media_revision: '1000000002',
      source_start_frame: 24,
    }
    const { props } = widgetProps({
      value: { ...projectData, clips: [projectData.clips[0], secondClip] },
    })
    const { container } = render(<ProjectVideoCombineWidget {...props} />)
    const videosBefore = [...container.querySelectorAll('video')]
    const preloadedSecondVideo = videosBefore[1]
    expect(preloadedSecondVideo.currentTime).toBeCloseTo(1)

    fireEvent.click(screen.getByRole('button', { name: 'Select up to two videos for segment 2' }))

    const videosAfter = [...container.querySelectorAll('video')]
    expect(videosAfter[0]).toBe(preloadedSecondVideo)
    expect(videosAfter[0].getAttribute('aria-hidden')).toBe('false')
  })

  it('loops playback back to frame zero after reaching the project end', () => {
    let animationFrame: FrameRequestCallback | undefined
    vi.stubGlobal('requestAnimationFrame', vi.fn((callback: FrameRequestCallback) => {
      animationFrame = callback
      return 1
    }))
    vi.stubGlobal('cancelAnimationFrame', vi.fn())
    const { props } = widgetProps()
    const { container } = render(<ProjectVideoCombineWidget {...props} />)

    fireEvent.click(screen.getByRole('button', { name: 'Play' }))
    const clockStart = performance.now()
    act(() => animationFrame?.(clockStart + 2000))
    expect(container.querySelector('.text-gradient')?.textContent).not.toBe('00:00:00')

    act(() => animationFrame?.(clockStart + 6000))

    expect(container.querySelector('.text-gradient')?.textContent).toBe('00:00:00')
    expect(screen.getByRole('button', { name: 'Pause' })).not.toBeNull()
  })

  it('stops preview playback when the browser page becomes hidden', () => {
    const { props } = widgetProps()
    render(<ProjectVideoCombineWidget {...props} />)

    fireEvent.click(screen.getByRole('button', { name: 'Play' }))
    expect(screen.getByRole('button', { name: 'Pause' })).not.toBeNull()

    Object.defineProperty(document, 'visibilityState', {
      configurable: true,
      value: 'hidden',
    })
    fireEvent(document, new Event('visibilitychange'))

    expect(HTMLMediaElement.prototype.pause).toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Play' })).not.toBeNull()
  })

  it('stops only this project preview when the active ComfyUI workflow tab changes', () => {
    let workflowSubscriber: ((mutation: unknown, state: {
      activeWorkflow: { key: string }
    }) => void) | undefined
    const { props, workflow } = widgetProps()
    workflow.$subscribe.mockImplementation((subscriber) => {
      workflowSubscriber = subscriber
      return vi.fn()
    })
    render(<ProjectVideoCombineWidget {...props} />)

    fireEvent.click(screen.getByRole('button', { name: 'Play' }))
    expect(screen.getByRole('button', { name: 'Pause' })).not.toBeNull()

    act(() => {
      workflow.activeWorkflow = { key: 'workflow-b' }
      workflowSubscriber?.({}, { activeWorkflow: workflow.activeWorkflow })
    })

    expect(HTMLMediaElement.prototype.pause).toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Play' })).not.toBeNull()
  })

  it('uses one-based labels and shows the continuity mode', () => {
    const { props } = widgetProps()

    render(<ProjectVideoCombineWidget {...props} />)

    expect(screen.getByText('Segment 1')).not.toBeNull()
    expect(screen.getByText('Shot')).not.toBeNull()
    expect(screen.queryByRole('combobox', { name: 'Select a file for segment 1' })).toBeNull()
  })

  it('keeps timeline content mounted while hiding and showing the track area', () => {
    const { props } = widgetProps()
    render(<ProjectVideoCombineWidget {...props} />)
    const segmentLabel = screen.getByText('Segment 1')

    fireEvent.click(screen.getByRole('button', { name: 'Hide timeline' }))

    expect(segmentLabel.isConnected).toBe(true)
    expect(screen.getByText('Segment 1')).toBe(segmentLabel)

    fireEvent.click(screen.getByRole('button', { name: 'Show timeline' }))

    expect(screen.getByText('Segment 1')).toBe(segmentLabel)
  })

  it('allows selecting two videos for comparison and promotes the remaining video for output', () => {
    const alternatePath = 'easy_media/projects/demo/video_0_2.mp4'
    const data: ProjectData = {
      ...projectData,
      clips: [{
        ...projectData.clips[0],
        video_files: [
          {
            file_path: projectData.clips[0].file_path,
            file_name: projectData.clips[0].file_name,
            media_revision: projectData.clips[0].media_revision,
            source_frame_count: 120,
          },
          {
            file_path: alternatePath,
            file_name: 'video_0_2.mp4',
            media_revision: '1000000002',
            source_frame_count: 196,
            continuity_mode: 'context_swap',
          },
          {
            file_path: 'easy_media/projects/demo/video_0_3.mp4',
            file_name: 'video_0_3.mp4',
            media_revision: '1000000003',
            source_frame_count: 72,
          },
        ],
      }],
    }
    const { props, api } = widgetProps({ value: data })
    api.fetchApi.mockResolvedValue({ ok: true, json: vi.fn().mockResolvedValue(data) })

    const { container } = render(<ProjectVideoCombineWidget {...props} />)
    const fileSelect = screen.getByRole('button', { name: 'Select up to two videos for segment 1' })
    expect(fileSelect.className).toContain('justify-center')
    expect(fileSelect.firstElementChild?.className).toContain('flex-col')
    fireEvent.click(fileSelect)
    const original = screen.getByRole('checkbox', { name: 'video_0_1.mp4' })
    const alternate = screen.getByRole('checkbox', { name: 'video_0_2.mp4' })
    expect(original.getAttribute('aria-checked')).toBe('true')
    expect(alternate.getAttribute('aria-checked')).toBe('false')

    fireEvent.click(alternate)

    expect(container.querySelectorAll('video')).toHaveLength(2)
    expect(screen.getByRole('button', { name: 'A/B' })).not.toBeNull()
    expect((screen.getByRole('checkbox', { name: 'video_0_3.mp4' }) as HTMLButtonElement).disabled).toBe(true)
    expect(screen.queryByRole('button', { name: 'Select source' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Select output' })).toBeNull()
    expect(props.onChange).not.toHaveBeenCalled()
    expect((screen.getByRole('button', { name: 'Delete video_0_3.mp4' }) as HTMLButtonElement).disabled).toBe(false)

    fireEvent.click(original)

    expect(props.onChange).toHaveBeenCalledWith({
      ...data,
      clips: [expect.objectContaining({
        file_path: alternatePath,
        file_name: 'video_0_2.mp4',
        media_revision: '1000000002',
        source_end_frame: 196,
        source_frame_count: 196,
        continuity_mode: 'context_swap',
      })],
    })
  })

  it('shows the continuity mode saved with the selected generation', () => {
    const alternate = {
      file_path: 'easy_media/projects/demo/video_0_2.mp4',
      file_name: 'video_0_2.mp4',
      source_frame_count: 96,
      continuity_mode: 'context_swap' as const,
    }
    const initial = {
      ...projectData,
      clips: [{
        ...projectData.clips[0],
        video_files: [projectData.clips[0], alternate],
      }],
    }
    const { props, api } = widgetProps({ value: initial })
    api.fetchApi.mockResolvedValue({ ok: true, json: vi.fn().mockResolvedValue(initial) })

    function Widget() {
      const [value, setValue] = useState<ProjectData>(initial)
      return <ProjectVideoCombineWidget {...props} value={value} onChange={setValue} />
    }

    render(<Widget />)
    const fileSelect = screen.getByRole('button', { name: 'Select up to two videos for segment 1' })
    fireEvent.click(fileSelect)
    const original = screen.getByRole('checkbox', { name: projectData.clips[0].file_name })
    fireEvent.click(screen.getByRole('checkbox', { name: alternate.file_name }))
    fireEvent.click(original)

    expect(screen.getByText('Drift Context')).not.toBeNull()
  })

  it('persists the primary video selection for the next segment context', async () => {
    const alternate = {
      file_path: 'easy_media/projects/demo/video_0_2.mp4',
      file_name: 'video_0_2.mp4',
      source_frame_count: 96,
    }
    const initial = {
      ...projectData,
      clips: [{
        ...projectData.clips[0],
        video_files: [projectData.clips[0], alternate],
      }],
    }
    const { props, api } = widgetProps({ value: initial })
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: vi.fn().mockResolvedValue(initial),
    })

    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Select up to two videos for segment 1' }))
    fireEvent.click(screen.getByRole('checkbox', { name: alternate.file_name }))
    fireEvent.click(screen.getByRole('checkbox', { name: projectData.clips[0].file_name }))

    await waitFor(() => expect(api.fetchApi).toHaveBeenCalledWith(
      '/easy-media/project/video',
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          project_name: 'demo',
          segment_index: 0,
          file_path: alternate.file_path,
        }),
      },
    ))
  })

  it('cancels deletion without changing selection or bubbling the delete click', async () => {
    const { props, api, dialog } = widgetProps()
    dialog.confirm.mockResolvedValue(false)
    const bubbled = vi.fn()
    render(<div onClick={bubbled}><ProjectVideoCombineWidget {...props} /></div>)
    fireEvent.click(screen.getByRole('button', { name: 'Select up to two videos for segment 1' }))
    bubbled.mockClear()

    const deleteButton = screen.getByRole('button', { name: 'Delete video_0_1.mp4' })
    fireEvent.pointerDown(deleteButton)
    fireEvent.click(deleteButton)

    await waitFor(() => expect(dialog.confirm).toHaveBeenCalledWith({
      title: 'Delete generated clip?',
      message: expect.stringContaining('video_0_1.mp4'),
    }))
    expect(bubbled).not.toHaveBeenCalled()
    expect(api.fetchApi).not.toHaveBeenCalled()
    expect(props.onChange).not.toHaveBeenCalled()
    expect(screen.getByRole('checkbox', { name: 'video_0_1.mp4' }).getAttribute('aria-checked')).toBe('true')
  })

  it('deletes the selected version and keeps the remaining comparison video and trim', async () => {
    const alternate = {
      file_path: 'easy_media/projects/demo/video_0_2.mp4',
      file_name: 'video_0_2.mp4',
      source_frame_count: 96,
    }
    const clip = { ...projectData.clips[0], source_start_frame: 12, video_files: [projectData.clips[0], alternate] }
    const { props, api } = widgetProps({ value: { ...projectData, clips: [clip], auto_combine: false } })
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({ ...projectData, updated_at: 123, clips: [{ ...clip, ...alternate, video_files: [alternate] }] }),
    })
    const { rerender, container } = render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Select up to two videos for segment 1' }))
    fireEvent.click(screen.getByRole('checkbox', { name: 'video_0_2.mp4' }))
    expect(container.querySelectorAll('video')).toHaveLength(2)
    fireEvent.click(screen.getByRole('button', { name: 'Delete video_0_1.mp4' }))

    await waitFor(() => expect(props.onChange).toHaveBeenCalledWith(expect.objectContaining({
      auto_combine: false,
      updated_at: 123,
      clips: [expect.objectContaining({ ...alternate, source_start_frame: 0, source_end_frame: 96, video_files: [alternate] })],
    })))
    expect(api.fetchApi).toHaveBeenCalledWith('/easy-media/project/video', {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_name: 'demo', segment_index: 0, file_path: clip.file_path }),
    })
    const nextData = vi.mocked(props.onChange).mock.calls.at(-1)![0]
    rerender(<ProjectVideoCombineWidget {...props} value={nextData} />)
    expect(screen.queryByRole('checkbox', { name: 'video_0_1.mp4' })).toBeNull()
    expect(container.querySelectorAll('video')).toHaveLength(1)
  })

  it('removes the last generated clip after confirmation', async () => {
    const { props, api } = widgetProps()
    api.fetchApi.mockResolvedValue({ ok: true, json: async () => ({ ...projectData, clips: [], updated_at: 123 }) })
    const { rerender } = render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Select up to two videos for segment 1' }))
    fireEvent.click(screen.getByRole('button', { name: 'Delete video_0_1.mp4' }))

    await waitFor(() => expect(props.onChange).toHaveBeenCalledWith({ ...projectData, clips: [], updated_at: 123 }))
    rerender(<ProjectVideoCombineWidget {...props} value={{ ...projectData, clips: [], updated_at: 123 }} />)
    expect(screen.queryByText('Segment 1')).toBeNull()
  })

  it.each([0, 1])('returns to normal preview after deleting comparison video %s', async (deletedIndex) => {
    const files = [projectData.clips[0], {
      file_path: 'easy_media/projects/demo/video_0_2.mp4',
      file_name: 'video_0_2.mp4',
      source_frame_count: 96,
    }]
    const initial = { ...projectData, clips: [{ ...projectData.clips[0], video_files: files }] }
    const remaining = files[1 - deletedIndex]
    const { props, api } = widgetProps({ value: initial })
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({ ...initial, clips: [{ ...initial.clips[0], ...remaining, video_files: [remaining] }] }),
    })
    function Widget() {
      const [value, setValue] = useState<ProjectData>(initial)
      return <ProjectVideoCombineWidget {...props} value={value} onChange={(next) => {
        props.onChange(next)
        setValue(next)
      }} />
    }
    const { container } = render(<Widget />)
    fireEvent.click(screen.getByRole('button', { name: 'Select up to two videos for segment 1' }))
    fireEvent.click(screen.getByRole('checkbox', { name: files[1].file_name }))
    const controls = container.querySelector('[data-compare-video-playback]') as HTMLElement
    const comparisonVideos = [...container.querySelectorAll('video')]
    fireEvent.click(within(controls).getByRole('button', { name: 'Play' }))
    fireEvent.click(screen.getByRole('button', { name: `Delete ${files[deletedIndex].file_name}` }))

    await waitFor(() => expect(props.onChange).toHaveBeenCalled())
    await waitFor(() => expect(container.querySelector('[data-compare-video-playback]')).toBeNull())
    expect(screen.queryByRole('button', { name: 'A/B' })).toBeNull()
    expect(container.querySelectorAll('video')).toHaveLength(1)
    const preview = container.querySelector('video')!
    expect(preview.src).toContain(remaining.file_name)
    expect(preview.getAttribute('aria-hidden')).toBe('false')
    for (const video of comparisonVideos) {
      expect(vi.mocked(HTMLMediaElement.prototype.pause).mock.contexts).toContain(video)
    }
    fireEvent.click(screen.getByRole('button', { name: 'Play' }))
    expect(vi.mocked(HTMLMediaElement.prototype.play).mock.contexts).toContain(preview)
    expect(screen.getByRole('button', { name: 'Pause' })).not.toBeNull()
  })

  it('keeps project data unchanged and reports a deletion failure', async () => {
    const { props, api, toast } = widgetProps()
    api.fetchApi.mockResolvedValue({ ok: false, json: async () => ({ error: 'Could not save project' }) })
    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Select up to two videos for segment 1' }))
    fireEvent.click(screen.getByRole('button', { name: 'Delete video_0_1.mp4' }))

    await waitFor(() => expect(toast.add).toHaveBeenCalledWith(expect.objectContaining({
      severity: 'error', summary: 'Clip deletion failed', detail: 'Could not save project',
    })))
    expect(props.onChange).not.toHaveBeenCalled()
    expect((screen.getByRole('button', { name: 'Delete video_0_1.mp4' }) as HTMLButtonElement).disabled).toBe(false)
  })

  it.each([404, 405])('explains that the backend must be restarted for a plain-text HTTP %s response', async (status) => {
    const { props, api, toast } = widgetProps()
    api.fetchApi.mockResolvedValue(new Response(`${status}: Not Found`, { status }))
    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Select up to two videos for segment 1' }))
    fireEvent.click(screen.getByRole('button', { name: 'Delete video_0_1.mp4' }))

    await waitFor(() => expect(toast.add).toHaveBeenCalledWith(expect.objectContaining({
      severity: 'error', detail: expect.stringContaining('Restart ComfyUI'),
    })))
    expect(props.onChange).not.toHaveBeenCalled()
    expect(api.fetchApi).toHaveBeenCalledTimes(1)
  })

  it.each([
    { body: '<html>Bad Gateway</html>', status: 502 },
    { body: '<html>Fallback page</html>', status: 200 },
    { body: '{"error":"Unexpected payload"}', status: 200 },
    { body: '{"project_name":"other","clips":[]}', status: 200 },
  ])('preserves project state for an invalid deletion response: $status $body', async ({ body, status }) => {
    const { props, api, toast } = widgetProps()
    api.fetchApi.mockResolvedValue(new Response(body, { status }))
    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Select up to two videos for segment 1' }))
    fireEvent.click(screen.getByRole('button', { name: 'Delete video_0_1.mp4' }))

    await waitFor(() => expect(toast.add).toHaveBeenCalledWith(expect.objectContaining({
      severity: 'error', detail: expect.stringContaining(`invalid project response (HTTP ${status})`),
    })))
    expect(props.onChange).not.toHaveBeenCalled()
  })

  it('preserves a JSON 404 error from the registered deletion endpoint', async () => {
    const { props, api, toast } = widgetProps()
    api.fetchApi.mockResolvedValue(new Response(JSON.stringify({ error: 'Project manifest was not found' }), { status: 404 }))
    render(<ProjectVideoCombineWidget {...props} />)
    fireEvent.click(screen.getByRole('button', { name: 'Select up to two videos for segment 1' }))
    fireEvent.click(screen.getByRole('button', { name: 'Delete video_0_1.mp4' }))

    await waitFor(() => expect(toast.add).toHaveBeenCalledWith(expect.objectContaining({
      severity: 'error', detail: 'Project manifest was not found',
    })))
    expect(props.onChange).not.toHaveBeenCalled()
  })

  it('preserves upstream model_loader subgraph when queueing manual combine without generation nodes', async () => {
    const { props, api, graphToPrompt } = widgetProps()
    const nodeWithLoader = {
      ...props.node,
      graph: {
        links: new Map([
          [7, { origin_id: 3, target_id: 8 }],
          [8, { origin_id: 5, target_id: 8 }],
          [9, { origin_id: 8, target_id: 10 }],
          [12, { origin_id: 4, target_id: 5 }],
        ]),
        _nodes: [{ id: 3 }, { id: 4 }, { id: 5 }, { id: 8 }, { id: 10 }],
      },
    }
    graphToPrompt.mockResolvedValue({
      workflow: { nodes: [{ id: 3 }, { id: 4 }, { id: 5 }, { id: 8 }, { id: 10 }] },
      output: {
        '3': { inputs: {}, class_type: 'easy multitrackProject' },
        '4': { inputs: { vae_name: 'h3.safetensors' }, class_type: 'VAELoader' },
        '5': { inputs: { vae: ['4', 0] }, class_type: 'easy modelLoaderPack' },
        '8': {
          inputs: {
            project_name: ['3', 0],
            project_data: JSON.stringify(projectData),
            model_loader: ['5', 0],
          },
          class_type: 'easy multitrackProjectVideoCombine',
        },
        '10': {
          inputs: {
            input_mode: { input_mode: 'video', video: ['8', 0] },
            filename_prefix: ['8', 1],
          },
          class_type: 'easy saveVideo',
        },
      },
    })

    render(<ProjectVideoCombineWidget {...props} node={nodeWithLoader} />)
    fireEvent.click(screen.getByRole('button', { name: 'Combine' }))

    await waitFor(() => expect(api.queuePrompt).toHaveBeenCalledTimes(1))
    const queuedOutput = api.queuePrompt.mock.calls[0][1].output
    expect(Object.keys(queuedOutput).sort()).toEqual(['10', '4', '5', '8'])
    expect(queuedOutput['8'].inputs.model_loader).toEqual(['5', 0])
    expect(queuedOutput['8'].inputs.project_name).toBe('demo')
  })

  it('displays Joint suffix on clip labels when joint_decode is enabled', () => {
    const { props } = widgetProps()
    const jointData = {
      ...projectData,
      clips: [
        { ...projectData.clips[0], index: 0, id: 'segment-0', joint_decode: true },
        { ...projectData.clips[0], index: 1, id: 'segment-1', joint_decode: false },
      ],
    }
    render(<ProjectVideoCombineWidget {...props} value={jointData} />)
    expect(screen.getByText('Segment 1 (Joint)')).not.toBeNull()
    expect(screen.getByText('Segment 2')).not.toBeNull()
  })
})
