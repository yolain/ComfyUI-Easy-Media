import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { PreviewArea } from '@/components/widgets/multitrack/PreviewArea'
import type { SelectedMultiTrackSegment } from '@/lib/multitrack-utils'
import { loadBrowserVideoMetadata } from '@/lib/video-utils'
import type { TrackData } from '@/types/multitrack'

vi.mock('@/lib/video-utils', () => ({
  loadBrowserVideoMetadata: vi.fn(() => new Promise(() => {})),
}))

vi.mock('@/components/widgets/mediaSelector/MediaSelector', () => ({
  MediaSelector: ({ mediaType, onChange, value, defaultTab, allowMultipleSelection }: {
    mediaType?: string
    value: string
    defaultTab?: string
    allowMultipleSelection?: boolean
    onChange: (value: string, source?: 'input' | 'output' | 'local') => void
  }) => (
    <button
      type="button"
      data-value={value}
      data-tab={defaultTab}
      data-multiple={String(allowMultipleSelection === true)}
      onClick={() => mediaType === 'mod' ? onChange('people/subject.safetensors') : onChange('picked.png', 'input')}
    >
      {mediaType === 'mod' ? 'mock select mod' : 'mock select image'}
    </button>
  ),
}))

function trackData(): { data: TrackData; selectedSegment: SelectedMultiTrackSegment } {
  const videoSegment = {
    id: 'selected-video',
    start_frame: 0,
    end_frame: 2,
    color: 'var(--primary)',
    content: {
      media_type: 'video' as const,
      source_type: 'input' as const,
      file_path: 'clips/shot.mp4',
      file_name: 'shot.mp4',
      duration: 2,
    },
  }
  const data: TrackData = {
    muted: false,
    frame_rate: 24,
    total_length: 5,
    tracks: [
      {
        id: 'video-track',
        name: 'Video 1',
        type: 'video',
        color: 'var(--primary)',
        muted: false,
        locked: false,
        segments: [videoSegment],
      },
    ],
  }
  return {
    data,
    selectedSegment: {
      trackId: 'video-track',
      trackType: 'video',
      segment: videoSegment,
    },
  }
}

function addActiveTaskTrack(data: TrackData): void {
  data.tracks.unshift({
    id: 'task-track',
    name: 'Task 1',
    type: 'task',
    color: 'var(--primary)',
    muted: false,
    locked: false,
    segments: [
      {
        id: 'task-before',
        start_frame: 0,
        end_frame: 24,
        color: 'var(--primary)',
        content: { media_type: 'none', images: [] },
      },
      {
        id: 'active-task',
        start_frame: 24,
        end_frame: 48,
        color: 'var(--primary)',
        content: {
          media_type: 'none',
          images: [
            {
              id: 'first',
              source_type: 'input',
              file_path: 'tasks/first.png',
              file_name: 'first.png',
              panorama_view: {
                version: 1,
                projection: 'equirectangular',
                yaw: 30,
                pitch: -10,
                hfov: 75,
                aspect_ratio: 16 / 9,
              },
            },
            { id: 'second', source_type: 'url', url: 'https://example.com/second.png', file_name: 'second.png' },
          ],
        },
      },
    ],
  })
}

describe('PreviewArea', () => {
  it('lets unlocked MiniMax clip FPS follow output or override it down to 1', () => {
    const { data, selectedSegment } = trackData()
    const onSelectedSegmentContentChange = vi.fn()
    const props = {
      selectedSegment, currentTime: 0, isPlaying: false,
      node: { widgets: [{ name: 'format', value: 'MiniMax' }] },
      onGlobalSettingsChange: vi.fn(), onSelectedSegmentContentChange,
      onSelectedSegmentDurationChange: vi.fn(),
    }
    const { rerender } = render(<PreviewArea {...props} data={data} />)
    fireEvent.click(screen.getByRole('button', { name: 'fps settings' }))
    expect(screen.getByRole('slider', { name: 'Output FPS' })).toBeTruthy()
    const reference = screen.getByRole('spinbutton', { name: 'Clip FPS' }) as HTMLInputElement
    expect(reference.value).toBe('24')
    const interval = screen.getByRole('spinbutton', { name: 'Select every Nth frame' }) as HTMLInputElement
    expect(interval.value).toBe('1')
    fireEvent.blur(reference)
    expect(onSelectedSegmentContentChange).not.toHaveBeenCalled()
    rerender(<PreviewArea {...props} data={{ ...data, frame_rate: 30 }} />)
    expect(reference.value).toBe('30')
    fireEvent.change(reference, { target: { value: '1' } })
    fireEvent.blur(reference)
    expect(onSelectedSegmentContentChange).toHaveBeenLastCalledWith({ reference_fps: 1 })
    fireEvent.change(interval, { target: { value: '3' } })
    fireEvent.blur(interval)
    expect(onSelectedSegmentContentChange).toHaveBeenLastCalledWith({ reference_interval: 3 })
    const segment = { ...selectedSegment.segment, content: { ...selectedSegment.segment.content, reference_fps: 1 } }
    const overrideProps = { ...props, selectedSegment: { ...selectedSegment, segment } }
    const track = { ...data.tracks[0], segments: [segment] }
    rerender(<PreviewArea {...overrideProps} data={{ ...data, frame_rate: 25, tracks: [track] }} />)
    expect(reference.value).toBe('1')
    fireEvent.click(screen.getByRole('button', { name: 'Follow output FPS' }))
    expect(onSelectedSegmentContentChange).toHaveBeenLastCalledWith({ reference_fps: undefined })
    rerender(<PreviewArea {...overrideProps} data={{ ...data, tracks: [{ ...track, audio_locked: true }] }} />)
    expect(screen.queryByRole('spinbutton', { name: 'Clip FPS' })).toBeNull()
    expect(screen.queryByRole('spinbutton', { name: 'Select every Nth frame' })).toBeNull()
  })

  it('routes floating audio lock changes to the selected track', () => {
    const { data, selectedSegment } = trackData()
    data.tracks[0].audio_locked = true
    const onTrackAudioSettingsChange = vi.fn()
    const onSelectedSegmentContentChange = vi.fn()
    render(<PreviewArea data={data} selectedSegment={selectedSegment} currentTime={0} isPlaying={false} node={{ widgets: [] }}
      onGlobalSettingsChange={vi.fn()} onSelectedSegmentContentChange={onSelectedSegmentContentChange}
      onSelectedSegmentDurationChange={vi.fn()} onTrackAudioSettingsChange={onTrackAudioSettingsChange} />)
    fireEvent.click(screen.getByRole('button', { name: 'Audio settings' }))
    expect(screen.getByRole('switch', { name: 'Lock audio' }).getAttribute('aria-checked')).toBe('true')
    fireEvent.click(screen.getByRole('switch', { name: 'Lock audio' }))
    expect(onTrackAudioSettingsChange).toHaveBeenLastCalledWith('video-track', { audio_locked: false })
    expect(onSelectedSegmentContentChange).not.toHaveBeenCalled()
  })

  beforeEach(() => {
    vi.stubGlobal('PointerEvent', MouseEvent)
    vi.useFakeTimers()
    vi.stubGlobal('fetch', vi.fn(() => new Promise(() => {})))
    vi.stubGlobal('ResizeObserver', class {
      observe() {}
      unobserve() {}
      disconnect() {}
    })
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined)
    vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => undefined)
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.useRealTimers()
  })

  it('shows track guidance in the preview when the timeline has no segments', () => {
    const { data } = trackData()
    data.tracks[0].segments = []

    render(
      <PreviewArea
        data={data}
        currentTime={0}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.getByTestId('multitrack-empty-preview')).not.toBeNull()
    expect(screen.getByText('Add a task segment or video clip to the tracks below.')).not.toBeNull()
    expect(screen.getByText('Task track')).not.toBeNull()
    expect(screen.getByText('Video track')).not.toBeNull()
    expect(screen.getByText('Audio track')).not.toBeNull()
    expect(screen.getByText('Subtitle track')).not.toBeNull()
    expect(screen.getByText('Task track').closest('dt')?.querySelector('svg')).not.toBeNull()
    expect(screen.getByText('Video track').closest('dt')?.querySelector('svg')).not.toBeNull()
    expect(screen.getByText('Audio track').closest('dt')?.querySelector('svg')).not.toBeNull()
    expect(screen.getByText('Subtitle track').closest('dt')?.querySelector('svg')).not.toBeNull()
    expect(screen.getByText('Task markers')).not.toBeNull()
    expect(screen.getByText('Markers can group multiple segments into one loop task.')).not.toBeNull()
    expect(screen.getByText('Task track overview')).not.toBeNull()
    expect(screen.getByText("Expand the task track to view each segment's prompt and reference images.")).not.toBeNull()
    expect(screen.getByText('Task markers').closest('div')?.querySelector('svg')).not.toBeNull()
    expect(screen.getByText('Task track overview').closest('div')?.querySelector('svg')).not.toBeNull()
    expect(screen.getByTestId('multitrack-video-stage').closest('.hidden')).not.toBeNull()
  })

  it('shows the final video frame when the playhead is at the timeline end', () => {
    const { data } = trackData()
    data.total_length = data.tracks[0].segments[0].end_frame

    render(
      <PreviewArea
        data={data}
        currentTime={data.total_length}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const video = screen.getByTestId('multitrack-video-preview') as HTMLVideoElement
    expect(video.currentTime).toBeCloseTo(1 / data.frame_rate)
    expect(screen.queryByTestId('multitrack-black-frame')).toBeNull()
  })

  it('keeps task preview content visible at the timeline end', () => {
    const { data } = trackData()
    addActiveTaskTrack(data)
    data.total_length = 48

    render(
      <PreviewArea
        data={data}
        currentTime={data.total_length}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.getAllByRole('img').map((image) => image.getAttribute('alt'))).toEqual(['first.png', 'second.png'])
    expect(screen.getByTestId('task-prompt-overlay')).not.toBeNull()
  })

  it('does not bubble preview clicks to the widget clear-selection handler when a segment is selected', () => {
    const onParentClick = vi.fn()
    const { data, selectedSegment } = trackData()

    render(
      <div onClick={onParentClick}>
        <PreviewArea
          data={data}
          currentTime={3}
          selectedSegment={selectedSegment}
          isPlaying={false}
          node={{ widgets: [] }}
          onGlobalSettingsChange={vi.fn()}
          onSelectedSegmentContentChange={vi.fn()}
          onSelectedSegmentDurationChange={vi.fn()}
        />
      </div>,
    )

    fireEvent.click(screen.getByTestId('multitrack-black-frame'))

    expect(onParentClick).not.toHaveBeenCalled()
    const previewArea = screen.getByTestId('multitrack-black-frame').closest('[data-multitrack-preview-area]')
    expect(previewArea?.className).toContain('w-full')
    expect(previewArea?.className).toContain('min-w-0')
    expect(previewArea?.className).toContain('max-w-full')
  })

  it('saves subtitle speech settings into the selected subtitle segment', () => {
    const { data } = trackData()
    const subtitleSegment = {
      id: 'subtitle-1',
      start_frame: 0,
      end_frame: 48,
      color: 'var(--primary)',
      content: {
        media_type: 'subtitle' as const,
        text: '字幕',
        subtitle_style: {
          font_size: 24,
          color: '#ffffff',
          outline_color: '#000000',
          background_color: 'transparent',
          background_opacity: 0.7,
          x: 0.15,
          y: 0.8,
          width: 0.7,
        },
        subtitle_speech: {
          model: 'VoxCPM2' as const,
          prompt: '旧提示',
          cfg: 3.4,
          steps: 18,
          referenceAudio: 'picked.png',
          referenceAudioSourceType: 'input' as const,
        },
      },
    }
    const taskSegment = {
      id: 'task-1',
      start_frame: 0,
      end_frame: 48,
      color: 'var(--primary)',
      content: { media_type: 'none' as const },
    }
    data.tracks.push({
      id: 'subtitle-track',
      name: 'Subtitle',
      type: 'subtitle',
      color: 'var(--primary)',
      muted: false,
      locked: false,
      segments: [subtitleSegment],
    })
    data.tracks.push({
      id: 'task-track',
      name: 'Task',
      type: 'task',
      color: 'var(--primary)',
      muted: false,
      locked: false,
      segments: [taskSegment],
    })
    const subtitleSelection: SelectedMultiTrackSegment = {
      trackId: 'subtitle-track',
      trackType: 'subtitle',
      segment: subtitleSegment,
    }
    const taskSelection: SelectedMultiTrackSegment = {
      trackId: 'task-track',
      trackType: 'task',
      segment: taskSegment,
    }
    const onSelectedSegmentContentChange = vi.fn()
    const props = {
      data,
      currentTime: 0,
      selectedSegment: subtitleSelection,
      isPlaying: false,
      node: { widgets: [] },
      onGlobalSettingsChange: vi.fn(),
      onSelectedSegmentContentChange,
      onSelectedSegmentDurationChange: vi.fn(),
    }

    const { rerender } = render(<PreviewArea {...props} />)

    fireEvent.mouseDown(screen.getByRole('tab', { name: /Speech/ }))
    expect((screen.getByRole('textbox', { name: 'Control prompt' }) as HTMLTextAreaElement).value).toBe('旧提示')
    expect(screen.getByRole('spinbutton', { name: 'CFG' }).getAttribute('value')).toBe('3.4')
    expect(screen.getByRole('spinbutton', { name: 'Steps' }).getAttribute('value')).toBe('18')
    expect(screen.getByText('picked.png')).not.toBeNull()
    fireEvent.change(screen.getByRole('textbox', { name: 'Control prompt' }), { target: { value: '四川话' } })

    expect(onSelectedSegmentContentChange).toHaveBeenLastCalledWith({
      subtitle_speech: {
        model: 'VoxCPM2',
        prompt: '四川话',
        cfg: 3.4,
        steps: 18,
        referenceAudio: 'picked.png',
        referenceAudioSourceType: 'input',
      },
    })

    rerender(<PreviewArea {...props} selectedSegment={taskSelection} />)
    expect(screen.queryByTestId('subtitle-settings-panel')).toBeNull()
  })

  it('opens and exits the enlarged image preview for a selected task segment', () => {
    const { data } = trackData()
    const taskSegment = {
      id: 'selected-task',
      start_frame: 0,
      end_frame: 24,
      color: 'var(--primary)',
      content: {
        media_type: 'none' as const,
        images: [
          { id: 'a', source_type: 'input' as const, file_path: 'a.png', file_name: 'a.png' },
          { id: 'b', source_type: 'input' as const, file_path: 'b.png', file_name: 'b.png' },
        ],
      },
    }
    data.tracks.unshift({
      id: 'task-track',
      name: 'Task',
      type: 'task',
      color: 'var(--primary)',
      muted: false,
      locked: false,
      segments: [taskSegment],
    })
    const selectedSegment: SelectedMultiTrackSegment = {
      trackId: 'task-track',
      trackType: 'task',
      segment: taskSegment,
    }
    const props = {
      data,
      currentTime: 0,
      selectedSegment,
      isPlaying: false,
      node: { widgets: [] },
      onGlobalSettingsChange: vi.fn(),
      onSelectedSegmentContentChange: vi.fn(),
      onSelectedSegmentDurationChange: vi.fn(),
    }
    const { rerender } = render(<PreviewArea {...props} />)

    expect(screen.getByTestId('task-image-drop-zone')).not.toBeNull()
    expect(screen.queryByRole('button', { name: '720° panorama preview' })).toBeNull()
    fireEvent.click(screen.getAllByRole('button', { name: 'Preview image' })[0])
    const expandedPreview = screen.getByTestId('task-image-expanded-preview')
    const expandedImage = screen.getByRole('img', { name: 'a.png' }) as HTMLImageElement
    expect(expandedPreview).not.toBeNull()
    expect(expandedImage.className).toContain('object-contain')
    expect(screen.queryByTestId('task-image-drop-zone')).toBeNull()
    const previewArea = screen.getByTestId('task-image-expanded-preview').closest('[data-multitrack-preview-area]')
    expect(previewArea).not.toBeNull()
    expect(previewArea?.className).toContain('w-full')
    expect(previewArea?.className).toContain('min-w-0')
    expect(previewArea?.className).toContain('max-w-full')

    vi.spyOn(expandedImage, 'getBoundingClientRect').mockReturnValue({
      bottom: 250,
      height: 200,
      left: 100,
      right: 500,
      top: 50,
      width: 400,
      x: 100,
      y: 50,
      toJSON: () => ({}),
    })
    fireEvent.wheel(expandedPreview, { clientX: 200, clientY: 100, deltaY: -100 })
    expect(expandedPreview.getAttribute('data-zoom')).toBe('1.15')
    expect(expandedImage.style.transform).toBe('scale(1.15)')
    expect(expandedImage.style.transformOrigin).toBe('25% 25%')

    fireEvent.wheel(expandedPreview, { clientX: 200, clientY: 100, deltaY: 100 })
    expect(expandedPreview.getAttribute('data-zoom')).toBe('1.00')

    const backButton = screen.getByRole('button', { name: 'Back to preview' })
    expect(backButton.className).toContain('z-20')
    fireEvent.click(backButton)
    expect(screen.getByTestId('task-image-drop-zone')).not.toBeNull()

    fireEvent.click(screen.getAllByRole('button', { name: 'Preview image' })[0])
    rerender(<PreviewArea {...props} selectedSegment={{ ...selectedSegment, segment: { ...taskSegment, id: 'other-task' } }} />)
    expect(screen.queryByTestId('task-image-expanded-preview')).toBeNull()
  })

  it('updates preview aspect ratio when resolution child widgets change after render', () => {
    const { data, selectedSegment } = trackData()
    const widthWidget = { name: 'resolution.width', value: [1024] }
    const heightWidget = { name: 'resolution.height', value: [576] }
    const node = {
      widgets: [
        { name: 'resolution', value: ['width x height (custom)'] },
        { name: 'resolution.resize_method', value: ['crop'] },
        widthWidget,
        heightWidget,
      ],
    }

    render(
      <PreviewArea
        data={data}
        currentTime={1}
        selectedSegment={selectedSegment}
        isPlaying={false}
        node={node}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const previewFrame = screen.getByTestId('multitrack-video-preview').parentElement as HTMLElement
    expect(previewFrame.style.aspectRatio).toBe('1024 / 576')

    widthWidget.value = [576]
    heightWidget.value = [1024]

    act(() => {
      vi.advanceTimersByTime(300)
    })

    expect(previewFrame.style.aspectRatio).toBe('576 / 1024')
  })

  it('keeps secondary video previews at source aspect when resolution and selection change', async () => {
    const { data, selectedSegment } = trackData()
    const second = {
      ...selectedSegment.segment,
      id: 'second-clip',
      content: { ...selectedSegment.segment.content, file_path: 'clips/portrait.mp4' },
    }
    data.tracks.push({ ...data.tracks[0], id: 'second', name: 'Video 2', segments: [second] })
    const width = { name: 'resolution.width', value: 960 }
    const props = {
      data, currentTime: 0, isPlaying: false,
      node: { widgets: [
        { name: 'resolution', value: 'width x height (custom)' },
        { name: 'resolution.resize_method', value: 'crop' },
        width, { name: 'resolution.height', value: 544 },
      ] },
      onGlobalSettingsChange: vi.fn(), onSelectedSegmentContentChange: vi.fn(),
      onSelectedSegmentDurationChange: vi.fn(),
    }
    vi.mocked(loadBrowserVideoMetadata).mockResolvedValueOnce({ width: 720, height: 1280, duration: 2 })
    const { rerender } = render(<PreviewArea {...props}
      selectedSegment={{ trackId: 'second', trackType: 'video', segment: second }} />)
    await act(async () => {})
    expect(loadBrowserVideoMetadata).toHaveBeenLastCalledWith(expect.stringContaining('portrait.mp4'))
    const stage = screen.getByTestId('multitrack-video-stage')
    expect(stage.style.aspectRatio).toBe('720 / 1280')
    expect(screen.getByTestId('multitrack-video-preview').style.objectFit).toBe('contain')
    width.value = 1280
    act(() => { vi.advanceTimersByTime(300) })
    expect(stage.style.aspectRatio).toBe('720 / 1280')
    rerender(<PreviewArea {...props} selectedSegment={selectedSegment} />)
    expect(stage.style.aspectRatio).toBe('1280 / 544')
    expect(screen.getByTestId('multitrack-video-preview').style.objectFit).toBe('cover')
  })

  it('shows the megapixel resolution badge only when no segment is selected', () => {
    const { data, selectedSegment } = trackData()
    const props = {
      data,
      currentTime: 1,
      isPlaying: false,
      node: {
        widgets: [
          { name: 'resolution', value: ['width x height (megapixels)'] },
          { name: 'resolution.aspect_ratio', value: ['16:9 (Widescreen)'] },
          { name: 'resolution.megapixels', value: [1] },
          { name: 'format', value: ['Wan'] },
        ],
      },
      onGlobalSettingsChange: vi.fn(),
      onSelectedSegmentContentChange: vi.fn(),
      onSelectedSegmentDurationChange: vi.fn(),
    }
    const { rerender } = render(<PreviewArea {...props} selectedSegment={null} />)

    const badge = screen.getByTestId('multitrack-preview-resolution-badge')
    expect(badge.textContent).toContain('Current resolution')
    expect(badge.textContent).toContain('1368 × 768')

    rerender(<PreviewArea {...props} selectedSegment={selectedSegment} />)
    expect(screen.queryByTestId('multitrack-preview-resolution-badge')).toBeNull()
  })

  it('updates the global megapixel resolution badge while its widget values change', () => {
    const { data } = trackData()
    const megapixelsWidget = { name: 'resolution.megapixels', value: [1] }

    render(
      <PreviewArea
        data={data}
        currentTime={1}
        selectedSegment={null}
        isPlaying={false}
        node={{
          widgets: [
            { name: 'resolution', value: ['width x height (megapixels)'] },
            { name: 'resolution.aspect_ratio', value: ['16:9 (Widescreen)'] },
            megapixelsWidget,
            { name: 'format', value: ['Wan'] },
          ],
        }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.getByTestId('multitrack-preview-resolution-badge').textContent).toContain('1368 × 768')

    megapixelsWidget.value = [0.5]
    act(() => {
      vi.advanceTimersByTime(300)
    })

    expect(screen.getByTestId('multitrack-preview-resolution-badge').textContent).toContain('968 × 544')
  })

  it('shows images from the task segment at the current time when no segment is selected', () => {
    const { data } = trackData()
    addActiveTaskTrack(data)

    const props = {
      data,
      selectedSegment: null,
      isPlaying: false,
      node: { widgets: [] },
      onGlobalSettingsChange: vi.fn(),
      onSelectedSegmentContentChange: vi.fn(),
      onSelectedSegmentDurationChange: vi.fn(),
    }
    const { rerender } = render(<PreviewArea {...props} currentTime={36} />)

    const imageArea = screen.getByTestId('task-preview-images')
    expect(imageArea.getAttribute('data-layout')).toBe('flow')
    expect(imageArea.className).toContain('flex-wrap')
    expect(imageArea.className).toContain('overflow-y-auto')
    expect(screen.queryByTestId('multitrack-video-preview')).toBeNull()
    expect(screen.getAllByRole('img').map((image) => image.getAttribute('src'))).toContain(
      '/view?filename=first.png&type=input&subfolder=tasks',
    )
    expect(screen.getAllByRole('img').map((image) => image.getAttribute('src'))).toContain('https://example.com/second.png')
    expect(screen.getByRole('img', { name: 'second.png' }).className).toContain('w-auto')
    expect(screen.getByTestId('task-preview-image-first').className).toContain('h-40')
    expect(screen.getByTestId('task-preview-image-first').className).toContain('group/task-image')
    expect(screen.getByTestId('task-preview-image-first').className).not.toContain('container-type')
    expect(screen.getByTestId('task-preview-image-second').className).toContain('h-40')
    expect(screen.getByTestId('panorama-image-preview-first').className).toContain('aspect-video')
    expect(screen.queryByLabelText('720° panorama preview')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'second.png' }))
    expect(screen.getByTestId('task-preview-image-second').className).toContain('border-primary')

    const addImage = screen.getByTestId('task-preview-add-image')
    expect(addImage.className).toContain('h-40')
    expect(addImage.className).toContain('w-40')
    expect(imageArea.lastElementChild).toBe(addImage)

    rerender(<PreviewArea {...props} currentTime={48} />)
    expect(screen.queryByTestId('task-preview-images')).toBeNull()
  })

  it('shows MiniMax task image item numbering from one', () => {
    const { data } = trackData()
    addActiveTaskTrack(data)
    const taskTrack = data.tracks.find((track) => track.type === 'task')!
    const selectedTask = taskTrack.segments[1]

    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={{ trackId: taskTrack.id, trackType: 'task', segment: selectedTask }}
        isPlaying={false}
        node={{ widgets: [{ name: 'format', value: ['MiniMax'] }] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.getByTestId('task-image-index-first').textContent).toBe('1')
    expect(screen.getByTestId('task-image-index-second').textContent).toBe('2')
  })

  it('renders active subtitles over an image-only task preview', () => {
    const { data } = trackData()
    addActiveTaskTrack(data)
    data.tracks.push({
      id: 'subtitle-track',
      name: 'Subtitle 1',
      type: 'subtitle',
      color: '#9D4937',
      muted: false,
      locked: false,
      segments: [{
        id: 'image-preview-subtitle',
        start_frame: 24,
        end_frame: 48,
        color: '#9D4937',
        content: { media_type: 'subtitle', text: 'Visible over images' },
      }],
    })

    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.getByTestId('task-preview-images')).not.toBeNull()
    expect(screen.getByTestId('subtitle-preview-text').textContent).toBe('Visible over images')
  })

  it('edits the active task user prompt inline when no segment is selected', () => {
    const { data } = trackData()
    data.tracks.unshift({
      id: 'task-track',
      name: 'Task 1',
      type: 'task',
      color: 'var(--primary)',
      muted: false,
      locked: false,
      segments: [{
        id: 'active-task',
        start_frame: 24,
        end_frame: 48,
        color: 'var(--primary)',
        content: {
          media_type: 'none',
          user_prompt: 'A long active task prompt that should stay on one preview line and truncate when needed',
        },
      }],
    })

    const onTrackSegmentsContentChange = vi.fn()
    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const overlay = screen.getByTestId('task-prompt-overlay')
    expect(overlay.className).toContain('bg-background/70')
    expect(screen.getByTestId('task-prompt-text').className).toContain('truncate')
    expect(screen.getByTestId('task-prompt-text').textContent).toBe(
      'A long active task prompt that should stay on one preview line and truncate when needed',
    )

    fireEvent.doubleClick(screen.getByTestId('task-prompt-text'))
    const editor = screen.getByTestId('task-prompt-editor') as HTMLTextAreaElement
    expect(editor.value).toBe('A long active task prompt that should stay on one preview line and truncate when needed')
    fireEvent.change(editor, { target: { value: 'Updated preview prompt' } })

    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'active-task',
      patch: { user_prompt: 'Updated preview prompt' },
    }])
    expect((screen.getByTestId('task-prompt-editor') as HTMLTextAreaElement).value).toBe('Updated preview prompt')
  })

  it('shows and edits the selected B prompt for the active unselected task segment', () => {
    const { data } = trackData()
    data.tracks.unshift({
      id: 'task-track',
      name: 'Task 1',
      type: 'task',
      color: 'var(--primary)',
      muted: false,
      locked: false,
      segments: [{
        id: 'active-task',
        start_frame: 24,
        end_frame: 48,
        color: 'var(--primary)',
        content: {
          media_type: 'none',
          user_prompt: 'Prompt A',
          user_prompt_b: 'Prompt B',
          user_prompt_variant: 'b',
        },
      }],
    })

    const onTrackSegmentsContentChange = vi.fn()
    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.getByTestId('task-prompt-text').textContent).toBe('Prompt B')

    fireEvent.doubleClick(screen.getByTestId('task-prompt-text'))
    const editor = screen.getByTestId('task-prompt-editor') as HTMLTextAreaElement
    expect(editor.value).toBe('Prompt B')
    fireEvent.change(editor, { target: { value: 'Updated prompt B' } })

    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'active-task',
      patch: { user_prompt_b: 'Updated prompt B' },
    }])
    expect((screen.getByTestId('task-prompt-editor') as HTMLTextAreaElement).value).toBe('Updated prompt B')
  })

  it('shows and updates the active task mode from the prompt bar', () => {
    const { data } = trackData()
    data.tracks.unshift({
      id: 'task-track',
      name: 'Task 1',
      type: 'task',
      color: 'var(--primary)',
      muted: false,
      locked: false,
      segments: [{
        id: 'active-task',
        start_frame: 24,
        end_frame: 48,
        color: 'var(--primary)',
        content: {
          media_type: 'none',
          task_mode: 'ref',
          user_prompt: 'Use this reference',
        },
      }],
    })

    const onTrackSegmentsContentChange = vi.fn()
    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [{ name: 'format', value: 'MiniMax' }] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const modeSelect = screen.getByTestId('task-mode-select')
    const refImageSizeSelect = screen.getByTestId('task-ref-image-size-select')
    expect(modeSelect.textContent).toContain('R2V')
    expect(refImageSizeSelect.textContent).toContain('Match')
    expect(screen.getAllByText('|').every((separator) => separator.className.includes('text-secondary'))).toBe(true)

    fireEvent.click(refImageSizeSelect)
    fireEvent.click(screen.getByRole('option', { name: 'Max' }))

    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'active-task',
      patch: { ref_image_size: 'max' },
    }])

    fireEvent.click(modeSelect)
    fireEvent.click(screen.getByRole('option', { name: 'Edit' }))

    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'active-task',
      patch: { task_mode: 'edit' },
    }])
  })

  it('shows MiniMax continuity mode beside task mode from the second active task onward', () => {
    const { data } = trackData()
    addActiveTaskTrack(data)
    data.tracks[0].segments[1].content.continuity_mode = 'shot'
    const onTrackSegmentsContentChange = vi.fn()
    const props = {
      data,
      selectedSegment: null,
      isPlaying: false,
      node: { widgets: [{ name: 'format', value: 'MiniMax' }] },
      onGlobalSettingsChange: vi.fn(),
      onSelectedSegmentContentChange: vi.fn(),
      onTrackSegmentsContentChange,
      onSelectedSegmentDurationChange: vi.fn(),
    }
    const view = render(<PreviewArea {...props} currentTime={36} />)

    const continuitySelect = screen.getByTestId('task-continuity-mode-select')
    expect(continuitySelect.textContent).toContain('Shot')
    expect(continuitySelect.className).toContain('w-24')
    expect(screen.getByTestId('task-mode-select').className).toContain('w-12')
    expect(continuitySelect.compareDocumentPosition(screen.getByTestId('task-mode-select')))
      .toBe(Node.DOCUMENT_POSITION_FOLLOWING)
    fireEvent.click(continuitySelect)
    fireEvent.click(screen.getByRole('option', { name: 'Context' }))

    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'active-task',
      patch: { continuity_mode: 'context' },
    }])

    view.rerender(<PreviewArea {...props} currentTime={12} />)
    expect(screen.queryByTestId('task-continuity-mode-select')).toBeNull()

    view.rerender(
      <PreviewArea
        {...props}
        currentTime={36}
        node={{ widgets: [{ name: 'format', value: 'Seedance' }] }}
      />,
    )
    expect(screen.queryByTestId('task-continuity-mode-select')).toBeNull()
  })

  it('hides continuity for an active passthrough task', () => {
    const { data } = trackData()
    addActiveTaskTrack(data)
    data.tracks[0].segments[1].content.task_mode = 'passthrough'
    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [{ name: 'format', value: 'MiniMax' }] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )
    expect(screen.getByTestId('task-mode-select').textContent).toContain('Passthrough')
    expect(screen.queryByTestId('task-continuity-mode-select')).toBeNull()
  })

  it('shows an editable active task prompt placeholder and toggles image/video layout', () => {
    const { data } = trackData()
    data.tracks[0].segments[0].end_frame = 48
    addActiveTaskTrack(data)
    data.tracks[0].segments[1].content.user_prompt = ''
    const onTrackSegmentsContentChange = vi.fn()

    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.getByTestId('task-prompt-text').textContent).toBe('Double-click to describe what you want to generate...')
    const imageArea = screen.getByTestId('task-preview-images')
    expect(imageArea.className).toContain('w-20')
    expect(imageArea.parentElement?.className).toContain('w-fit')
    expect(screen.getByTestId('multitrack-video-stage').parentElement?.className).toContain('h-full')
    const addSlot = within(screen.getByTestId('task-preview-add-image'))
    expect(addSlot.queryByText('Add reference')).toBeNull()
    expect(addSlot.getByRole('button', { name: 'Add Image' })).toBeTruthy()
    expect(addSlot.getByRole('button', { name: 'Add Mod' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Enlarge task images' }))

    expect(screen.getByTestId('task-preview-images').className).toContain('w-32')
    expect(screen.getByTestId('multitrack-video-stage').parentElement?.className).toContain('h-full')
    expect(screen.getByRole('button', { name: 'Use balanced preview layout' })).not.toBeNull()

    fireEvent.doubleClick(screen.getByTestId('task-prompt-text'))
    fireEvent.change(screen.getByTestId('task-prompt-editor'), { target: { value: 'Prompt from preview' } })

    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'active-task',
      patch: { user_prompt: 'Prompt from preview' },
    }])
  })

  it('shows slot image resource cells in the global preview', () => {
    const { data } = trackData()
    data.tracks[0].segments = []
    data.tracks.unshift({
      id: 'task-track',
      name: 'Task 1',
      type: 'task',
      color: 'var(--primary)',
      muted: false,
      locked: false,
      segments: [{
        id: 'active-task',
        start_frame: 0,
        end_frame: 24,
        color: 'var(--primary)',
        content: {
          media_type: 'none',
          images: [{
            id: 'slot-image',
            source_type: 'slot',
            slot_name: 'image1',
            file_name: 'image1',
          }],
        },
      }],
    })

    render(
      <PreviewArea
        data={data}
        currentTime={0}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.getByTestId('task-preview-slot-image-slot-image').textContent).toBe('Image 1')
    const slotImage = screen.getByTestId('task-preview-image-slot-image')
    const addImage = screen.getByTestId('task-preview-add-image')
    for (const sizeClass of ['h-40', 'w-40', 'aspect-square']) {
      expect(slotImage.className).toContain(sizeClass)
      expect(addImage.className).toContain(sizeClass)
    }
    expect(screen.getByTestId('task-preview-images')).not.toBeNull()
  })

  it('does not show the active task prompt while another segment is selected', () => {
    const { data, selectedSegment } = trackData()
    data.tracks.unshift({
      id: 'task-track',
      name: 'Task 1',
      type: 'task',
      color: 'var(--primary)',
      muted: false,
      locked: false,
      segments: [{
        id: 'active-task',
        start_frame: 0,
        end_frame: 48,
        color: 'var(--primary)',
        content: { media_type: 'none', user_prompt: 'Hidden prompt' },
      }],
    })

    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={selectedSegment}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.queryByTestId('task-prompt-overlay')).toBeNull()
  })

  it('opens and exits the enlarged preview from an active task image', () => {
    const { data } = trackData()
    addActiveTaskTrack(data)
    const onTrackSegmentsContentChange = vi.fn()

    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const firstImage = screen.getByTestId('task-preview-image-first')
    const viewButton = firstImage.querySelector<HTMLButtonElement>('[aria-label="Preview image"]')
    expect(viewButton).not.toBeNull()
    fireEvent.click(viewButton!)
    const expandedPreview = screen.getByTestId('task-image-expanded-preview')
    expect(expandedPreview).not.toBeNull()
    expect(expandedPreview.querySelector('img[alt="first.png"]')).not.toBeNull()
    expect(screen.queryByLabelText('720° panorama preview')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Back to preview' }))
    expect(screen.getByTestId('task-preview-images')).not.toBeNull()
    expect(onTrackSegmentsContentChange).not.toHaveBeenCalled()
  })

  it.each([false, true])('opens single-image replacement from the preview (with video: %s)', async (withVideo) => {
    vi.useRealTimers()
    const { data } = trackData()
    if (withVideo) data.tracks[0].segments[0].end_frame = 48
    addActiveTaskTrack(data)
    const task = data.tracks[0].segments[1]
    const images = task.content.images ?? []
    images[0].source_type = 'output'
    const onTrackSegmentsContentChange = vi.fn()
    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    fireEvent.click(screen.getByRole('button', { name: 'first.png' }), { detail: 1 })
    const selector = await screen.findByRole('button', { name: 'mock select image' })
    expect(selector.dataset.value).toBe('tasks/first.png')
    expect(selector.dataset.tab).toBe('outputs')
    expect(selector.dataset.multiple).toBe('false')
    fireEvent.click(selector)
    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: task.id,
      patch: { images: [expect.objectContaining({ id: 'first', file_path: 'picked.png' }), images[1]] },
    }])
    expect(screen.queryByRole('button', { name: 'mock select image' })).toBeNull()
  })

  it('deletes an active task image from the global preview', () => {
    const { data } = trackData()
    addActiveTaskTrack(data)
    const onTrackSegmentsContentChange = vi.fn()

    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const firstImage = screen.getByTestId('task-preview-image-first')
    expect(firstImage.className).toContain('cursor-pointer')
    const deleteButton = screen.getByRole('button', { name: 'Delete image first.png' })
    expect(firstImage.contains(deleteButton)).toBe(true)
    expect(deleteButton.parentElement?.className).toContain('group-hover/task-image:opacity-100')
    expect(deleteButton.parentElement?.className).toContain('right-0')
    expect(deleteButton.parentElement?.className).toContain('flex')
    expect(deleteButton.style.width).toBe('18px')
    expect(deleteButton.className).toContain('text-destructive')

    fireEvent.click(deleteButton)

    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'active-task',
      patch: {
        images: [expect.objectContaining({ id: 'second' })],
      },
    }])
  })

  it('bypasses an active task image from the global preview', () => {
    const { data } = trackData()
    addActiveTaskTrack(data)
    const onTrackSegmentsContentChange = vi.fn()

    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const muteButton = screen.getByTestId('task-preview-image-muted-first')
    expect(muteButton.textContent).toBe('M')
    expect(muteButton.parentElement?.className).toContain('right-0')
    expect(muteButton.parentElement?.className).toContain('top-1')
    fireEvent.click(muteButton)

    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'active-task',
      patch: {
        images: [
          expect.objectContaining({ id: 'first', muted: true }),
          expect.objectContaining({ id: 'second' }),
        ],
      },
    }])
  })

  it('reorders active task images by dragging in the global preview', () => {
    const { data } = trackData()
    addActiveTaskTrack(data)
    const onTrackSegmentsContentChange = vi.fn()

    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    fireEvent.dragStart(screen.getByTestId('task-preview-image-first'))
    fireEvent.dragOver(screen.getByTestId('task-preview-image-second'))
    fireEvent.drop(screen.getByTestId('task-preview-image-second'))

    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'active-task',
      patch: {
        images: [
          expect.objectContaining({ id: 'second' }),
          expect.objectContaining({ id: 'first' }),
        ],
      },
    }])
  })

  it('adds an image to the active task from the global preview media selector', async () => {
    vi.useRealTimers()
    const { data } = trackData()
    addActiveTaskTrack(data)
    const onTrackSegmentsContentChange = vi.fn()

    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    fireEvent.click(within(screen.getByTestId('task-preview-add-image')).getByRole('button', { name: 'Add Image' }))
    fireEvent.click(await screen.findByRole('button', { name: 'mock select image' }))

    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'active-task',
      patch: {
        images: [
          expect.objectContaining({ id: 'first' }),
          expect.objectContaining({ id: 'second' }),
          expect.objectContaining({ source_type: 'input', file_path: 'picked.png', file_name: 'picked.png' }),
        ],
      },
    }])
  })

  it('opens the media selector from the empty image-only task preview', async () => {
    vi.useRealTimers()
    const { data } = trackData()
    data.tracks.unshift({
      id: 'task-track',
      name: 'Task 1',
      type: 'task',
      color: 'var(--primary)',
      muted: false,
      locked: false,
      segments: [{
        id: 'active-task',
        start_frame: 24,
        end_frame: 48,
        color: 'var(--primary)',
        content: { media_type: 'none', images: [] },
      }],
    })
    const onTrackSegmentsContentChange = vi.fn()

    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.getByTestId('task-preview-images').className).toContain('flex-wrap')
    const addCard = screen.getByTestId('task-preview-empty-add-image')
    expect(addCard.className).toContain('text-image-tile-foreground')
    const addSlot = within(addCard)
    expect(addSlot.getByText('Add reference').className).toContain('text-muted-foreground')
    expect(addSlot.getByRole('button', { name: 'Add Mod' })).toBeTruthy()
    fireEvent.click(addSlot.getByRole('button', { name: 'Add Image' }))
    fireEvent.click(await screen.findByRole('button', { name: 'mock select image' }))

    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'active-task',
      patch: {
        images: [
          expect.objectContaining({ source_type: 'input', file_path: 'picked.png', file_name: 'picked.png' }),
        ],
      },
    }])
  })

  it('adds and replaces mods on the playhead task without selecting a segment', async () => {
    vi.useRealTimers()
    const { data } = trackData()
    addActiveTaskTrack(data)
    const task = data.tracks[0].segments[1]
    task.content.mods = [{ id: 'existing', file_path: 'existing.safetensors' }]
    const onTrackSegmentsContentChange = vi.fn()

    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const referenceList = screen.getByTestId('task-preview-images')
    const addItem = screen.getByTestId('task-preview-add-image')
    expect(addItem.className).toContain('text-image-tile-foreground')
    expect(referenceList.firstElementChild).toBe(screen.getByTestId('task-mod-existing'))
    expect(screen.getByTestId('task-mod-index-existing').textContent).toBe('mod1')
    expect(referenceList.lastElementChild).toBe(addItem)
    const muteMod = within(screen.getByTestId('task-mod-existing')).getByRole('button', { name: 'Disable mod' })
    const muteImage = screen.getByTestId('task-preview-image-muted-first')
    expect(muteMod.textContent).toBe('M')
    expect(muteMod.className).toBe(muteImage.className)
    expect(muteMod.getAttribute('style')).toBe(muteImage.getAttribute('style'))
    const modControls = screen.getByTestId('task-mod-actions-existing')
    for (const button of within(modControls).getAllByRole('button')) {
      expect(button.className).toContain('rounded-sm')
      expect(button.getAttribute('style')).toContain('width: 18px')
      expect(button.getAttribute('style')).toContain('height: 18px')
    }
    expect(within(addItem).getByRole('button', { name: 'Add Image' })).toBeTruthy()
    fireEvent.click(within(addItem).getByRole('button', { name: 'Add Mod' }))
    fireEvent.click(await screen.findByRole('button', { name: 'mock select mod' }))

    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: task.id,
      patch: {
        mods: [
          { id: 'existing', file_path: 'existing.safetensors' },
          expect.objectContaining({ file_path: 'people/subject.safetensors' }),
        ],
      },
    }])

    fireEvent.click(screen.getByRole('button', { name: 'Replace mod existing' }), { detail: 1 })
    fireEvent.click(await screen.findByRole('button', { name: 'mock select mod' }))
    expect(onTrackSegmentsContentChange).toHaveBeenLastCalledWith([{
      segmentId: task.id,
      patch: { mods: [{ id: 'existing', file_path: 'people/subject.safetensors' }] },
    }])
  })

  it('uploads a local image dropped on the active task preview add slot', async () => {
    vi.useRealTimers()
    const { data } = trackData()
    addActiveTaskTrack(data)
    const onTrackSegmentsContentChange = vi.fn()
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue({
      ok: true,
      json: async () => ({ name: 'dropped.png', subfolder: 'tasks' }),
    } as Response)

    render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const file = new File(['image'], 'dropped.png', { type: 'image/png' })
    fireEvent.drop(screen.getByTestId('task-preview-add-image'), {
      dataTransfer: {
        files: [file],
        items: [{ kind: 'file', type: 'image/png' }],
      },
    })

    await waitFor(() => expect(onTrackSegmentsContentChange).toHaveBeenCalled())
    expect(fetchMock).toHaveBeenCalledWith('/upload/image', expect.objectContaining({ method: 'POST' }))
    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'active-task',
      patch: {
        images: [
          expect.objectContaining({ id: 'first' }),
          expect.objectContaining({ id: 'second' }),
          expect.objectContaining({ source_type: 'input', file_path: 'tasks/dropped.png', file_name: 'dropped.png' }),
        ],
      },
    }])
    fetchMock.mockRestore()
  })

  it('does not show task images while another segment is selected', () => {
    const { data, selectedSegment } = trackData()
    data.tracks.unshift({
      id: 'task-track',
      name: 'Task 1',
      type: 'task',
      color: 'var(--primary)',
      muted: false,
      locked: false,
      segments: [{
        id: 'active-task',
        start_frame: 0,
        end_frame: 48,
        color: 'var(--primary)',
        content: {
          media_type: 'none',
          images: [{ id: 'first', source_type: 'input', file_path: 'first.png' }],
        },
      }],
    })

    render(
      <PreviewArea
        data={data}
        currentTime={1}
        selectedSegment={selectedSegment}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.queryByTestId('task-preview-images')).toBeNull()
  })

  it('shows a constrained full-width waveform and media toolbar for a selected audio segment', () => {
    const { data } = trackData()
    const audioSegment = {
      id: 'selected-audio',
      start_frame: 0,
      end_frame: 48,
      color: 'var(--multitrack-audio-bg)',
      content: {
        media_type: 'audio' as const,
        source_type: 'input' as const,
        file_path: 'audio.wav',
        volume_db: 2,
      },
    }
    data.tracks.push({
      id: 'audio-track',
      name: 'Audio 1',
      type: 'audio',
      color: 'var(--multitrack-audio-bg)',
      muted: false,
      locked: false,
      segments: [audioSegment],
    })

    render(
      <PreviewArea
        data={data}
        currentTime={12}
        selectedSegment={{ trackId: 'audio-track', trackType: 'audio', segment: audioSegment }}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.queryByTestId('selected-audio-waveform')).toBeNull()
    expect(screen.getByRole('button', { name: 'Audio settings' })).not.toBeNull()
  })

  it('overlays active subtitles on the video preview frame', () => {
    const { data } = trackData()
    data.tracks[0].segments[0].end_frame = 96
    const subtitleSegment = {
      id: 'subtitle-active',
      start_frame: 24,
      end_frame: 48,
      color: '#9D4937',
      content: {
        media_type: 'subtitle' as const,
        text: 'Recognized line',
        subtitle_style: {
          font_size: 12,
          color: '#ffffff',
          outline_color: '#000000',
          background_color: 'rgba(0, 0, 0, 0.7)',
          background_opacity: 0.7,
          x: 0.15,
          y: 0.8,
          width: 0.7,
        },
      },
    }
    data.tracks.push({
      id: 'subtitle-track',
      name: 'Subtitle 1',
      type: 'subtitle',
      color: '#9D4937',
      muted: false,
      locked: false,
      segments: [subtitleSegment],
    })

    const { rerender } = render(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.getByTestId('subtitle-preview-overlay').textContent).toContain('Recognized line')
    expect(screen.getByTestId('subtitle-preview-overlay').closest('[data-testid="multitrack-video-stage"]')).not.toBeNull()
    expect(screen.getByTestId('subtitle-preview-overlay').style.top).toBe('80%')
    expect(screen.getByTestId('subtitle-preview-overlay').style.backgroundColor).toBe('')
    expect(screen.getByTestId('subtitle-preview-text').style.backgroundColor).toBe('rgba(0, 0, 0, 0.7)')

    rerender(
      <PreviewArea
        data={data}
        currentTime={36}
        selectedSegment={{ trackId: 'subtitle-track', trackType: 'subtitle', segment: subtitleSegment }}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.getByTestId('multitrack-video-preview')).not.toBeNull()
    const videoStage = screen.getByTestId('multitrack-video-stage')
    expect(videoStage.className).toContain('absolute')
    expect(videoStage.className).toContain('inset-0')
    expect(videoStage.parentElement?.className).toContain('relative')
    expect(videoStage.parentElement?.className).toContain('min-h-0')
    expect(videoStage.parentElement?.className).toContain('h-auto')
    expect(videoStage.parentElement?.className).toContain('max-h-full')
    expect(videoStage.parentElement?.style.aspectRatio).toBe(videoStage.style.aspectRatio)
    expect(videoStage.parentElement?.className).not.toContain('transition')
    expect(screen.getByTestId('subtitle-settings-panel')).not.toBeNull()
    expect(screen.getByRole('tab', { name: /Text/ })).not.toBeNull()
  })

  it('renders active subtitles from multiple subtitle tracks at the same time', () => {
    const { data } = trackData()
    data.tracks[0].segments[0].end_frame = 96
    data.tracks.push(
      {
        id: 'subtitle-track-a',
        name: 'Subtitle 1',
        type: 'subtitle',
        color: '#9D4937',
        muted: false,
        locked: false,
        segments: [{
          id: 'subtitle-a',
          start_frame: 0,
          end_frame: 48,
          color: '#9D4937',
          content: { media_type: 'subtitle' as const, text: 'First subtitle' },
        }],
      },
      {
        id: 'subtitle-track-b',
        name: 'Subtitle 2',
        type: 'subtitle',
        color: '#9D4937',
        muted: false,
        locked: false,
        segments: [{
          id: 'subtitle-b',
          start_frame: 0,
          end_frame: 48,
          color: '#9D4937',
          content: { media_type: 'subtitle' as const, text: 'Second subtitle' },
        }],
      },
    )

    render(
      <PreviewArea
        data={data}
        currentTime={12}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const overlays = screen.getAllByTestId('subtitle-preview-overlay')
    expect(overlays).toHaveLength(2)
    expect(overlays.map((overlay) => overlay.textContent)).toEqual([
      expect.stringContaining('First subtitle'),
      expect.stringContaining('Second subtitle'),
    ])
    expect(overlays.every((overlay) => overlay.closest('[data-testid="multitrack-video-stage"]'))).toBe(true)
  })

  it('renders transparent subtitle backgrounds without filling the preview width', () => {
    const { data } = trackData()
    const subtitleSegment = {
      id: 'subtitle-transparent',
      start_frame: 0,
      end_frame: 48,
      color: '#9D4937',
      content: {
        media_type: 'subtitle' as const,
        text: 'Transparent line',
        subtitle_style: {
          font_size: 12,
          color: '#ffffff',
          outline_color: '#000000',
          background_color: 'transparent',
          background_opacity: 0.7,
          x: 0.15,
          y: 0.8,
          width: 0.7,
        },
      },
    }
    data.tracks.push({
      id: 'subtitle-track',
      name: 'Subtitle 1',
      type: 'subtitle',
      color: '#9D4937',
      muted: false,
      locked: false,
      segments: [subtitleSegment],
    })

    render(
      <PreviewArea
        data={data}
        currentTime={12}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    expect(screen.getByTestId('subtitle-preview-overlay').style.width).toBe('max-content')
    expect(screen.getByTestId('subtitle-preview-overlay').style.maxWidth).toBe('70%')
    expect(screen.getByTestId('subtitle-preview-overlay').style.backgroundColor).toBe('')
    expect(screen.getByTestId('subtitle-preview-text').className).toContain('inline-block')
    expect(screen.getByTestId('subtitle-preview-text').style.backgroundColor).toBe('transparent')
  })

  it('selects an active subtitle from the preview overlay', () => {
    const { data } = trackData()
    const onSelectSegment = vi.fn()
    const subtitleSegment = {
      id: 'subtitle-clickable',
      start_frame: 0,
      end_frame: 48,
      color: '#9D4937',
      content: {
        media_type: 'subtitle' as const,
        text: 'Clickable line',
      },
    }
    data.tracks.push({
      id: 'subtitle-track',
      name: 'Subtitle 1',
      type: 'subtitle',
      color: '#9D4937',
      muted: false,
      locked: false,
      segments: [subtitleSegment],
    })

    render(
      <PreviewArea
        data={data}
        currentTime={12}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onSelectSegment={onSelectSegment}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const overlay = screen.getByTestId('subtitle-preview-overlay')
    expect(overlay.className).toContain('cursor-pointer')
    expect(overlay.className).not.toContain('pointer-events-none')
    expect(overlay.style.left).toBe('50%')
    expect(overlay.style.maxWidth).toBe('75%')
    expect(overlay.style.transform).toBe('translateX(-50%)')

    fireEvent.mouseDown(overlay)

    expect(onSelectSegment).toHaveBeenCalledWith('subtitle-clickable')
  })

  it('edits an active subtitle inline by double clicking the preview overlay', () => {
    const { data } = trackData()
    const onSelectSegment = vi.fn()
    const onTrackSegmentsContentChange = vi.fn()
    const subtitleSegment = {
      id: 'subtitle-editable',
      start_frame: 0,
      end_frame: 48,
      color: '#9D4937',
      content: {
        media_type: 'subtitle' as const,
        text: 'Original line',
      },
    }
    data.tracks.push({
      id: 'subtitle-track',
      name: 'Subtitle 1',
      type: 'subtitle',
      color: '#9D4937',
      muted: false,
      locked: false,
      segments: [subtitleSegment],
    })

    render(
      <PreviewArea
        data={data}
        currentTime={12}
        selectedSegment={null}
        isPlaying={false}
        node={{ widgets: [] }}
        onSelectSegment={onSelectSegment}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={vi.fn()}
        onTrackSegmentsContentChange={onTrackSegmentsContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const overlay = screen.getByTestId('subtitle-preview-overlay')
    fireEvent.doubleClick(overlay)
    const editor = screen.getByTestId('subtitle-preview-editor')
    expect(overlay.contains(editor)).toBe(true)
    expect(screen.queryByRole('dialog')).toBeNull()
    fireEvent.change(editor, { target: { value: 'Updated line' } })
    fireEvent.keyDown(editor, { key: 'Enter' })

    expect(onSelectSegment).toHaveBeenCalledWith('subtitle-editable')
    expect(onTrackSegmentsContentChange).toHaveBeenCalledWith([{
      segmentId: 'subtitle-editable',
      patch: { text: 'Updated line' },
    }])
  })

  it('edits a selected subtitle inline when editing is requested externally', () => {
    const { data } = trackData()
    const onSelectedSegmentContentChange = vi.fn()
    const subtitleSegment = {
      id: 'subtitle-edit-request',
      start_frame: 0,
      end_frame: 48,
      color: '#9D4937',
      content: {
        media_type: 'subtitle' as const,
        text: 'Timeline line',
      },
    }
    data.tracks.push({
      id: 'subtitle-track',
      name: 'Subtitle 1',
      type: 'subtitle',
      color: '#9D4937',
      muted: false,
      locked: false,
      segments: [subtitleSegment],
    })

    render(
      <PreviewArea
        data={data}
        currentTime={12}
        selectedSegment={{ trackId: 'subtitle-track', trackType: 'subtitle', segment: subtitleSegment }}
        editingSubtitleSegmentId="subtitle-edit-request"
        isPlaying={false}
        node={{ widgets: [] }}
        onGlobalSettingsChange={vi.fn()}
        onSelectedSegmentContentChange={onSelectedSegmentContentChange}
        onSelectedSegmentDurationChange={vi.fn()}
      />,
    )

    const overlay = screen.getByTestId('subtitle-preview-overlay')
    const editor = screen.getByTestId('subtitle-preview-editor')
    expect(overlay.contains(editor)).toBe(true)
    expect((editor as HTMLInputElement).value).toBe('Timeline line')
    fireEvent.change(editor, { target: { value: 'Edited from timeline' } })
    fireEvent.keyDown(editor, { key: 'Enter' })

    expect(onSelectedSegmentContentChange).toHaveBeenCalledWith({ text: 'Edited from timeline' })
  })
})
