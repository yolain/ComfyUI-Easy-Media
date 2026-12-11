import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowLeft, Captions, Clapperboard, GalleryHorizontalEnd, ListTree, PanelLeft, PanelRight, Volume2 } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { TaskMarkerIcon } from '@/components/ui/custom-lucide-icon'
import { Input } from '@/components/ui/input'
import { Popover, PopoverAnchor, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Textarea } from '@/components/ui/textarea'
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip'
import { MediaSelector } from '@/components/widgets/mediaSelector/MediaSelector'
import {
  frameToSeconds,
  getActivePreviewAudioSources,
  getActivePreviewVideoSegment,
  getContextWindowSelectionUpdates,
  type getContextWindowTasks,
  getMultiTrackPreviewFrame,
  getMultiTrackTaskModeLabel,
  getSelectedTaskUserPrompt,
  getSelectedTaskUserPromptPatch,
  MULTITRACK_CONTINUITY_MODES,
  MULTITRACK_DEFAULT_CONTINUITY_MODE,
  MULTITRACK_DEFAULT_REF_IMAGE_SIZE,
  MULTITRACK_REF_IMAGE_SIZES,
  MULTITRACK_TASK_MODES,
  parseMultiTrackPreviewResolution,
  segmentDuration,
  type MultiTrackVideoMetadata,
  type SelectedMultiTrackSegment,
} from '@/lib/multitrack-utils'
import { useMultiTrackResolutionInput } from '@/hooks/use-multitrack-resolution-input'
import { useExpandedImagePreview } from '@/hooks/use-expanded-image-preview'
import { useT } from '@/lib/i18n'
import { mediaContentToViewUrl } from '@/lib/media-url'
import { computeSlotItems } from '@/lib/timeline-utils'
import {
  DEFAULT_SUBTITLE_SPEECH_SETTINGS,
  type SubtitleSpeechSettings,
} from '@/lib/subtitle-speech'
import {
  createTaskImage,
  canEnableSharedTaskImage,
  imageSelectorTab,
  imageSelectorValue,
  MAX_TASK_IMAGES,
  replaceSharedTaskImage,
  selectedImageSource,
  sharedTaskImageUpdates,
  splitSelectedTaskMedia,
  taskImageIdentity,
  taskImageSlotNumber,
  taskImagesFromContent,
  uploadTaskImageFile,
} from '@/lib/task-image-utils'
import {
  appendTaskMods, canShareTaskMod, MAX_TASK_MODS, replaceTaskMod, sharedTaskModUpdates, taskMods,
  type TaskModUpdate,
} from '@/lib/task-mod-utils'
import { loadBrowserVideoMetadata } from '@/lib/video-utils'
import { DEFAULT_SUBTITLE_STYLE } from '@/lib/subtitle-recognition'
import { invalidateMediaListCache } from '@/stores/media-list-store'
import type { MultiTrack, MultiTrackContinuityMode, MultiTrackRefImageSize, MultiTrackSegment, MultiTrackSegmentContent, MultiTrackSubtitleStyle, MultiTrackTaskImage, MultiTrackTaskMod, MultiTrackTaskMode, MultiTrackUserPromptVariant, TrackData } from '@/types/multitrack'
import { PreviewFloatingToolbar } from './PreviewFloatingToolbar'
import { PreviewAudioPlayback } from './PreviewAudioPlayback'
import { PanoramaImagePreview } from '@/components/widgets/panorama/PanoramaImagePreview'
import { TaskSegmentEditor } from './TaskSegmentEditor'
import { TaskRefModCard } from './TaskRefModCard'
import { TaskReferenceControls } from './TaskReferenceControls'
import { TaskReferenceActions, type TaskReferencePicker } from './TaskReferenceActions'
import { VideoPreview } from './VideoPreview'
import { SubtitleSettingsPanel } from './SubtitleSettingsPanel'

const SUBTITLE_SETTINGS_PANEL_TOOLBAR_INSET = 'calc(max(35%, 18rem) + 12px)'

interface PreviewAreaProps {
  data: TrackData
  windowTasks?: ReturnType<typeof getContextWindowTasks>
  currentTime: number
  selectedSegment: SelectedMultiTrackSegment | null
  isPlaying: boolean
  playbackNonce?: number
  node: unknown
  app?: unknown
  editingSubtitleSegmentId?: string | null
  onSubtitleEditRequestHandled?: () => void
  onSelectSegment?: (segmentId: string) => void
  onGlobalSettingsChange: (patch: Partial<Pick<TrackData, 'muted' | 'volume_db' | 'frame_rate'>>) => void
  onTrackAudioSettingsChange?: (trackId: string, patch: Partial<Pick<MultiTrack, 'audio_locked'>>) => void
  onSelectedSegmentContentChange: (patch: Partial<MultiTrackSegmentContent>) => void
  taskSegments?: MultiTrackSegment[]
  selectedTaskSegments?: MultiTrackSegment[]
  onTrackSegmentsContentChange?: (updates: Array<{ segmentId: string; patch: Partial<MultiTrackSegmentContent> }>) => void
  onTaskTrackSegmentsChange?: (segments: MultiTrackSegment[]) => void
  onSelectedSegmentDurationChange: (duration: number) => void
  onGenerateSubtitleSpeech?: (
    segment: MultiTrackSegment,
    settings: SubtitleSpeechSettings,
  ) => Promise<void>
}

interface ActiveTaskImages {
  index: number
  segmentId: string
  allImages: MultiTrackTaskImage[]
  mods: MultiTrackTaskMod[]
  images: Array<{ image: MultiTrackTaskImage; url?: string }>
}

interface ActiveTaskPrompt {
  index: number
  segmentId: string
  prompt: string
  taskMode: MultiTrackTaskMode
  content: MultiTrackSegmentContent
}

type PreviewLayoutMode = 'balanced' | 'image-large'

interface ExpandedTaskImageTarget {
  imageId: string
  segmentId: string
  source: 'active' | 'selected'
}

function moveTaskImage(
  images: MultiTrackTaskImage[],
  sourceId: string,
  targetId: string,
): MultiTrackTaskImage[] {
  const sourceIndex = images.findIndex((image) => image.id === sourceId)
  const targetIndex = images.findIndex((image) => image.id === targetId)
  if (sourceIndex < 0 || targetIndex < 0 || sourceIndex === targetIndex) return images

  const nextImages = [...images]
  const [movedImage] = nextImages.splice(sourceIndex, 1)
  nextImages.splice(targetIndex, 0, movedImage)
  return nextImages
}

function getActiveTaskImages(data: TrackData, currentTime: number): ActiveTaskImages | null {
  const currentFrame = getMultiTrackPreviewFrame(data, currentTime)

  for (const track of data.tracks) {
    if (track.type !== 'task') continue
    const index = track.segments.findIndex((segment) => (
      currentFrame >= segment.start_frame && currentFrame < segment.end_frame
    ))
    if (index < 0) continue

    const segment = track.segments[index]
    const allImages = taskImagesFromContent(segment.content.images)
    const images = allImages.map((image) => {
      const url = mediaContentToViewUrl({
        source_type: image.source_type ?? 'input',
        file_path: image.file_path,
        local_path: image.local_path,
        url: image.url,
        slot_name: image.slot_name,
      })
      return { image, url: url ?? undefined }
    })
    return { index, segmentId: segment.id, allImages, images, mods: taskMods(segment) }
  }

  return null
}

function getActiveTaskPrompt(data: TrackData, currentTime: number): ActiveTaskPrompt | null {
  const currentFrame = getMultiTrackPreviewFrame(data, currentTime)

  for (const track of data.tracks) {
    if (track.type !== 'task') continue
    const index = track.segments.findIndex((item) => (
      currentFrame >= item.start_frame && currentFrame < item.end_frame
    ))
    if (index < 0) continue
    const segment = track.segments[index]

    const prompt = getSelectedTaskUserPrompt(segment.content)
    return {
      index,
      segmentId: segment.id,
      prompt,
      taskMode: segment.content.task_mode ?? 'default',
      content: segment.content,
    }
  }

  return null
}

function getActiveSubtitleSegments(data: TrackData, currentTime: number): MultiTrackSegment[] {
  const currentFrame = getMultiTrackPreviewFrame(data, currentTime)
  return data.tracks.flatMap((track) => {
    if (track.type !== 'subtitle' || track.visible === false) return []
    return track.segments.filter((item) => (
      currentFrame >= item.start_frame && currentFrame < item.end_frame
    ))
  })
}

function clampSubtitleStyle(style: MultiTrackSubtitleStyle): MultiTrackSubtitleStyle {
  const width = Math.max(0.1, Math.min(1, style.width))
  const x = Math.max(0, Math.min(1 - width, style.x))
  return {
    ...style,
    font_size: Math.max(8, Math.min(96, style.font_size)),
    outline_color: style.outline_color || '#000000',
    background_opacity: Math.max(0, Math.min(1, style.background_opacity ?? 0.7)),
    x,
    y: Math.max(0, Math.min(0.95, style.y)),
    width,
  }
}

function isTransparentSubtitleBackground(backgroundColor: string): boolean {
  const value = backgroundColor.trim().toLowerCase()
  return value === 'transparent' || value === 'rgba(0, 0, 0, 0)' || value === 'rgba(0,0,0,0)'
}

function subtitleBackgroundColor(backgroundColor: string, opacity: number): string {
  if (isTransparentSubtitleBackground(backgroundColor)) return 'transparent'
  const alpha = Math.max(0, Math.min(1, opacity))
  const hex = backgroundColor.trim().match(/^#?([0-9a-fA-F]{6})$/)
  if (hex) {
    const raw = hex[1]
    const red = Number.parseInt(raw.slice(0, 2), 16)
    const green = Number.parseInt(raw.slice(2, 4), 16)
    const blue = Number.parseInt(raw.slice(4, 6), 16)
    return `rgba(${red}, ${green}, ${blue}, ${alpha})`
  }
  const rgb = backgroundColor.trim().match(/^rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*[0-9.]+)?\s*\)$/)
  if (rgb) return `rgba(${rgb[1]}, ${rgb[2]}, ${rgb[3]}, ${alpha})`
  return backgroundColor
}

function subtitleTextShadow(outlineColor: string): string {
  return [
    `1px 0 0 ${outlineColor}`,
    `-1px 0 0 ${outlineColor}`,
    `0 1px 0 ${outlineColor}`,
    `0 -1px 0 ${outlineColor}`,
    `1px 1px 0 ${outlineColor}`,
    `-1px 1px 0 ${outlineColor}`,
    `1px -1px 0 ${outlineColor}`,
    `-1px -1px 0 ${outlineColor}`,
  ].join(', ')
}

export function PreviewArea({
  data,
  windowTasks = [],
  currentTime,
  selectedSegment,
  isPlaying,
  playbackNonce = 0,
  node,
  app,
  editingSubtitleSegmentId,
  onSubtitleEditRequestHandled,
  onSelectSegment,
  onGlobalSettingsChange,
  onSelectedSegmentContentChange,
  onTrackAudioSettingsChange,
  taskSegments,
  selectedTaskSegments,
  onTrackSegmentsContentChange,
  onTaskTrackSegmentsChange,
  onSelectedSegmentDurationChange,
  onGenerateSubtitleSpeech,
}: Readonly<PreviewAreaProps>) {
  const t = useT()
  const draggedTaskImageIdRef = useRef<string | null>(null)
  const [expandedTaskImageTarget, setExpandedTaskImageTarget] = useState<ExpandedTaskImageTarget | null>(null)
  const expandedImagePreview = useExpandedImagePreview(
    expandedTaskImageTarget ? `${expandedTaskImageTarget.segmentId}:${expandedTaskImageTarget.imageId}` : null,
    () => setExpandedTaskImageTarget(null),
  )
  const [activeTaskPreviewImageId, setActiveTaskPreviewImageId] = useState<string | null>(null)
  const [reselectTaskImageId, setReselectTaskImageId] = useState<string | null>(null)
  const [previewLayoutMode, setPreviewLayoutMode] = useState<PreviewLayoutMode>('balanced')
  const [activeTaskPicker, setActiveTaskPicker] = useState<TaskReferencePicker | null>(null)
  const [activeTaskImageDragOver, setActiveTaskImageDragOver] = useState(false)
  const [editingTaskPrompt, setEditingTaskPrompt] = useState<{
    segmentId: string
    variant: MultiTrackUserPromptVariant
    text: string
  } | null>(null)
  const [editingSubtitle, setEditingSubtitle] = useState<{ segmentId: string; text: string } | null>(null)
  const [firstVideoMetadata, setFirstVideoMetadata] = useState<MultiTrackVideoMetadata | null>(null)
  const resolutionInput = useMultiTrackResolutionInput(node)
  const imageSlotItems = useMemo(
    () => computeSlotItems(node, app, 'image'),
    [node, app, activeTaskPicker, reselectTaskImageId],
  )
  const videoSegments = useMemo(() => (
    data.tracks
      .filter((track) => track.type === 'video')
      .flatMap((track) => track.segments)
  ), [data.tracks])
  const hasSegments = useMemo(
    () => data.tracks.some((track) => track.segments.length > 0),
    [data.tracks],
  )
  const firstVideoUrl = useMemo(() => {
    const firstVideoSegment = videoSegments.find((segment) => segment.content.media_type === 'video')
    if (!firstVideoSegment) return null
    return mediaContentToViewUrl({
      source_type: firstVideoSegment.content.source_type ?? 'input',
      file_path: firstVideoSegment.content.file_path,
      local_path: firstVideoSegment.content.local_path,
      url: firstVideoSegment.content.url,
      slot_name: firstVideoSegment.content.slot_name,
    })
  }, [videoSegments])
  const previewSelectedSegment = selectedSegment?.trackType === 'audio' ? null : selectedSegment
  const activeVideo = previewSelectedSegment?.trackType === 'task'
    ? null
    : getActivePreviewVideoSegment(data, currentTime, previewSelectedSegment?.trackType === 'video' ? previewSelectedSegment.segment.id : null, resolutionInput.format)
  const activeAudioSources = getActivePreviewAudioSources(data, currentTime, previewSelectedSegment)
  const activeTaskImages = previewSelectedSegment === null ? getActiveTaskImages(data, currentTime) : null
  const activeTaskPrompt = previewSelectedSegment === null ? getActiveTaskPrompt(data, currentTime) : null
  const previewTaskSegments = useMemo(
    () => data.tracks.filter((track) => track.type === 'task').flatMap((track) => track.segments),
    [data.tracks],
  )
  const activeSubtitleSegments = useMemo(() => {
    if (previewSelectedSegment?.trackType === 'task') return []
    const segments = getActiveSubtitleSegments(data, currentTime)
    if (previewSelectedSegment?.trackType !== 'subtitle') return segments
    const selectedSubtitle = previewSelectedSegment.segment
    const selectedIndex = segments.findIndex((segment) => segment.id === selectedSubtitle.id)
    if (selectedIndex < 0) return [...segments, selectedSubtitle]
    return segments.map((segment, index) => index === selectedIndex ? selectedSubtitle : segment)
  }, [currentTime, data, previewSelectedSegment])
  const resolution = parseMultiTrackPreviewResolution(resolutionInput, firstVideoMetadata)
  const selectedMediaDuration = selectedSegment?.trackType === 'video' || selectedSegment?.trackType === 'audio'
    ? frameToSeconds(segmentDuration(selectedSegment.segment), data.frame_rate)
    : null
  const selectedTrack = data.tracks.find((track) => track.id === selectedSegment?.trackId)
  const referenceVideo = resolutionInput.format === 'MiniMax'
    && selectedTrack?.type === 'video'
    && selectedTrack.audio_locked !== true
    && selectedSegment?.segment.content.media_type === 'video'
    ? selectedSegment.segment
    : undefined
  const selectedSubtitleStyle = selectedSegment?.trackType === 'subtitle'
    ? clampSubtitleStyle({
        ...DEFAULT_SUBTITLE_STYLE,
        ...selectedSegment.segment.content.subtitle_style,
      })
    : null
  const selectedSubtitleSpeechSettings = selectedSegment?.trackType === 'subtitle'
    ? {
        ...DEFAULT_SUBTITLE_SPEECH_SETTINGS,
        ...selectedSegment.segment.content.subtitle_speech,
      }
    : DEFAULT_SUBTITLE_SPEECH_SETTINGS
  const selectedTaskImages = selectedSegment?.trackType === 'task'
    ? selectedSegment.segment.content.images ?? []
    : []
  const expandedTaskImage = expandedTaskImageTarget?.source === 'selected'
    ? selectedTaskImages.find((image) => image.id === expandedTaskImageTarget.imageId) ?? null
    : expandedTaskImageTarget?.source === 'active'
      ? activeTaskImages?.allImages.find((image) => image.id === expandedTaskImageTarget.imageId) ?? null
      : null
  const activeTaskPreviewImage = activeTaskImages?.images.find(({ image }) => image.id === activeTaskPreviewImageId)
    ?? activeTaskImages?.images[0]
    ?? null
  const usesTaskImageOnlyPreview = Boolean(activeTaskImages && !activeVideo)
  const activeTaskImagePanelClassName = previewLayoutMode === 'image-large'
    ? 'w-32 flex-[0_0_8rem]'
    : 'w-20 flex-[0_0_5rem]'
  const activeTaskVideoPanelClassName = previewLayoutMode === 'image-large'
    ? 'h-full flex-none'
    : 'h-full flex-none'
  const previewMediaGroupClassName = selectedSubtitleStyle
    ? 'mx-auto flex h-full min-h-24 w-full max-w-full items-stretch justify-center gap-0'
    : usesTaskImageOnlyPreview
    ? 'mx-auto flex h-full min-h-24 w-full max-w-full items-center justify-center gap-3'
    : 'mx-auto flex h-full min-h-24 w-fit max-w-full items-center justify-center gap-3'

  useEffect(() => {
    setExpandedTaskImageTarget(null)
  }, [selectedSegment?.segment.id])

  useEffect(() => {
    if (!editingSubtitleSegmentId) return
    const segment = activeSubtitleSegments.find((item) => item.id === editingSubtitleSegmentId)
    if (!segment) return
    setEditingSubtitle({
      segmentId: segment.id,
      text: segment.content.text ?? '',
    })
    onSubtitleEditRequestHandled?.()
  }, [activeSubtitleSegments, editingSubtitleSegmentId, onSubtitleEditRequestHandled])

  useEffect(() => {
    if (!activeTaskImages) {
      setActiveTaskPreviewImageId(null)
      return
    }
    if (activeTaskImages.images.some(({ image }) => image.id === activeTaskPreviewImageId)) return
    setActiveTaskPreviewImageId(activeTaskImages.images[0]?.image.id ?? null)
  }, [activeTaskImages, activeTaskPreviewImageId])

  useEffect(() => {
    setActiveTaskPicker(null)
    setReselectTaskImageId(null)
  }, [activeTaskImages?.segmentId])

  useEffect(() => {
    if (!activeTaskPrompt) {
      setEditingTaskPrompt(null)
      return
    }
    const activeVariant = activeTaskPrompt.content.user_prompt_variant === 'b' ? 'b' : 'a'
    if (
      editingTaskPrompt?.segmentId === activeTaskPrompt.segmentId
      && editingTaskPrompt.variant === activeVariant
    ) return
    setEditingTaskPrompt(null)
  }, [activeTaskPrompt, editingTaskPrompt?.segmentId, editingTaskPrompt?.variant])

  useEffect(() => {
    if (expandedTaskImageTarget?.source === 'active' && expandedTaskImageTarget.segmentId !== activeTaskImages?.segmentId) {
      setExpandedTaskImageTarget(null)
    }
  }, [expandedTaskImageTarget, activeTaskImages?.segmentId])

  useEffect(() => {
    if (!firstVideoUrl) {
      setFirstVideoMetadata(null)
      return
    }

    let cancelled = false
    loadBrowserVideoMetadata(firstVideoUrl)
      .then((metadata) => {
        if (!cancelled) setFirstVideoMetadata({ width: metadata.width, height: metadata.height })
      })
      .catch((error: unknown) => {
        console.error('[PreviewArea] failed to read first video metadata:', error)
        if (!cancelled) setFirstVideoMetadata(null)
      })

    return () => {
      cancelled = true
    }
  }, [firstVideoUrl])

  function handleActiveTaskImageReorderDrop(targetImageId: string) {
    if (!activeTaskImages) return
    const sourceId = draggedTaskImageIdRef.current
    draggedTaskImageIdRef.current = null
    if (!sourceId) return
    onTrackSegmentsContentChange?.([{
      segmentId: activeTaskImages.segmentId,
      patch: { images: moveTaskImage(activeTaskImages.allImages, sourceId, targetImageId) },
    }])
  }

  function handleActiveTaskImageDelete(imageId: string) {
    if (!activeTaskImages) return
    const image = activeTaskImages.allImages.find((item) => item.id === imageId)
    if (image?.shared_reference === true) {
      const segments = taskSegments && taskSegments.length > 0
        ? taskSegments
        : data.tracks.filter((track) => track.type === 'task').flatMap((track) => track.segments)
      const identity = taskImageIdentity(image)
      onTrackSegmentsContentChange?.(sharedTaskImageUpdates(segments, image, false).map((update) => ({
        segmentId: update.segmentId,
        patch: {
          images: update.segmentId === activeTaskImages.segmentId
            ? update.images.filter((item) => taskImageIdentity(item) !== identity)
            : update.images,
        },
      })))
      return
    }
    onTrackSegmentsContentChange?.([{
      segmentId: activeTaskImages.segmentId,
      patch: {
        images: activeTaskImages.allImages.filter((item) => item.id !== imageId),
      },
    }])
  }

  function handleActiveTaskImageSharedChange(image: MultiTrackTaskImage, enabled: boolean) {
    const segments = taskSegments && taskSegments.length > 0
      ? taskSegments
      : activeTaskImages
        ? data.tracks
            .filter((track) => track.type === 'task')
            .flatMap((track) => track.segments)
        : []
    if (segments.length === 0 || (enabled && !canEnableSharedTaskImage(segments, image))) return
    onTrackSegmentsContentChange?.(sharedTaskImageUpdates(segments, image, enabled).map((update) => ({
      segmentId: update.segmentId,
      patch: { images: update.images },
    })))
  }

  function handleActiveTaskImageMutedChange(imageId: string, muted: boolean) {
    if (!activeTaskImages) return
    onTrackSegmentsContentChange?.([{
      segmentId: activeTaskImages.segmentId,
      patch: {
        images: activeTaskImages.allImages.map((image) => (
          image.id === imageId ? { ...image, muted } : image
        )),
      },
    }])
  }

  function hasDraggedImageFile(dataTransfer: DataTransfer): boolean {
    const files = Array.from(dataTransfer.files)
    if (files.some((file) => file.type.startsWith('image/'))) return true
    return Array.from(dataTransfer.items ?? []).some((item) => item.kind === 'file' && item.type.startsWith('image/'))
  }

  function handleActiveTaskImageDragEnter(event: React.DragEvent<HTMLDivElement | HTMLButtonElement>) {
    if (!event.dataTransfer || !hasDraggedImageFile(event.dataTransfer)) return
    event.preventDefault()
    setActiveTaskImageDragOver(true)
  }

  function handleActiveTaskImageDragOver(event: React.DragEvent<HTMLDivElement | HTMLButtonElement>) {
    if (!event.dataTransfer || !hasDraggedImageFile(event.dataTransfer)) return
    event.preventDefault()
    setActiveTaskImageDragOver(true)
  }

  function handleActiveTaskImageDragLeave(event: React.DragEvent<HTMLDivElement | HTMLButtonElement>) {
    const relatedTarget = event.relatedTarget
    if (relatedTarget instanceof Node && event.currentTarget.contains(relatedTarget)) return
    setActiveTaskImageDragOver(false)
  }

  async function handleActiveTaskImageDrop(event: React.DragEvent<HTMLDivElement | HTMLButtonElement>) {
    event.preventDefault()
    setActiveTaskImageDragOver(false)
    if (!event.dataTransfer || !activeTaskImages) return
    const remainingSlots = MAX_TASK_IMAGES - activeTaskImages.allImages.length
    if (remainingSlots <= 0) return
    const files = Array.from(event.dataTransfer.files)
      .filter((file) => file.type.startsWith('image/'))
      .slice(0, remainingSlots)
    if (files.length === 0) return

    const results = await Promise.allSettled(files.map((file) => uploadTaskImageFile(file)))
    const uploaded = results.flatMap((result) => {
      if (result.status === 'fulfilled') return [result.value]
      console.error('[PreviewArea] failed to upload active task image:', result.reason)
      return []
    })
    if (uploaded.length === 0) return
    invalidateMediaListCache('inputs')
    onTrackSegmentsContentChange?.([{
      segmentId: activeTaskImages.segmentId,
      patch: { images: [...activeTaskImages.allImages, ...uploaded] },
    }])
  }

  function handleActiveTaskSelectedMedia(filePath: string, source?: 'input' | 'output' | 'local') {
    if (!activeTaskImages) return
    const remainingSlots = MAX_TASK_IMAGES - activeTaskImages.allImages.length
    if (remainingSlots <= 0) return
    const selectedPaths = splitSelectedTaskMedia(filePath).slice(0, remainingSlots)
    const sourceType = selectedImageSource(filePath, source)
    const nextImages = selectedPaths.map((path) => createTaskImage(path, sourceType))
    if (nextImages.length === 0) return
    onTrackSegmentsContentChange?.([{
      segmentId: activeTaskImages.segmentId,
      patch: { images: [...activeTaskImages.allImages, ...nextImages] },
    }])
    setActiveTaskPicker(null)
  }

  function handleActiveTaskImageReplacement(
    image: MultiTrackTaskImage,
    value: string,
    source?: 'input' | 'output' | 'local',
  ) {
    const [path] = splitSelectedTaskMedia(value)
    if (!path || !activeTaskImages) return
    const { segmentId, allImages } = activeTaskImages
    const replacement = { ...createTaskImage(path, selectedImageSource(path, source)), id: image.id }
    const updates = image.shared_reference
      ? replaceSharedTaskImage(taskSegments?.length ? taskSegments : previewTaskSegments, segmentId, image, replacement)
      : [{ segmentId, images: allImages.map((item) => item.id === image.id ? replacement : item) }]
    onTrackSegmentsContentChange?.(updates.map(({ segmentId, images }) => ({ segmentId, patch: { images } })))
    setReselectTaskImageId(null)
  }

  function handleTaskPromptInput(text: string) {
    if (!editingTaskPrompt || !activeTaskPrompt) return
    setEditingTaskPrompt({ ...editingTaskPrompt, text })
    onTrackSegmentsContentChange?.([{
      segmentId: editingTaskPrompt.segmentId,
      patch: getSelectedTaskUserPromptPatch(activeTaskPrompt.content, text),
    }])
  }

  function commitTaskPromptEditing() {
    setEditingTaskPrompt(null)
  }

  function handleActiveTaskModeChange(segmentId: string, taskMode: MultiTrackTaskMode) {
    onTrackSegmentsContentChange?.([{
      segmentId,
      patch: { task_mode: taskMode },
    }])
  }

  function handleActiveTaskContinuityModeChange(
    segmentId: string,
    continuityMode: MultiTrackContinuityMode,
  ) {
    onTrackSegmentsContentChange?.([{
      segmentId,
      patch: { continuity_mode: continuityMode },
    }])
  }

  function handleActiveTaskRefImageSizeChange(
    segmentId: string,
    refImageSize: MultiTrackRefImageSize,
  ) {
    onTrackSegmentsContentChange?.([{
      segmentId,
      patch: { ref_image_size: refImageSize },
    }])
  }

  function commitSubtitleEditing() {
    if (!editingSubtitle) return
    if (selectedSegment?.trackType === 'subtitle' && selectedSegment.segment.id === editingSubtitle.segmentId) {
      onSelectedSegmentContentChange({ text: editingSubtitle.text })
    } else {
      onTrackSegmentsContentChange?.([{
        segmentId: editingSubtitle.segmentId,
        patch: { text: editingSubtitle.text },
      }])
    }
    setEditingSubtitle(null)
  }

  function renderActiveTaskImagePreview(
    image: MultiTrackTaskImage,
    url: string | undefined,
    imageName: string,
    imageIndex: number,
    className: string,
  ) {
    if (!url) {
      return (
        <div
          data-testid={`task-preview-slot-image-${image.id}`}
          className={`${className} flex items-center justify-center bg-muted/30 px-2 text-center text-[9px] text-muted-foreground`}
        >
          {image.source_type === 'slot'
            ? t('mediaSelector.slotImage', { n: taskImageSlotNumber(image, imageIndex) })
            : imageName}
        </div>
      )
    }
    return image.panorama_view ? (
      <PanoramaImagePreview
        imageId={image.id}
        imageUrl={url}
        alt={imageName}
        view={image.panorama_view}
        className={className}
      />
    ) : (
      <img
        className={className}
        src={url}
        alt={imageName}
        draggable={false}
      />
    )
  }

  function updateActiveTaskMods(mods: MultiTrackTaskMod[]) {
    if (!activeTaskImages) return
    applyTaskModUpdates([{ segmentId: activeTaskImages.segmentId, mods }])
  }

  function applyTaskModUpdates(updates: TaskModUpdate[]) {
    if (!updates.length) return
    onTrackSegmentsContentChange?.(updates.map(({ segmentId, mods }) => ({ segmentId, patch: { mods } })))
  }

  function handleActiveTaskSelectedMods(value: string) {
    if (!activeTaskImages) return
    const mods = appendTaskMods(activeTaskImages.mods, splitSelectedTaskMedia(value))
    if (mods !== activeTaskImages.mods) updateActiveTaskMods(mods)
    setActiveTaskPicker(null)
  }

  function handleActiveTaskModSharedChange(mod: MultiTrackTaskMod, enabled: boolean, remove = false) {
    if (!activeTaskImages) return
    if (enabled && !canShareTaskMod(previewTaskSegments, mod)) return
    const updates = sharedTaskModUpdates(previewTaskSegments, mod, enabled, remove ? activeTaskImages.segmentId : undefined)
    applyTaskModUpdates(updates)
  }

  function renderActiveTaskMods(className: string, layout: 'flow' | 'split') {
    if (!activeTaskImages) return null
    const { mods, segmentId } = activeTaskImages
    return mods.map((mod, index) => (
      <TaskRefModCard
        key={`${segmentId}:${mod.id}`}
        mod={mod}
        index={index + 1}
        className={className}
        layout={layout}
        canShare={mod.shared_reference === true || canShareTaskMod(previewTaskSegments, mod)}
        onReselect={(path) => {
          const updates = replaceTaskMod(previewTaskSegments, segmentId, mod, path)
          if (!updates) return false
          applyTaskModUpdates(updates)
          return true
        }}
        onShare={() => handleActiveTaskModSharedChange(mod, mod.shared_reference !== true)}
        onMute={() => updateActiveTaskMods(
          mods.map((item) => item.id === mod.id ? { ...item, muted: !item.muted } : item),
        )}
        onDelete={() => {
          if (mod.shared_reference) handleActiveTaskModSharedChange(mod, false, true)
          else updateActiveTaskMods(mods.filter((item) => item.id !== mod.id))
        }}
      />
    ))
  }

  function renderActiveTaskReferenceAddSlot(className: string) {
    if (!activeTaskImages) return null
    const imageCount = activeTaskImages.allImages.length
    const modCount = activeTaskImages.mods.length
    if (imageCount >= MAX_TASK_IMAGES && modCount >= MAX_TASK_MODS) return null
    return (
      <Popover open={activeTaskPicker !== null} onOpenChange={(open) => { if (!open) setActiveTaskPicker(null) }}>
        <PopoverAnchor asChild>
          <div
            data-testid={imageCount + modCount === 0 ? 'task-preview-empty-add-image' : 'task-preview-add-image'}
            className={`flex shrink-0 items-center rounded-md border border-dashed p-2 text-image-tile-foreground transition-colors ${
              activeTaskImageDragOver ? 'border-primary bg-accent/20' : 'border-border'
            } ${className}`}
            onDragEnter={handleActiveTaskImageDragEnter}
            onDragOver={handleActiveTaskImageDragOver}
            onDragLeave={handleActiveTaskImageDragLeave}
            onDrop={handleActiveTaskImageDrop}
          >
            <TaskReferenceActions
              imageCount={imageCount}
              modCount={modCount}
              openPicker={activeTaskPicker}
              onPick={setActiveTaskPicker}
              showHeading={selectedSegment !== null || !activeVideo}
            />
          </div>
        </PopoverAnchor>
        {activeTaskPicker && (
          <PopoverContent className="w-auto p-0" align="end">
            {activeTaskPicker === 'mod' ? (
              <MediaSelector
                key="add-mod"
                value=""
                mediaType="mod"
                allowMultipleSelection
                maxSelectionCount={MAX_TASK_MODS - modCount}
                onChange={handleActiveTaskSelectedMods}
              />
            ) : (
              <MediaSelector
                key="add-image"
                value=""
                mediaType="image"
                allowMultipleSelection
                maxSelectionCount={MAX_TASK_IMAGES - imageCount}
                slotItems={imageSlotItems}
                onChange={handleActiveTaskSelectedMedia}
              />
            )}
          </PopoverContent>
        )}
      </Popover>
    )
  }

  function renderActiveTaskImageThumbnail(
    image: MultiTrackTaskImage,
    url: string | undefined,
    imageIndex: number,
    selected: boolean,
    className = 'aspect-square w-full',
    showControls = true,
    layout: 'thumbnail' | 'flow' = 'thumbnail',
  ) {
    if (!activeTaskImages) return null
    const imageName = image.file_name ?? image.file_path ?? image.local_path ?? image.url ?? image.slot_name ?? image.id
    const borderClass = image.shared_reference
      ? (image.muted === true ? 'border-highlight opacity-50' : 'border-highlight')
      : selected
        ? 'border-primary'
        : 'border-border'
    return (
      <div
        key={`${activeTaskImages.segmentId}:${image.id}`}
        data-testid={`task-preview-image-${image.id}`}
        className={`group/task-image relative shrink-0 cursor-pointer overflow-hidden rounded-sm border bg-black ${borderClass} ${className}`}
        draggable
        onDragStart={() => {
          draggedTaskImageIdRef.current = image.id
        }}
        onDragEnd={() => {
          draggedTaskImageIdRef.current = null
        }}
        onDragOver={(event) => event.preventDefault()}
        onDrop={() => handleActiveTaskImageReorderDrop(image.id)}
      >
        <Popover open={reselectTaskImageId === image.id} onOpenChange={(open) => {
          if (open) {
            setReselectTaskImageId(image.id)
            setActiveTaskPreviewImageId(image.id)
          } else {
            setReselectTaskImageId((current) => current === image.id ? null : current)
          }
        }}>
          <PopoverTrigger asChild>
            <Button
              type="button"
              variant="ghost"
              className={layout === 'flow' && url
                ? 'h-full w-auto max-w-full rounded-none p-0 hover:bg-transparent'
                : 'h-full w-full rounded-none p-0 hover:bg-transparent'}
              aria-label={imageName}
            >
              {renderActiveTaskImagePreview(
                image,
                url,
                imageName,
                imageIndex,
                layout === 'flow' && url
                  ? `h-full w-auto max-w-full object-contain transition-opacity ${image.muted === true ? 'opacity-40' : ''}`
                  : `h-full w-full object-contain transition-opacity ${image.muted === true ? 'opacity-40' : ''}`,
              )}
            </Button>
          </PopoverTrigger>
          <PopoverContent className="w-auto p-0" align="end">
            <MediaSelector
              value={imageSelectorValue(image)}
              mediaType="image"
              defaultTab={imageSelectorTab(image)}
              maxSelectionCount={1}
              slotItems={imageSlotItems}
              onChange={(path, source) => handleActiveTaskImageReplacement(image, path, source)}
            />
          </PopoverContent>
        </Popover>
        {showControls ? renderActiveTaskImageControls(image, imageName, layout === 'flow' ? 'flow' : 'split', Boolean(url)) : null}
      </div>
    )
  }

  function renderSubtitleOverlay(activeSegment: MultiTrackSegment) {
    const selected = selectedSegment?.segment.id === activeSegment.id && selectedSegment.trackType === 'subtitle'
    const style = clampSubtitleStyle({
      ...DEFAULT_SUBTITLE_STYLE,
      ...activeSegment.content.subtitle_style,
    })
    const editing = editingSubtitle?.segmentId === activeSegment.id ? editingSubtitle : null
    const renderedBackgroundColor = subtitleBackgroundColor(style.background_color, style.background_opacity)
    const hasSubtitleBackground = !isTransparentSubtitleBackground(renderedBackgroundColor)
    const updateStyle = (patch: Partial<MultiTrackSubtitleStyle>) => {
      if (!selected) return
      onSelectedSegmentContentChange({
        subtitle_style: clampSubtitleStyle({
          ...style,
          ...patch,
        }),
      })
    }

    function handleOverlayMouseDown(event: React.MouseEvent<HTMLDivElement>) {
      if (editing) {
        event.stopPropagation()
        return
      }
      event.preventDefault()
      event.stopPropagation()
      if (!selected) {
        onSelectSegment?.(activeSegment.id)
        return
      }

      const previewRect = event.currentTarget.closest('[data-multitrack-preview-area]')?.getBoundingClientRect()
      if (!previewRect) return
      const previewWidth = previewRect.width
      const previewHeight = previewRect.height
      const startX = event.clientX
      const startY = event.clientY
      const startStyle = style

      function handleMove(moveEvent: MouseEvent) {
        updateStyle({
          x: startStyle.x + ((moveEvent.clientX - startX) / previewWidth),
          y: startStyle.y + ((moveEvent.clientY - startY) / previewHeight),
        })
      }

      function handleUp() {
        globalThis.removeEventListener('mousemove', handleMove)
        globalThis.removeEventListener('mouseup', handleUp)
      }

      globalThis.addEventListener('mousemove', handleMove)
      globalThis.addEventListener('mouseup', handleUp)
    }

    function handleSubtitleDoubleClick(event: React.MouseEvent<HTMLDivElement>) {
      event.preventDefault()
      event.stopPropagation()
      onSelectSegment?.(activeSegment.id)
      setEditingSubtitle({
        segmentId: activeSegment.id,
        text: activeSegment.content.text ?? '',
      })
    }

    function handleResizeMouseDown(edge: 'left' | 'right', event: React.MouseEvent<HTMLSpanElement>) {
      if (!selected) return
      event.preventDefault()
      event.stopPropagation()
      const previewRect = event.currentTarget.closest('[data-multitrack-preview-area]')?.getBoundingClientRect()
      if (!previewRect) return
      const previewWidth = previewRect.width
      const startX = event.clientX
      const startStyle = style

      function handleMove(moveEvent: MouseEvent) {
        const delta = (moveEvent.clientX - startX) / previewWidth
        if (edge === 'left') {
          const nextX = startStyle.x + delta
          updateStyle({
            x: nextX,
            width: startStyle.width - delta,
          })
          return
        }
        updateStyle({ width: startStyle.width + delta })
      }

      function handleUp() {
        globalThis.removeEventListener('mousemove', handleMove)
        globalThis.removeEventListener('mouseup', handleUp)
      }

      globalThis.addEventListener('mousemove', handleMove)
      globalThis.addEventListener('mouseup', handleUp)
    }

    return (
      <div
        data-testid="subtitle-preview-overlay"
        className={`absolute z-10 text-center leading-snug ${selected ? 'ring-1 ring-primary cursor-move' : 'cursor-pointer'}`}
        style={{
          left: `${(style.x + style.width / 2) * 100}%`,
          top: `${style.y * 100}%`,
          width: 'max-content',
          maxWidth: `${style.width * 100}%`,
          transform: 'translateX(-50%)',
          color: style.color,
          fontSize: style.font_size,
          textShadow: subtitleTextShadow(style.outline_color || '#000000'),
        }}
        onMouseDown={handleOverlayMouseDown}
        onDoubleClick={handleSubtitleDoubleClick}
      >
        {editing ? (
          <Input
            data-testid="subtitle-preview-editor"
            autoFocus
            aria-label={t('multitrack.editSubtitle')}
            value={editing.text}
            className={`inline-block h-auto max-w-full rounded-sm border-primary px-3 py-1.5 text-center leading-snug text-inherit shadow-none focus-visible:ring-1 ${hasSubtitleBackground ? 'shadow-sm' : ''}`}
            style={{
              width: `${Math.max(editing.text.length + 2, 5)}em`,
              backgroundColor: renderedBackgroundColor,
              color: style.color,
              fontSize: style.font_size,
              textShadow: subtitleTextShadow(style.outline_color || '#000000'),
            }}
            onMouseDown={(event) => event.stopPropagation()}
            onClick={(event) => event.stopPropagation()}
            onDoubleClick={(event) => event.stopPropagation()}
            onChange={(event) => setEditingSubtitle({ ...editing, text: event.currentTarget.value })}
            onBlur={commitSubtitleEditing}
            onKeyDown={(event) => {
              if (event.key === 'Enter') {
                event.preventDefault()
                commitSubtitleEditing()
              }
              if (event.key === 'Escape') {
                event.preventDefault()
                setEditingSubtitle(null)
              }
            }}
          />
        ) : (
          <span
            data-testid="subtitle-preview-text"
            className={`inline-block max-w-full whitespace-pre-wrap break-words rounded-sm px-2 py-1 ${hasSubtitleBackground ? 'shadow-sm' : ''}`}
            style={{
              backgroundColor: renderedBackgroundColor,
            }}
          >
            {activeSegment.content.text}
          </span>
        )}
        {selected ? (
          <>
            <span
              className="absolute left-0 top-0 h-full w-1 cursor-ew-resize bg-primary"
              onMouseDown={(event) => handleResizeMouseDown('left', event)}
            />
            <span
              className="absolute right-0 top-0 h-full w-1 cursor-ew-resize bg-primary"
              onMouseDown={(event) => handleResizeMouseDown('right', event)}
            />
          </>
        ) : null}
      </div>
    )
  }

  function renderActiveTaskImageControls(
    image: MultiTrackTaskImage,
    imageName: string,
    layout: 'split' | 'flow',
    previewAvailable = true,
  ) {
    if (!activeTaskImages) return null
    const segmentId = activeTaskImages.segmentId
    const sharedImageSegments = taskSegments?.length ? taskSegments : previewTaskSegments
    const canShare = image.shared_reference === true || canEnableSharedTaskImage(sharedImageSegments, image)

    return (
      <TaskReferenceControls
        layout={layout}
        shared={image.shared_reference}
        muted={image.muted}
        canShare={canShare}
        canPreview={previewAvailable}
        share={{
          label: t(image.shared_reference ? 'multitrack.disableSharedReference' : 'multitrack.enableSharedReference'),
          tooltip: t(canShare ? 'multitrack.sharedImageReferenceTooltip' : 'multitrack.sharedImageLimitTooltip'),
          onClick: () => handleActiveTaskImageSharedChange(image, image.shared_reference !== true),
        }}
        mute={{
          label: t(image.muted ? 'multitrack.includeImage' : 'multitrack.bypassImage'),
          tooltip: t(image.muted ? 'multitrack.includeImageTooltip' : 'multitrack.bypassImageTooltip'),
          testId: `task-preview-image-muted-${image.id}`,
          onClick: () => handleActiveTaskImageMutedChange(image.id, image.muted !== true),
        }}
        preview={{
          label: t('multitrack.previewImage'),
          onClick: () => setExpandedTaskImageTarget({ imageId: image.id, segmentId, source: 'active' }),
        }}
        remove={{
          label: `${t('multitrack.deleteImage')} ${imageName}`,
          tooltip: t('multitrack.deleteImage'),
          onClick: () => handleActiveTaskImageDelete(image.id),
        }}
      />
    )
  }

  function renderActiveTaskPromptBar() {
    if (!activeTaskPrompt) return null
    const editing = editingTaskPrompt?.segmentId === activeTaskPrompt.segmentId ? editingTaskPrompt : null
    const promptText = editing?.text ?? activeTaskPrompt.prompt
    const hasPromptText = promptText.trim().length > 0
    const layoutLabel = previewLayoutMode === 'image-large'
      ? t('multitrack.previewLayoutBalanced')
      : t('multitrack.previewLayoutImageLarge')

    return (
      <div
        data-testid="task-prompt-overlay"
        className={`flex w-full editing ${ editing ? 'items-end' : 'items-center'} bg-background/70 px-2 text-primary-foreground`}
      >
        { !usesTaskImageOnlyPreview ? (<TooltipProvider>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                type="button"
                size="icon"
                variant="ghost"
                className="h-6 w-6 shrink-0 cursor-pointer rounded-none text-primary [&_svg]:!size-3"
                aria-label={layoutLabel}
                onClick={(event) => {
                  event.stopPropagation()
                  setPreviewLayoutMode((mode) => mode === 'balanced' ? 'image-large' : 'balanced')
                }}
              >
              {previewLayoutMode === 'image-large' ? <PanelRight /> : <PanelLeft />}
              </Button>
            </TooltipTrigger>
            <TooltipContent side="top">{layoutLabel}</TooltipContent>
          </Tooltip>
        </TooltipProvider>
        ) : null}
        {editing ? (
          <Textarea
            data-testid="task-prompt-editor"
            autoFocus
            aria-label={t('multitrack.userPrompt')}
            placeholder={t('multitrack.promptPlaceholder')}
            className="min-h-24 flex-1 resize-none border-none bg-transparent px-1 py-0 text-[9px] leading-4 text-primary shadow-none focus-visible:ring-0"
            value={editing.text}
            onMouseDown={(event) => event.stopPropagation()}
            onClick={(event) => event.stopPropagation()}
            onDoubleClick={(event) => event.stopPropagation()}
            onChange={(event) => handleTaskPromptInput(event.currentTarget.value)}
            onBlur={commitTaskPromptEditing}
            onKeyDown={(event) => {
              if (event.key === 'Escape') {
                event.preventDefault()
                setEditingTaskPrompt(null)
              }
              if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
                event.preventDefault()
                commitTaskPromptEditing()
              }
            }}
          />
        ) : (
          <div
            data-testid="task-prompt-text"
            className={`min-w-0 flex-1 truncate px-1 text-[9px] leading-4 ${
              hasPromptText ? 'text-primary' : 'text-muted-foreground'
            }`}
            title={hasPromptText ? activeTaskPrompt.prompt : t('multitrack.promptPlaceholder')}
            onDoubleClick={(event) => {
              event.preventDefault()
              event.stopPropagation()
              setEditingTaskPrompt({
                segmentId: activeTaskPrompt.segmentId,
                variant: activeTaskPrompt.content.user_prompt_variant === 'b' ? 'b' : 'a',
                text: activeTaskPrompt.prompt,
              })
            }}
          >
            {hasPromptText ? activeTaskPrompt.prompt : t('multitrack.promptPlaceholder')}
          </div>
        )}
        <span className="shrink-0 px-1 text-[9px] leading-4 text-secondary">|</span>
        {resolutionInput.format === 'MiniMax' && activeTaskPrompt.taskMode !== 'passthrough' && activeTaskPrompt.index > 0 && (
          <>
            <Select
              value={activeTaskPrompt.content.continuity_mode ?? MULTITRACK_DEFAULT_CONTINUITY_MODE}
              disabled={!onTrackSegmentsContentChange}
              onValueChange={(value) => handleActiveTaskContinuityModeChange(
                activeTaskPrompt.segmentId,
                value as MultiTrackContinuityMode,
              )}
            >
              <TooltipProvider delayDuration={300}>
                <Tooltip>
                  <TooltipTrigger asChild>
                    <SelectTrigger
                      data-testid="task-continuity-mode-select"
                      data-multitrack-guide-target="continuity-mode"
                      aria-label={t('multitrack.continuityMode')}
                      className="h-5 min-h-0 w-24 shrink-0 cursor-pointer border-none bg-transparent px-1 text-[9px] leading-4 text-primary shadow-none focus-visible:ring-1 focus-visible:ring-ring [&_svg]:size-3"
                      onClick={(event) => event.stopPropagation()}
                      onDoubleClick={(event) => event.stopPropagation()}
                    >
                      <SelectValue />
                    </SelectTrigger>
                  </TooltipTrigger>
                  <TooltipContent side="top" className="max-w-80 whitespace-pre-line">
                    {t('multitrack.continuityModeTooltip')}
                  </TooltipContent>
                </Tooltip>
              </TooltipProvider>
              <SelectContent>
                {MULTITRACK_CONTINUITY_MODES.map((continuityMode) => (
                  <SelectItem key={continuityMode} value={continuityMode} disabled={continuityMode === 'context_window'
                    && (!windowTasks.some((task) => task.id === activeTaskPrompt.segmentId)
                      || windowTasks.some((task) => task.id === activeTaskPrompt.segmentId && !task.canJoin))}>
                    <span className="text-[10px]">{t(`multitrackContinuityModes.${continuityMode}`)}</span>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <span className="shrink-0 px-1 text-[9px] leading-4 text-secondary">|</span>
          </>
        )}
        {resolutionInput.format === 'MiniMax'  && ['ref','edit'].includes(activeTaskPrompt.taskMode) && (
          <>
            <Select
              value={activeTaskPrompt.content.ref_image_size ?? MULTITRACK_DEFAULT_REF_IMAGE_SIZE}
              disabled={!onTrackSegmentsContentChange}
              onValueChange={(value) => handleActiveTaskRefImageSizeChange(
                activeTaskPrompt.segmentId,
                value as MultiTrackRefImageSize,
              )}
            >
              <TooltipProvider delayDuration={300}>
                <Tooltip>
                  <TooltipTrigger asChild>
                    <SelectTrigger
                      data-testid="task-ref-image-size-select"
                      aria-label={t('multitrack.refImageSize')}
                      className="h-5 min-h-0 w-16 shrink-0 cursor-pointer border-none bg-transparent px-1 text-[9px] leading-4 text-primary shadow-none focus-visible:ring-1 focus-visible:ring-ring [&_svg]:size-3"
                      onClick={(event) => event.stopPropagation()}
                      onDoubleClick={(event) => event.stopPropagation()}
                    >
                      <SelectValue />
                    </SelectTrigger>
                  </TooltipTrigger>
                  <TooltipContent side="top">{t('multitrack.refImageSizeTooltip')}</TooltipContent>
                </Tooltip>
              </TooltipProvider>
              <SelectContent>
                {MULTITRACK_REF_IMAGE_SIZES.map((refImageSize) => (
                  <SelectItem key={refImageSize} value={refImageSize}>
                    <span className="text-[10px]">{t(`multitrackRefImageSizes.${refImageSize}`)}</span>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <span className="shrink-0 px-1 text-[9px] leading-4 text-secondary">|</span>
          </>
        )}
        <Select
          value={activeTaskPrompt.taskMode}
          disabled={!onTrackSegmentsContentChange}
          onValueChange={(value) => handleActiveTaskModeChange(
            activeTaskPrompt.segmentId,
            value as MultiTrackTaskMode,
          )}
        >
          <TooltipProvider delayDuration={300}>
            <Tooltip>
              <TooltipTrigger asChild>
                <SelectTrigger
                  data-testid="task-mode-select"
                  data-multitrack-guide-target="generation-type"
                  aria-label={t('multitrack.taskMode')}
                  className="h-5 min-h-0 w-12 shrink-0 cursor-pointer border-none bg-transparent px-1 text-[9px] leading-4 text-primary shadow-none focus-visible:ring-1 focus-visible:ring-ring [&_svg]:size-3"
                  onClick={(event) => event.stopPropagation()}
                  onDoubleClick={(event) => event.stopPropagation()}
                >
                  <SelectValue />
                </SelectTrigger>
              </TooltipTrigger>
              <TooltipContent side="top">{t('multitrack.taskModeTooltip')}</TooltipContent>
            </Tooltip>
          </TooltipProvider>
          <SelectContent>
            {MULTITRACK_TASK_MODES.filter((taskMode) => taskMode !== 'passthrough' || resolutionInput.format === 'MiniMax').map((taskMode) => (
              <SelectItem key={taskMode} value={taskMode}>
                <span className="text-[10px]">
                  {getMultiTrackTaskModeLabel(taskMode, t)}
                </span>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
    )
  }

  function renderEmptyPreview() {
    const trackGuides = [
      [ListTree, 'multitrack.emptyTaskTrack', 'multitrack.emptyTaskTrackPurpose'],
      [Clapperboard, 'multitrack.emptyVideoTrack', 'multitrack.emptyVideoTrackPurpose'],
      [Volume2, 'multitrack.emptyAudioTrack', 'multitrack.emptyAudioTrackPurpose'],
      [Captions, 'multitrack.emptySubtitleTrack', 'multitrack.emptySubtitleTrackPurpose'],
    ] as const
    const featureGuides = [
      [TaskMarkerIcon, 'multitrack.emptyTaskMarkers', 'multitrack.emptyTaskMarkersPurpose'],
      [GalleryHorizontalEnd, 'multitrack.emptyTaskOverview', 'multitrack.emptyTaskOverviewPurpose'],
    ] as const

    return (
      <div
        data-testid="multitrack-empty-preview"
        className="flex h-full w-full flex-col items-center justify-center px-6 py-5 text-center"
      >
        <Clapperboard className="mb-2 h-9 w-9 text-muted-foreground" aria-hidden="true" />
        <h3 className="text-sm font-semibold text-foreground">
          {t('multitrack.emptyPreviewTitle')}
        </h3>
        <p className="mt-1 text-xs text-muted-foreground">
          {t('multitrack.emptyPreviewDescription')}
        </p>
        <dl className="mt-4 grid max-w-xl grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 text-left text-[11px] leading-4">
          {trackGuides.map(([Icon, trackKey, purposeKey]) => (
            <div key={trackKey} className="contents">
              <dt className="flex items-center gap-1.5 font-medium text-foreground">
                <Icon className="h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
                <span>{t(trackKey)}</span>
              </dt>
              <dd className="text-muted-foreground">{t(purposeKey)}</dd>
            </div>
          ))}
        </dl>
        <div
          data-testid="multitrack-empty-preview-features"
          className="mt-4 flex max-w-2xl items-start justify-center gap-5 border-t border-border pt-3 text-left"
        >
          {featureGuides.map(([Icon, titleKey, purposeKey]) => (
            <div key={titleKey} className="flex max-w-xs items-start gap-2">
              <Icon className="mt-0.5 h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
              <p className="text-[11px] leading-4 text-muted-foreground">
                <span className="font-medium text-foreground">{t(titleKey)}</span>
                <span className="block">{t(purposeKey)}</span>
              </p>
            </div>
          ))}
        </div>
      </div>
    )
  }

  function renderExpandedTaskImage(image: MultiTrackTaskImage) {
    const imageUrl = mediaContentToViewUrl({
      source_type: image.source_type ?? 'input',
      file_path: image.file_path,
      local_path: image.local_path,
      url: image.url,
      slot_name: image.slot_name,
    })
    if (!imageUrl) return null
    const imageName = image.file_name ?? image.file_path ?? image.local_path ?? image.url ?? image.id

    return (
      <div
        data-testid="task-image-expanded-preview"
        data-zoom={expandedImagePreview.zoom.toFixed(2)}
        className="absolute inset-0 z-30 flex items-center justify-center overflow-hidden bg-black p-3 pt-12"
        onWheel={expandedImagePreview.onWheel}
      >
        <Button
          type="button"
          variant="secondary"
          className="absolute left-2 top-2 z-20 h-8 cursor-pointer gap-1.5 px-2.5 text-xs"
          aria-label={t('multitrack.backToPreview')}
          onClick={() => setExpandedTaskImageTarget(null)}
        >
          <ArrowLeft className="h-4 w-4" />
          <span>{t('multitrack.backToPreview')}</span>
        </Button>
        <span className="pointer-events-none absolute right-2 top-2 z-20 rounded bg-background/70 px-2 py-1 text-[10px] tabular-nums text-foreground">
          {Math.round(expandedImagePreview.zoom * 100)}%
        </span>
        <img
          ref={expandedImagePreview.imageRef}
          src={imageUrl}
          alt={imageName}
          className="max-h-full max-w-full object-contain transition-transform duration-100 ease-out"
          style={{
            transform: `scale(${expandedImagePreview.zoom})`,
            transformOrigin: `${expandedImagePreview.origin.x}% ${expandedImagePreview.origin.y}%`,
          }}
          draggable={false}
        />
      </div>
    )
  }

  if (selectedSegment?.trackType === 'task') {
    return (
      <div
        data-multitrack-preview-area
        className="relative flex min-h-24 w-full min-w-0 max-w-full flex-1 overflow-hidden rounded-sm bg-background"
        onClick={(event) => event.stopPropagation()}
      >
        {expandedTaskImage ? (
          renderExpandedTaskImage(expandedTaskImage)
        ) : (
          <TaskSegmentEditor
            segment={selectedSegment.segment}
            windowTasks={windowTasks}
            node={node}
            app={app}
            trackSegments={taskSegments}
            selectedSegments={selectedTaskSegments}
            windowSelectionUpdates={selectedTaskSegments && getContextWindowSelectionUpdates(data, selectedTaskSegments)}
            videoSegments={videoSegments}
            mediaTracks={data.tracks.filter((track) => track.type === 'audio' || track.type === 'video')}
            frameRate={data.frame_rate}
            totalFrames={data.total_length}
            imageIndexOffset={resolutionInput.format === 'MiniMax' ? 1 : 0}
            format={resolutionInput.format}
            onContentChange={onSelectedSegmentContentChange}
            onTrackSegmentsContentChange={onTrackSegmentsContentChange}
            onTrackSegmentsChange={onTaskTrackSegmentsChange}
            onDurationChange={onSelectedSegmentDurationChange}
            onOpenImagePreview={(imageId) => setExpandedTaskImageTarget({
              imageId,
              segmentId: selectedSegment.segment.id,
              source: 'selected',
            })}
          />
        )}
      </div>
    )
  }

  return (
    <div
      data-multitrack-preview-area
      className="relative flex min-h-24 w-full min-w-0 max-w-full flex-1 items-center justify-center overflow-hidden rounded-sm text-xs text-muted-foreground bg-background"
      onClick={(event) => event.stopPropagation()}
    >
      {expandedTaskImage && expandedTaskImageTarget?.source === 'active'
        ? renderExpandedTaskImage(expandedTaskImage)
        : null}
      {selectedSegment === null && resolution.mode === 'megapixels' ? (
        <Badge
          data-testid="multitrack-preview-resolution-badge"
          variant="outline"
          className="pointer-events-none absolute right-2 top-2 z-30 flex items-baseline gap-1.5 border-border bg-background/90 px-2 py-1 text-foreground shadow-sm backdrop-blur"
        >
          <span className="text-[9px] font-normal text-muted-foreground">
            {t('multitrack.currentResolution')}
          </span>
          <span className="text-[11px] font-semibold tabular-nums">
            {resolution.width} × {resolution.height}
          </span>
        </Badge>
      ) : null}
      <div className="flex h-full min-h-24 w-full flex-col items-center justify-center gap-0.5">
        {!hasSegments ? renderEmptyPreview() : null}
        <div className={!hasSegments ? 'hidden' : `min-w-0 ${previewMediaGroupClassName}`}>
          {usesTaskImageOnlyPreview && activeTaskImages ? (
            <>
              <div
                data-testid="task-preview-images"
                data-layout="flow"
                className="flex h-full min-h-0 w-full flex-wrap content-center items-center justify-center gap-2 overflow-y-auto p-2"
              >
                {renderActiveTaskMods('h-40 w-40 shrink-0', 'flow')}
                {activeTaskImages.images.map(({ image, url }, imageIndex) => (
                  renderActiveTaskImageThumbnail(
                    image,
                    url,
                    imageIndex,
                    image.id === activeTaskPreviewImage?.image.id,
                    image.source_type === 'slot' && !url
                      ? 'h-40 w-40 aspect-square'
                      : 'h-40 w-fit max-w-full',
                    true,
                    'flow',
                  )
                ))}
                {renderActiveTaskReferenceAddSlot('h-40 w-40 aspect-square')}
              </div>
              {activeSubtitleSegments.map((segment) => (
                <div key={segment.id}>
                  {renderSubtitleOverlay(segment)}
                </div>
              ))}
            </>
          ) : activeTaskImages && (
            <div
              data-testid="task-preview-images"
              className={`flex max-h-full shrink-0 flex-col gap-2 overflow-hidden transition-all duration-300 ease-in-out ${activeTaskImagePanelClassName}`}
            >
              <div className="shrink-0 text-center text-[10px] font-medium text-foreground pt-2">
                {t('multitrack.previewTaskLabel', { n: activeTaskImages.index })}
              </div>
              <div className="flex min-h-0 flex-col gap-2 overflow-y-auto pb-2">
                {renderActiveTaskMods('w-full shrink-0', 'split')}
                {activeTaskImages.images.map(({ image, url }, imageIndex) => {
                  return renderActiveTaskImageThumbnail(image, url, imageIndex, image.id === activeTaskPreviewImage?.image.id)
                })}
                {renderActiveTaskReferenceAddSlot('aspect-square h-auto min-h-fit w-full')}
              </div>
            </div>
          )}
          {!usesTaskImageOnlyPreview ? (
            <div
              className={selectedSubtitleStyle
                ? 'relative flex h-auto min-h-0 min-w-0 max-h-full flex-1 self-center flex-col items-center justify-center overflow-hidden'
                : `min-w-0 transition-all duration-300 ease-in-out ${activeTaskImages ? activeTaskVideoPanelClassName : 'h-full flex-[1_1_100%]'}`
              }
              style={selectedSubtitleStyle
                ? { aspectRatio: `${resolution.width} / ${resolution.height}` }
                : undefined}
            >
              <VideoPreview
                activeVideo={activeVideo}
                resolution={resolution}
                isPlaying={isPlaying}
                playbackNonce={playbackNonce}
                muted
                volume={0}
                frameRate={data.frame_rate}
                className={selectedSubtitleStyle ? 'absolute inset-0 h-full w-full' : undefined}
              >
                {activeSubtitleSegments.map((segment) => (
                  <div key={segment.id}>
                    {renderSubtitleOverlay(segment)}
                  </div>
                ))}
              </VideoPreview>
            </div>
          ) : null}
          {selectedSegment?.trackType === 'subtitle' && selectedSubtitleStyle ? (
            <SubtitleSettingsPanel
              text={selectedSegment.segment.content.text ?? ''}
              style={selectedSubtitleStyle}
              onTextChange={(text) => onSelectedSegmentContentChange({ text })}
              onStyleChange={(patch) => {
                onSelectedSegmentContentChange({
                  subtitle_style: clampSubtitleStyle({
                    ...selectedSubtitleStyle,
                    ...patch,
                  }),
                })
              }}
              speechSettings={selectedSubtitleSpeechSettings}
              onSpeechSettingsChange={(settings) => onSelectedSegmentContentChange({ subtitle_speech: settings })}
              onGenerateSpeech={(settings) => onGenerateSubtitleSpeech?.(selectedSegment.segment, settings) ?? Promise.resolve()}
            />
          ) : null}
        </div>
        {hasSegments ? renderActiveTaskPromptBar() : null}
      </div>
      <PreviewAudioPlayback sources={activeAudioSources} isPlaying={isPlaying} playbackNonce={playbackNonce} />
      <PreviewFloatingToolbar
        globalMuted={data.muted === true}
        globalVolumeDb={data.volume_db ?? 0}
        frameRate={data.frame_rate}
        selectedMediaVolumeDb={selectedSegment?.trackType === 'video' || selectedSegment?.trackType === 'audio'
          ? selectedSegment.segment.content.volume_db ?? 0
          : null}
        selectedMediaMuted={selectedSegment?.trackType === 'video' || selectedSegment?.trackType === 'audio'
          ? selectedSegment.segment.content.muted === true
          : false}
        selectedMediaDuration={selectedMediaDuration}
        referenceVideo={referenceVideo}
        selectedTrackAudioLocked={selectedTrack?.audio_locked === true}
        onSelectedTrackAudioSettingsChange={selectedSegment && onTrackAudioSettingsChange
          ? (patch) => onTrackAudioSettingsChange(selectedSegment.trackId, patch)
          : undefined}
        rightInset={selectedSubtitleStyle
          ? SUBTITLE_SETTINGS_PANEL_TOOLBAR_INSET
          : 12}
        onGlobalSettingsChange={onGlobalSettingsChange}
        onSelectedSegmentContentChange={onSelectedSegmentContentChange}
        onSelectedSegmentDurationChange={onSelectedSegmentDurationChange}
      />
    </div>
  )
}
