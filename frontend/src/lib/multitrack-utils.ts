import type {
  MultiTrack,
  MultiTrackContinuityMode,
  MultiTrackRefImageSize,
  MultiTrackSegment,
  MultiTrackSegmentContent,
  MultiTrackSourceType,
  MultiTrackTaskMode,
  MultiTrackTaskMarker,
  MultiTrackType,
  TrackData,
} from '@/types/multitrack'
import { uuid } from './uuid'
import { activeTaskImages, synchronizeSharedTaskImages } from './task-image-utils'
import { synchronizeSharedTaskMods, taskMods } from './task-mod-utils'

export const MULTITRACK_DEFAULT_FRAME_RATE = 24
export const MULTITRACK_DEFAULT_TOTAL_LENGTH = 120
export const MULTITRACK_MIN_DURATION_SECONDS = 5
export function multiTrackTaskModes(format?: string) {
  return MULTITRACK_TASK_MODES.filter(mode => format === 'Magi'
    ? mode === 'default' || mode === 'ref'
    : mode !== 'passthrough' || format === 'MiniMax')
}

export const MULTITRACK_TASK_MODES = ['default', 'ref', 'edit', 'l2v', 'passthrough'] as const
export const MULTITRACK_DEFAULT_TASK_MODE: MultiTrackTaskMode = 'default'
export const MULTITRACK_CONTINUITY_MODES = ['shot', 'context', 'context_drift', 'context_window'] as const
export function multiTrackContinuityModes(format?: string) {
  return MULTITRACK_CONTINUITY_MODES.filter(mode => format !== 'Magi' || mode === 'shot' || mode === 'context_window')
}

export const MULTITRACK_DEFAULT_CONTINUITY_MODE: MultiTrackContinuityMode = 'shot'
export const MULTITRACK_CONTEXT_OVERLAP_OPTIONS = [5, 22, 39, 56, 73, 90] as const
export type MultiTrackContextOverlapFrames = (typeof MULTITRACK_CONTEXT_OVERLAP_OPTIONS)[number]
export const MULTITRACK_DEFAULT_CONTEXT_OVERLAP_FRAMES: MultiTrackContextOverlapFrames = 22
export const MULTITRACK_REF_IMAGE_SIZES = ['match', 'max'] as const
export const MULTITRACK_DEFAULT_REF_IMAGE_SIZE: MultiTrackRefImageSize = 'match'
export const MULTITRACK_DEFAULT_VOLUME_DB = 0
export const MULTITRACK_MIN_VOLUME_DB = -20
export const MULTITRACK_MAX_VOLUME_DB = 6
export const MULTITRACK_MEDIA_TRACK_LIMIT = 3
export const MAGI_FRAME_RATES = [12.5, 25] as const
export const MULTITRACK_FRAME_RATE_OPTIONS = [16, 20, 24, 25, 30, 50, 60] as const

export function getMultiTrackTrackHeight(type: string, taskOverview = false): number {
  if (type === 'task') return taskOverview ? 64 : 30
  if (type === 'subtitle') return 30
  return 64
}

export function createMultiTrackVideoContent(
  filePath: string,
  sourceType: MultiTrackSourceType,
): MultiTrackSegmentContent & { source_type: MultiTrackSourceType } {
  const normalizedSourceType = filePath.startsWith('__slot__:')
    ? 'slot'
    : sourceType === 'input' && /^https?:\/\//i.test(filePath)
      ? 'url'
      : sourceType
  const slotName = normalizedSourceType === 'slot'
    ? filePath.replace(/^__slot__:/, '')
    : undefined
  return {
    media_type: 'video',
    source_type: normalizedSourceType,
    file_path: normalizedSourceType === 'input' || normalizedSourceType === 'output' ? filePath : undefined,
    local_path: normalizedSourceType === 'local' ? filePath : undefined,
    url: normalizedSourceType === 'url' ? filePath : undefined,
    ...(slotName ? { slot_name: slotName } : {}),
    file_name: slotName ?? filePath.split(/[\\/]/).pop() ?? filePath,
  }
}

export function createMultiTrackAudioContent(
  filePath: string,
  sourceType: MultiTrackSourceType,
): MultiTrackSegmentContent & { source_type: MultiTrackSourceType } {
  const normalizedSourceType = filePath.startsWith('__slot__:')
    ? 'slot'
    : sourceType === 'input' && /^https?:\/\//i.test(filePath)
      ? 'url'
      : sourceType
  return {
    media_type: 'audio',
    source_type: normalizedSourceType,
    file_path: normalizedSourceType === 'input' || normalizedSourceType === 'output' ? filePath : undefined,
    local_path: normalizedSourceType === 'local' ? filePath : undefined,
    url: normalizedSourceType === 'url' ? filePath : undefined,
    slot_name: normalizedSourceType === 'slot' ? filePath.replace(/^__slot__:/, '') : undefined,
    file_name: normalizedSourceType === 'slot'
      ? filePath.replace(/^__slot__:/, '')
      : filePath.split(/[\\/]/).pop() ?? filePath,
    muted: false,
    volume_db: MULTITRACK_DEFAULT_VOLUME_DB,
  }
}

export function calculateReplacementAudioEndFrame(
  segment: Pick<MultiTrackSegment, 'start_frame' | 'end_frame'>,
  replacementDuration: number,
  frameRate: number,
): number {
  const currentDuration = Math.max(1, segment.end_frame - segment.start_frame)
  const replacementDurationFrames = Math.max(1, snapSecondsToFrame(replacementDuration, frameRate))
  return segment.start_frame + Math.min(currentDuration, replacementDurationFrames)
}

export const MULTITRACK_TRACK_COLORS: Record<MultiTrack['type'], string> = {
  task: 'var(--multitrack-task-bg)',
  video: 'var(--primary)',
  audio: 'var(--highlight)',
  subtitle: 'var(--accent)',
}

export function getMultiTrackTaskModeLabel(
  mode: MultiTrackTaskMode,
  t: (path: string) => string,
): string {
  return t(`multitrackTaskModes.${mode}`)
}

export function getMultiTrackTaskType(
  mode: MultiTrackTaskMode,
  imageCount: number,
  hasVideoInRange: boolean,
): string {
  if (mode === 'passthrough') return 'passthrough'
  if (mode === 'l2v') return 'l2v'
  if (mode === 'ref') return hasVideoInRange ? 'rv2v' : 'r2v'
  if (mode === 'edit') return imageCount > 0 ? 'vi2v' : 'v2v'
  if (imageCount <= 0) return 't2v'
  if (imageCount === 1) return 'i2v'
  if (imageCount === 2) return 'fl2v'
  return 'fmlf2v'
}

export interface MergeSelectedTaskSegmentsResult {
  tracks: MultiTrack[]
  mergedSegmentId: string
}

export function mergeSelectedTaskSegments(
  tracks: MultiTrack[],
  selectedSegmentIds: Set<string>,
): MergeSelectedTaskSegmentsResult | null {
  if (selectedSegmentIds.size < 2) return null

  const matchingTracks = tracks.filter((track) => (
    track.type === 'task'
    && track.segments.some((segment) => selectedSegmentIds.has(segment.id))
  ))
  if (matchingTracks.length !== 1) return null

  const track = matchingTracks[0]
  const orderedSegments = [...track.segments].sort((left, right) => left.start_frame - right.start_frame)
  const selectedIndexes = orderedSegments.flatMap((segment, index) => (
    selectedSegmentIds.has(segment.id) ? [index] : []
  ))
  if (selectedIndexes.length !== selectedSegmentIds.size || selectedIndexes.length < 2) return null
  const firstIndex = selectedIndexes[0]
  const lastIndex = selectedIndexes[selectedIndexes.length - 1]
  if (lastIndex - firstIndex + 1 !== selectedIndexes.length) return null

  const selectedSegments = orderedSegments.slice(firstIndex, lastIndex + 1)
  const firstSegment = selectedSegments[0]
  const contentSource = selectedSegments.find((segment) => (
    getSelectedTaskUserPrompt(segment.content).trim().length > 0
    || activeTaskImages(segment.content.images).length > 0
  )) ?? firstSegment
  const modSource = taskMods(contentSource).length
    ? contentSource
    : selectedSegments.find((segment) => taskMods(segment).length > 0)
  const mergedSegment: MultiTrackSegment = {
    ...firstSegment,
    start_frame: firstSegment.start_frame,
    end_frame: selectedSegments[selectedSegments.length - 1].end_frame,
    content: {
      ...contentSource.content,
      ...(modSource ? { mods: taskMods(modSource) } : {}),
    },
  }
  const mergedIds = new Set(selectedSegments.map((segment) => segment.id))
  const nextSegments = orderedSegments.flatMap((segment) => {
    if (segment.id === firstSegment.id) return [mergedSegment]
    return mergedIds.has(segment.id) ? [] : [segment]
  })

  return {
    tracks: tracks.map((candidate) => candidate.id === track.id
      ? { ...candidate, segments: nextSegments }
      : candidate),
    mergedSegmentId: mergedSegment.id,
  }
}

export function secondsToFrame(time: number, frameRate: number): number {
  if (frameRate <= 0) return 0
  return Math.round(time * frameRate)
}

export function frameToSeconds(frame: number, frameRate: number): number {
  if (frameRate <= 0) return 0
  return frame / frameRate
}

export function clampMultiTrackVolumeDb(value: number): number {
  if (!Number.isFinite(value)) return MULTITRACK_DEFAULT_VOLUME_DB
  return Math.max(MULTITRACK_MIN_VOLUME_DB, Math.min(MULTITRACK_MAX_VOLUME_DB, value))
}

export function multiTrackDbToLinearGain(value: number): number {
  return 10 ** ((Number.isFinite(value) ? value : MULTITRACK_DEFAULT_VOLUME_DB) / 20)
}

function normalizedVolumeDb(volumeDb: unknown): number {
  const db = finiteNumber(volumeDb)
  return db === null ? MULTITRACK_DEFAULT_VOLUME_DB : clampMultiTrackVolumeDb(db)
}

export function formatMultiTrackDurationTimecode(duration: number, frameRate: number): string {
  const safeFrameRate = frameRate > 0 ? frameRate : MULTITRACK_DEFAULT_FRAME_RATE
  const totalFrames = Math.max(0, Math.round(duration * safeFrameRate))
  const totalSeconds = Math.floor(totalFrames / safeFrameRate)
  const minutes = Math.floor(totalSeconds / 60)
  const seconds = totalSeconds % 60
  const frames = totalFrames - Math.ceil(totalSeconds * safeFrameRate)
  return [minutes, seconds, frames].map((value) => value.toString().padStart(2, '0')).join(':')
}

export function parseMultiTrackDurationTimecode(value: string, frameRate: number): number | null {
  if (!Number.isFinite(frameRate) || frameRate <= 0) return null
  const match = /^(\d{2,}):([0-5]\d):(\d{2})$/.exec(value.trim())
  if (!match) return null

  const minutes = Number.parseInt(match[1], 10)
  const seconds = Number.parseInt(match[2], 10)
  const frames = Number.parseInt(match[3], 10)
  // At 12.5 fps consecutive seconds contain 13 and 12 frame starts.
  const second = minutes * 60 + seconds
  const frame = Math.ceil(second * frameRate) + frames
  if (frame >= Math.ceil((second + 1) * frameRate)) return null
  const duration = frame / frameRate
  return duration > 0 ? duration : null
}

export function formatMultiTrackTime(
  frame: number,
  options: { frameRate?: number; showFrames?: boolean; showHours?: boolean } = {},
): string {
  const frameRate = options.frameRate && options.frameRate > 0 ? options.frameRate : 0
  const totalFrames = Math.max(0, options.showFrames ? Math.round(frame) : Math.floor(frame))
  const totalSeconds = options.showFrames && frameRate > 0
    ? Math.floor(totalFrames / frameRate)
    : frameRate > 0
      ? Math.floor(totalFrames / frameRate)
      : Math.floor(totalFrames)
  const hours = Math.floor(totalSeconds / 3600)
  const minutes = Math.floor((totalSeconds % 3600) / 60)
  const wholeSeconds = totalSeconds % 60
  const displayedMinutes = options.showHours === false ? Math.floor(totalSeconds / 60) : minutes
  const minutesLabel = displayedMinutes.toString().padStart(2, '0')
  const secondsLabel = wholeSeconds.toString().padStart(2, '0')

  if (options.showFrames && frameRate > 0) {
    const frameLabel = (totalFrames - Math.ceil(totalSeconds * frameRate)).toString().padStart(2, '0')
    if (options.showHours !== false && hours > 0) {
      return `${hours.toString().padStart(2, '0')}:${minutesLabel}:${secondsLabel}:${frameLabel}`
    }
    return `${minutesLabel}:${secondsLabel}:${frameLabel}`
  }

  if (options.showHours !== false && hours > 0) {
    return `${hours.toString().padStart(2, '0')}:${minutesLabel}:${secondsLabel}`
  }
  return `${minutesLabel}:${secondsLabel}`
}

export function snapTimeToFrame(time: number, frameRate: number): number {
  void frameRate
  return Math.max(0, Math.round(time))
}

export function snapMultiTrackResizeTime(
  data: TrackData,
  segmentId: string,
  edge: 'start' | 'end',
  nextTime: number,
  brakeDistanceFrames: number,
  currentTime?: number,
): number {
  const selected = data.tracks
    .flatMap((track) => track.segments)
    .find((segment) => segment.id === segmentId)
  if (!selected) return nextTime

  const requestedFrame = snapTimeToFrame(nextTime, data.frame_rate)
  const safeBrakeDistance = Math.max(0, Math.round(brakeDistanceFrames))
  if (safeBrakeDistance <= 0) return requestedFrame

  const candidates = new Set<number>([0, data.total_length])
  if (typeof currentTime === 'number' && Number.isFinite(currentTime)) {
    candidates.add(snapTimeToFrame(currentTime, data.frame_rate))
  }
  for (const track of data.tracks) {
    for (const segment of track.segments) {
      if (segment.id === segmentId) continue
      candidates.add(segment.start_frame)
      candidates.add(segment.end_frame)
    }
  }

  const oppositeEdgeFrame = edge === 'start' ? selected.end_frame : selected.start_frame
  let closestFrame = requestedFrame
  let closestDistance = safeBrakeDistance + 1
  for (const candidate of candidates) {
    if (edge === 'start' && candidate >= oppositeEdgeFrame) continue
    if (edge === 'end' && candidate <= oppositeEdgeFrame) continue
    const distance = Math.abs(requestedFrame - candidate)
    if (distance > safeBrakeDistance || distance >= closestDistance) continue
    closestFrame = candidate
    closestDistance = distance
  }

  return closestFrame
}

export function snapMultiTrackMoveStartTime(
  data: TrackData,
  segmentId: string,
  nextStartTime: number,
  brakeDistanceFrames: number,
  currentTime?: number,
): number {
  const selected = data.tracks
    .flatMap((track) => track.segments)
    .find((segment) => segment.id === segmentId)
  if (!selected) return nextStartTime

  const requestedFrame = snapTimeToFrame(nextStartTime, data.frame_rate)
  const safeBrakeDistance = Math.max(0, Math.round(brakeDistanceFrames))
  if (safeBrakeDistance <= 0) return requestedFrame
  const duration = segmentDuration(selected)
  const requestedEndFrame = requestedFrame + duration

  const candidates = new Set<number>([0, data.total_length])
  if (typeof currentTime === 'number' && Number.isFinite(currentTime)) {
    candidates.add(snapTimeToFrame(currentTime, data.frame_rate))
  }
  for (const track of data.tracks) {
    for (const segment of track.segments) {
      if (segment.id === segmentId) continue
      candidates.add(segment.start_frame)
    }
  }

  let closestFrame = requestedFrame
  let closestDistance = safeBrakeDistance + 1
  for (const candidate of candidates) {
    const startDistance = Math.abs(requestedFrame - candidate)
    if (startDistance <= safeBrakeDistance && startDistance < closestDistance) {
      closestFrame = candidate
      closestDistance = startDistance
    }

    const endDistance = Math.abs(requestedEndFrame - candidate)
    const snappedStartFrame = candidate - duration
    if (snappedStartFrame < 0 || endDistance > safeBrakeDistance || endDistance >= closestDistance) continue
    closestFrame = snappedStartFrame
    closestDistance = endDistance
  }

  return closestFrame
}

export function snapSecondsToFrame(seconds: number, frameRate: number): number {
  return Math.max(0, secondsToFrame(seconds, frameRate))
}

export function remapFrameToRate(frame: number, fromFrameRate: number, toFrameRate: number): number {
  return snapSecondsToFrame(frameToSeconds(frame, fromFrameRate), toFrameRate)
}

export function segmentDuration(segment: MultiTrackSegment): number {
  return Math.max(0, segment.end_frame - segment.start_frame)
}

export function calculateTotalLength(
  tracks: MultiTrack[],
  frameRate: number = MULTITRACK_DEFAULT_FRAME_RATE,
): number {
  const safeFrameRate = Math.max(1, frameRate)
  const minimumLength = Math.round(MULTITRACK_MIN_DURATION_SECONDS * safeFrameRate)
  const maxEnd = calculateMaxSegmentEnd(tracks)
  return maxEnd > 0 ? maxEnd : minimumLength
}

export const calculateTotalDuration = calculateTotalLength

function calculateMaxSegmentEnd(tracks: MultiTrack[]): number {
  return tracks
    .flatMap((track) => track.segments)
    .reduce((max, segment) => Math.max(max, segment.end_frame), 0)
}

function rangesOverlap(startA: number, endA: number, startB: number, endB: number): boolean {
  return startA < endB && endA > startB
}

function isMultiTrackTaskMode(value: unknown): value is MultiTrackTaskMode {
  return typeof value === 'string' && (MULTITRACK_TASK_MODES as readonly string[]).includes(value)
}

function normalizeTaskMode(value: unknown): MultiTrackTaskMode {
  return isMultiTrackTaskMode(value) ? value : MULTITRACK_DEFAULT_TASK_MODE
}

function normalizeContinuityMode(value: unknown): MultiTrackContinuityMode {
  if (value === 'context_swap') return 'context_drift'
  return typeof value === 'string' && (MULTITRACK_CONTINUITY_MODES as readonly string[]).includes(value)
    ? value as MultiTrackContinuityMode
    : MULTITRACK_DEFAULT_CONTINUITY_MODE
}

export function getContextWindowTasks(
  data: TrackData,
  continuityModes?: ReadonlyMap<string, MultiTrackContinuityMode>,
  magi = false,
) {
  const tasks = data.tracks.filter((track) => track.type === 'task').flatMap((track) => track.segments)
    .sort((a, b) => a.start_frame - b.start_frame)
  const timelineEnd = data.tracks.reduce((end, track) => (
    track.segments.reduce((trackEnd, segment) => Math.max(trackEnd, segment.end_frame), end)
  ), 0) || data.total_length
  const markerFrames = [...new Set((data.task_markers ?? []).map((marker) => marker.frame))]
    .filter((frame) => frame > 0 && frame <= timelineEnd).sort((a, b) => a - b)
  const boundaries = [0, ...markerFrames]
  if ((boundaries.at(-1) ?? 0) < timelineEnd) boundaries.push(timelineEnd)
  const entries = markerFrames.length > 0 && tasks.length > 0
    ? boundaries.slice(1).map((end, index) => {
        const start = boundaries[index]
        const overlap = (task: MultiTrackSegment) => Math.max(0,
          Math.min(end, task.end_frame) - Math.max(start, task.start_frame))
        const task = tasks.reduce((best, candidate) => overlap(candidate) > overlap(best) ? candidate : best)
        return { task, start, end }
      })
    : tasks.map((task) => ({ task, start: task.start_frame, end: task.end_frame }))
  const continuityMode = ({ task }: typeof entries[number]) => (
    continuityModes?.get(task.id) ?? task.content.continuity_mode
  )

  let segmentNumber = 0
  let childNumber = 1
  let windowStart = entries[0]
  return entries.map((entry, index) => {
    const previous = entries[index - 1]
    const earlier = entries[index - 2]
    const previousChild = earlier != null && continuityMode(previous) === 'context_window'
    const duration = (item: typeof entry) => item.end - item.start
    const root = previousChild ? windowStart : previous
    const windowLength = root ? 5 + Math.max(0, Math.round((duration(root) - 5) / 17)) * 17 : 0
    const rootMode = root && continuityMode(root)
    const canJoin = magi
      ? root != null && previous != null && (rootMode ?? 'shot') === 'shot'
        && (entry.task.content.task_mode ?? 'default') === (root.task.content.task_mode ?? 'default')
        && entry.start === previous.end && duration(entry) === duration(root)
        && duration(root) * 2 > (data.frame_rate === 25 ? 34 : 33)
      : root != null && previous != null && windowLength >= 22
      && entry.end - root.start > windowLength
      && entry.task.content.task_mode !== 'passthrough' && previous.task.content.task_mode !== 'passthrough'
      && (root === entries[0] || (rootMode !== 'context_drift' && rootMode !== 'context_swap'))
      && (!previousChild || duration(previous) === duration(earlier))
    const isChild = index > 0 && continuityMode(entry) === 'context_window'
    if (isChild) childNumber += 1
    else {
      segmentNumber += 1
      childNumber = 1
      windowStart = entry
    }
    return {
      id: entry.task.id, end: entry.end, segmentNumber, isChild, canJoin,
      label: isChild ? `${segmentNumber}-${childNumber}` : String(segmentNumber),
    }
  })
}

export function getContextWindowSelectionUpdates(data: TrackData, selected: MultiTrackSegment[], magi = false) {
  if (selected.length < 2) return undefined

  const selectedById = new Map(selected.map((task) => [task.id, task]))
  const tasks = getContextWindowTasks(data)
  const start = tasks.findIndex((task) => selectedById.has(task.id))
  if (start < 0) return undefined
  const selectedTasks = tasks.filter((task) => selectedById.has(task.id))
  if (new Set(selectedTasks.map((task) => task.id)).size !== selected.length
    || !selectedTasks.every((task, index) => task === tasks[start + index])) return undefined

  const rootId = tasks[start].id
  const rootMode = selectedById.get(rootId)?.content.continuity_mode
  const modes = new Map<string, MultiTrackContinuityMode>()
  if (rootMode === 'context_window' || (start > 0 && (rootMode === 'context_drift' || rootMode === 'context_swap'))) {
    modes.set(rootId, MULTITRACK_DEFAULT_CONTINUITY_MODE)
  }
  for (const task of selectedTasks) {
    if (task.id !== rootId) modes.set(task.id, 'context_window')
  }

  const planned = getContextWindowTasks(data, modes, magi)
  const group = planned[start].segmentNumber
  if (selectedTasks.some((_, index) => planned[start + index].segmentNumber !== group)
    || planned.some((task) => task.segmentNumber === group && task.isChild && !task.canJoin)) return undefined

  return Array.from(modes, ([segmentId, continuity_mode]) => ({ segmentId, patch: { continuity_mode } }))
}

function normalizeRefImageSize(value: unknown): MultiTrackRefImageSize {
  return typeof value === 'string' && (MULTITRACK_REF_IMAGE_SIZES as readonly string[]).includes(value)
    ? value as MultiTrackRefImageSize
    : MULTITRACK_DEFAULT_REF_IMAGE_SIZE
}

export function normalizeContextOverlapFrames(value: unknown): MultiTrackContextOverlapFrames {
  if (typeof value === 'number' && Number.isInteger(value)) {
    const exact = MULTITRACK_CONTEXT_OVERLAP_OPTIONS.find((option) => option === value)
    if (exact !== undefined) return exact
  }
  return MULTITRACK_DEFAULT_CONTEXT_OVERLAP_FRAMES
}

export function isContextOverlapContinuityMode(mode: MultiTrackContinuityMode | undefined): boolean {
  return mode === 'context' || mode === 'context_drift' || mode === 'context_swap'
}

export function isJointTask(segment: MultiTrackSegment, next?: MultiTrackSegment): boolean {
  return segment.content.task_mode !== 'passthrough' && (
    segment.content.joint_decode === true || (
      next?.content.joint_decode === true && next.content.task_mode !== 'passthrough'
      && isContextOverlapContinuityMode(next.content.continuity_mode)
    )
  )
}

export function formatJointTaskLabel(
  baseLabel: string | number,
  jointDecode: boolean | undefined,
  t: (key: string, params?: Record<string, string | number>) => string,
): string | number {
  return jointDecode === true ? t('multitrack.jointTaskSuffix', { n: baseLabel }) : baseLabel
}

export function getInheritedTaskSegmentContent(
  segments: MultiTrackSegment[],
  startFrame: number,
  fallbackTaskMode: MultiTrackTaskMode = MULTITRACK_DEFAULT_TASK_MODE,
): Pick<MultiTrackSegmentContent, 'task_mode' | 'system_prompt' | 'continuity_mode' | 'ref_image_size' | 'context_overlap_frames' | 'joint_decode'> {
  const previousSegment = segments
    .filter((segment) => segment.start_frame < startFrame)
    .sort((left, right) => right.start_frame - left.start_frame)[0]
  const systemPrompt = previousSegment?.content.system_prompt
  const previousContinuity = previousSegment?.content.continuity_mode
  const previousOverlap = previousSegment?.content.context_overlap_frames
  const previousJointDecode = previousSegment?.content.joint_decode

  return {
    task_mode: previousSegment?.content.task_mode ?? fallbackTaskMode,
    continuity_mode: previousContinuity === 'context_window'
      ? MULTITRACK_DEFAULT_CONTINUITY_MODE
      : previousContinuity ?? MULTITRACK_DEFAULT_CONTINUITY_MODE,
    ref_image_size: previousSegment?.content.ref_image_size ?? MULTITRACK_DEFAULT_REF_IMAGE_SIZE,
    ...(systemPrompt ? { system_prompt: systemPrompt } : {}),
    ...(previousOverlap !== undefined ? { context_overlap_frames: normalizeContextOverlapFrames(previousOverlap) } : {}),
    ...(typeof previousJointDecode === 'boolean' ? { joint_decode: previousJointDecode } : {}),
  }
}

function insertionIndexForCenter(segments: MultiTrackSegment[], startTime: number): number {
  return segments.filter((segment) => {
    const center = segment.start_frame + segmentDuration(segment) / 2
    return center < startTime
  }).length
}

function insertIndexForTrack(
  segments: MultiTrackSegment[],
  startFrame: number,
  frameRate: number,
): number {
  void frameRate
  const sorted = [...segments].sort((a, b) => a.start_frame - b.start_frame)
  const targetStart = Math.max(0, Math.round(startFrame))
  return insertionIndexForCenter(sorted, targetStart)
}

function repositionSegment(
  segment: MultiTrackSegment,
  startFrame: number,
  endFrame: number,
): MultiTrackSegment {
  const shift = startFrame - segment.start_frame
  return {
    ...segment,
    start_frame: startFrame,
    end_frame: endFrame,
    origin_start_frame: segment.origin_start_frame === undefined
      ? undefined
      : segment.origin_start_frame + shift,
  }
}

function packSegmentsFromZero(segments: MultiTrackSegment[], frameRate: number): MultiTrackSegment[] {
  void frameRate
  let cursor = 0
  return segments.map((segment) => {
    const duration = segmentDuration(segment)
    const startFrame = Math.round(cursor)
    const endFrame = Math.round(startFrame + duration)
    cursor = endFrame
    return repositionSegment(segment, startFrame, endFrame)
  })
}

function arrangeNonOverlappingDrop(
  targetSegments: MultiTrackSegment[],
  movingSegment: MultiTrackSegment,
  nextStartTime: number,
  frameRate: number,
): { segments: MultiTrackSegment[]; insertIndex: number } {
  const insertIndex = insertIndexForTrack(targetSegments, nextStartTime, frameRate)
  const duration = segmentDuration(movingSegment)
  const requestedStart = snapTimeToFrame(nextStartTime, frameRate)
  const previousEnd = targetSegments[insertIndex - 1]?.end_frame ?? 0
  const movedStart = Math.max(requestedStart, previousEnd)
  const arranged = [
    ...targetSegments.slice(0, insertIndex),
    repositionSegment(movingSegment, movedStart, movedStart + duration),
    ...targetSegments.slice(insertIndex),
  ]

  let cursor = 0
  return {
    insertIndex,
    segments: arranged.map((segment, index) => {
      if (index < insertIndex) {
        cursor = Math.max(cursor, segment.end_frame)
        return segment
      }
      const segmentStart = Math.max(segment.start_frame, cursor)
      const shifted = segmentStart === segment.start_frame
        ? segment
        : repositionSegment(segment, segmentStart, segmentStart + segmentDuration(segment))
      cursor = shifted.end_frame
      return shifted
    }),
  }
}

function isFreeTimedTrack(type: MultiTrack['type']): boolean {
  return type === 'task' || type === 'video' || type === 'audio' || type === 'subtitle'
}

export function syncMatchingTasksToPrimaryVideoTrack(
  originalTracks: MultiTrack[],
  updatedTracks: MultiTrack[],
): MultiTrack[] {
  const originalVideoTrack = originalTracks.find((track) => track.type === 'video')
  if (!originalVideoTrack) return updatedTracks

  const updatedVideoSegments = updatedTracks
    .filter((track) => track.type === 'video')
    .flatMap((track) => track.segments)
  const rangeUpdates = originalVideoTrack.segments.flatMap((originalSegment) => {
    const updatedSegment = updatedVideoSegments.find((segment) => segment.id === originalSegment.id)
    return updatedSegment ? [{ originalSegment, updatedSegment }] : []
  })

  return updatedTracks.map((track) => {
    if (track.type !== 'task') return track
    return {
      ...track,
      segments: track.segments.map((segment) => {
        const match = rangeUpdates.find(({ originalSegment }) => (
          segment.start_frame === originalSegment.start_frame &&
          segment.end_frame === originalSegment.end_frame
        ))
        return match
          ? {
              ...segment,
              start_frame: match.updatedSegment.start_frame,
              end_frame: match.updatedSegment.end_frame,
            }
          : segment
      }),
    }
  })
}

export function addDefaultTaskSegmentIfRangeEmpty(
  tracks: MultiTrack[],
  startFrame: number,
  endFrame: number,
): MultiTrack[] {
  const safeStartFrame = snapTimeToFrame(startFrame, MULTITRACK_DEFAULT_FRAME_RATE)
  const safeEndFrame = Math.max(safeStartFrame + 1, snapTimeToFrame(endFrame, MULTITRACK_DEFAULT_FRAME_RATE))
  const taskTrack = tracks.find((track) => track.type === 'task')
  if (!taskTrack) return tracks
  const hasTaskCoverage = taskTrack.segments.some((segment) => (
    rangesOverlap(segment.start_frame, segment.end_frame, safeStartFrame, safeEndFrame)
  ))
  if (hasTaskCoverage) return tracks

  const taskSegment: MultiTrackSegment = {
    id: uuid(),
    start_frame: safeStartFrame,
    end_frame: safeEndFrame,
    color: MULTITRACK_TRACK_COLORS.task,
    content: {
      media_type: 'none',
      ...getInheritedTaskSegmentContent(
        taskTrack.segments,
        safeStartFrame,
        taskTrack.task_mode ?? MULTITRACK_DEFAULT_TASK_MODE,
      ),
    },
  }

  return tracks.map((track) => {
    if (track.id !== taskTrack.id) return track
    return {
      ...track,
      segments: [...track.segments, taskSegment].sort((a, b) => a.start_frame - b.start_frame),
    }
  })
}

export function applyCombinedTaskTexts(
  parts: string[],
  segments: MultiTrackSegment[],
  totalFrames: number,
  color: string,
): MultiTrackSegment[] {
  const normalizedParts = parts.length > 0 ? parts : ['']
  if (normalizedParts.length === segments.length) {
    return segments.map((segment, index) => ({
      ...segment,
      content: applySelectedTaskUserPrompt(segment.content, normalizedParts[index]),
    }))
  }

  const count = normalizedParts.length
  const span = Math.max(count, Math.round(totalFrames))
  const base = Math.floor(span / count)
  const remainder = span % count
  let cursor = 0
  const nextSegments: MultiTrackSegment[] = []

  normalizedParts.forEach((userPrompt, index) => {
    const existing = segments[index]
    const size = base + (index < remainder ? 1 : 0)
    const startFrame = cursor
    cursor += size
    nextSegments.push({
      id: existing?.id ?? uuid(),
      start_frame: startFrame,
      end_frame: cursor,
      color: existing?.color ?? color,
      content: existing
        ? applySelectedTaskUserPrompt(existing.content, userPrompt)
        : {
            media_type: 'none',
            ...getInheritedTaskSegmentContent(nextSegments, startFrame),
            images: [],
            user_prompt: userPrompt,
          },
    })
  })
  return nextSegments
}

export function getSelectedTaskUserPrompt(content: MultiTrackSegmentContent): string {
  return content.user_prompt_variant === 'b'
    ? content.user_prompt_b ?? ''
    : content.user_prompt ?? content.text ?? ''
}

export function getSelectedTaskUserPromptPatch(
  content: MultiTrackSegmentContent,
  value: string,
): Partial<MultiTrackSegmentContent> {
  return content.user_prompt_variant === 'b'
    ? { user_prompt_b: value }
    : { user_prompt: value }
}

function applySelectedTaskUserPrompt(
  content: MultiTrackSegmentContent,
  value: string,
): MultiTrackSegmentContent {
  return { ...content, ...getSelectedTaskUserPromptPatch(content, value) }
}

export function distributeMultiTrackSegmentsEvenly(
  segments: MultiTrackSegment[],
  totalFrames: number,
): MultiTrackSegment[] {
  if (segments.length === 0) return []
  const span = Math.max(segments.length, Math.round(totalFrames))
  const base = Math.floor(span / segments.length)
  const remainder = span % segments.length
  let cursor = 0

  return [...segments]
    .sort((left, right) => left.start_frame - right.start_frame)
    .map((segment, index) => {
      const size = base + (index < remainder ? 1 : 0)
      const startFrame = cursor
      cursor += size
      return { ...segment, start_frame: startFrame, end_frame: cursor }
    })
}

export interface SplitMultiTrackSegmentResult {
  segments: MultiTrackSegment[]
  splitSegmentIds: string[]
}

export function splitMultiTrackSegmentByFrames(
  segments: MultiTrackSegment[],
  segmentId: string,
  targetFrames: number,
): SplitMultiTrackSegmentResult | null {
  const sorted = [...segments].sort((left, right) => left.start_frame - right.start_frame)
  const index = sorted.findIndex((segment) => segment.id === segmentId)
  if (index < 0) return null

  const source = sorted[index]
  const duration = segmentDuration(source)
  const safeTargetFrames = Math.round(targetFrames)
  if (duration <= 1 || safeTargetFrames < 1 || safeTargetFrames >= duration) return null

  let cursor = source.start_frame
  const splitSegments: MultiTrackSegment[] = []
  while (cursor < source.end_frame) {
    const splitIndex = splitSegments.length
    const nextEndFrame = Math.min(cursor + safeTargetFrames, source.end_frame)
    const startFrame = cursor
    cursor = nextEndFrame
    splitSegments.push({
      ...structuredClone(source),
      id: splitIndex === 0 ? source.id : uuid(),
      start_frame: startFrame,
      end_frame: cursor,
    })
  }

  return {
    segments: [
      ...sorted.slice(0, index),
      ...splitSegments,
      ...sorted.slice(index + 1),
    ],
    splitSegmentIds: splitSegments.map((segment) => segment.id),
  }
}

export interface ClonedMultiTrackSegmentResult {
  segments: MultiTrackSegment[]
  clonedSegmentId: string
  addedDuration: number
}

export function cloneMultiTrackSegment(
  segments: MultiTrackSegment[],
  segmentId: string,
): ClonedMultiTrackSegmentResult | null {
  const sorted = [...segments].sort((left, right) => left.start_frame - right.start_frame)
  const index = sorted.findIndex((segment) => segment.id === segmentId)
  if (index < 0) return null

  const source = sorted[index]
  const duration = segmentDuration(source)
  if (duration <= 0) return null
  const clonedSegmentId = uuid()
  const cloneStart = source.end_frame
  const cloneOffset = cloneStart - source.start_frame
  const clone: MultiTrackSegment = {
    ...structuredClone(source),
    id: clonedSegmentId,
    start_frame: cloneStart,
    end_frame: cloneStart + duration,
    ...(source.origin_start_frame === undefined
      ? {}
      : { origin_start_frame: source.origin_start_frame + cloneOffset }),
  }
  let nextStart = clone.end_frame
  const subsequent = sorted.slice(index + 1).map((segment) => {
    const nextDuration = segmentDuration(segment)
    const shift = nextStart - segment.start_frame
    const shifted = {
      ...segment,
      start_frame: nextStart,
      end_frame: nextStart + nextDuration,
      ...(segment.origin_start_frame === undefined
        ? {}
        : { origin_start_frame: segment.origin_start_frame + shift }),
    }
    nextStart = shifted.end_frame
    return shifted
  })

  return {
    segments: [...sorted.slice(0, index + 1), clone, ...subsequent],
    clonedSegmentId,
    addedDuration: duration,
  }
}

export function deleteSegmentWithLinkedTasks(
  tracks: MultiTrack[],
  segmentId: string,
  frameRate = MULTITRACK_DEFAULT_FRAME_RATE,
): MultiTrack[] {
  return deleteSegmentsWithLinkedTasks(tracks, [segmentId], frameRate)
}

export function deleteSegmentsWithLinkedTasks(
  tracks: MultiTrack[],
  segmentIds: Iterable<string>,
  frameRate = MULTITRACK_DEFAULT_FRAME_RATE,
): MultiTrack[] {
  void frameRate
  const ids = new Set(segmentIds)
  if (ids.size === 0) return tracks

  return tracks.map((track) => ({
    ...track,
    segments: track.segments.filter((segment) => !ids.has(segment.id)),
  }))
}

export function moveSegmentBetweenCompatibleTracks(
  tracks: MultiTrack[],
  segmentId: string,
  targetTrackId: string,
  nextStartTime: number,
  frameRate: number,
): MultiTrack[] {
  const sourceTrack = tracks.find((track) => track.segments.some((segment) => segment.id === segmentId))
  const targetTrack = tracks.find((track) => track.id === targetTrackId)
  if (!sourceTrack || !targetTrack || sourceTrack.type !== targetTrack.type) return tracks

  const movingSegment = sourceTrack.segments.find((segment) => segment.id === segmentId)
  if (!movingSegment) return tracks

  const duration = segmentDuration(movingSegment)
  if (duration <= 0) return tracks
  const targetSegments = targetTrack.segments
    .filter((segment) => segment.id !== segmentId)
    .sort((a, b) => a.start_frame - b.start_frame)
  const insertIndex = insertIndexForTrack(targetSegments, nextStartTime, frameRate)

  if (isFreeTimedTrack(targetTrack.type)) {
    const arranged = arrangeNonOverlappingDrop(targetSegments, movingSegment, nextStartTime, frameRate)
    const movedTracks = tracks.map((track) => {
      if (track.id === sourceTrack.id && track.id !== targetTrack.id) {
        return {
          ...track,
          segments: track.segments.filter((segment) => segment.id !== segmentId),
        }
      }
      if (track.id !== targetTrack.id) return track
      return { ...track, segments: arranged.segments }
    })
    return targetTrack.type === 'video'
      ? syncMatchingTasksToPrimaryVideoTrack(tracks, movedTracks)
      : movedTracks
  }

  const nextTargetSegments = packSegmentsFromZero([
    ...targetSegments.slice(0, insertIndex),
    movingSegment,
    ...targetSegments.slice(insertIndex),
  ], frameRate)

  const movedTracks = tracks.map((track) => {
    if (track.id === sourceTrack.id && track.id !== targetTrack.id) {
      return {
        ...track,
        segments: packSegmentsFromZero(
          track.segments.filter((segment) => segment.id !== segmentId),
          frameRate,
        ),
      }
    }
    if (track.id !== targetTrack.id) return track
    return {
      ...track,
      segments: nextTargetSegments,
    }
  })
  return syncMatchingTasksToPrimaryVideoTrack(tracks, movedTracks)
}

function moveSegmentsWithinOriginalTracks(
  tracks: MultiTrack[],
  segmentIds: Set<string>,
  anchorSegmentId: string,
  nextStartTime: number,
  frameRate: number,
): MultiTrack[] {
  const anchorSegment = tracks
    .flatMap((track) => track.segments)
    .find((segment) => segment.id === anchorSegmentId)
  if (!anchorSegment) return tracks

  const delta = snapTimeToFrame(nextStartTime - anchorSegment.start_frame, frameRate)
  if (delta === 0) return tracks

  const movedTracks = tracks.map((track) => {
    const selected = track.segments
      .filter((segment) => segmentIds.has(segment.id))
      .sort((left, right) => left.start_frame - right.start_frame)
    if (selected.length === 0) return track

    const remaining = track.segments
      .filter((segment) => !segmentIds.has(segment.id))
      .sort((left, right) => left.start_frame - right.start_frame)
    const moved = selected.map((segment) => {
      const duration = segmentDuration(segment)
      const startFrame = Math.max(0, segment.start_frame + delta)
      return repositionSegment(segment, startFrame, startFrame + duration)
    })

    if (isFreeTimedTrack(track.type)) {
      const combined = [...remaining, ...moved].sort((left, right) => left.start_frame - right.start_frame)
      let cursor = 0
      return {
        ...track,
        segments: combined.map((segment) => {
          const segmentStart = segmentIds.has(segment.id)
            ? Math.max(segment.start_frame, cursor)
            : segment.start_frame
          const shifted = segmentStart === segment.start_frame
            ? segment
            : repositionSegment(segment, segmentStart, segmentStart + segmentDuration(segment))
          cursor = Math.max(cursor, shifted.end_frame)
          return shifted
        }),
      }
    }

    const insertStart = moved.reduce((min, segment) => Math.min(min, segment.start_frame), Number.POSITIVE_INFINITY)
    const insertIndex = insertIndexForTrack(remaining, insertStart, frameRate)
    return {
      ...track,
      segments: packSegmentsFromZero([
        ...remaining.slice(0, insertIndex),
        ...moved,
        ...remaining.slice(insertIndex),
      ], frameRate),
    }
  })

  return syncMatchingTasksToPrimaryVideoTrack(tracks, movedTracks)
}

export function moveSelectedSegments(
  tracks: MultiTrack[],
  segmentIds: Iterable<string>,
  anchorSegmentId: string,
  targetTrackId: string,
  nextStartTime: number,
  frameRate: number,
): MultiTrack[] {
  const selectedIds = new Set(segmentIds)
  if (selectedIds.size <= 1 || !selectedIds.has(anchorSegmentId)) {
    return moveSegmentBetweenCompatibleTracks(tracks, anchorSegmentId, targetTrackId, nextStartTime, frameRate)
  }
  return moveSegmentsWithinOriginalTracks(tracks, selectedIds, anchorSegmentId, nextStartTime, frameRate)
}

export interface SegmentDragPlaceholder {
  segmentId: string
  targetTrackId: string
  insertIndex: number
  start_frame: number
  end_frame: number
}

export function getSegmentDragPlaceholder(
  tracks: MultiTrack[],
  segmentId: string,
  targetTrackId: string,
  nextStartTime: number,
  frameRate: number,
): SegmentDragPlaceholder | null {
  const sourceTrack = tracks.find((track) => track.segments.some((segment) => segment.id === segmentId))
  const targetTrack = tracks.find((track) => track.id === targetTrackId)
  if (!sourceTrack || !targetTrack || sourceTrack.type !== targetTrack.type) return null

  const movingSegment = sourceTrack.segments.find((segment) => segment.id === segmentId)
  if (!movingSegment) return null

  const duration = segmentDuration(movingSegment)
  if (duration <= 0) return null

  const targetSegments = targetTrack.segments
    .filter((segment) => segment.id !== segmentId)
    .sort((a, b) => a.start_frame - b.start_frame)
  const insertIndex = insertIndexForTrack(targetSegments, nextStartTime, frameRate)
  if (isFreeTimedTrack(targetTrack.type)) {
    const arranged = arrangeNonOverlappingDrop(targetSegments, movingSegment, nextStartTime, frameRate)
    const placeholder = arranged.segments[arranged.insertIndex]
    return {
      segmentId,
      targetTrackId,
      insertIndex: arranged.insertIndex,
      start_frame: placeholder.start_frame,
      end_frame: placeholder.end_frame,
    }
  }
  const packed = packSegmentsFromZero([
    ...targetSegments.slice(0, insertIndex),
    movingSegment,
    ...targetSegments.slice(insertIndex),
  ], frameRate)
  const placeholder = packed[insertIndex]
  if (!placeholder) return null

  return {
    segmentId,
    targetTrackId,
    insertIndex,
    start_frame: placeholder.start_frame,
    end_frame: placeholder.end_frame,
  }
}

export function getSegmentDragPreviewSegments(
  tracks: MultiTrack[],
  placeholder: SegmentDragPlaceholder,
  frameRate: number,
): MultiTrackSegment[] | null {
  const targetTrack = tracks.find((track) => track.id === placeholder.targetTrackId)
  const movingSegment = tracks
    .flatMap((track) => track.segments)
    .find((segment) => segment.id === placeholder.segmentId)
  if (!targetTrack || !movingSegment) return null

  const duration = segmentDuration(movingSegment)
  if (duration <= 0) return null

  const targetSegments = targetTrack.segments
    .filter((segment) => segment.id !== placeholder.segmentId)
    .sort((a, b) => a.start_frame - b.start_frame)
  const nextTargetSegments = isFreeTimedTrack(targetTrack.type)
    ? arrangeNonOverlappingDrop(
        targetSegments,
        movingSegment,
        placeholder.start_frame,
        frameRate,
      ).segments
    : packSegmentsFromZero([
      ...targetSegments.slice(0, placeholder.insertIndex),
      movingSegment,
      ...targetSegments.slice(placeholder.insertIndex),
    ], frameRate)
  const changedTargetSegments = nextTargetSegments.filter((segment) => segment.id !== placeholder.segmentId)
  if (targetTrack.type !== 'video') return changedTargetSegments

  const previewTracks = tracks.map((track) => (
    track.id === targetTrack.id ? { ...track, segments: nextTargetSegments } : track
  ))
  const syncedPreviewTracks = syncMatchingTasksToPrimaryVideoTrack(tracks, previewTracks)
  const originalTaskSegments = new Map(
    tracks
      .filter((track) => track.type === 'task')
      .flatMap((track) => track.segments)
      .map((segment) => [segment.id, segment]),
  )
  const changedTaskSegments = syncedPreviewTracks
    .filter((track) => track.type === 'task')
    .flatMap((track) => track.segments)
    .filter((segment) => {
      const original = originalTaskSegments.get(segment.id)
      return original && (
        original.start_frame !== segment.start_frame ||
        original.end_frame !== segment.end_frame
      )
    })
  return [
    ...changedTargetSegments,
    ...changedTaskSegments,
  ]
}

export interface ActivePreviewVideoSegment {
  trackId: string
  segment: MultiTrackSegment
  localTime: number
  referenceSample?: { fps: number; frame: number; baseFps: number; baseFrame: number; sourceTime: number }
}

function segmentContainsTime(segment: MultiTrackSegment, time: number): boolean {
  return time >= segment.start_frame && time < segment.end_frame
}

/** Keep the timeline end selectable while previewing the final valid frame. */
export function getMultiTrackPreviewFrame(data: TrackData, currentTime: number): number {
  const currentFrame = snapTimeToFrame(currentTime, data.frame_rate)
  if (data.total_length > 0 && currentFrame === data.total_length) return data.total_length - 1
  return currentFrame
}

function segmentSourceFrame(segment: MultiTrackSegment, currentFrame: number): number {
  return Math.max(0, currentFrame - (segment.origin_start_frame ?? segment.start_frame))
}

export function getReferenceSampleRate(content: MultiTrackSegmentContent, outputFps: number): number | undefined {
  if (content.reference_fps === undefined && content.reference_interval === undefined) return
  return content.reference_fps ?? outputFps
}

function referenceSourceRange(segment: MultiTrackSegment, outputFps: number) {
  return segment.content.reference_source_range ?? {
    start: segmentSourceFrame(segment, segment.start_frame) / outputFps,
    end: segmentSourceFrame(segment, segment.end_frame) / outputFps,
  }
}

function referenceCeil(value: number): number {
  return Math.ceil(value - Number.EPSILON * Math.max(1, Math.abs(value)) * 4)
}

function referenceVideoTiming(segment: MultiTrackSegment, outputFps: number) {
  const fps = getReferenceSampleRate(segment.content, outputFps)
  if (fps === undefined) return
  const range = referenceSourceRange(segment, outputFps)
  const stride = segment.content.reference_interval ?? 1
  const first = referenceCeil(range.start * fps)
  const count = Math.max(0, Math.ceil((referenceCeil(range.end * fps) - first) / stride))
  return { fps, stride, range, first, count }
}

export function getReferenceVideoSample(segment: MultiTrackSegment, currentFrame: number, outputFps: number) {
  const timing = referenceVideoTiming(segment, outputFps)
  if (!timing?.count) return
  const { fps, stride, first, count } = timing
  const frame = Math.min(count - 1, Math.max(0, Math.floor((currentFrame - segment.start_frame) * fps / outputFps)))
  const baseFrame = first + frame * stride
  return { fps, frame, baseFps: fps, baseFrame, sourceTime: baseFrame / fps }
}

/** Translate a presentation boundary to a source trim boundary. */
export function getReferenceSourceBoundary(segment: MultiTrackSegment, frame: number, outputFps: number): number {
  const timing = referenceVideoTiming(segment, outputFps)
  if (!timing?.count) return referenceSourceRange(segment, outputFps).start
  const { fps, stride, first, count, range } = timing
  const index = referenceCeil((frame - segment.start_frame) * fps / outputFps)
  if (index === 0) return range.start
  if (index === count) return range.end
  return Math.max(0, Math.min(segment.content.duration ?? Infinity, (first + index * stride) / fps))
}

export function reconcileReferenceVideoTiming(data: TrackData, format?: string): TrackData {
  if (!format) return data
  let changed = false
  const tracks = data.tracks.map((track) => {
    if (track.type !== 'video') return track
    let cursor = 0
    let resized = false
    const segments = track.segments.map((segment) => {
      const { content } = segment
      const timing = format === 'MiniMax' && track.audio_locked !== true
        ? referenceVideoTiming(segment, data.frame_rate)
        : undefined
      const sourceRange = timing?.range ?? content.reference_source_range
      if (sourceRange) {
        const duration = timing
          ? timing.count / timing.fps
          : sourceRange.end - sourceRange.start
        const end = segment.start_frame + Math.max(1, Math.round(duration * data.frame_rate))
        const origin = segment.start_frame - Math.round(sourceRange.start * data.frame_rate)
        if (end !== segment.end_frame || sourceRange !== content.reference_source_range
          || (segment.origin_start_frame ?? segment.start_frame) !== origin) {
          resized ||= end !== segment.end_frame
          changed = true
          segment = {
            ...segment,
            end_frame: end,
            origin_start_frame: origin,
            content: { ...content, reference_source_range: sourceRange },
          }
        }
      }
      if (resized && segment.start_frame < cursor) {
        changed = true
        segment = repositionSegment(segment, cursor, cursor + segmentDuration(segment))
      }
      cursor = Math.max(cursor, segment.end_frame)
      return segment
    })
    return { ...track, segments }
  })
  if (!changed) return data
  const syncedTracks = syncMatchingTasksToPrimaryVideoTrack(data.tracks, tracks)
  return { ...data, tracks: syncedTracks, total_length: calculateTotalLength(syncedTracks, data.frame_rate) }
}

export function getActivePreviewVideoSegment(
  data: TrackData,
  currentTime: number,
  selectedSegmentId: string | null,
  format?: string,
): ActivePreviewVideoSegment | null {
  const currentFrame = getMultiTrackPreviewFrame(data, currentTime)
  for (const track of data.tracks) {
    if (track.type !== 'video') continue
    const segment = track.segments.find((item) => (
      (!selectedSegmentId || selectedSegmentId === item.id)
      && item.content.media_type === 'video' && segmentContainsTime(item, currentFrame)
    ))
    if (!segment) continue
    const sourceFrame = segmentSourceFrame(segment, currentFrame)
    const referenceSample = format === 'MiniMax' && track.audio_locked !== true
      ? getReferenceVideoSample(segment, currentFrame, data.frame_rate)
      : undefined
    if (referenceSample) {
      return { trackId: track.id, segment, localTime: referenceSample.baseFrame / referenceSample.baseFps, referenceSample }
    }
    return {
      trackId: track.id,
      segment,
      localTime: frameToSeconds(sourceFrame, data.frame_rate),
    }
  }
  return null
}

export interface SelectedMultiTrackSegment {
  trackId: string
  trackType: MultiTrackType
  segment: MultiTrackSegment
}

export interface ActivePreviewAudioSource {
  trackId: string
  segment: MultiTrackSegment
  localTime: number
  volumeDb: number
}

export function getActivePreviewAudioSources(
  data: TrackData,
  currentTime: number,
  selectedSegment: SelectedMultiTrackSegment | null,
): ActivePreviewAudioSource[] {
  if (
    data.muted === true ||
    (selectedSegment !== null && selectedSegment.trackType !== 'video' && selectedSegment.trackType !== 'audio')
  ) return []
  const currentFrame = getMultiTrackPreviewFrame(data, currentTime)
  const audioTracks = data.tracks.filter((track) => track.type === 'video' || track.type === 'audio')
  const hasSolo = audioTracks.some((track) => track.solo === true)
  const selectedId = selectedSegment && (selectedSegment.trackType === 'video' || selectedSegment.trackType === 'audio')
    ? selectedSegment.segment.id
    : null

  return audioTracks.flatMap((track) => {
    if (track.muted || (hasSolo && track.solo !== true)) return []
    return track.segments.flatMap((segment) => {
      if (selectedId && segment.id !== selectedId) return []
      if (!segmentContainsTime(segment, currentFrame) || segment.content.muted === true) return []
      if (segment.content.media_type !== 'video' && segment.content.media_type !== 'audio') return []
      return [{
        trackId: track.id,
        segment,
        localTime: frameToSeconds(segmentSourceFrame(segment, currentFrame), data.frame_rate),
        volumeDb: (data.volume_db ?? 0) + (track.volume_db ?? 0) + (segment.content.volume_db ?? 0),
      }]
    })
  })
}

export function getSelectedMultiTrackSegment(
  data: TrackData,
  selectedSegmentId: string | null,
): SelectedMultiTrackSegment | null {
  if (!selectedSegmentId) return null
  for (const track of data.tracks) {
    const segment = track.segments.find((item) => item.id === selectedSegmentId)
    if (!segment) continue
    return {
      trackId: track.id,
      trackType: track.type,
      segment,
    }
  }
  return null
}

export function updateMultiTrackSegmentContent(
  data: TrackData,
  segmentId: string,
  patch: Partial<MultiTrackSegmentContent>,
): TrackData {
  return {
    ...data,
    tracks: data.tracks.map((track) => ({
      ...track,
      segments: track.segments.map((segment) => (
        segment.id === segmentId
          ? {
              ...segment,
              content: {
                ...segment.content,
                ...patch,
              },
            }
          : segment
      )),
    })),
  }
}

export function syncMatchingTasksToPrimaryVideoSegment(
  originalTracks: MultiTrack[],
  updatedTracks: MultiTrack[],
  segmentId: string,
): MultiTrack[] {
  const primaryVideoTrack = originalTracks.find((track) => track.type === 'video')
  const originalSegment = primaryVideoTrack?.segments.find((segment) => segment.id === segmentId)
  if (!primaryVideoTrack || !originalSegment) return updatedTracks

  const updatedSegment = updatedTracks
    .find((track) => track.id === primaryVideoTrack.id)
    ?.segments.find((segment) => segment.id === segmentId)
  if (!updatedSegment) return updatedTracks

  return updatedTracks.map((track) => {
    if (track.type !== 'task') return track
    return {
      ...track,
      segments: track.segments.map((segment) => (
        segment.start_frame === originalSegment.start_frame &&
        segment.end_frame === originalSegment.end_frame
          ? {
              ...segment,
              start_frame: updatedSegment.start_frame,
              end_frame: updatedSegment.end_frame,
            }
          : segment
      )),
    }
  })
}

export function resizeTaskSegmentEnd(
  segments: MultiTrackSegment[],
  segmentId: string,
  requestedEndFrame: number,
): MultiTrackSegment[] {
  const sorted = [...segments].sort((left, right) => left.start_frame - right.start_frame)
  const selectedIndex = sorted.findIndex((segment) => segment.id === segmentId)
  if (selectedIndex < 0) return segments

  const selected = sorted[selectedIndex]
  const endFrame = Math.max(selected.start_frame + 1, Math.round(requestedEndFrame))
  const delta = endFrame - selected.end_frame
  if (delta === 0) return sorted

  const nextSegment = sorted[selectedIndex + 1]
  const gapAfterSelected = nextSegment
    ? Math.max(0, nextSegment.start_frame - selected.end_frame)
    : 0
  const downstreamDelta = delta > 0
    ? Math.max(0, delta - gapAfterSelected)
    : delta

  return sorted.map((segment, index) => {
    if (index < selectedIndex) return segment
    if (index === selectedIndex) return { ...segment, end_frame: endFrame }
    if (downstreamDelta === 0) return segment
    return {
      ...segment,
      start_frame: segment.start_frame + downstreamDelta,
      end_frame: segment.end_frame + downstreamDelta,
    }
  })
}

export function updateMultiTrackSegmentDuration(
  data: TrackData,
  segmentId: string,
  duration: number,
  frameRate: number,
): TrackData {
  const nextDuration = Math.max(1, snapSecondsToFrame(duration, frameRate))
  const resizedTracks = data.tracks.map((track) => {
    const selected = track.segments.find((segment) => segment.id === segmentId)
    if (!selected) return track
    const requestedEnd = snapTimeToFrame(selected.start_frame + nextDuration, frameRate)
    if (track.type === 'task') {
      return {
        ...track,
        segments: resizeTaskSegmentEnd(track.segments, segmentId, requestedEnd),
      }
    }
    const nextSegmentStart = track.segments
      .filter((segment) => segment.id !== segmentId && segment.start_frame > selected.start_frame)
      .reduce((nearest, segment) => Math.min(nearest, segment.start_frame), Number.POSITIVE_INFINITY)
    const endFrame = Math.max(selected.start_frame + 1, Math.min(requestedEnd, nextSegmentStart))

    return {
      ...track,
      segments: track.segments.map((segment) => (
        segment.id === segmentId ? { ...segment, end_frame: endFrame } : segment
      )),
    }
  })
  const tracks = syncMatchingTasksToPrimaryVideoSegment(data.tracks, resizedTracks, segmentId)

  return {
    ...data,
    tracks,
    total_length: calculateTotalLength(tracks, frameRate),
  }
}

export function remapTrackDataFrameRate(data: TrackData, nextFrameRate: number): TrackData {
  const safeNextFrameRate = Math.max(1, nextFrameRate)
  if (safeNextFrameRate === data.frame_rate) return data

  const tracks = data.tracks.map((track) => ({
    ...track,
    segments: track.segments.map((segment) => {
      const startFrame = remapFrameToRate(segment.start_frame, data.frame_rate, safeNextFrameRate)
      const endFrame = Math.max(
        startFrame + 1,
        remapFrameToRate(segment.end_frame, data.frame_rate, safeNextFrameRate),
      )
      return {
        ...segment,
        start_frame: startFrame,
        end_frame: endFrame,
        origin_start_frame: segment.origin_start_frame === undefined
          ? undefined
          : Math.round(segment.origin_start_frame * safeNextFrameRate / data.frame_rate),
      }
    }),
  }))

  return {
    ...data,
    frame_rate: safeNextFrameRate,
    task_markers: (data.task_markers ?? []).map((marker) => ({
      ...marker,
      frame: remapFrameToRate(marker.frame, data.frame_rate, safeNextFrameRate),
    })),
    tracks,
    total_length: calculateTotalLength(tracks, safeNextFrameRate),
  }
}

export type MultiTrackPreviewResizeMethod =
  | 'stretch'
  | 'resize'
  | 'pad'
  | 'pad (white)'
  | 'pad_edge'
  | 'pad_edge_pixel'
  | 'crop'
  | 'pillarbox_blur'

export interface MultiTrackPreviewResolution {
  width: number
  height: number
  resizeMethod: MultiTrackPreviewResizeMethod
  mode: 'fixed' | 'custom' | 'auto' | 'longest' | 'shortest' | 'megapixels'
}

export interface MultiTrackVideoMetadata {
  width: number
  height: number
}

const DEFAULT_PREVIEW_RESOLUTION = {
  width: 544,
  height: 960,
}

function positiveNumber(value: unknown): number | null {
  const numeric = Number(value)
  return Number.isFinite(numeric) && numeric > 0 ? numeric : null
}

function parseResizeMethod(value: unknown): MultiTrackPreviewResizeMethod {
  const methods: readonly string[] = [
    'stretch',
    'resize',
    'pad',
    'pad (white)',
    'pad_edge',
    'pad_edge_pixel',
    'crop',
    'pillarbox_blur',
  ]
  return typeof value === 'string' && methods.includes(value)
    ? value as MultiTrackPreviewResizeMethod
    : 'stretch'
}

export interface MultiTrackPreviewResolutionInput {
  resolution?: string
  resize_method?: MultiTrackPreviewResizeMethod
  resize_to_pixel?: number
  width?: number
  height?: number
  aspect_ratio?: string
  megapixels?: number
  format?: string
}

export function setMultiTrackAudioTrackLock(
  data: TrackData,
  trackId: string,
  locked: boolean,
): TrackData {
  const target = data.tracks.find((track) => track.id === trackId)
  if (!target || (target.type !== 'audio' && target.type !== 'video')) return data

  return {
    ...data,
    tracks: data.tracks.map((track) => (
      track.type === target.type
        ? { ...track, audio_locked: locked && track.id === trackId }
        : track
    )),
  }
}

function normalizeMultiTrackAudioLocks(tracks: MultiTrack[]): MultiTrack[] {
  const lockedTrackTypes = new Set<MultiTrack['type']>()
  return tracks.map((track) => {
    if ((track.type !== 'audio' && track.type !== 'video') || track.audio_locked !== true) return track
    if (!lockedTrackTypes.has(track.type)) {
      lockedTrackTypes.add(track.type)
      return track
    }
    return { ...track, audio_locked: false }
  })
}

interface NodeResolutionWidget {
  name?: string
  value?: unknown
  serializeValue?: () => unknown
}

interface NodeWithResolutionWidgets {
  widgets?: NodeResolutionWidget[]
}

function unwrapDynamicValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.length > 0 ? unwrapDynamicValue(value[0]) : undefined
  return value
}

function readWidgetValue(widget: NodeResolutionWidget | undefined): unknown {
  if (!widget) return undefined
  if (widget.value !== undefined) return unwrapDynamicValue(widget.value)
  if (!widget.serializeValue) return undefined
  try {
    return unwrapDynamicValue(widget.serializeValue())
  } catch (error) {
    console.error('[multitrack-utils] failed to read resolution widget value:', error)
    return undefined
  }
}

export function collectMultiTrackPreviewResolutionInput(node: unknown): MultiTrackPreviewResolutionInput {
  const widgets = (node as NodeWithResolutionWidgets | null)?.widgets ?? []
  const widgetByName = new Map(widgets.map((widget) => [widget.name, widget]))
  const resolutionValue = readWidgetValue(widgetByName.get('resolution'))
  const collected: MultiTrackPreviewResolutionInput = {}

  if (typeof resolutionValue === 'string') {
    collected.resolution = resolutionValue
  } else if (resolutionValue && typeof resolutionValue === 'object') {
    const value = resolutionValue as Record<string, unknown>
    if (typeof value.resolution === 'string') collected.resolution = value.resolution
    const resizeMethod = parseResizeMethod(value.resize_method)
    if (value.resize_method !== undefined) collected.resize_method = resizeMethod
    const resizeToPixel = positiveNumber(value.resize_to_pixel)
    if (resizeToPixel !== null) collected.resize_to_pixel = resizeToPixel
    const width = positiveNumber(value.width)
    if (width !== null) collected.width = width
    const height = positiveNumber(value.height)
    if (height !== null) collected.height = height
    if (typeof value.aspect_ratio === 'string') collected.aspect_ratio = value.aspect_ratio
    const megapixels = positiveNumber(value.megapixels)
    if (megapixels !== null) collected.megapixels = megapixels
  }

  const resizeMethodValue = readWidgetValue(widgetByName.get('resolution.resize_method'))
  if (resizeMethodValue !== undefined) collected.resize_method = parseResizeMethod(resizeMethodValue)
  const resizeToPixel = positiveNumber(readWidgetValue(widgetByName.get('resolution.resize_to_pixel')))
  if (resizeToPixel !== null) collected.resize_to_pixel = resizeToPixel
  const width = positiveNumber(readWidgetValue(widgetByName.get('resolution.width')))
  if (width !== null) collected.width = width
  const height = positiveNumber(readWidgetValue(widgetByName.get('resolution.height')))
  if (height !== null) collected.height = height
  const aspectRatio = readWidgetValue(widgetByName.get('resolution.aspect_ratio'))
  if (typeof aspectRatio === 'string') collected.aspect_ratio = aspectRatio
  const megapixels = positiveNumber(readWidgetValue(widgetByName.get('resolution.megapixels')))
  if (megapixels !== null) collected.megapixels = megapixels
  const format = readWidgetValue(widgetByName.get('format'))
  if (typeof format === 'string') collected.format = format

  return collected
}

function scaledMetadataResolution(
  metadata: MultiTrackVideoMetadata | null,
  mode: 'longest' | 'shortest',
  resizeToPixel: number,
): Pick<MultiTrackPreviewResolution, 'width' | 'height'> {
  if (!metadata || metadata.width <= 0 || metadata.height <= 0) return DEFAULT_PREVIEW_RESOLUTION
  const aspect = metadata.width / metadata.height
  if (mode === 'longest') {
    if (metadata.width >= metadata.height) {
      return { width: resizeToPixel, height: Math.round(resizeToPixel / aspect) }
    }
    return { width: Math.round(resizeToPixel * aspect), height: resizeToPixel }
  }

  if (metadata.width <= metadata.height) {
    return { width: resizeToPixel, height: Math.round(resizeToPixel / aspect) }
  }
  return { width: Math.round(resizeToPixel * aspect), height: resizeToPixel }
}

export function parseMultiTrackPreviewResolution(
  resolution: unknown,
  firstVideoMetadata: MultiTrackVideoMetadata | null,
): MultiTrackPreviewResolution {
  const parsed = previewResolution(resolution, firstVideoMetadata)
  if (!resolution || typeof resolution !== 'object' || !('format' in resolution) || resolution.format !== 'Magi') return parsed
  const align = (size: number) => Math.max(32, Math.ceil(size / 16) * 16)
  return { ...parsed, width: align(parsed.width), height: align(parsed.height) }
}

function previewResolution(
  resolution: unknown,
  firstVideoMetadata: MultiTrackVideoMetadata | null,
): MultiTrackPreviewResolution {
  const values = typeof resolution === 'string'
    ? { resolution }
    : resolution && typeof resolution === 'object'
      ? resolution as Record<string, unknown>
      : {}
  const resolutionLabel = typeof values.resolution === 'string' ? values.resolution : ''
  const normalizedLabel = resolutionLabel.toLowerCase()
  const resizeMethod = parseResizeMethod(values.resize_method)
  const fixedMatch = resolutionLabel.match(/(\d+)\s*x\s*(\d+)/i)

  if (normalizedLabel.includes('megapixels')) {
    const aspectRatioMatch = typeof values.aspect_ratio === 'string'
      ? values.aspect_ratio.match(/(\d+)\s*:\s*(\d+)/)
      : null
    const widthRatio = positiveNumber(aspectRatioMatch?.[1]) ?? 1
    const heightRatio = positiveNumber(aspectRatioMatch?.[2]) ?? 1
    const megapixels = positiveNumber(values.megapixels) ?? 1
    const formatMultiples: Record<string, number> = {
      AnimateDiff: 8,
      Mochi: 16,
      LTXV: 32,
      Hunyuan: 16,
      Cosmos: 16,
      Wan: 8,
      MiniMax: 32,
      Magi: 16,
    }
    const multiple = typeof values.format === 'string' ? formatMultiples[values.format] ?? 1 : 1
    const scale = Math.sqrt(megapixels * 1024 * 1024 / (widthRatio * heightRatio))
    return {
      width: Math.round(widthRatio * scale / multiple) * multiple,
      height: Math.round(heightRatio * scale / multiple) * multiple,
      resizeMethod,
      mode: 'megapixels',
    }
  }

  if (normalizedLabel.includes('custom')) {
    return {
      width: positiveNumber(values.width) ?? DEFAULT_PREVIEW_RESOLUTION.width,
      height: positiveNumber(values.height) ?? DEFAULT_PREVIEW_RESOLUTION.height,
      resizeMethod,
      mode: 'custom',
    }
  }

  if (normalizedLabel.includes('longest') || normalizedLabel.includes('shortest')) {
    const mode = normalizedLabel.includes('longest') ? 'longest' : 'shortest'
    const scaled = scaledMetadataResolution(
      firstVideoMetadata,
      mode,
      positiveNumber(values.resize_to_pixel) ?? 960,
    )
    return {
      ...scaled,
      resizeMethod,
      mode,
    }
  }

  if (fixedMatch) {
    return {
      width: Number(fixedMatch[1]),
      height: Number(fixedMatch[2]),
      resizeMethod,
      mode: 'fixed',
    }
  }

  if (normalizedLabel.includes('auto') && firstVideoMetadata && firstVideoMetadata.width > 0 && firstVideoMetadata.height > 0) {
    return {
      width: firstVideoMetadata.width,
      height: firstVideoMetadata.height,
      resizeMethod,
      mode: 'auto',
    }
  }

  return {
    ...DEFAULT_PREVIEW_RESOLUTION,
    resizeMethod,
    mode: 'auto',
  }
}

interface LegacyMultiTrackSegment extends Omit<MultiTrackSegment, 'start_frame' | 'end_frame'> {
  start_frame?: unknown
  end_frame?: unknown
}

interface LegacyMultiTrack extends Omit<MultiTrack, 'type' | 'segments'> {
  type: MultiTrack['type'] | 'segment'
  segments: LegacyMultiTrackSegment[]
}

interface LegacyTrackData extends Omit<Partial<TrackData>, 'tracks' | 'total_length'> {
  tracks: LegacyMultiTrack[]
  total_length?: unknown
}

function finiteNumber(value: unknown): number | null {
  const numeric = Number(value)
  return Number.isFinite(numeric) ? numeric : null
}

function normalizeFrameValue(value: unknown): number | null {
  const numeric = finiteNumber(value)
  return numeric === null ? null : Math.max(0, Math.round(numeric))
}

function normalizeSignedFrameValue(value: unknown): number | null {
  const numeric = finiteNumber(value)
  return numeric === null ? null : Math.round(numeric)
}

function omitLegacyVolume<T extends object>(value: T): Omit<T, 'volume'> {
  const copy = { ...value } as T & { volume?: unknown }
  delete copy.volume
  return copy
}

function normalizeLegacySegment(segment: LegacyMultiTrackSegment): MultiTrackSegment {
  const startFrame = normalizeFrameValue(segment.start_frame)
    ?? 0
  const endFrame = normalizeFrameValue(segment.end_frame)
    ?? startFrame + 1

  const content = {
    ...omitLegacyVolume(segment.content),
    muted: segment.content.muted === true,
    volume_db: normalizedVolumeDb(segment.content.volume_db),
  } as MultiTrackSegment['content'] & { audio_locked?: unknown }
  delete content.audio_locked
  if (content.media_type !== 'video' || typeof content.reference_fps !== 'number'
    || !Number.isFinite(content.reference_fps) || content.reference_fps < 1) {
    delete content.reference_fps
  }
  if (content.media_type !== 'video' || !Number.isSafeInteger(content.reference_interval)
    || (content.reference_interval ?? 1) <= 1) {
    delete content.reference_interval
  }
  const range = content.reference_source_range
  if (content.media_type !== 'video' || !range || !Number.isFinite(range.start)
    || !Number.isFinite(range.end) || range.start < 0 || range.end <= range.start) {
    delete content.reference_source_range
  }
  if (content.media_type === 'audio' || content.media_type === 'video') {
    content.shared_reference = content.shared_reference === true || content.speaker_reference === true
  }
  delete content.speaker_reference
  return {
    ...omitLegacyVolume(segment),
    start_frame: startFrame,
    end_frame: Math.max(startFrame + 1, endFrame),
    origin_start_frame: normalizeSignedFrameValue(segment.origin_start_frame) ?? undefined,
    content,
  }
}

function normalizeTrackSegments(track: LegacyMultiTrack): MultiTrackSegment[] {
  const segments = track.segments
    .map((segment) => normalizeLegacySegment(segment))
    .sort((a, b) => a.start_frame - b.start_frame)
  if (track.type !== 'audio' && track.type !== 'video') return segments

  let keptSharedReference = false
  return segments.map((segment) => {
    if (segment.content.shared_reference !== true) return segment
    if (!keptSharedReference) {
      keptSharedReference = true
      return segment
    }
    return {
      ...segment,
      content: { ...segment.content, shared_reference: false },
    }
  })
}

function normalizeTaskSegmentContent(content: MultiTrackSegment['content']): MultiTrackSegment['content'] {
  const normalized = {
    ...content,
    task_mode: normalizeTaskMode(content.task_mode),
    continuity_mode: normalizeContinuityMode(content.continuity_mode),
    ref_image_size: normalizeRefImageSize(content.ref_image_size),
    images: Array.isArray(content.images) ? content.images : [],
  }
  // Older Tela workflows stored the overlap as context_length.
  const overlap = content.context_overlap_frames ?? (
    content.context_length === undefined ? undefined : Number(content.context_length)
  )
  delete normalized.context_length
  if (overlap !== undefined) {
    normalized.context_overlap_frames = normalizeContextOverlapFrames(overlap)
  } else {
    delete normalized.context_overlap_frames
  }
  if (content.joint_decode !== undefined) {
    normalized.joint_decode = content.joint_decode === true
  } else {
    delete normalized.joint_decode
  }
  if (normalized.user_prompt === undefined && typeof normalized.text === 'string') {
    normalized.user_prompt = normalized.text
  }
  delete normalized.text
  return normalized
}

function normalizeTotalLength(tracks: MultiTrack[], frameRate: number): number {
  return calculateTotalLength(tracks, frameRate)
}

export function createDefaultTrackData(): TrackData {
  return {
    muted: false,
    volume_db: MULTITRACK_DEFAULT_VOLUME_DB,
    task_markers: [],
    task_overview: false,
    tracks: [
      {
        id: uuid(),
        name: 'Task 0',
        type: 'task',
        task_mode: MULTITRACK_DEFAULT_TASK_MODE,
        color: MULTITRACK_TRACK_COLORS.task,
        muted: false,
        solo: false,
        volume_db: MULTITRACK_DEFAULT_VOLUME_DB,
        locked: false,
        segments: [],
      },
      {
        id: uuid(),
        name: 'Video 0',
        type: 'video',
        color: MULTITRACK_TRACK_COLORS.video,
        muted: false,
        solo: false,
        volume_db: MULTITRACK_DEFAULT_VOLUME_DB,
        locked: false,
        segments: [],
      },
    ],
    total_length: MULTITRACK_DEFAULT_TOTAL_LENGTH,
    frame_rate: MULTITRACK_DEFAULT_FRAME_RATE,
  }
}

export function normalizeTrackData(raw: LegacyTrackData): TrackData {
  const frameRate = Math.max(1, raw.frame_rate ?? MULTITRACK_DEFAULT_FRAME_RATE)
  const tracks = raw.tracks.map((track) => {
    const normalizedTrack = omitLegacyVolume(track)
    const legacyAudioLocked = (track.type === 'audio' || track.type === 'video') && track.segments.some((segment) => (
      (segment.content as MultiTrackSegment['content'] & { audio_locked?: unknown }).audio_locked === true
    ))
    const segments = normalizeTrackSegments(track)
    const audioSettings = {
      muted: track.muted === true,
      solo: track.solo === true,
      volume_db: normalizedVolumeDb(track.volume_db),
    }
    if (track.type !== 'segment') {
      if (track.type === 'task') {
        return {
          ...normalizedTrack,
          ...audioSettings,
          type: 'task' as const,
          task_mode: normalizeTaskMode(track.task_mode),
          color: track.color === 'var(--muted)' ? MULTITRACK_TRACK_COLORS.task : track.color,
          segments: segments.map((segment) => ({
            ...segment,
            content: normalizeTaskSegmentContent(segment.content),
          })),
        }
      }
      return {
        ...normalizedTrack,
        ...audioSettings,
        type: track.type,
        audio_locked: track.type === 'audio' || track.type === 'video'
          ? track.audio_locked === true || legacyAudioLocked
          : undefined,
        visible: track.type === 'subtitle' ? track.visible !== false : track.visible,
        segments,
      } as MultiTrack
    }

    return {
      ...normalizedTrack,
      ...audioSettings,
      name: track.name,
      type: 'task' as const,
      task_mode: MULTITRACK_DEFAULT_TASK_MODE,
      color: MULTITRACK_TRACK_COLORS.task,
      segments: segments.map((segment) => ({
        ...segment,
        content: normalizeTaskSegmentContent(segment.content),
      })),
    }
  })

  const trackCounts: Record<MultiTrackType, number> = {
    task: 0,
    video: 0,
    audio: 0,
    subtitle: 0,
  }
  const namedTracks = tracks.map((track) => {
    const index = trackCounts[track.type]
    trackCounts[track.type] += 1
    const typeName = track.type.charAt(0).toUpperCase() + track.type.slice(1)
    return { ...track, name: `${typeName} ${index}` }
  })
  const normalizedAudioLocks = normalizeMultiTrackAudioLocks(namedTracks)
  const normalizedSharedAssets = synchronizeSharedTaskMods(synchronizeSharedTaskImages(normalizedAudioLocks))
  const totalLength = normalizeTotalLength(normalizedSharedAssets, frameRate)
  const taskMarkers = normalizeTaskMarkers(raw.task_markers, totalLength)

  return {
    ...omitLegacyVolume(raw),
    muted: raw.muted ?? false,
    volume_db: normalizedVolumeDb(raw.volume_db),
    frame_rate: frameRate,
    total_length: totalLength,
    task_markers: taskMarkers,
    task_overview: raw.task_overview === true,
    tracks: normalizedSharedAssets,
  }
}

function normalizeTaskMarkers(value: unknown, totalLength: number): MultiTrackTaskMarker[] {
  if (!Array.isArray(value)) return []

  const sorted = value.flatMap((marker) => {
    if (!marker || typeof marker !== 'object') return []
    const candidate = marker as Partial<MultiTrackTaskMarker>
    const frame = normalizeFrameValue(candidate.frame)
    if (typeof candidate.id !== 'string' || candidate.id.length === 0) return []
    if (frame === null || frame <= 0 || frame > totalLength) return []
    return [{ id: candidate.id, frame }]
  }).sort((left, right) => left.frame - right.frame)

  const seenFrames = new Set<number>()
  return sorted.filter((marker) => {
    if (seenFrames.has(marker.frame)) return false
    seenFrames.add(marker.frame)
    return true
  })
}
