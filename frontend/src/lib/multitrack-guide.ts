export const MULTITRACK_GUIDE_STEPS = [
  { name: 'task', targets: ['add-task'] },
  { name: 'image', targets: ['add-image', 'image-area', 'individual-mode', 'task-segment', 'add-task'] },
  { name: 'prompt', targets: ['user-prompt', 'task-segment', 'add-task'] },
  { name: 'generation', targets: ['generation-type', 'task-segment', 'add-task'] },
  { name: 'continuity', targets: ['continuity-mode', 'continuity-task', 'add-task'] },
  { name: 'video', targets: ['add-video', 'new-video-track'] },
  { name: 'audio', targets: ['add-audio', 'new-audio-track'] },
  { name: 'share', targets: ['share', 'add-image', 'image-area', 'individual-mode', 'task-segment', 'add-task'] },
  { name: 'videoLock', targets: ['video-lock', 'add-video', 'new-video-track'] },
  { name: 'audioLock', targets: ['audio-lock', 'add-audio', 'new-audio-track'] },
] as const

export type MultiTrackGuideAction = 'task' | 'image' | 'video' | 'audio'
