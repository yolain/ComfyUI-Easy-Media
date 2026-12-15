import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { ProjectDemoClip } from '@/lib/project-demo'

export function useProjectDemoPlayback(clips: ProjectDemoClip[], frameRate: number) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const pendingTime = useRef(0)
  const playingRef = useRef(false)
  const [playing, setPlaying] = useState(false)
  const [index, setIndex] = useState(0)
  const [time, setTime] = useState(0)
  const [failed, setFailed] = useState(false)
  const timeline = useMemo(() => {
    let total = 0
    const segments = clips.map((clip) => {
      const frames = Math.max(1, Math.round(clip.duration * frameRate))
      const segment = { ...clip, start: total, frames }
      total += frames
      return segment
    })
    return { segments, total }
  }, [clips, frameRate])
  const active = timeline.segments[index]

  const pause = useCallback(() => {
    playingRef.current = false
    setPlaying(false)
    videoRef.current?.pause()
  }, [])

  useEffect(() => {
    pause()
    pendingTime.current = 0
    setIndex(0)
    setTime(0)
    setFailed(false)
  }, [clips, pause])

  const play = useCallback((video: HTMLVideoElement) => {
    void video.play().catch((error: unknown) => {
      if (videoRef.current !== video || !playingRef.current) return
      console.error('[ProjectDemo] Could not play the video', error)
      pause()
      setFailed(true)
    })
  }, [pause])

  const seek = useCallback((frame: number) => {
    const nextFrame = Math.max(0, Math.min(timeline.total - 1, Math.round(frame)))
    const nextIndex = timeline.segments.findIndex((clip) => nextFrame < clip.start + clip.frames)
    const next = timeline.segments[nextIndex]
    if (!next) return
    const seconds = (nextFrame - next.start) / frameRate
    pendingTime.current = seconds
    setTime(seconds)
    if (nextIndex !== index) {
      setFailed(false)
      setIndex(nextIndex)
      return
    }
    const video = videoRef.current
    if (video?.readyState) video.currentTime = Math.min(seconds, video.duration)
  }, [frameRate, index, timeline])

  function loaded(video: HTMLVideoElement) {
    video.currentTime = Math.min(pendingTime.current, video.duration)
    if (playingRef.current) play(video)
  }

  function ended() {
    if (index + 1 < timeline.segments.length) {
      seek(timeline.segments[index + 1].start)
    } else {
      pause()
      setTime(active?.duration ?? 0)
    }
  }

  const start = useCallback((fromStart: boolean, muted?: boolean) => {
    if (!active) return
    playingRef.current = true
    setPlaying(true)
    setFailed(false)
    const video = videoRef.current
    if (fromStart || (video?.ended && index === timeline.segments.length - 1)) {
      seek(0)
      if (index !== 0) {
        // The first clip starts in loaded() after React replaces the video.
        video?.pause()
        return
      }
    }
    if (!video) return
    if (typeof muted === 'boolean') video.muted = muted
    if (video.error) video.load()
    else play(video)
  }, [active, index, play, seek, timeline.segments.length])

  const playFromStart = useCallback((muted?: boolean) => start(true, muted), [start])

  function toggle() {
    if (playingRef.current) pause()
    else start(false)
  }

  return {
    ...timeline,
    videoRef,
    active,
    index,
    playing,
    failed,
    frame: active ? active.start + Math.min(active.frames, Math.floor(time * frameRate)) : 0,
    pause,
    playFromStart,
    seek,
    toggle,
    loaded,
    ended,
    onTimeUpdate: (video: HTMLVideoElement) => setTime(video.currentTime),
    onError: () => { pause(); setFailed(true) },
  }
}
