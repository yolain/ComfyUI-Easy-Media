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

  function play(video: HTMLVideoElement) {
    void video.play().catch((error: unknown) => {
      if (videoRef.current !== video || !playingRef.current) return
      console.error('[ProjectDemo] Could not play the video', error)
      pause()
      setFailed(true)
    })
  }

  function seek(frame: number) {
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
  }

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

  function toggle() {
    if (playingRef.current) {
      pause()
      return
    }
    if (!active) return
    playingRef.current = true
    setPlaying(true)
    setFailed(false)
    const video = videoRef.current
    if (video?.error) {
      video.load()
    } else if (video?.ended && index === timeline.segments.length - 1) {
      seek(0)
      if (index === 0) play(video)
    } else if (video) {
      play(video)
    }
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
    seek,
    toggle,
    loaded,
    ended,
    onTimeUpdate: (video: HTMLVideoElement) => setTime(video.currentTime),
    onError: () => { pause(); setFailed(true) },
  }
}
