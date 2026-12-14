import { useEffect, useState } from 'react'
import type { MouseEvent } from 'react'
import { MULTITRACK_GUIDE_STEPS, type MultiTrackGuideAction } from '@/lib/multitrack-guide'

const SEEN_KEY = 'easy-media.multitrack.anchored-guide-seen'
const GUIDE_COMPLETION_DELAY_MS = 650
let guideSeen = false

function hasSeenGuide() {
  try {
    return guideSeen || localStorage.getItem(SEEN_KEY) === '1'
  } catch (error) {
    console.warn('[MultiTrackGuide] Could not read guide preference:', error)
    return guideSeen
  }
}

export function useMultiTrackGuide() {
  const [guide, setGuide] = useState<{ index: number; completed: boolean } | null>(null)
  const guideStep = guide?.index ?? null

  function setGuideStep(index: number | null) {
    setGuide(index === null ? null : { index, completed: false })
  }

  function completeGuideStep(...actions: MultiTrackGuideAction[]) {
    setGuide((current) => {
      if (!current || current.completed) return current
      const step = MULTITRACK_GUIDE_STEPS[current.index].name
      return actions.some((action) => action === step) ? { ...current, completed: true } : current
    })
  }

  useEffect(() => {
    if (!guide?.completed) return
    const timer = window.setTimeout(() => {
      setGuide((current) => current === guide ? { index: guide.index + 1, completed: false } : current)
    }, GUIDE_COMPLETION_DELAY_MS)
    return () => window.clearTimeout(timer)
  }, [guide])

  function openGuide() {
    if (!guideSeen) {
      guideSeen = true
      try {
        localStorage.setItem(SEEN_KEY, '1')
      } catch (error) {
        console.warn('[MultiTrackGuide] Could not save guide preference:', error)
      }
    }
    setGuideStep(0)
  }

  function startGuideOnFirstClick(event: MouseEvent<HTMLDivElement>) {
    const target = event.target
    // Opening a node, dropping it onto the canvas, and interacting with a React portal
    // aren't clicks inside the editor.
    if (guideStep !== null || !(target instanceof Element) || !event.currentTarget.contains(target)
      || target.closest('[data-multitrack-guide-trigger]') || hasSeenGuide()) return
    openGuide()
  }

  return {
    guideStep,
    guideStepCompleted: guide?.completed ?? false,
    setGuideStep,
    completeGuideStep,
    openGuide,
    startGuideOnFirstClick,
  }
}
