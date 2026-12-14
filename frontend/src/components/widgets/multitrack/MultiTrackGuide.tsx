import { useId, useLayoutEffect, useRef, useState, type RefObject } from 'react'
import { Button } from '@/components/ui/button'
import { useT } from '@/lib/i18n'
import { MULTITRACK_GUIDE_STEPS } from '@/lib/multitrack-guide'
import { MULTITRACK_CONTINUITY_MODES, MULTITRACK_TASK_MODES } from '@/lib/multitrack-utils'

const EDGE = 8
const GAP = 10

interface Bounds {
  left: number
  top: number
  width: number
  height: number
}

interface Placement {
  anchor: Bounds | null
  target: string
  left: number
  top: number
}

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), Math.max(min, max))
}

function measurePlacement(root: HTMLElement, panel: HTMLElement, targets: readonly string[]): Placement {
  const rootBounds = root.getBoundingClientRect()
  const scaleX = rootBounds.width / root.offsetWidth || 1
  const scaleY = rootBounds.height / root.offsetHeight || 1
  const rightLimit = root.clientWidth - EDGE - panel.offsetWidth
  const bottomLimit = root.clientHeight - EDGE - panel.offsetHeight

  for (const target of [...targets, 'show-timeline', 'guide']) {
    for (const element of root.querySelectorAll<HTMLElement>(`[data-multitrack-guide-target~="${target}"]:not(:disabled)`)) {
      if (element.closest('[aria-hidden="true"]')) continue
      const rect = element.getBoundingClientRect()
      const scrollBounds = element.closest('[data-multitrack-timeline-scroll]')?.getBoundingClientRect()
      const clipLeft = Math.max(rootBounds.left, scrollBounds?.left ?? rootBounds.left)
      const clipRight = Math.min(rootBounds.right, scrollBounds?.right ?? rootBounds.right)
      const clipTop = Math.max(rootBounds.top, scrollBounds?.top ?? rootBounds.top)
      const clipBottom = Math.min(rootBounds.bottom, scrollBounds?.bottom ?? rootBounds.bottom)
      if (rect.width === 0 || rect.height === 0 || rect.right <= clipLeft || rect.left >= clipRight
        || rect.bottom <= clipTop || rect.top >= clipBottom) continue

      const left = (Math.max(rect.left, clipLeft) - rootBounds.left) / scaleX
      const top = (Math.max(rect.top, clipTop) - rootBounds.top) / scaleY
      const right = (Math.min(rect.right, clipRight) - rootBounds.left) / scaleX
      const bottom = (Math.min(rect.bottom, clipBottom) - rootBounds.top) / scaleY
      const anchor = { left, top, width: right - left, height: bottom - top }
      const centerX = clamp((left + right - panel.offsetWidth) / 2, EDGE, rightLimit)
      const centerY = clamp((top + bottom - panel.offsetHeight) / 2, EDGE, bottomLimit)
      const above = top - GAP - panel.offsetHeight
      const below = bottom + GAP
      const besideRight = right + GAP
      const besideLeft = left - GAP - panel.offsetWidth
      if (target === 'user-prompt' || target === 'add-image' || target === 'image-area') {
        if (besideRight <= rightLimit) return { anchor, target, left: besideRight, top: centerY }
        if (besideLeft >= EDGE) return { anchor, target, left: besideLeft, top: centerY }
      }
      if (above >= EDGE) return { anchor, target, left: centerX, top: above }
      if (below <= bottomLimit) return { anchor, target, left: centerX, top: below }
      if (besideRight <= rightLimit) return { anchor, target, left: besideRight, top: centerY }
      if (besideLeft >= EDGE) return { anchor, target, left: besideLeft, top: centerY }
      // Pin to the edge furthest from the target when the widget is too short
      // to fit the entire card beside it.
      return { anchor, target, left: centerX, top: top > root.clientHeight - bottom ? EDGE : Math.max(EDGE, bottomLimit) }
    }
  }

  return { anchor: null, target: '', left: EDGE, top: EDGE }
}

function samePlacement(previous: Placement | null, next: Placement) {
  return previous?.target === next.target && previous.left === next.left && previous.top === next.top
    && previous.anchor?.left === next.anchor?.left && previous.anchor?.top === next.anchor?.top
    && previous.anchor?.width === next.anchor?.width && previous.anchor?.height === next.anchor?.height
}

function prerequisite(step: string, target: string, isMiniMax: boolean) {
  if (target === 'show-timeline') return 'multitrackGuide.expandTimeline'
  if ((step === 'videoLock' || step === 'audioLock') && !isMiniMax) return 'multitrackGuide.minimaxLock'
  if (step === 'continuity' && !isMiniMax) return 'multitrackGuide.minimaxContinuity'
  if (target === 'continuity-task') return 'multitrackGuide.selectLaterTask'
  if (target === 'add-task' && step === 'continuity') return 'multitrackGuide.createContinuityTask'
  if (target === 'individual-mode') return 'multitrackGuide.individualMode'
  if (target === 'task-segment') return 'multitrackGuide.selectTask'
  if (target === 'add-task' && step !== 'task') return 'multitrackGuide.createTaskFirst'
  if (target === 'new-video-track') return 'multitrackGuide.createVideoTrack'
  if (target === 'new-audio-track') return 'multitrackGuide.createAudioTrack'
  if (step === 'share' && target !== 'share') return 'multitrackGuide.addReferenceFirst'
  if (step === 'videoLock' && target === 'add-video') return 'multitrackGuide.addVideoFirst'
  if (step === 'audioLock' && target === 'add-audio') return 'multitrackGuide.addAudioFirst'
  return null
}

interface MultiTrackGuideProps {
  rootRef: RefObject<HTMLDivElement | null>
  index: number
  isMiniMax: boolean
  completed?: boolean
  onStepChange: (index: number | null) => void
}

export function MultiTrackGuide({ rootRef, index, isMiniMax, completed = false, onStepChange }: MultiTrackGuideProps) {
  const t = useT()
  const titleId = useId()
  const cardRef = useRef<HTMLElement>(null)
  const [placement, setPlacement] = useState<Placement | null>(null)
  const step = MULTITRACK_GUIDE_STEPS[index]
  const optionLabels = step.name === 'continuity' ? 'multitrackContinuityModes' : 'multitrackTaskModes'
  const options = step.name === 'continuity' ? MULTITRACK_CONTINUITY_MODES
    : step.name === 'generation' ? MULTITRACK_TASK_MODES.filter((mode) => isMiniMax || mode !== 'passthrough')
    : []

  useLayoutEffect(() => {
    const root = rootRef.current
    const card = cardRef.current
    if (!root || !card) return
    function measure() {
      if (!root || !card) return
      const next = measurePlacement(root, card, step.name === 'continuity' && !isMiniMax ? ['guide'] : step.targets)
      setPlacement((previous) => samePlacement(previous, next) ? previous : next)
    }
    let frame = 0
    function scheduleMeasure() {
      if (frame) return
      frame = requestAnimationFrame(() => {
        frame = 0
        measure()
      })
    }

    measure()
    const resizeObserver = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(scheduleMeasure)
    resizeObserver?.observe(root)
    resizeObserver?.observe(card)
    const overlay = card.parentElement
    const mutationObserver = new MutationObserver((records) => {
      if (records.some((record) => !overlay?.contains(record.target))) scheduleMeasure()
    })
    mutationObserver.observe(root, {
      childList: true, subtree: true, attributes: true,
      attributeFilter: ['aria-hidden', 'disabled', 'style', 'data-multitrack-guide-target'],
    })
    root.addEventListener('scroll', scheduleMeasure, true)
    root.addEventListener('transitionend', scheduleMeasure)
    return () => {
      resizeObserver?.disconnect()
      mutationObserver.disconnect()
      root.removeEventListener('scroll', scheduleMeasure, true)
      root.removeEventListener('transitionend', scheduleMeasure)
      if (frame) cancelAnimationFrame(frame)
    }
  }, [rootRef, step, isMiniMax])

  const hint = prerequisite(step.name, placement?.target ?? '', isMiniMax)
  return (
    <div className="pointer-events-none absolute inset-0 z-40" data-multitrack-guide-overlay="">
      {placement?.anchor && (
        <div
          aria-hidden="true"
          data-multitrack-guide-highlight={placement.target}
          className="absolute rounded-sm ring-2 ring-highlight shadow-sm"
          style={placement.anchor}
        />
      )}
      <section
        ref={cardRef}
        aria-labelledby={titleId}
        data-multitrack-guide-step={step.name}
        className="pointer-events-auto absolute grid max-h-[calc(100%-1rem)] w-72 max-w-[calc(100%-1rem)] select-text gap-2 overflow-y-auto rounded-lg border border-highlight/60 bg-popover p-3 text-popover-foreground shadow-lg"
        style={{ left: placement?.left ?? EDGE, top: placement?.top ?? EDGE }}
        onPointerDown={(event) => event.stopPropagation()}
        onClick={(event) => event.stopPropagation()}
        onKeyDown={(event) => {
          event.stopPropagation()
          if (event.key === 'Escape') onStepChange(null)
        }}
      >
        <div aria-live="polite" className="space-y-1.5">
          <p className="text-[10px] text-muted-foreground">{t('multitrackGuide.progress', { n: index + 1, total: MULTITRACK_GUIDE_STEPS.length })}</p>
          <h3 id={titleId} className="text-sm font-semibold">{t(`multitrackGuide.${step.name}Title`)}</h3>
          <p className="text-xs leading-relaxed text-muted-foreground">{t(`multitrackGuide.${step.name}Description`)}</p>
          {options.length > 0 && (
            <dl className="space-y-1 text-[11px] leading-snug">
              {options.map((mode) => (
                <div key={mode}>
                  <dt className="inline font-medium">{t(`${optionLabels}.${mode}`)}</dt>{' '}
                  <dd className="inline text-muted-foreground">{t(`multitrackGuide.option_${mode}`)}</dd>
                </div>
              ))}
            </dl>
          )}
          {completed
            ? <p className="text-xs leading-relaxed text-highlight">{t('multitrackGuide.stepCompleted')}</p>
            : hint && <p className="text-xs leading-relaxed text-highlight">{t(hint)}</p>}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-1">
          <Button type="button" variant="ghost" size="sm" className="px-2" onClick={() => onStepChange(null)}>{t('multitrackGuide.skip')}</Button>
          <div className="flex gap-1">
            <Button type="button" variant="outline" size="sm" className="px-2" disabled={index === 0} onClick={() => onStepChange(index - 1)}>{t('multitrackGuide.previous')}</Button>
            <Button type="button" size="sm" className="px-2" onClick={() => onStepChange(index === MULTITRACK_GUIDE_STEPS.length - 1 ? null : index + 1)}>
              {t(index === MULTITRACK_GUIDE_STEPS.length - 1 ? 'multitrackGuide.finish' : 'multitrackGuide.next')}
            </Button>
          </div>
        </div>
      </section>
    </div>
  )
}
