import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useRef, useState } from 'react'
import { describe, expect, it, vi } from 'vitest'
import { Button } from '@/components/ui/button'
import { MultiTrackGuide } from '@/components/widgets/multitrack/MultiTrackGuide'
import { useMultiTrackGuide } from '@/hooks/use-multitrack-guide'

function Editor({ completeActions = false }: { completeActions?: boolean }) {
  const ref = useRef<HTMLDivElement>(null)
  const [created, setCreated] = useState(false)
  const [selectedLater, setSelectedLater] = useState(false)
  const guide = useMultiTrackGuide()
  return (
    <div ref={ref} data-testid="editor" onClickCapture={guide.startGuideOnFirstClick}>
      <Button data-multitrack-guide-target="add-task" onClick={() => {
        setCreated(true)
        if (completeActions) guide.completeGuideStep('task')
      }}>Add task</Button>
      {created && (
        <>
          <Button data-multitrack-guide-target="add-image" onClick={() => {
            if (completeActions) guide.completeGuideStep('image')
          }}>Add image</Button>
          <Button data-multitrack-guide-target="generation-type">Task mode</Button>
          <Button data-multitrack-guide-target="continuity-task" onClick={() => setSelectedLater(true)}>Select later segment</Button>
          {selectedLater && <Button data-multitrack-guide-target="continuity-mode">Continuity mode</Button>}
        </>
      )}
      <Button data-multitrack-guide-trigger="" onClick={guide.openGuide}>Open guide</Button>
      {guide.guideStep !== null && (
        <MultiTrackGuide rootRef={ref} index={guide.guideStep} completed={guide.guideStepCompleted} onStepChange={guide.setGuideStep} isMiniMax />
      )}
    </div>
  )
}

describe('MultiTrackGuide', () => {
  it('waits for an editor interaction and anchors the steps to the enabled controls', async () => {
    const { container } = render(<Editor />)
    const root = screen.getByTestId('editor')
    const layout = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      if (this === root) return new DOMRect(0, 0, 640, 500)
      return new DOMRect(30, this.matches('[data-multitrack-guide-target="add-task"]') ? 350 : 80, 32, 24)
    })
    try {
      expect(screen.queryByRole('region')).toBeNull()
      fireEvent.click(screen.getByRole('button', { name: 'Add task' }))
      expect(screen.getByRole('button', { name: 'Add image' })).toBeTruthy()
      expect(screen.getByRole('region', { name: 'Add a task segment' })).toBeTruthy()
      expect(container.querySelector('[data-multitrack-guide-highlight="add-task"]')).toBeTruthy()
      expect(screen.queryByRole('dialog')).toBeNull()

      fireEvent.click(screen.getByRole('button', { name: 'Next' }))
      await waitFor(() => expect(container.querySelector('[data-multitrack-guide-highlight="add-image"]')).toBeTruthy())
      fireEvent.click(screen.getByRole('button', { name: 'Next' }))
      fireEvent.click(screen.getByRole('button', { name: 'Next' }))
      expect(screen.getByRole('region', { name: 'Choose a generation type' })).toBeTruthy()
      expect(container.querySelector('[data-multitrack-guide-highlight="generation-type"]')).toBeTruthy()
      fireEvent.click(screen.getByRole('button', { name: 'Next' }))
      expect(screen.getByRole('region', { name: 'Choose a continuity mode' })).toBeTruthy()
      expect(container.querySelector('[data-multitrack-guide-highlight="continuity-task"]')).toBeTruthy()
      fireEvent.click(screen.getByRole('button', { name: 'Select later segment' }))
      await waitFor(() => expect(container.querySelector('[data-multitrack-guide-highlight="continuity-mode"]')).toBeTruthy())
      fireEvent.click(screen.getByRole('button', { name: 'Skip guide' }))
      fireEvent.click(screen.getByRole('button', { name: 'Add task' }))
      expect(screen.queryByRole('region')).toBeNull()

      fireEvent.click(screen.getByRole('button', { name: 'Open guide' }))
      expect(screen.getByRole('region', { name: 'Add a task segment' })).toBeTruthy()
    } finally {
      layout.mockRestore()
    }
  })

  it('advances after a matching completion and cancels a pending advance when the guide is skipped', () => {
    vi.useFakeTimers()
    const { unmount } = render(<Editor completeActions />)
    try {
      fireEvent.click(screen.getByRole('button', { name: 'Open guide' }))
      fireEvent.click(screen.getByRole('button', { name: 'Add task' }))
      expect(screen.getByText('Done. Moving to the next step…')).toBeTruthy()
      act(() => vi.advanceTimersByTime(650))
      expect(screen.getByRole('region', { name: 'Add a reference image' })).toBeTruthy()

      fireEvent.click(screen.getByRole('button', { name: 'Add task' }))
      act(() => vi.advanceTimersByTime(650))
      expect(screen.getByRole('region', { name: 'Add a reference image' })).toBeTruthy()

      fireEvent.click(screen.getByRole('button', { name: 'Add image' }))
      act(() => vi.advanceTimersByTime(650))
      expect(screen.getByRole('region', { name: 'Write a prompt' })).toBeTruthy()

      fireEvent.click(screen.getByRole('button', { name: 'Back' }))
      fireEvent.click(screen.getByRole('button', { name: 'Add image' }))
      fireEvent.click(screen.getByRole('button', { name: 'Skip guide' }))
      act(() => vi.advanceTimersByTime(650))
      expect(screen.queryByRole('region')).toBeNull()
    } finally {
      unmount()
      vi.useRealTimers()
    }
  })
})
