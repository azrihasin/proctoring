import { useEffect, useRef, useState } from 'react'
import { Check, Layers } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import type { OverlayFlags } from '@/types/proctoring'

const ITEMS: Array<{ key: keyof OverlayFlags; label: string }> = [
  { key: 'person', label: 'Person detection' },
  { key: 'phone', label: 'Phone usage detection' },
  { key: 'eyes', label: 'Eye looking away detection' },
  { key: 'headTurn', label: 'Head turn detection' },
  { key: 'hands', label: 'Hand landmarks' },
]

type Props = {
  overlays: OverlayFlags
  onToggle: (key: keyof OverlayFlags) => void
}

/** Dropdown of the debug overlays drawn on the webcam. */
export function OverlayMenu({ overlays, onToggle }: Props) {
  const [isOpen, setIsOpen] = useState(false)
  const menuRef = useRef<HTMLDivElement>(null)
  const anyOn = Object.values(overlays).some(Boolean)

  useEffect(() => {
    if (!isOpen) return
    const handleClickOutside = (event: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(event.target as Node)) {
        setIsOpen(false)
      }
    }
    document.addEventListener('mousedown', handleClickOutside)
    return () => document.removeEventListener('mousedown', handleClickOutside)
  }, [isOpen])

  return (
    <div className="relative" ref={menuRef}>
      <Button
        onClick={() => setIsOpen(open => !open)}
        variant={anyOn ? 'default' : 'secondary'}
        size="icon"
        title="Toggle detection overlays"
        aria-haspopup="true"
        aria-expanded={isOpen}
      >
        <Layers className="w-5 h-5" />
      </Button>
      {isOpen && (
        <div className="absolute right-0 top-full z-50 mt-2 w-60 rounded-md border border-input bg-background p-1 shadow-md">
          <div className="px-2 py-1.5 text-xs font-semibold text-muted-foreground">
            Show on webcam
          </div>
          {ITEMS.map(({ key, label }) => (
            <button
              key={key}
              type="button"
              onClick={() => onToggle(key)}
              className="flex w-full items-center gap-2 rounded-sm px-2 py-1.5 text-sm hover:bg-accent hover:text-accent-foreground"
            >
              <span
                className={cn(
                  'flex h-4 w-4 shrink-0 items-center justify-center rounded border',
                  overlays[key]
                    ? 'border-primary bg-primary text-primary-foreground'
                    : 'border-input bg-background'
                )}
              >
                {overlays[key] && <Check className="h-3 w-3" />}
              </span>
              <span>{label}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
