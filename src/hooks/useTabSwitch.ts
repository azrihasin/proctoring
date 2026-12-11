import { useEffect, type RefObject } from 'react'
import { useLatestRef } from '@/hooks/useLatestRef'

type Params = {
  /** Only reports while the exam is active. */
  isActiveRef: RefObject<boolean>
  onHidden: () => void
  onVisible: () => void
}

/** Reports the tab being hidden (tab switch, minimize) and shown again. */
export function useTabSwitch({ isActiveRef, onHidden, onVisible }: Params) {
  const onHiddenRef = useLatestRef(onHidden)
  const onVisibleRef = useLatestRef(onVisible)

  useEffect(() => {
    const handleVisibilityChange = () => {
      if (document.hidden) {
        if (isActiveRef.current) onHiddenRef.current()
      } else {
        onVisibleRef.current()
      }
    }

    // A blur that leaves the document hidden shortly after is also a tab switch.
    const handleBlur = () => {
      if (isActiveRef.current && !document.hidden) {
        setTimeout(() => {
          if (document.hidden && isActiveRef.current) {
            handleVisibilityChange()
          }
        }, 100)
      }
    }

    document.addEventListener('visibilitychange', handleVisibilityChange)
    window.addEventListener('blur', handleBlur)
    return () => {
      document.removeEventListener('visibilitychange', handleVisibilityChange)
      window.removeEventListener('blur', handleBlur)
    }
  }, [isActiveRef, onHiddenRef, onVisibleRef])
}
