import { X } from 'lucide-react'
import { useStrings } from '@/hooks/useStrings'
import type { WarningToast } from '@/types/proctoring'

type Props = {
  toasts: WarningToast[]
  onDismiss: (id: string) => void
}

export function WarningToastStack({ toasts, onDismiss }: Props) {
  const t = useStrings()

  return (
    <div
      className="absolute bottom-3 left-3 flex flex-col gap-2 pointer-events-none"
      style={{ zIndex: 20 }}
    >
      {toasts.map(toast => (
        <div
          key={toast.id}
          className="flex items-center gap-1 rounded-md bg-white px-1.5 py-1 text-[10px] shadow-[0_8px_32px_rgba(0,0,0,0.12),0_0_0_1px_rgba(0,0,0,0.06)] animate-in fade-in slide-in-from-left-2 pointer-events-auto"
        >
          <span className="font-semibold text-red-600">{t.warning}</span>
          <span className="text-slate-400">:</span>
          <span className="text-slate-700">{toast.label}</span>
          <button
            type="button"
            onClick={() => onDismiss(toast.id)}
            className="ml-1 shrink-0 rounded-sm p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700 transition-colors"
            aria-label={t.dismissWarning}
          >
            <X className="h-2.5 w-2.5" />
          </button>
        </div>
      ))}
    </div>
  )
}
