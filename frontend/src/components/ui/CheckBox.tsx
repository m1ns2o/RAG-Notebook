import React from 'react'
import { Check, Minus } from 'lucide-react'

interface CheckBoxProps {
  checked: boolean
  indeterminate?: boolean
  onChange: () => void
  ariaLabel: string
}

export const CheckBox: React.FC<CheckBoxProps> = ({
  checked,
  indeterminate = false,
  onChange,
  ariaLabel,
}) => {
  const active = checked || indeterminate
  return (
    <button
      type="button"
      role="checkbox"
      aria-checked={indeterminate ? 'mixed' : checked}
      aria-label={ariaLabel}
      onClick={(e) => {
        e.stopPropagation()
        onChange()
      }}
      style={
        active
          ? {
              backgroundColor: 'var(--accent-primary)',
              borderColor: 'var(--accent-primary)',
              color: '#ffffff',
            }
          : {
              backgroundColor: 'var(--paper-surface)',
              borderColor: 'var(--border-strong)',
              color: 'transparent',
            }
      }
      className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-[5px] border transition-colors hover:border-stone-500 cursor-pointer"
    >
      {indeterminate ? (
        <Minus className="h-2.5 w-2.5 stroke-[3]" />
      ) : checked ? (
        <Check className="h-2.5 w-2.5 stroke-[3]" />
      ) : null}
    </button>
  )
}
