import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Check, ChevronDown, Search } from 'lucide-react'

export interface PopoverSelectOption {
  value: string
  label: string
  description?: string
  badge?: string
  group?: string
}

interface PopoverSelectProps {
  value: string
  options: PopoverSelectOption[]
  onChange: (value: string) => void
  prefix?: string
  placeholder?: string
  icon?: React.ReactNode
  align?: 'left' | 'right'
  placement?: 'bottom' | 'top'
  searchable?: boolean
  allowCustomValue?: boolean
  size?: 'sm' | 'md'
  className?: string
  menuWidthClass?: string
}

export const PopoverSelect: React.FC<PopoverSelectProps> = ({
  value,
  options,
  onChange,
  prefix,
  placeholder = '선택',
  icon,
  align = 'left',
  placement = 'bottom',
  searchable = false,
  allowCustomValue = false,
  size = 'sm',
  className = '',
  menuWidthClass = 'min-w-[220px]',
}) => {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const containerRef = useRef<HTMLDivElement | null>(null)

  const selected = options.find((o) => o.value === value)

  useEffect(() => {
    if (!open) {
      setQuery('')
      return
    }
    const onPointerDown = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('mousedown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return options
    return options.filter(
      (o) =>
        o.label.toLowerCase().includes(q) ||
        o.value.toLowerCase().includes(q) ||
        (o.description || '').toLowerCase().includes(q) ||
        (o.badge || '').toLowerCase().includes(q),
    )
  }, [options, query])

  const customCandidate =
    allowCustomValue &&
    query.trim().includes('/') &&
    !options.some((o) => o.value.toLowerCase() === query.trim().toLowerCase())
      ? query.trim()
      : null

  const paddingCls = size === 'sm' ? 'px-2.5 py-1 text-[11px]' : 'px-3 py-1.5 text-xs'
  const posCls = placement === 'top' ? 'bottom-full mb-1.5' : 'top-full mt-1.5'
  const alignCls = align === 'right' ? 'right-0' : 'left-0'

  return (
    <div ref={containerRef} className={`relative inline-block ${className}`}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="listbox"
        aria-expanded={open}
        style={{
          backgroundColor: 'var(--paper-surface)',
          borderColor: open ? 'var(--accent-primary)' : 'var(--border-hairline)',
          color: 'var(--ink-primary)',
          boxShadow: open ? '0 0 0 2px rgba(58, 99, 146, 0.16)' : '0 1px 2px rgba(23, 33, 51, 0.04)',
        }}
        className={`inline-flex items-center gap-1.5 rounded-lg border font-medium transition hover:border-stone-400 focus:outline-none cursor-pointer whitespace-nowrap ${paddingCls}`}
      >
        {icon && <span className="shrink-0 opacity-75">{icon}</span>}
        {prefix && (
          <span style={{ color: 'var(--ink-muted)' }} className="font-normal">
            {prefix}
          </span>
        )}
        <span className="max-w-[148px] truncate">{selected?.label || value || placeholder}</span>
        <ChevronDown
          className={`h-3.5 w-3.5 shrink-0 opacity-55 transition-transform duration-150 ${
            open ? 'rotate-180' : ''
          }`}
        />
      </button>

      {open && (
        <div
          role="listbox"
          style={{
            backgroundColor: 'var(--paper-surface)',
            borderColor: 'var(--border-strong)',
            boxShadow: '0 12px 32px -6px rgba(26, 25, 23, 0.18), 0 2px 6px rgba(26, 25, 23, 0.06)',
          }}
          className={`absolute ${posCls} ${alignCls} z-50 rounded-xl border p-1.5 ${menuWidthClass}`}
        >
          {searchable && (
            <div
              style={{
                backgroundColor: 'var(--paper-bg)',
                borderColor: 'var(--border-hairline)',
              }}
              className="mb-1.5 flex items-center gap-1.5 rounded-lg border px-2 py-1"
            >
              <Search className="h-3 w-3 shrink-0 opacity-50" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && customCandidate) {
                    e.preventDefault()
                    onChange(customCandidate)
                    setOpen(false)
                  }
                }}
                placeholder={allowCustomValue ? '모델 검색 또는 OpenRouter ID 입력...' : '검색...'}
                autoFocus
                style={{ color: 'var(--ink-primary)' }}
                className="w-full bg-transparent text-[11px] focus:outline-none"
              />
            </div>
          )}

          <div className="max-h-72 overflow-y-auto space-y-0.5 pr-0.5">
            {customCandidate && (
              <button
                type="button"
                onClick={() => {
                  onChange(customCandidate)
                  setOpen(false)
                }}
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent-primary)',
                }}
                className="flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-xs font-semibold hover:brightness-95 cursor-pointer"
              >
                <span className="truncate">직접 지정: {customCandidate}</span>
              </button>
            )}

            {filtered.map((opt) => {
              const isSelected = opt.value === value
              return (
                <button
                  key={opt.value}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  onClick={() => {
                    onChange(opt.value)
                    setOpen(false)
                  }}
                  style={
                    isSelected
                      ? {
                          backgroundColor: 'var(--accent-soft)',
                          color: 'var(--accent-primary)',
                        }
                      : { color: 'var(--ink-primary)' }
                  }
                  className="flex w-full items-start justify-between gap-2 rounded-lg px-2.5 py-2 text-left transition hover:bg-stone-100/90 cursor-pointer"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5 text-xs font-semibold">
                      <span className="truncate">{opt.label}</span>
                      {opt.badge && (
                        <span
                          style={{
                            backgroundColor: isSelected ? 'var(--accent-primary)' : 'var(--paper-muted)',
                            color: isSelected ? '#ffffff' : 'var(--ink-secondary)',
                          }}
                          className="shrink-0 rounded px-1.5 py-0.2 text-[10px] font-semibold"
                        >
                          {opt.badge}
                        </span>
                      )}
                    </div>
                    {opt.description && (
                      <p
                        style={{ color: 'var(--ink-muted)' }}
                        className="mt-0.5 text-[10px] leading-snug line-clamp-1"
                      >
                        {opt.description}
                      </p>
                    )}
                  </div>
                  {isSelected && <Check className="mt-0.5 h-3.5 w-3.5 shrink-0" />}
                </button>
              )
            })}

            {filtered.length === 0 && !customCandidate && (
              <p style={{ color: 'var(--ink-muted)' }} className="px-2 py-3 text-center text-[11px]">
                일치하는 항목이 없습니다
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
