import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Check, ChevronDown, Hash, Plus } from 'lucide-react'

interface TagPickerPopoverProps {
  availableTags: string[]
  selectedTags: string[]
  onChange: (nextTags: string[]) => void
  onCreateTag?: (newTag: string) => Promise<void> | void
  placeholder?: string
  placement?: 'bottom' | 'top'
}

/**
 * Compact popover tag selector — prevents dumping dozens of tag chips inline
 * and breaking narrow sidebar proportions.
 */
export const TagPickerPopover: React.FC<TagPickerPopoverProps> = ({
  availableTags,
  selectedTags,
  onChange,
  onCreateTag,
  placeholder = '태그 선택',
  placement = 'bottom',
}) => {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const rootRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const mergedTags = useMemo(() => {
    const s = new Set([...availableTags, ...selectedTags])
    const arr = Array.from(s).sort((a, b) => a.localeCompare(b, 'ko'))
    const q = query.trim().toLowerCase()
    return q ? arr.filter((t) => t.toLowerCase().includes(q)) : arr
  }, [availableTags, selectedTags, query])

  const cleanQuery = query.trim().replace(/^#+/, '')
  const canCreate =
    cleanQuery.length > 0 &&
    !availableTags.some((t) => t.toLowerCase() === cleanQuery.toLowerCase()) &&
    !selectedTags.some((t) => t.toLowerCase() === cleanQuery.toLowerCase())

  const toggleTag = (tag: string) => {
    if (selectedTags.includes(tag)) {
      onChange(selectedTags.filter((t) => t !== tag))
    } else {
      onChange([...selectedTags, tag])
    }
  }

  const handleAddNew = async () => {
    if (!cleanQuery) return
    await onCreateTag?.(cleanQuery)
    if (!selectedTags.includes(cleanQuery)) {
      onChange([...selectedTags, cleanQuery])
    }
    setQuery('')
  }

  return (
    <div ref={rootRef} className="relative w-full">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        style={{
          backgroundColor: 'var(--paper-surface)',
          borderColor: open ? 'var(--accent-primary)' : 'var(--border-hairline)',
          color: 'var(--ink-primary)',
        }}
        className="flex w-full items-center justify-between gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] transition hover:border-stone-400 cursor-pointer"
      >
        <div className="flex items-center gap-1 min-w-0 overflow-hidden">
          <Hash className="h-3 w-3 shrink-0 opacity-60" />
          {selectedTags.length === 0 ? (
            <span style={{ color: 'var(--ink-muted)' }} className="truncate">
              {placeholder}
            </span>
          ) : (
            <>
              {selectedTags.slice(0, 2).map((t) => (
                <span
                  key={t}
                  style={{
                    backgroundColor: 'var(--accent-soft)',
                    color: 'var(--accent-primary)',
                  }}
                  className="truncate max-w-[72px] rounded px-1.5 py-0.2 text-[10px] font-semibold"
                >
                  {t}
                </span>
              ))}
              {selectedTags.length > 2 && (
                <span
                  style={{
                    backgroundColor: 'var(--paper-muted)',
                    color: 'var(--ink-secondary)',
                  }}
                  className="shrink-0 rounded px-1 py-0.2 text-[10px] font-semibold"
                >
                  +{selectedTags.length - 2}
                </span>
              )}
            </>
          )}
        </div>
        <ChevronDown
          className={`h-3.5 w-3.5 shrink-0 opacity-55 transition-transform ${open ? 'rotate-180' : ''}`}
        />
      </button>

      {open && (
        <div
          style={{
            backgroundColor: 'var(--paper-surface)',
            borderColor: 'var(--border-strong)',
            boxShadow: '0 10px 28px -6px rgba(26, 25, 23, 0.16), 0 2px 6px rgba(26, 25, 23, 0.06)',
          }}
          className={`absolute left-0 right-0 z-50 rounded-xl border p-1.5 space-y-1.5 ${
            placement === 'top' ? 'bottom-full mb-1.5' : 'top-full mt-1'
          }`}
        >
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault()
                if (canCreate) handleAddNew()
                else if (mergedTags.length === 1) toggleTag(mergedTags[0])
              }
            }}
            placeholder="태그 검색 또는 새 태그 입력..."
            style={{
              backgroundColor: 'var(--paper-bg)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-primary)',
            }}
            className="w-full rounded-lg border px-2 py-1 text-[11px] focus:outline-none"
          />

          <div className="max-h-40 overflow-y-auto space-y-0.5 pr-0.5">
            {canCreate && (
              <button
                type="button"
                onClick={handleAddNew}
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent-primary)',
                }}
                className="flex w-full items-center gap-1.5 rounded-lg px-2 py-1.5 text-left text-[11px] font-semibold hover:brightness-95 cursor-pointer"
              >
                <Plus className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">새 태그 &quot;#{cleanQuery}&quot; 추가</span>
              </button>
            )}

            {mergedTags.map((tag) => {
              const active = selectedTags.includes(tag)
              return (
                <button
                  key={tag}
                  type="button"
                  onClick={() => toggleTag(tag)}
                  style={
                    active
                      ? { backgroundColor: 'var(--accent-soft)', color: 'var(--accent-primary)' }
                      : { color: 'var(--ink-primary)' }
                  }
                  className="flex w-full items-center justify-between rounded-lg px-2 py-1.5 text-left text-[11px] font-medium hover:bg-stone-100/80 transition cursor-pointer"
                >
                  <span className="truncate">#{tag}</span>
                  {active && <Check className="h-3.5 w-3.5 shrink-0" />}
                </button>
              )
            })}

            {mergedTags.length === 0 && !canCreate && (
              <p style={{ color: 'var(--ink-muted)' }} className="px-2 py-2 text-center text-[11px]">
                태그가 없습니다
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
