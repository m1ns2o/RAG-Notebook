import React, { useState } from 'react'
import { AlertTriangle, BookOpen, CheckCircle2, FileText, HelpCircle } from 'lucide-react'
import type { BBox, CitationRef } from '../types'
import { pdfBridge } from '../lib/pdfBridge'
import { useWorkspaceStore } from '../store/useWorkspaceStore'

interface CitationChipProps {
  citation: CitationRef
  inline?: boolean
}

function cleanShortTitle(raw: string, maxLen: number): string {
  const stripped = (raw || '')
    .replace(/\.pdf$/i, '')
    .replace(/\s*\([^)]*\)\s*/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
  if (!stripped) return '출처'
  if (stripped.length <= maxLen) return stripped
  return `${stripped.slice(0, maxLen).trimEnd()}…`
}

export const CitationChip: React.FC<CitationChipProps> = ({ citation, inline = false }) => {
  const openNoteInLeft = useWorkspaceStore((s) => s.openNoteInLeft)
  const doc = useWorkspaceStore((s) =>
    citation.doc_id ? s.documents.find((d) => d.doc_id === citation.doc_id) : undefined,
  )

  const handleClick = (e: React.MouseEvent) => {
    e.preventDefault()
    e.stopPropagation()

    if (citation.source_kind === 'note' && citation.note_id) {
      openNoteInLeft(citation.note_id)
      const linked = citation.linked_pdf_citations?.[0] as
        | { doc_id?: string; doc_name?: string; page?: number; bbox?: BBox; quote?: string; block_id?: string }
        | undefined
      if (linked?.doc_id && linked?.page) {
        pdfBridge.openCitation({
          docId: linked.doc_id,
          docName: linked.doc_name || '원본 PDF',
          page: linked.page,
          bbox: linked.bbox ?? null,
          quote: linked.quote || citation.quote,
          blockId: linked.block_id ?? null,
        })
      }
      return
    }

    if (citation.doc_id && citation.page) {
      pdfBridge.openCitation({
        docId: citation.doc_id,
        docName: doc?.title || citation.doc_name || '원본 PDF',
        page: citation.page,
        bbox: citation.bbox ?? null,
        quote: citation.quote,
        blockId: citation.matched_block_id || citation.block_id || null,
      })
    }
  }

  const fullTitle =
    citation.source_kind === 'note'
      ? citation.note_title || '단권화 노트'
      : doc?.title || citation.doc_name || '참고자료'
  const primaryTag = doc?.tags?.[0]

  const tooltip = [
    citation.source_kind === 'note'
      ? `단권화: ${fullTitle}`
      : `${fullTitle} p.${citation.page ?? '?'}`,
    doc?.tags?.length ? `태그: ${doc.tags.map((t) => `#${t}`).join(' ')}` : '',
    citation.verification_note || '',
    citation.quote ? `"${citation.quote.slice(0, 140)}"` : '',
  ]
    .filter(Boolean)
    .join('\n')

  if (inline) {
    const isBad = citation.verification_status === 'mismatch'
    const shortName = cleanShortTitle(fullTitle, 11)
    const inlineText =
      citation.source_kind === 'note'
        ? `노트·${shortName}`
        : `${shortName} p.${citation.page ?? '?'}`

    return (
      <button
        type="button"
        onClick={handleClick}
        title={tooltip}
        style={{
          backgroundColor: isBad ? 'var(--danger-bg)' : 'var(--cite-bg)',
          borderColor: isBad ? 'var(--danger-border)' : 'var(--cite-border)',
          color: isBad ? 'var(--danger-ink)' : 'var(--cite-ink)',
        }}
        className="mx-0.5 inline-flex items-center gap-1 rounded border px-1.5 py-0 text-[11px] font-semibold leading-5 align-baseline hover:brightness-95 transition cursor-pointer whitespace-nowrap"
      >
        {citation.source_kind === 'note' ? (
          <BookOpen className="h-2.5 w-2.5 shrink-0 opacity-75" />
        ) : (
          <FileText className="h-2.5 w-2.5 shrink-0 opacity-75" />
        )}
        <span>{inlineText}</span>
      </button>
    )
  }

  const palette =
    citation.verification_status === 'mismatch'
      ? { bg: 'var(--danger-bg)', border: 'var(--danger-border)', ink: 'var(--danger-ink)' }
      : citation.verification_status === 'partial'
        ? { bg: 'var(--warn-bg)', border: 'var(--warn-border)', ink: 'var(--warn-ink)' }
        : { bg: 'var(--cite-bg)', border: 'var(--cite-border)', ink: 'var(--cite-ink)' }

  const Icon =
    citation.verification_status === 'mismatch'
      ? AlertTriangle
      : citation.verification_status === 'partial'
        ? HelpCircle
        : citation.source_kind === 'note'
          ? BookOpen
          : citation.verification_status === 'verified'
            ? CheckCircle2
            : FileText

  const footerLabel =
    citation.source_kind === 'note'
      ? `단권화 · ${fullTitle}`
      : `${cleanShortTitle(fullTitle, 18)} · p.${citation.page ?? '?'}`

  return (
    <button
      type="button"
      onClick={handleClick}
      title={tooltip}
      style={{
        backgroundColor: palette.bg,
        borderColor: palette.border,
        color: palette.ink,
      }}
      className="inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs font-medium hover:brightness-95 transition cursor-pointer"
    >
      <Icon className="h-3.5 w-3.5 shrink-0" />
      <span className="max-w-[210px] truncate">{footerLabel}</span>
      {primaryTag && (
        <span
          style={{ backgroundColor: 'rgba(0,0,0,0.06)' }}
          className="hidden sm:inline-block rounded px-1 py-0 text-[10px] font-semibold opacity-80"
        >
          #{primaryTag}
        </span>
      )}
      {citation.verification_status === 'mismatch' && (
        <span className="font-bold">불일치</span>
      )}
    </button>
  )
}

interface GroupedCitationChipProps {
  citations: CitationRef[]
  inline?: boolean
}

/**
 * Renders 1 citation as a normal CitationChip, or 2+ citations on the same
 * document & page as a single clean chip (`문서명 · p.1 (N곳)`) that cycles
 * through each exact bbox highlight on consecutive clicks.
 */
export const GroupedCitationChip: React.FC<GroupedCitationChipProps> = ({
  citations,
  inline = false,
}) => {
  const [cursor, setCursor] = useState(0)
  const openNoteInLeft = useWorkspaceStore((s) => s.openNoteInLeft)
  const first = citations[0]
  const doc = useWorkspaceStore((s) =>
    first?.doc_id ? s.documents.find((d) => d.doc_id === first.doc_id) : undefined,
  )

  if (!first) return null
  if (citations.length === 1) {
    return <CitationChip citation={first} inline={inline} />
  }

  const activeIndex = cursor % citations.length
  const hasMismatch = citations.some((c) => c.verification_status === 'mismatch')
  const hasPartial = !hasMismatch && citations.some((c) => c.verification_status === 'partial')
  const allVerified = citations.every((c) => c.verification_status === 'verified')

  const fullTitle =
    first.source_kind === 'note'
      ? first.note_title || '단권화 노트'
      : doc?.title || first.doc_name || '참고자료'

  const handleClick = (e: React.MouseEvent) => {
    e.preventDefault()
    e.stopPropagation()
    const target = citations[activeIndex]
    setCursor((prev) => (prev + 1) % citations.length)

    if (target.source_kind === 'note' && target.note_id) {
      openNoteInLeft(target.note_id)
      return
    }
    if (target.doc_id && target.page) {
      pdfBridge.openCitation({
        docId: target.doc_id,
        docName: doc?.title || target.doc_name || '원본 PDF',
        page: target.page,
        bbox: target.bbox ?? null,
        quote: target.quote,
        blockId: target.matched_block_id || target.block_id || null,
      })
    }
  }

  const tooltip = [
    `${fullTitle} p.${first.page ?? '?'} (${citations.length}곳 · 클릭할 때마다 다음 위치로 이동)`,
    ...citations
      .slice(0, 6)
      .map((c, idx) => `${idx + 1}. "${(c.quote || '').slice(0, 90)}"`),
    citations.length > 6 ? `… 외 ${citations.length - 6}곳` : '',
  ]
    .filter(Boolean)
    .join('\n')

  const palette = hasMismatch
    ? { bg: 'var(--danger-bg)', border: 'var(--danger-border)', ink: 'var(--danger-ink)' }
    : hasPartial
      ? { bg: 'var(--warn-bg)', border: 'var(--warn-border)', ink: 'var(--warn-ink)' }
      : { bg: 'var(--cite-bg)', border: 'var(--cite-border)', ink: 'var(--cite-ink)' }

  const countBadge =
    cursor > 0
      ? `${activeIndex === 0 ? citations.length : activeIndex}/${citations.length}`
      : `${citations.length}곳`

  if (inline) {
    const shortName = cleanShortTitle(fullTitle, 11)
    const label =
      first.source_kind === 'note'
        ? `노트·${shortName}`
        : `${shortName} p.${first.page ?? '?'}`
    return (
      <button
        type="button"
        onClick={handleClick}
        title={tooltip}
        style={{
          backgroundColor: palette.bg,
          borderColor: palette.border,
          color: palette.ink,
        }}
        className="mx-0.5 inline-flex items-center gap-1 rounded border px-1.5 py-0 text-[11px] font-semibold leading-5 align-baseline hover:brightness-95 transition cursor-pointer whitespace-nowrap"
      >
        {first.source_kind === 'note' ? (
          <BookOpen className="h-2.5 w-2.5 shrink-0 opacity-75" />
        ) : (
          <FileText className="h-2.5 w-2.5 shrink-0 opacity-75" />
        )}
        <span>{label}</span>
        <span
          style={{ backgroundColor: 'rgba(0,0,0,0.08)' }}
          className="rounded px-1 text-[9.5px] font-bold opacity-85"
        >
          {countBadge}
        </span>
      </button>
    )
  }

  const Icon = hasMismatch
    ? AlertTriangle
    : hasPartial
      ? HelpCircle
      : first.source_kind === 'note'
        ? BookOpen
        : allVerified
          ? CheckCircle2
          : FileText

  const footerLabel =
    first.source_kind === 'note'
      ? `단권화 · ${fullTitle}`
      : `${cleanShortTitle(fullTitle, 18)} · p.${first.page ?? '?'}`

  return (
    <button
      type="button"
      onClick={handleClick}
      title={tooltip}
      style={{
        backgroundColor: palette.bg,
        borderColor: palette.border,
        color: palette.ink,
      }}
      className="inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs font-medium hover:brightness-95 transition cursor-pointer"
    >
      <Icon className="h-3.5 w-3.5 shrink-0" />
      <span className="max-w-[210px] truncate">{footerLabel}</span>
      <span
        style={{ backgroundColor: 'rgba(0,0,0,0.08)' }}
        className="rounded-full px-1.5 py-0 text-[10px] font-bold opacity-90"
      >
        {countBadge}
      </span>
    </button>
  )
}

export function groupCitationsByPage(
  citations: CitationRef[],
): Array<{ key: string; items: CitationRef[] }> {
  const map = new Map<string, CitationRef[]>()
  for (const c of citations) {
    const key =
      c.source_kind === 'note'
        ? `note::${c.note_id || c.note_title || c.cite_id}`
        : `pdf::${c.doc_id || c.doc_name || c.cite_id}::${c.page ?? 0}`
    const arr = map.get(key)
    if (arr) {
      arr.push(c)
    } else {
      map.set(key, [c])
    }
  }
  return Array.from(map.entries()).map(([key, items]) => ({ key, items }))
}
