import React from 'react'
import { AlertTriangle, BookOpen, CheckCircle2, FileText, HelpCircle } from 'lucide-react'
import type { BBox, CitationRef } from '../types'
import { pdfBridge } from '../lib/pdfBridge'
import { useWorkspaceStore } from '../store/useWorkspaceStore'

interface CitationChipProps {
  citation: CitationRef
  inline?: boolean
}

export const CitationChip: React.FC<CitationChipProps> = ({ citation, inline = false }) => {
  const openNoteInLeft = useWorkspaceStore((s) => s.openNoteInLeft)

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
        docName: citation.doc_name || '원본 PDF',
        page: citation.page,
        bbox: citation.bbox ?? null,
        quote: citation.quote,
        blockId: citation.matched_block_id || citation.block_id || null,
      })
    }
  }

  const tooltip = [
    citation.source_kind === 'note'
      ? `단권화: ${citation.note_title || '노트'}`
      : `${citation.doc_name || 'PDF'} p.${citation.page ?? '?'}`,
    citation.verification_note || '',
    citation.quote ? `"${citation.quote.slice(0, 140)}"` : '',
  ]
    .filter(Boolean)
    .join('\n')

  if (inline) {
    const isBad = citation.verification_status === 'mismatch'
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
        className="mx-0.5 inline-flex items-center rounded border px-1.5 py-0 text-[11px] font-semibold leading-5 align-baseline hover:brightness-95 transition cursor-pointer"
      >
        {citation.cite_id}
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

  const label =
    citation.source_kind === 'note'
      ? `단권화 · ${citation.note_title || '노트'}`
      : `${citation.doc_name || 'PDF'} · p.${citation.page ?? '?'}`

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
      <span className="text-[10px] font-bold opacity-75">{citation.cite_id}</span>
      <Icon className="h-3.5 w-3.5 shrink-0" />
      <span className="max-w-[200px] truncate">{label}</span>
      {citation.verification_status === 'mismatch' && (
        <span className="font-bold">불일치</span>
      )}
    </button>
  )
}
