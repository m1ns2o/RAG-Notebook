import React, { useEffect, useRef, useState } from 'react'
import { BookOpen, BookPlus, Check, Crop, Loader2, Plus, Quote } from 'lucide-react'
import { api } from '../../lib/api'
import { useWorkspaceStore } from '../../store/useWorkspaceStore'
import type { BBox, CitationRef } from '../../types'

export type SaveToNotePayload =
  | {
      kind: 'section'
      heading: string
      markdown: string
      citations: CitationRef[]
    }
  | {
      kind: 'citation'
      docId: string
      docName: string
      page: number
      bbox?: BBox | null
      quote: string
      blockId?: string | null
    }
  | {
      kind: 'crop'
      docId: string
      docName: string
      page: number
      bbox: BBox
      label?: string
      blockId?: string | null
    }

interface SaveToNotePopoverProps {
  payload: SaveToNotePayload
  buttonLabel?: string
  savedLabel?: string
  placement?: 'top' | 'bottom'
  variant?: 'soft' | 'primary' | 'outline'
  onSaved?: () => void
}

function generateCiteKey(): string {
  return `c_${Math.random().toString(36).slice(2, 10)}`
}

async function resolvePayloadBlocks(
  payload: SaveToNotePayload,
  refreshCrops: () => Promise<void>,
): Promise<{
  blocks: Array<Record<string, unknown>>
  newCitationsMap: Record<string, Record<string, unknown>>
  mdSnippet: string
  defaultTitle: string
  cropCreated?: {
    cropId: string
    imageUrl: string
    label: string
    docId: string
    docName: string
    page: number
    bbox: BBox
    blockId?: string | null
  }
}> {
  if (payload.kind === 'section') {
    const newCitationsMap: Record<string, Record<string, unknown>> = {}
    const citeNodes: Array<Record<string, unknown>> = []

    for (const c of payload.citations) {
      if (c.source_kind === 'pdf' && c.doc_id && c.page) {
        const citeKey = generateCiteKey()
        newCitationsMap[citeKey] = {
          source_kind: 'pdf',
          doc_id: c.doc_id,
          doc_name: c.doc_name,
          page: c.page,
          block_id: c.matched_block_id || c.block_id,
          bbox: c.bbox,
          quote: c.quote,
        }
        citeNodes.push({
          type: 'citationChip',
          attrs: {
            citeId: citeKey,
            docId: c.doc_id,
            docName: c.doc_name || 'PDF',
            page: c.page,
            blockId: c.matched_block_id || c.block_id || null,
            bbox: c.bbox ?? null,
            quote: c.quote,
            label: `${c.doc_name || 'PDF'} p.${c.page}`,
          },
        })
        citeNodes.push({ type: 'text', text: ' ' })
      }
    }

    const blocks: Array<Record<string, unknown>> = [
      {
        type: 'heading',
        attrs: { level: 2 },
        content: [{ type: 'text', text: payload.heading }],
      },
    ]
    for (const para of payload.markdown.split(/\n{2,}/)) {
      const t = para.trim()
      if (t) blocks.push({ type: 'paragraph', content: [{ type: 'text', text: t }] })
    }
    if (citeNodes.length > 0) {
      blocks.push({
        type: 'paragraph',
        content: [{ type: 'text', text: '출처: ' }, ...citeNodes],
      })
    }
    return {
      blocks,
      newCitationsMap,
      mdSnippet: `## ${payload.heading}\n\n${payload.markdown.trim()}`,
      defaultTitle: payload.heading.slice(0, 40) || '새 단권화 정리본',
    }
  }

  if (payload.kind === 'citation') {
    const citeKey = generateCiteKey()
    const quoteText = payload.quote || `${payload.docName} p.${payload.page} 참조`
    const newCitationsMap: Record<string, Record<string, unknown>> = {
      [citeKey]: {
        source_kind: 'pdf',
        doc_id: payload.docId,
        doc_name: payload.docName,
        page: payload.page,
        block_id: payload.blockId ?? null,
        bbox: payload.bbox ?? null,
        quote: quoteText,
      },
    }
    const blocks: Array<Record<string, unknown>> = [
      {
        type: 'paragraph',
        content: [
          { type: 'text', text: quoteText },
          { type: 'text', text: ' ' },
          {
            type: 'citationChip',
            attrs: {
              citeId: citeKey,
              docId: payload.docId,
              docName: payload.docName,
              page: payload.page,
              blockId: payload.blockId ?? null,
              bbox: payload.bbox ?? null,
              quote: quoteText,
              label: `${payload.docName} p.${payload.page}`,
            },
          },
        ],
      },
    ]
    return {
      blocks,
      newCitationsMap,
      mdSnippet: `> ${quoteText} (${payload.docName} p.${payload.page})`,
      defaultTitle: `${payload.docName} 단권화`.slice(0, 40),
    }
  }

  // kind === 'crop'
  const crop = await api.createCrop({
    doc_id: payload.docId,
    page: payload.page,
    bbox: payload.bbox,
    block_id: payload.blockId ?? null,
    label: payload.label || `${payload.docName} p.${payload.page}`,
    dpi: 300,
  })
  await refreshCrops()

  const citeKey = generateCiteKey()
  const newCitationsMap: Record<string, Record<string, unknown>> = {
    [citeKey]: {
      source_kind: 'pdf',
      doc_id: crop.doc_id,
      doc_name: crop.doc_name,
      page: crop.page,
      block_id: crop.block_id ?? null,
      bbox: crop.bbox,
      quote: crop.label,
      crop_id: crop.crop_id,
    },
  }
  const blocks: Array<Record<string, unknown>> = [
    {
      type: 'cropCard',
      attrs: {
        cropId: crop.crop_id,
        imageUrl: crop.image_url,
        label: crop.label,
        docId: crop.doc_id,
        docName: crop.doc_name,
        page: crop.page,
        bbox: crop.bbox,
        blockId: crop.block_id ?? null,
        citeId: citeKey,
      },
    },
  ]
  return {
    blocks,
    newCitationsMap,
    mdSnippet: `![${crop.label}](${crop.image_url})`,
    defaultTitle: `${payload.docName} 단권화`.slice(0, 40),
    cropCreated: {
      cropId: crop.crop_id,
      imageUrl: crop.image_url,
      label: crop.label,
      docId: crop.doc_id,
      docName: crop.doc_name,
      page: crop.page,
      bbox: crop.bbox,
      blockId: crop.block_id ?? null,
    },
  }
}

export const SaveToNotePopover: React.FC<SaveToNotePopoverProps> = ({
  payload,
  buttonLabel,
  savedLabel,
  placement = 'top',
  variant = 'soft',
  onSaved,
}) => {
  const notes = useWorkspaceStore((s) => s.notes)
  const leftPane = useWorkspaceStore((s) => s.leftPane)
  const openNoteInLeft = useWorkspaceStore((s) => s.openNoteInLeft)
  const refreshNotes = useWorkspaceStore((s) => s.refreshNotes)
  const refreshCrops = useWorkspaceStore((s) => s.refreshCrops)
  const requestAppendSectionToNote = useWorkspaceStore((s) => s.requestAppendSectionToNote)
  const requestInsertCitationIntoNote = useWorkspaceStore((s) => s.requestInsertCitationIntoNote)
  const requestInsertCropIntoNote = useWorkspaceStore((s) => s.requestInsertCropIntoNote)
  const showToast = useWorkspaceStore((s) => s.showToast)

  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [savedOnce, setSavedOnce] = useState(false)
  const [creatingNew, setCreatingNew] = useState(false)
  const [newTitle, setNewTitle] = useState('')
  const containerRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!open) {
      setCreatingNew(false)
      setNewTitle('')
      return
    }
    const onDown = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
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

  const actionNoun =
    payload.kind === 'crop'
      ? '이미지 발췌를'
      : payload.kind === 'citation'
        ? '인용을'
        : '내용을'

  const handleSaveToExisting = async (noteId: string, noteTitle: string) => {
    setBusy(true)
    try {
      const isCurrentlyOpen = leftPane?.kind === 'note' && leftPane.noteId === noteId

      if (isCurrentlyOpen) {
        if (payload.kind === 'section') {
          requestAppendSectionToNote({
            heading: payload.heading,
            markdown: payload.markdown,
            citations: payload.citations,
          })
        } else if (payload.kind === 'citation') {
          requestInsertCitationIntoNote({
            docId: payload.docId,
            docName: payload.docName,
            page: payload.page,
            bbox: payload.bbox ?? null,
            quote: payload.quote,
            blockId: payload.blockId ?? null,
          })
        } else {
          const resolved = await resolvePayloadBlocks(payload, refreshCrops)
          if (resolved.cropCreated) {
            requestInsertCropIntoNote(resolved.cropCreated)
          }
        }
        setSavedOnce(true)
        setOpen(false)
        onSaved?.()
        showToast({ message: `「${noteTitle}」에 ${actionNoun} 담았습니다` })
        return
      }

      // Silent background append: no need to force-open the note editor!
      const latest = await api.getNote(noteId)
      const { blocks, newCitationsMap, mdSnippet } = await resolvePayloadBlocks(
        payload,
        refreshCrops,
      )
      const prevDoc =
        latest.content_json && latest.content_json.type === 'doc'
          ? latest.content_json
          : { type: 'doc', content: [] }
      const prevContent = Array.isArray(prevDoc.content) ? prevDoc.content : []
      const nextJson = {
        ...prevDoc,
        content: [...prevContent, ...blocks],
      }
      const nextMd = latest.content_md?.trim()
        ? `${latest.content_md.trim()}\n\n${mdSnippet}`
        : mdSnippet
      const nextCites = { ...(latest.citations_map || {}), ...newCitationsMap }

      await api.updateNote(noteId, {
        content_json: nextJson,
        content_md: nextMd,
        citations_map: nextCites,
      })
      await refreshNotes()
      setSavedOnce(true)
      setOpen(false)
      onSaved?.()
      showToast({
        message: `「${noteTitle}」에 ${actionNoun} 담았습니다`,
        actionLabel: '노트 열기',
        onAction: () => openNoteInLeft(noteId),
      })
    } catch (err) {
      alert(err instanceof Error ? err.message : '단권화 저장 실패')
    } finally {
      setBusy(false)
    }
  }

  const handleCreateAndSave = async (e: React.FormEvent) => {
    e.preventDefault()
    setBusy(true)
    try {
      const { blocks, newCitationsMap, mdSnippet, defaultTitle } = await resolvePayloadBlocks(
        payload,
        refreshCrops,
      )
      const cleanTitle = newTitle.trim() || defaultTitle
      const created = await api.createNote({
        title: cleanTitle,
        folder_path: '단권화',
        subject: 'general',
        content_json: { type: 'doc', content: blocks },
        content_md: mdSnippet,
        citations_map: newCitationsMap,
      })
      await refreshNotes()
      setSavedOnce(true)
      setOpen(false)
      onSaved?.()
      showToast({
        message: `새 단권화 「${created.title}」에 ${actionNoun} 담았습니다`,
        actionLabel: '노트 열기',
        onAction: () => openNoteInLeft(created.note_id),
      })
    } catch (err) {
      alert(err instanceof Error ? err.message : '새 단권화 생성 실패')
    } finally {
      setBusy(false)
    }
  }

  const defaultButtonLabel =
    buttonLabel ||
    (payload.kind === 'crop'
      ? '이미지 발췌'
      : payload.kind === 'citation'
        ? '단권화에 인용'
        : '단권화에 담기')

  const defaultSavedLabel =
    savedLabel || (payload.kind === 'crop' ? '발췌됨' : '단권화에 담김')

  const TriggerIcon =
    payload.kind === 'crop' ? Crop : payload.kind === 'citation' ? Quote : BookPlus

  const buttonStyle = savedOnce
    ? {
        backgroundColor: 'var(--ok-bg)',
        borderColor: 'var(--ok-border)',
        color: 'var(--ok-ink)',
      }
    : variant === 'primary'
      ? {
          backgroundColor: 'var(--accent-primary)',
          borderColor: 'var(--accent-primary)',
          color: '#ffffff',
        }
      : variant === 'outline'
        ? {
            backgroundColor: 'var(--paper-surface)',
            borderColor: 'var(--accent-border)',
            color: 'var(--accent-primary)',
          }
        : {
            backgroundColor: 'var(--accent-soft)',
            borderColor: 'var(--accent-border)',
            color: 'var(--accent-primary)',
          }

  const posClass = placement === 'bottom' ? 'top-full mt-1.5' : 'bottom-full mb-1.5'

  return (
    <div ref={containerRef} className="relative inline-block shrink-0">
      <button
        type="button"
        disabled={busy}
        onClick={() => setOpen((v) => !v)}
        style={buttonStyle}
        className="inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-semibold hover:brightness-95 transition cursor-pointer whitespace-nowrap"
        title="저장할 단권화 노트를 선택하거나 새로 생성합니다"
      >
        {busy ? (
          <Loader2 className="h-3 w-3 animate-spin" />
        ) : savedOnce ? (
          <Check className="h-3 w-3" />
        ) : (
          <TriggerIcon className="h-3 w-3" />
        )}
        <span>{savedOnce ? defaultSavedLabel : defaultButtonLabel}</span>
      </button>

      {open && (
        <div
          style={{
            backgroundColor: 'var(--paper-surface)',
            borderColor: 'var(--border-strong)',
            boxShadow: 'var(--shadow-float)',
          }}
          className={`absolute right-0 ${posClass} z-50 w-64 rounded-xl border p-2 space-y-1.5 text-left`}
        >
          <div className="flex items-center justify-between px-1">
            <span style={{ color: 'var(--ink-muted)' }} className="text-[10.5px] font-bold">
              어느 단권화에 담을까요?
            </span>
          </div>

          {notes.length > 0 && (
            <div className="max-h-44 overflow-y-auto space-y-0.5">
              {notes.map((n) => {
                const isOpenNow = leftPane?.kind === 'note' && leftPane.noteId === n.note_id
                return (
                  <button
                    key={n.note_id}
                    type="button"
                    disabled={busy}
                    onClick={() => handleSaveToExisting(n.note_id, n.title)}
                    style={
                      isOpenNow
                        ? { backgroundColor: 'var(--accent-soft)', color: 'var(--accent-primary)' }
                        : { color: 'var(--ink-primary)' }
                    }
                    className="flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-xs hover:bg-black/[0.04] transition cursor-pointer"
                  >
                    <span className="inline-flex items-center gap-1.5 min-w-0 flex-1">
                      <BookOpen className="h-3.5 w-3.5 shrink-0 opacity-70" />
                      <span className="truncate font-medium">{n.title}</span>
                    </span>
                    <span style={{ color: 'var(--ink-muted)' }} className="shrink-0 text-[10px]">
                      {isOpenNow ? '열림' : n.folder_path || '단권화'}
                    </span>
                  </button>
                )
              })}
            </div>
          )}

          {/* Create New Note & Save */}
          <div
            style={{ borderColor: 'var(--border-hairline)' }}
            className={notes.length > 0 ? 'border-t pt-1.5' : ''}
          >
            {creatingNew || notes.length === 0 ? (
              <form onSubmit={handleCreateAndSave} className="space-y-1.5">
                <input
                  value={newTitle}
                  onChange={(e) => setNewTitle(e.target.value)}
                  placeholder="새 단권화 제목 (예: 운영체제 핵심)"
                  autoFocus
                  style={{
                    borderColor: 'var(--border-hairline)',
                    backgroundColor: 'var(--paper-bg)',
                    color: 'var(--ink-primary)',
                  }}
                  className="w-full rounded-lg border px-2 py-1.5 text-xs focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={busy}
                  style={{ backgroundColor: 'var(--accent-primary)', color: '#ffffff' }}
                  className="flex w-full items-center justify-center gap-1 rounded-lg py-1.5 text-[11.5px] font-semibold hover:opacity-90 disabled:opacity-40 cursor-pointer"
                >
                  {busy && <Loader2 className="h-3 w-3 animate-spin" />}
                  새 단권화 생성 후 담기
                </button>
              </form>
            ) : (
              <button
                type="button"
                onClick={() => setCreatingNew(true)}
                style={{ color: 'var(--accent-primary)' }}
                className="flex w-full items-center gap-1.5 rounded-lg px-2 py-1.5 text-xs font-semibold hover:bg-black/[0.04] cursor-pointer"
              >
                <Plus className="h-3.5 w-3.5" />
                새 단권화 만들어서 담기
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
