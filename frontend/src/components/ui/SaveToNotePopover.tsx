import React, { useEffect, useRef, useState } from 'react'
import { BookOpen, BookPlus, Check, Loader2, Plus } from 'lucide-react'
import { api } from '../../lib/api'
import { useWorkspaceStore } from '../../store/useWorkspaceStore'
import type { CitationRef } from '../../types'

interface SaveToNotePopoverProps {
  heading: string
  markdown: string
  citations: CitationRef[]
}

function generateCiteKey(): string {
  return `c_${Math.random().toString(36).slice(2, 10)}`
}

function buildSectionNodesAndCitations(
  heading: string,
  markdown: string,
  citations: CitationRef[],
): {
  blocks: Array<Record<string, unknown>>
  newCitationsMap: Record<string, Record<string, unknown>>
  mdSnippet: string
} {
  const newCitationsMap: Record<string, Record<string, unknown>> = {}
  const citeNodes: Array<Record<string, unknown>> = []

  for (const c of citations) {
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
      content: [{ type: 'text', text: heading }],
    },
  ]

  for (const para of markdown.split(/\n{2,}/)) {
    const t = para.trim()
    if (t) blocks.push({ type: 'paragraph', content: [{ type: 'text', text: t }] })
  }

  if (citeNodes.length > 0) {
    blocks.push({
      type: 'paragraph',
      content: [{ type: 'text', text: '출처: ' }, ...citeNodes],
    })
  }

  const mdSnippet = `## ${heading}\n\n${markdown.trim()}`
  return { blocks, newCitationsMap, mdSnippet }
}

export const SaveToNotePopover: React.FC<SaveToNotePopoverProps> = ({
  heading,
  markdown,
  citations,
}) => {
  const notes = useWorkspaceStore((s) => s.notes)
  const leftPane = useWorkspaceStore((s) => s.leftPane)
  const openNoteInLeft = useWorkspaceStore((s) => s.openNoteInLeft)
  const refreshNotes = useWorkspaceStore((s) => s.refreshNotes)
  const requestAppendSectionToNote = useWorkspaceStore((s) => s.requestAppendSectionToNote)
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

  const handleSaveToExisting = async (noteId: string, noteTitle: string) => {
    setBusy(true)
    try {
      // If this exact note is currently mounted in the editor, insert live so unsaved edits aren't overwritten!
      if (leftPane?.kind === 'note' && leftPane.noteId === noteId) {
        requestAppendSectionToNote({ heading, markdown, citations })
        setSavedOnce(true)
        setOpen(false)
        showToast({ message: `「${noteTitle}」에 담았습니다` })
        return
      }

      // Silent background append: no need to force-open the note panel!
      const latest = await api.getNote(noteId)
      const { blocks, newCitationsMap, mdSnippet } = buildSectionNodesAndCitations(
        heading,
        markdown,
        citations,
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
      showToast({
        message: `「${noteTitle}」에 담았습니다`,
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
    const cleanTitle = newTitle.trim() || heading.slice(0, 40) || '새 단권화 정리본'
    setBusy(true)
    try {
      const { blocks, newCitationsMap, mdSnippet } = buildSectionNodesAndCitations(
        heading,
        markdown,
        citations,
      )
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
      showToast({
        message: `새 단권화 「${created.title}」에 담았습니다`,
        actionLabel: '노트 열기',
        onAction: () => openNoteInLeft(created.note_id),
      })
    } catch (err) {
      alert(err instanceof Error ? err.message : '새 단권화 생성 실패')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div ref={containerRef} className="relative inline-block">
      <button
        type="button"
        disabled={busy}
        onClick={() => setOpen((v) => !v)}
        style={
          savedOnce
            ? {
                backgroundColor: 'var(--ok-bg)',
                borderColor: 'var(--ok-border)',
                color: 'var(--ok-ink)',
              }
            : {
                backgroundColor: 'var(--accent-soft)',
                borderColor: 'var(--accent-border)',
                color: 'var(--accent-primary)',
              }
        }
        className="inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-[11px] font-semibold hover:brightness-95 transition cursor-pointer"
        title="저장할 단권화 노트를 선택하거나 새로 생성합니다"
      >
        {busy ? (
          <Loader2 className="h-3 w-3 animate-spin" />
        ) : savedOnce ? (
          <Check className="h-3 w-3" />
        ) : (
          <BookPlus className="h-3 w-3" />
        )}
        <span>{savedOnce ? '단권화에 담김' : '단권화에 담기'}</span>
      </button>

      {open && (
        <div
          style={{
            backgroundColor: 'var(--paper-surface)',
            borderColor: 'var(--border-strong)',
            boxShadow: 'var(--shadow-float)',
          }}
          className="absolute right-0 bottom-full z-40 mb-1.5 w-64 rounded-xl border p-2 space-y-1.5"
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
