import React, { useCallback, useEffect, useRef, useState } from 'react'
import { EditorContent, useEditor } from '@tiptap/react'
import StarterKit from '@tiptap/starter-kit'
import Placeholder from '@tiptap/extension-placeholder'
import Highlight from '@tiptap/extension-highlight'
import Table from '@tiptap/extension-table'
import TableRow from '@tiptap/extension-table-row'
import TableCell from '@tiptap/extension-table-cell'
import TableHeader from '@tiptap/extension-table-header'
import {
  AlertTriangle,
  Bold,
  CheckCircle2,
  Code,
  Download,
  Heading1,
  Heading2,
  Highlighter,
  History,
  Italic,
  Link2,
  List,
  ListOrdered,
  Loader2,
  Printer,
  Quote,
  RotateCcw,
  Save,
  ShieldCheck,
  Table as TableIcon,
  Trash2,
  X,
} from 'lucide-react'
import { api } from '../lib/api'
import { pdfBridge } from '../lib/pdfBridge'
import { useWorkspaceStore } from '../store/useWorkspaceStore'
import type { BBox, CitationRef, NoteRevisionItem, StudyNote, SubjectType } from '../types'
import { CitationChipExtension } from './tiptap/CitationChipExtension'
import { CropCardExtension } from './tiptap/CropCardExtension'
import { WikiLinkExtension } from './tiptap/WikiLinkExtension'

function generateCiteKey(): string {
  return `c_${Math.random().toString(36).slice(2, 10)}`
}

interface NoteEditorPanelProps {
  noteId: string
  onClose: () => void
  dragHandle?: React.ReactNode
}

export const NoteEditorPanel: React.FC<NoteEditorPanelProps> = ({ noteId, onClose, dragHandle }) => {
  const notes = useWorkspaceStore((s) => s.notes)
  const refreshNotes = useWorkspaceStore((s) => s.refreshNotes)
  const noteRefreshNonce = useWorkspaceStore((s) => s.noteRefreshNonce)
  const bumpNoteRefreshNonce = useWorkspaceStore((s) => s.bumpNoteRefreshNonce)
  const showToast = useWorkspaceStore((s) => s.showToast)

  const pendingCitationInsert = useWorkspaceStore((s) => s.pendingCitationInsert)
  const clearPendingCitationInsert = useWorkspaceStore((s) => s.clearPendingCitationInsert)
  const pendingCropInsert = useWorkspaceStore((s) => s.pendingCropInsert)
  const clearPendingCropInsert = useWorkspaceStore((s) => s.clearPendingCropInsert)
  const pendingSectionAppend = useWorkspaceStore((s) => s.pendingSectionAppend)
  const clearPendingSectionAppend = useWorkspaceStore((s) => s.clearPendingSectionAppend)

  const [note, setNote] = useState<StudyNote | null>(null)
  const [title, setTitle] = useState('')
  const [folderPath, setFolderPath] = useState('단권화')
  const [subject, setSubject] = useState<SubjectType>('general')
  const [citationsMap, setCitationsMap] = useState<Record<string, Record<string, unknown>>>({})
  const [saving, setSaving] = useState(false)
  const [savedAt, setSavedAt] = useState('')
  const [showWikiPicker, setShowWikiPicker] = useState(false)
  const [showRevisions, setShowRevisions] = useState(false)
  const [revisions, setRevisions] = useState<NoteRevisionItem[]>([])
  const [loadingRevisions, setLoadingRevisions] = useState(false)
  const [revertingRevId, setRevertingRevId] = useState<string | null>(null)
  const [verifying, setVerifying] = useState(false)
  const [verifyReport, setVerifyReport] = useState<{
    total: number
    mismatchCount: number
    citations: Array<{
      cite_id?: string
      doc_id?: string
      doc_name?: string
      page?: number
      bbox?: BBox | null
      quote?: string
      verification_status?: string
      verification_note?: string
    }>
  } | null>(null)

  const citationsMapRef = useRef(citationsMap)
  citationsMapRef.current = citationsMap

  const editor = useEditor({
    extensions: [
      StarterKit,
      Highlight,
      Placeholder.configure({
        placeholder:
          '단권화 정리 내용을 작성하세요. 출처 칩을 누르면 우측 원본 PDF 뷰어가 열리고 해당 위치가 강조됩니다...',
      }),
      Table.configure({ resizable: true }),
      TableRow,
      TableHeader,
      TableCell,
      CitationChipExtension,
      CropCardExtension,
      WikiLinkExtension,
    ],
    content: '',
  })

  useEffect(() => {
    let cancelled = false
    api
      .getNote(noteId)
      .then((n) => {
        if (cancelled) return
        setNote(n)
        setTitle(n.title)
        setFolderPath(n.folder_path)
        setSubject(n.subject)
        setCitationsMap((n.citations_map as Record<string, Record<string, unknown>>) || {})
        if (editor && n.content_json && Object.keys(n.content_json).length > 0) {
          editor.commands.setContent(n.content_json, false)
        }
      })
      .catch(() => undefined)
    return () => {
      cancelled = true
    }
  }, [noteId, editor, noteRefreshNonce])

  const saveCurrentNote = useCallback(
    async (overrideMap?: Record<string, Record<string, unknown>>) => {
      if (!note || !editor) return
      setSaving(true)
      try {
        const json = editor.getJSON() as Record<string, unknown>
        const textMd = editor.getText({ blockSeparator: '\n\n' })
        const mapToSave = overrideMap ?? citationsMapRef.current
        const updated = await api.updateNote(note.note_id, {
          title: title.trim() || note.title,
          folder_path: folderPath.trim() || '단권화',
          subject,
          content_json: json,
          content_md: textMd,
          citations_map: mapToSave,
        })
        setNote(updated)
        setCitationsMap(updated.citations_map as Record<string, Record<string, unknown>>)
        setSavedAt(
          new Date().toLocaleTimeString('ko-KR', {
            hour: '2-digit',
            minute: '2-digit',
          }),
        )
        await refreshNotes()
      } catch (err) {
        alert(err instanceof Error ? err.message : '노트 저장 실패')
      } finally {
        setSaving(false)
      }
    },
    [note, editor, title, folderPath, subject, refreshNotes],
  )

  useEffect(() => {
    if (!pendingCitationInsert || !editor || !note) return
    const citeKey = generateCiteKey()
    const nextMap = {
      ...citationsMapRef.current,
      [citeKey]: {
        source_kind: 'pdf',
        doc_id: pendingCitationInsert.docId,
        doc_name: pendingCitationInsert.docName,
        page: pendingCitationInsert.page,
        block_id: pendingCitationInsert.blockId ?? null,
        bbox: pendingCitationInsert.bbox ?? null,
        quote: pendingCitationInsert.quote,
      },
    }
    setCitationsMap(nextMap)
    editor
      .chain()
      .focus()
      .insertContent([
        { type: 'text', text: `${pendingCitationInsert.quote} ` },
        {
          type: 'citationChip',
          attrs: {
            citeId: citeKey,
            docId: pendingCitationInsert.docId,
            docName: pendingCitationInsert.docName,
            page: pendingCitationInsert.page,
            blockId: pendingCitationInsert.blockId ?? null,
            bbox: pendingCitationInsert.bbox ?? null,
            quote: pendingCitationInsert.quote,
            label: `${pendingCitationInsert.docName} p.${pendingCitationInsert.page}`,
          },
        },
        { type: 'text', text: ' ' },
      ])
      .run()
    clearPendingCitationInsert()
    setTimeout(() => saveCurrentNote(nextMap), 150)
  }, [pendingCitationInsert, editor, note, clearPendingCitationInsert, saveCurrentNote])

  useEffect(() => {
    if (!pendingCropInsert || !editor || !note) return
    const citeKey = generateCiteKey()
    const nextMap = {
      ...citationsMapRef.current,
      [citeKey]: {
        source_kind: 'pdf',
        doc_id: pendingCropInsert.docId,
        doc_name: pendingCropInsert.docName,
        page: pendingCropInsert.page,
        block_id: pendingCropInsert.blockId ?? null,
        bbox: pendingCropInsert.bbox ?? null,
        quote: pendingCropInsert.label,
        crop_id: pendingCropInsert.cropId,
      },
    }
    setCitationsMap(nextMap)
    editor
      .chain()
      .focus()
      .insertContent({
        type: 'cropCard',
        attrs: {
          cropId: pendingCropInsert.cropId,
          imageUrl: pendingCropInsert.imageUrl,
          label: pendingCropInsert.label,
          docId: pendingCropInsert.docId,
          docName: pendingCropInsert.docName,
          page: pendingCropInsert.page,
          bbox: pendingCropInsert.bbox ?? null,
          blockId: pendingCropInsert.blockId ?? null,
          citeId: citeKey,
        },
      })
      .run()
    clearPendingCropInsert()
    setTimeout(() => saveCurrentNote(nextMap), 150)
  }, [pendingCropInsert, editor, note, clearPendingCropInsert, saveCurrentNote])

  useEffect(() => {
    if (!pendingSectionAppend || !editor || !note) return
    const nextMap = { ...citationsMapRef.current }
    const citeNodes: Array<Record<string, unknown>> = []
    pendingSectionAppend.citations.forEach((c: CitationRef) => {
      if (c.source_kind === 'pdf' && c.doc_id && c.page) {
        const citeKey = generateCiteKey()
        nextMap[citeKey] = {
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
    })
    setCitationsMap(nextMap)

    const blocks: Array<Record<string, unknown>> = [
      {
        type: 'heading',
        attrs: { level: 2 },
        content: [{ type: 'text', text: pendingSectionAppend.heading }],
      },
    ]
    for (const line of pendingSectionAppend.markdown.split('\n\n')) {
      const t = line.trim()
      if (t) blocks.push({ type: 'paragraph', content: [{ type: 'text', text: t }] })
    }
    if (citeNodes.length > 0) {
      blocks.push({
        type: 'paragraph',
        content: [{ type: 'text', text: '출처: ' }, ...citeNodes],
      })
    }

    editor.chain().focus('end').insertContent(blocks).run()
    clearPendingSectionAppend()
    setTimeout(() => saveCurrentNote(nextMap), 200)
  }, [pendingSectionAppend, editor, note, clearPendingSectionAppend, saveCurrentNote])

  const handleDeleteNote = async () => {
    if (!note) return
    if (!window.confirm(`"${note.title}" 단권화 노트를 삭제할까요?`)) return
    await api.deleteNote(note.note_id)
    await refreshNotes()
    onClose()
  }

  const handleExportMd = () => {
    if (!note || !editor) return
    const md = `# ${title}\n\n${editor.getText({ blockSeparator: '\n\n' })}`
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${title || 'note'}.md`
    a.click()
    URL.revokeObjectURL(url)
  }

  const handleToggleRevisions = async () => {
    const next = !showRevisions
    setShowRevisions(next)
    if (next && note) {
      setLoadingRevisions(true)
      try {
        const list = await api.listNoteRevisions(note.note_id)
        setRevisions(list)
      } catch {
        setRevisions([])
      } finally {
        setLoadingRevisions(false)
      }
    }
  }

  const handleRevertFromHistory = async (rev: NoteRevisionItem) => {
    if (revertingRevId) return
    setRevertingRevId(rev.revision_id)
    try {
      const res = await api.revertNoteRevision(rev.revision_id)
      await refreshNotes()
      bumpNoteRefreshNonce()
      setShowRevisions(false)
      if (res.deleted_created_note) {
        onClose()
      }
      showToast({
        message: res.deleted_created_note
          ? `새로 생성된 「${res.note_title}」 노트를 되돌려 삭제했습니다.`
          : `「${res.note_title}」을(를) 변경 직전 상태로 복원했습니다.`,
      })
    } catch (err) {
      alert(err instanceof Error ? err.message : '되돌리기 실패')
    } finally {
      setRevertingRevId(null)
    }
  }

  const handleVerifyCitations = async () => {
    if (!note) return
    setVerifying(true)
    try {
      await saveCurrentNote()
      const res = await api.verifyNoteCitations(note.note_id)
      setVerifyReport({
        total: res.citations.length,
        mismatchCount: res.mismatch_count,
        citations: res.citations as NonNullable<typeof verifyReport>['citations'],
      })
    } catch (err) {
      alert(err instanceof Error ? err.message : '출처 일괄 검증 실패')
    } finally {
      setVerifying(false)
    }
  }

  const handlePrintPdf = () => {
    if (!editor) return
    const htmlBody = editor.getHTML()
    const printWin = window.open('', '_blank', 'width=900,height=1000')
    if (!printWin) {
      alert('팝업이 차단되어 인쇄 창을 열 수 없습니다. 팝업 허용 후 다시 시도해 주세요.')
      return
    }
    const safeTitle = (title || '단권화 정리본').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    printWin.document.write(`<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<title>${safeTitle}</title>
<style>
  @page { size: A4; margin: 16mm; }
  body {
    font-family: "Pretendard Variable", "Pretendard", "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
    color: #1a1917;
    line-height: 1.72;
    font-size: 11pt;
    max-width: 720px;
    margin: 0 auto;
    padding: 8px 0;
  }
  h1 { font-size: 18pt; border-bottom: 2px solid #2563eb; padding-bottom: 6px; margin-bottom: 14px; }
  h2 { font-size: 13.5pt; border-bottom: 1px solid #c2d5eb; padding-bottom: 3px; margin-top: 18px; }
  h3 { font-size: 11.5pt; margin-top: 14px; }
  blockquote { border-left: 3px solid #2563eb; background: #f3f7fc; padding: 6px 12px; margin: 10px 0; }
  pre { background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 6px; font-size: 9.5pt; white-space: pre-wrap; }
  table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 10pt; }
  th, td { border: 1px solid #c2d5eb; padding: 5px 8px; text-align: left; }
  th { background: #eaf1fa; }
  img { max-width: 100%; height: auto; border: 1px solid #dce7f3; border-radius: 6px; margin: 6px 0; }
  mark { background: #f4e3a3; padding: 0 2px; }
  [data-citation-chip] {
    display: inline-block; background: #edf4ff; border: 1px solid #bdd4f8;
    color: #1d4ed8; border-radius: 4px; padding: 0 5px; font-size: 9pt; font-weight: 600;
  }
</style>
</head>
<body>
  <h1>${safeTitle}</h1>
  ${htmlBody}
  <script>window.onload = function() { setTimeout(function() { window.print(); }, 250); };</script>
</body>
</html>`)
    printWin.document.close()
  }

  return (
    <div
      style={{
        backgroundColor: 'var(--paper-surface)',
        borderColor: 'var(--border-hairline)',
      }}
      className="flex h-full flex-col"
    >
      {/* Header */}
      <div
        style={{ borderColor: 'var(--border-hairline)' }}
        className="flex items-center justify-between gap-2 border-b px-3 py-2"
      >
        <div className="flex items-center gap-1.5 min-w-0 flex-1">
          {dragHandle}
          <span
            style={{
              backgroundColor: 'var(--accent-soft)',
              color: 'var(--accent-primary)',
            }}
            className="shrink-0 rounded px-1.5 py-0.5 text-[10px] font-bold"
          >
            단권화
          </span>
          <input
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            onBlur={() => saveCurrentNote()}
            style={{ color: 'var(--ink-primary)' }}
            className="min-w-0 flex-1 bg-transparent text-sm font-bold focus:outline-none"
            placeholder="단권화 제목"
          />
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {savedAt && (
            <span style={{ color: 'var(--ink-muted)' }} className="hidden sm:inline text-[11px] mr-1">
              {savedAt} 저장
            </span>
          )}
          <button
            type="button"
            disabled={saving}
            onClick={() => saveCurrentNote()}
            style={{
              backgroundColor: 'var(--accent-primary)',
              color: '#ffffff',
            }}
            className="inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-xs font-semibold hover:opacity-90 disabled:opacity-40 cursor-pointer"
          >
            <Save className="h-3.5 w-3.5" />
            {saving ? '저장중' : '저장'}
          </button>
          <button
            type="button"
            disabled={verifying}
            onClick={handleVerifyCitations}
            style={{
              borderColor: 'var(--border-hairline)',
              color: 'var(--accent-primary)',
            }}
            className="inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-semibold hover:bg-black/5 disabled:opacity-40 cursor-pointer"
            title="노트 내 모든 출처를 원본 PDF와 일괄 재대조"
          >
            {verifying ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <ShieldCheck className="h-3.5 w-3.5" />
            )}
            <span className="hidden md:inline">출처 검증</span>
          </button>
          <div className="relative">
            <button
              type="button"
              onClick={handleToggleRevisions}
              style={
                showRevisions
                  ? {
                      backgroundColor: 'var(--accent-soft)',
                      borderColor: 'var(--accent-border)',
                      color: 'var(--accent-primary)',
                    }
                  : {
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-secondary)',
                    }
              }
              className="inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-semibold hover:bg-black/5 cursor-pointer"
              title="AI 편집 기록 및 되돌리기"
            >
              <History className="h-3.5 w-3.5" />
              <span className="hidden lg:inline">기록</span>
            </button>
            {showRevisions && (
              <div
                style={{
                  backgroundColor: 'var(--paper-surface)',
                  borderColor: 'var(--border-strong)',
                  boxShadow: 'var(--shadow-float)',
                }}
                className="absolute right-0 top-full z-40 mt-1.5 w-72 rounded-xl border p-2.5 text-xs space-y-2"
              >
                <div className="flex items-center justify-between border-b pb-1.5" style={{ borderColor: 'var(--border-hairline)' }}>
                  <span style={{ color: 'var(--ink-primary)' }} className="font-bold">
                    AI 변경 기록 · 되돌리기
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowRevisions(false)}
                    className="rounded p-0.5 hover:bg-black/10 cursor-pointer"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
                {loadingRevisions ? (
                  <div className="py-4 text-center opacity-60">불러오는 중...</div>
                ) : revisions.length === 0 ? (
                  <div style={{ color: 'var(--ink-muted)' }} className="py-4 text-center text-[11px]">
                    아직 채팅 AI가 변경한 기록이 없습니다.
                  </div>
                ) : (
                  <div className="max-h-60 overflow-y-auto space-y-1.5">
                    {revisions.map((rev) => {
                      const opLbl =
                        rev.action_type === 'create'
                          ? '생성'
                          : rev.action_type === 'update_section'
                            ? '섹션 수정'
                            : rev.action_type === 'replace_text'
                              ? '문구 수정'
                              : rev.action_type === 'delete_section'
                                ? '섹션 삭제'
                                : '추가'
                      return (
                        <div
                          key={rev.revision_id}
                          style={{
                            backgroundColor: 'var(--paper-bg)',
                            borderColor: 'var(--border-hairline)',
                          }}
                          className="flex items-center justify-between gap-2 rounded-lg border px-2 py-1.5"
                        >
                          <div className="min-w-0">
                            <div className="flex items-center gap-1 font-semibold truncate">
                              <span
                                style={{
                                  backgroundColor: 'var(--accent-soft)',
                                  color: 'var(--accent-primary)',
                                }}
                                className="rounded px-1 py-0 text-[10px]"
                              >
                                {opLbl}
                              </span>
                              <span style={{ color: 'var(--ink-primary)' }} className="truncate text-[11px]">
                                {rev.summary || '단권화 변경'}
                              </span>
                            </div>
                            <div style={{ color: 'var(--ink-muted)' }} className="text-[10px]">
                              {new Date(rev.created_at).toLocaleString('ko-KR', {
                                month: 'numeric',
                                day: 'numeric',
                                hour: '2-digit',
                                minute: '2-digit',
                              })}
                              {rev.reverted_at ? ' · 되돌림 완료' : ''}
                            </div>
                          </div>
                          {!rev.reverted_at && (
                            <button
                              type="button"
                              disabled={revertingRevId === rev.revision_id}
                              onClick={() => handleRevertFromHistory(rev)}
                              style={{
                                borderColor: 'var(--border-strong)',
                                color: 'var(--ink-primary)',
                              }}
                              className="inline-flex shrink-0 items-center gap-1 rounded-md border bg-white px-2 py-1 text-[10.5px] font-semibold hover:bg-black/5 disabled:opacity-45 cursor-pointer"
                            >
                              <RotateCcw className="h-3 w-3" />
                              복원
                            </button>
                          )}
                        </div>
                      )
                    })}
                  </div>
                )}
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={handlePrintPdf}
            style={{ color: 'var(--ink-secondary)' }}
            className="rounded p-1.5 hover:bg-black/5 cursor-pointer"
            title="인쇄 / A4 PDF 저장"
          >
            <Printer className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={handleExportMd}
            style={{ color: 'var(--ink-secondary)' }}
            className="rounded p-1.5 hover:bg-black/5 cursor-pointer"
            title="Markdown 내보내기"
          >
            <Download className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={handleDeleteNote}
            style={{ color: 'var(--ink-muted)' }}
            className="rounded p-1.5 hover:bg-rose-50 hover:text-rose-700 cursor-pointer"
            title="삭제"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onClose}
            style={{ color: 'var(--ink-secondary)' }}
            className="rounded p-1.5 hover:bg-black/10 cursor-pointer"
            title="단권화 패널 닫기"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Citation Integrity Audit Summary Strip */}
      {verifyReport && (
        <div
          style={
            verifyReport.mismatchCount > 0
              ? {
                  backgroundColor: 'var(--danger-bg)',
                  borderColor: 'var(--danger-border)',
                  color: 'var(--danger-ink)',
                }
              : {
                  backgroundColor: 'var(--ok-bg)',
                  borderColor: 'var(--ok-border)',
                  color: 'var(--ok-ink)',
                }
          }
          className="border-b px-3.5 py-2 text-xs space-y-1.5"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-semibold">
              {verifyReport.mismatchCount > 0 ? (
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
              ) : (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
              )}
              {verifyReport.total === 0
                ? '검증할 PDF 출처 링크가 아직 없습니다.'
                : verifyReport.mismatchCount === 0
                  ? `전체 ${verifyReport.total}개 출처 원문 대조 완료 · 불일치 없음`
                  : `전체 ${verifyReport.total}개 중 ${verifyReport.mismatchCount}개 출처 불일치 감지`}
            </span>
            <button
              type="button"
              onClick={() => setVerifyReport(null)}
              className="rounded p-0.5 hover:bg-black/10 cursor-pointer"
              title="닫기"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
          {verifyReport.mismatchCount > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {verifyReport.citations
                .filter((c) => c.verification_status === 'mismatch')
                .map((c, idx) => (
                  <button
                    key={`${c.cite_id || idx}`}
                    type="button"
                    onClick={() => {
                      if (c.doc_id && c.page) {
                        pdfBridge.openCitation({
                          docId: c.doc_id,
                          docName: c.doc_name || '원본 PDF',
                          page: c.page,
                          bbox: c.bbox ?? null,
                          quote: c.quote || '',
                        })
                      }
                    }}
                    style={{
                      backgroundColor: 'var(--paper-surface)',
                      borderColor: 'var(--danger-border)',
                      color: 'var(--danger-ink)',
                    }}
                    className="rounded border px-2 py-0.5 text-[11px] font-medium hover:brightness-95 cursor-pointer"
                  >
                    {c.doc_name || 'PDF'} p.{c.page ?? '?'} 확인 →
                  </button>
                ))}
            </div>
          )}
        </div>
      )}

      {/* Compact TipTap Toolbar */}
      {editor && (
        <div
          style={{
            backgroundColor: 'var(--paper-bg)',
            borderColor: 'var(--border-hairline)',
          }}
          className="flex flex-wrap items-center gap-0.5 border-b px-3 py-1 relative"
        >
          {[
            { icon: Heading1, action: () => editor.chain().focus().toggleHeading({ level: 1 }).run(), active: editor.isActive('heading', { level: 1 }), title: '제목 1' },
            { icon: Heading2, action: () => editor.chain().focus().toggleHeading({ level: 2 }).run(), active: editor.isActive('heading', { level: 2 }), title: '제목 2' },
            { icon: Bold, action: () => editor.chain().focus().toggleBold().run(), active: editor.isActive('bold'), title: '굵게' },
            { icon: Italic, action: () => editor.chain().focus().toggleItalic().run(), active: editor.isActive('italic'), title: '기울임' },
            { icon: Highlighter, action: () => editor.chain().focus().toggleHighlight().run(), active: editor.isActive('highlight'), title: '형광펜' },
            { icon: List, action: () => editor.chain().focus().toggleBulletList().run(), active: editor.isActive('bulletList'), title: '목록' },
            { icon: ListOrdered, action: () => editor.chain().focus().toggleOrderedList().run(), active: editor.isActive('orderedList'), title: '번호 목록' },
            { icon: Quote, action: () => editor.chain().focus().toggleBlockquote().run(), active: editor.isActive('blockquote'), title: '인용' },
            { icon: Code, action: () => editor.chain().focus().toggleCodeBlock().run(), active: editor.isActive('codeBlock'), title: '코드' },
            { icon: TableIcon, action: () => editor.chain().focus().insertTable({ rows: 3, cols: 3, withHeaderRow: true }).run(), active: false, title: '표' },
          ].map((btn) => {
            const Icon = btn.icon
            return (
              <button
                key={btn.title}
                type="button"
                onClick={btn.action}
                title={btn.title}
                style={
                  btn.active
                    ? { backgroundColor: 'var(--accent-soft)', color: 'var(--accent-primary)' }
                    : { color: 'var(--ink-secondary)' }
                }
                className="rounded p-1.5 hover:bg-black/5 cursor-pointer"
              >
                <Icon className="h-3.5 w-3.5" />
              </button>
            )
          })}

          <div className="relative ml-1">
            <button
              type="button"
              onClick={() => setShowWikiPicker((v) => !v)}
              style={{ color: 'var(--accent-primary)' }}
              className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium hover:bg-black/5 cursor-pointer"
            >
              <Link2 className="h-3 w-3" />
              노트 연결
            </button>
            {showWikiPicker && (
              <div
                style={{
                  backgroundColor: 'var(--paper-surface)',
                  borderColor: 'var(--border-strong)',
                }}
                className="absolute left-0 top-7 z-30 w-52 rounded-lg border p-1 shadow-lg max-h-52 overflow-auto"
              >
                {notes
                  .filter((n) => n.note_id !== noteId)
                  .map((target) => (
                    <button
                      key={target.note_id}
                      type="button"
                      onClick={() => {
                        editor
                          .chain()
                          .focus()
                          .insertContent([
                            { type: 'wikiLink', attrs: { noteId: target.note_id, title: target.title } },
                            { type: 'text', text: ' ' },
                          ])
                          .run()
                        setShowWikiPicker(false)
                      }}
                      className="block w-full truncate rounded px-2 py-1.5 text-left text-xs hover:bg-black/5 cursor-pointer"
                    >
                      {target.title}
                    </button>
                  ))}
                {notes.length <= 1 && (
                  <p style={{ color: 'var(--ink-muted)' }} className="p-2 text-[11px]">
                    연결할 다른 노트가 없습니다.
                  </p>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Editor Surface */}
      <div className="flex-1 overflow-auto px-6 py-4 tiptap-editor">
        <EditorContent editor={editor} />
      </div>
    </div>
  )
}
