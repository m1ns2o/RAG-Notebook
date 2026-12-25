import React, { useMemo, useState } from 'react'
import {
  BookOpen,
  CheckSquare,
  ChevronDown,
  ChevronRight,
  FileText,
  Folder,
  FolderOpen,
  FolderPlus,
  Hash,
  Loader2,
  Pencil,
  Plus,
  Square,
  Trash2,
  Upload,
  X,
} from 'lucide-react'
import { api } from '../lib/api'
import { useWorkspaceStore } from '../store/useWorkspaceStore'
import type { DocumentItem, SubjectType } from '../types'
import { CheckBox } from './ui/CheckBox'
import { PopoverSelect, type PopoverSelectOption } from './ui/PopoverSelect'
import { TagPickerPopover } from './ui/TagPickerPopover'

interface FolderTreeNode {
  name: string
  fullPath: string
  children: Map<string, FolderTreeNode>
  docs: DocumentItem[]
  allDocIds: string[]
}

function buildFolderTree(docs: DocumentItem[], extraFolders: string[]): FolderTreeNode {
  const root: FolderTreeNode = {
    name: 'root',
    fullPath: '',
    children: new Map(),
    docs: [],
    allDocIds: [],
  }

  const ensurePath = (rawPath: string): FolderTreeNode => {
    const segments = (rawPath || '미분류')
      .split('/')
      .map((s) => s.trim())
      .filter(Boolean)
    const parts = segments.length > 0 ? segments : ['미분류']
    let cur = root
    let accum = ''
    for (const seg of parts) {
      accum = accum ? `${accum}/${seg}` : seg
      if (!cur.children.has(seg)) {
        cur.children.set(seg, {
          name: seg,
          fullPath: accum,
          children: new Map(),
          docs: [],
          allDocIds: [],
        })
      }
      cur = cur.children.get(seg)!
    }
    return cur
  }

  for (const fp of extraFolders) {
    if (fp.trim()) ensurePath(fp)
  }

  for (const doc of docs) {
    const segments = (doc.folder_path || '미분류')
      .split('/')
      .map((s) => s.trim())
      .filter(Boolean)
    const parts = segments.length > 0 ? segments : ['미분류']

    let cur = root
    cur.allDocIds.push(doc.doc_id)
    let accum = ''
    for (const seg of parts) {
      accum = accum ? `${accum}/${seg}` : seg
      if (!cur.children.has(seg)) {
        cur.children.set(seg, {
          name: seg,
          fullPath: accum,
          children: new Map(),
          docs: [],
          allDocIds: [],
        })
      }
      cur = cur.children.get(seg)!
      cur.allDocIds.push(doc.doc_id)
    }
    cur.docs.push(doc)
  }

  return root
}

function inferSubject(folder: string, tags: string[]): SubjectType {
  const joined = `${folder} ${tags.join(' ')}`.toLowerCase()
  if (joined.includes('교육학') || joined.includes('교육심리') || joined.includes('교육과정')) {
    return 'pedagogy'
  }
  if (
    joined.includes('컴퓨터') ||
    joined.includes('운영체제') ||
    joined.includes('네트워크') ||
    joined.includes('알고리즘') ||
    joined.includes('python') ||
    tags.some((t) => t.toLowerCase() === 'c')
  ) {
    return 'cs'
  }
  return 'general'
}

interface SidebarExplorerProps {
  dragHandle?: React.ReactNode
  onClose?: () => void
}

export const SidebarExplorer: React.FC<SidebarExplorerProps> = ({ dragHandle, onClose }) => {
  const documents = useWorkspaceStore((s) => s.documents)
  const notes = useWorkspaceStore((s) => s.notes)
  const folders = useWorkspaceStore((s) => s.folders)
  const tags = useWorkspaceStore((s) => s.tags)
  const leftPane = useWorkspaceStore((s) => s.leftPane)
  const selectedDocIds = useWorkspaceStore((s) => s.selectedDocIds)
  const selectedNoteIds = useWorkspaceStore((s) => s.selectedNoteIds)

  const toggleDocSelection = useWorkspaceStore((s) => s.toggleDocSelection)
  const toggleDocGroupSelection = useWorkspaceStore((s) => s.toggleDocGroupSelection)
  const toggleNoteSelection = useWorkspaceStore((s) => s.toggleNoteSelection)
  const toggleNoteGroupSelection = useWorkspaceStore((s) => s.toggleNoteGroupSelection)
  const selectAllSources = useWorkspaceStore((s) => s.selectAllSources)
  const clearAllSources = useWorkspaceStore((s) => s.clearAllSources)

  const openNoteInLeft = useWorkspaceStore((s) => s.openNoteInLeft)
  const openReferencePdfInLeft = useWorkspaceStore((s) => s.openReferencePdfInLeft)
  const refreshDocuments = useWorkspaceStore((s) => s.refreshDocuments)
  const refreshNotes = useWorkspaceStore((s) => s.refreshNotes)
  const refreshTaxonomy = useWorkspaceStore((s) => s.refreshTaxonomy)

  const [treeMode, setTreeMode] = useState<'folder' | 'tag'>('folder')
  const [collapsedKeys, setCollapsedKeys] = useState<Record<string, boolean>>({})

  // Quick Folder / Tag creation inline bars
  const [addingFolder, setAddingFolder] = useState(false)
  const [newFolderPath, setNewFolderPath] = useState('')
  const [addingTag, setAddingTag] = useState(false)
  const [newTagName, setNewTagName] = useState('')

  // Upload drawer state (compact — no inline wall of tags!)
  const [showUpload, setShowUpload] = useState(false)
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploadTitle, setUploadTitle] = useState('')
  const [uploadFolder, setUploadFolder] = useState('')
  const [uploadTags, setUploadTags] = useState<string[]>([])
  const [uploading, setUploading] = useState(false)

  // Inline document metadata editor
  const [editingDocId, setEditingDocId] = useState<string | null>(null)
  const [editFolder, setEditFolder] = useState('')
  const [editTags, setEditTags] = useState<string[]>([])

  const selectedDocSet = useMemo(() => new Set(selectedDocIds), [selectedDocIds])
  const selectedNoteSet = useMemo(() => new Set(selectedNoteIds), [selectedNoteIds])

  const folderTree = useMemo(() => buildFolderTree(documents, folders), [documents, folders])

  const folderOptions = useMemo<PopoverSelectOption[]>(() => {
    const all = Array.from(new Set([...folders, '미분류'])).sort((a, b) => a.localeCompare(b, 'ko'))
    return all.map((fp) => ({ value: fp, label: fp }))
  }, [folders])

  const docsByTag = useMemo(() => {
    const map = new Map<string, DocumentItem[]>()
    for (const t of tags) {
      map.set(t, [])
    }
    for (const d of documents) {
      if (!d.tags || d.tags.length === 0) {
        const arr = map.get('태그 없음') || []
        arr.push(d)
        map.set('태그 없음', arr)
      } else {
        for (const t of d.tags) {
          const arr = map.get(t) || []
          arr.push(d)
          map.set(t, arr)
        }
      }
    }
    return Array.from(map.entries()).sort((a, b) => {
      if (a[0] === '태그 없음') return 1
      if (b[0] === '태그 없음') return -1
      return a[0].localeCompare(b[0], 'ko')
    })
  }, [documents, tags])

  const notesByFolder = useMemo(() => {
    const map = new Map<string, typeof notes>()
    for (const n of notes) {
      const f = n.folder_path || '단권화'
      const arr = map.get(f) || []
      arr.push(n)
      map.set(f, arr)
    }
    return Array.from(map.entries())
  }, [notes])

  const totalCount = documents.length + notes.length
  const selectedCount = selectedDocIds.length + selectedNoteIds.length
  const allChecked = totalCount > 0 && selectedCount === totalCount

  const toggleCollapse = (key: string) =>
    setCollapsedKeys((prev) => ({ ...prev, [key]: !prev[key] }))

  const handleCreateFolder = async (e: React.FormEvent) => {
    e.preventDefault()
    const clean = newFolderPath.trim()
    if (!clean) return
    await api.createFolder(clean)
    await refreshTaxonomy()
    setNewFolderPath('')
    setAddingFolder(false)
  }

  const handleDeleteFolder = async (path: string, e: React.MouseEvent) => {
    e.stopPropagation()
    if (!window.confirm(`"${path}" 폴더를 삭제할까요?\n(내부 PDF는 삭제되지 않고 상위 폴더/미분류로 이동됩니다.)`)) {
      return
    }
    await api.deleteFolder(path)
    await Promise.all([refreshDocuments(), refreshTaxonomy()])
  }

  const handleCreateTag = async (name: string) => {
    const clean = name.trim().replace(/^#+/, '')
    if (!clean) return
    await api.createTag(clean)
    await refreshTaxonomy()
  }

  const handleCreateTagForm = async (e: React.FormEvent) => {
    e.preventDefault()
    await handleCreateTag(newTagName)
    setNewTagName('')
    setAddingTag(false)
  }

  const handleDeleteTag = async (tag: string, e: React.MouseEvent) => {
    e.stopPropagation()
    if (tag === '태그 없음') return
    if (!window.confirm(`"#${tag}" 태그를 삭제할까요?`)) return
    await api.deleteTag(tag)
    await Promise.all([refreshDocuments(), refreshTaxonomy()])
  }

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!uploadFile) return
    const targetFolder = uploadFolder.trim() || folders[0] || '미분류'
    setUploading(true)
    try {
      const doc = await api.uploadDocument({
        file: uploadFile,
        title: uploadTitle.trim() || undefined,
        subject: inferSubject(targetFolder, uploadTags),
        folder_path: targetFolder,
        tags: uploadTags,
        parse_mode: 'auto',
        run_sync: true,
      })
      await Promise.all([refreshDocuments(), refreshTaxonomy()])
      setShowUpload(false)
      setUploadFile(null)
      setUploadTitle('')
      setUploadTags([])
      openReferencePdfInLeft(doc.doc_id, doc.title, 1)
    } catch (err) {
      alert(err instanceof Error ? err.message : 'PDF 업로드 실패')
    } finally {
      setUploading(false)
    }
  }

  const startEditDoc = (doc: DocumentItem, e: React.MouseEvent) => {
    e.stopPropagation()
    setEditingDocId(doc.doc_id)
    setEditFolder(doc.folder_path || '미분류')
    setEditTags(doc.tags || [])
  }

  const saveEditDoc = async (docId: string) => {
    await api.updateDocumentMeta(docId, {
      folder_path: editFolder.trim() || '미분류',
      tags: editTags,
      subject: inferSubject(editFolder, editTags),
    })
    setEditingDocId(null)
    await Promise.all([refreshDocuments(), refreshTaxonomy()])
  }

  const handleNewNote = async () => {
    const created = await api.createNote({
      title: '새 단권화 정리본',
      folder_path: '단권화',
      subject: 'general',
    })
    await refreshNotes()
    openNoteInLeft(created.note_id)
  }

  const handleDeleteDoc = async (docId: string, title: string, e: React.MouseEvent) => {
    e.stopPropagation()
    if (!window.confirm(`"${title}" 참고자료를 삭제할까요?`)) return
    await api.deleteDocument(docId)
    await refreshDocuments()
  }

  /** Clean single-line doc row — max 1 tag pill + +N overflow so layout never stretches */
  const renderDocRow = (d: DocumentItem, keyPrefix: string) => {
    const isOpen = leftPane?.kind === 'pdf' && leftPane.docId === d.doc_id
    const isChecked = selectedDocSet.has(d.doc_id)
    const isEditing = editingDocId === d.doc_id

    return (
      <div key={`${keyPrefix}-${d.doc_id}`} className="space-y-1">
        <div
          onClick={() => openReferencePdfInLeft(d.doc_id, d.title, 1)}
          title={`${d.title} (${d.page_count}p)${d.tags.length ? `\n태그: ${d.tags.map((t) => '#' + t).join(' ')}` : ''}`}
          style={
            isOpen
              ? {
                  backgroundColor: 'var(--paper-surface)',
                  borderColor: 'var(--accent-border)',
                  boxShadow: 'var(--shadow-card)',
                }
              : {
                  backgroundColor: isChecked ? 'rgba(255,255,255,0.62)' : 'transparent',
                  borderColor: 'transparent',
                }
          }
          className="group flex items-center gap-2 rounded-lg border px-2 py-1.5 hover:bg-white transition cursor-pointer"
        >
          <CheckBox
            checked={isChecked}
            onChange={() => toggleDocSelection(d.doc_id)}
            ariaLabel={`${d.title} 검색 포함`}
          />

          <div className="min-w-0 flex-1">
            <div className="flex items-center justify-between gap-1">
              <span
                style={{
                  color: isChecked ? 'var(--ink-primary)' : 'var(--ink-muted)',
                }}
                className="truncate text-[12px] font-medium leading-tight"
              >
                {d.title}
              </span>

              <div className="flex items-center gap-0.5 opacity-0 group-hover:opacity-100 shrink-0 transition-opacity">
                <button
                  type="button"
                  onClick={(e) => startEditDoc(d, e)}
                  className="rounded p-0.5 text-stone-400 hover:text-stone-700 cursor-pointer"
                  title="폴더·태그 편집"
                >
                  <Pencil className="h-3 w-3" />
                </button>
                <button
                  type="button"
                  onClick={(e) => handleDeleteDoc(d.doc_id, d.title, e)}
                  className="rounded p-0.5 text-stone-400 hover:text-rose-600 cursor-pointer"
                  title="삭제"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </div>
            </div>

            <div className="mt-0.5 flex items-center gap-1 overflow-hidden">
              <span style={{ color: 'var(--ink-muted)' }} className="shrink-0 text-[10px]">
                {d.page_count}p
              </span>
              {d.tags.length > 0 && (
                <>
                  <span
                    style={{
                      backgroundColor: 'var(--paper-muted)',
                      color: 'var(--ink-secondary)',
                    }}
                    className="truncate max-w-[82px] rounded px-1 py-0 text-[9px] font-medium"
                  >
                    #{d.tags[0]}
                  </span>
                  {d.tags.length > 1 && (
                    <span
                      style={{ color: 'var(--ink-muted)' }}
                      className="shrink-0 text-[9px] font-semibold"
                    >
                      +{d.tags.length - 1}
                    </span>
                  )}
                </>
              )}
            </div>
          </div>
        </div>

        {/* Compact inline metadata editor using PopoverSelect & TagPickerPopover */}
        {isEditing && (
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              backgroundColor: 'var(--paper-surface)',
              borderColor: 'var(--border-strong)',
              boxShadow: 'var(--shadow-card)',
            }}
            className="ml-4 rounded-xl border p-2.5 space-y-2"
          >
            <div className="space-y-1">
              <label style={{ color: 'var(--ink-muted)' }} className="block text-[10px] font-semibold">
                폴더
              </label>
              <PopoverSelect
                value={editFolder}
                options={folderOptions}
                onChange={setEditFolder}
                className="w-full"
                menuWidthClass="min-w-[190px]"
              />
            </div>

            <div className="space-y-1">
              <label style={{ color: 'var(--ink-muted)' }} className="block text-[10px] font-semibold">
                태그
              </label>
              <TagPickerPopover
                availableTags={tags}
                selectedTags={editTags}
                onChange={setEditTags}
                onCreateTag={handleCreateTag}
              />
            </div>

            <div className="flex justify-end gap-1 pt-0.5">
              <button
                type="button"
                onClick={() => setEditingDocId(null)}
                className="rounded-md px-2 py-1 text-[11px] text-stone-500 hover:bg-stone-100 cursor-pointer"
              >
                취소
              </button>
              <button
                type="button"
                onClick={() => saveEditDoc(d.doc_id)}
                style={{ backgroundColor: 'var(--accent-primary)', color: '#fff' }}
                className="rounded-md px-2.5 py-1 text-[11px] font-semibold cursor-pointer"
              >
                저장
              </button>
            </div>
          </div>
        )}
      </div>
    )
  }

  const renderFolderNode = (node: FolderTreeNode, depth = 0): React.ReactNode => {
    const entries = Array.from(node.children.values()).sort((a, b) =>
      a.name.localeCompare(b.name, 'ko'),
    )
    return entries.map((child) => {
      const cKey = `folder:${child.fullPath}`
      const isCollapsed = !!collapsedKeys[cKey]
      const selCount = child.allDocIds.filter((id) => selectedDocSet.has(id)).length
      const allIn = child.allDocIds.length > 0 && selCount === child.allDocIds.length
      const someIn = selCount > 0 && !allIn

      return (
        <div key={cKey} style={{ paddingLeft: depth > 0 ? 10 : 0 }} className="space-y-0.5">
          <div
            onClick={() => toggleCollapse(cKey)}
            className="group flex items-center gap-1.5 rounded-lg px-1.5 py-1 hover:bg-black/5 transition cursor-pointer"
          >
            {isCollapsed ? (
              <ChevronRight className="h-3.5 w-3.5 shrink-0 opacity-55" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5 shrink-0 opacity-55" />
            )}
            {child.allDocIds.length > 0 ? (
              <CheckBox
                checked={allIn}
                indeterminate={someIn}
                onChange={() => toggleDocGroupSelection(child.allDocIds)}
                ariaLabel={`${child.name} 폴더 전체 선택`}
              />
            ) : (
              <span className="w-4 shrink-0" />
            )}
            {isCollapsed ? (
              <Folder className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--cite-ink)' }} />
            ) : (
              <FolderOpen className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--cite-ink)' }} />
            )}
            <span
              style={{ color: 'var(--ink-primary)' }}
              className="truncate text-[11.5px] font-semibold flex-1"
            >
              {child.name}
            </span>
            <span style={{ color: 'var(--ink-muted)' }} className="text-[10px] shrink-0">
              {child.allDocIds.length}
            </span>
            {child.fullPath !== '미분류' && (
              <button
                type="button"
                onClick={(e) => handleDeleteFolder(child.fullPath, e)}
                className="opacity-0 group-hover:opacity-100 rounded p-0.5 text-stone-400 hover:text-rose-600 cursor-pointer shrink-0"
                title="폴더 삭제"
              >
                <Trash2 className="h-3 w-3" />
              </button>
            )}
          </div>

          {!isCollapsed && (
            <div className="pl-3 space-y-0.5">
              {renderFolderNode(child, depth + 1)}
              {child.docs.map((doc) => renderDocRow(doc, cKey))}
              {child.docs.length === 0 && child.children.size === 0 && (
                <p style={{ color: 'var(--ink-muted)' }} className="px-2 py-1 text-[10px]">
                  비어 있음
                </p>
              )}
            </div>
          )}
        </div>
      )
    })
  }

  return (
    <aside
      style={{
        backgroundColor: 'var(--paper-muted)',
        borderColor: 'var(--border-hairline)',
      }}
      className="flex h-full min-w-0 flex-col text-xs select-none"
    >
      {/* Top Global Checkbox Counter */}
      <div
        style={{
          backgroundColor: 'var(--paper-surface)',
          borderColor: 'var(--border-hairline)',
        }}
        className="flex items-center justify-between gap-1.5 border-b px-2.5 py-2"
      >
        <div className="flex items-center gap-1 min-w-0">
          {dragHandle}
          <button
            type="button"
            onClick={() => (allChecked ? clearAllSources() : selectAllSources())}
            style={{ color: 'var(--ink-primary)' }}
            className="inline-flex items-center gap-1.5 text-[11px] font-semibold hover:opacity-80 cursor-pointer whitespace-nowrap"
          >
            {allChecked ? (
              <CheckSquare className="h-3.5 w-3.5" style={{ color: 'var(--accent-primary)' }} />
            ) : (
              <Square className="h-3.5 w-3.5 opacity-55" />
            )}
            <span>전체 소스</span>
          </button>
        </div>
        <div className="flex items-center gap-1 shrink-0">
          <span
            style={{
              backgroundColor: selectedCount > 0 ? 'var(--accent-soft)' : 'var(--warn-bg)',
              color: selectedCount > 0 ? 'var(--accent-primary)' : 'var(--warn-ink)',
            }}
            className="rounded-full px-2 py-0.5 text-[10px] font-bold whitespace-nowrap"
          >
            {selectedCount} / {totalCount}
          </span>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              style={{ color: 'var(--ink-secondary)' }}
              className="rounded p-0.5 hover:bg-black/10 cursor-pointer"
              title="자료함 닫기"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto overflow-x-hidden p-3 space-y-5">
        {/* Reference PDFs Section */}
        <section>
          <div className="mb-2 flex items-center justify-between gap-1 px-0.5">
            <span
              style={{ color: 'var(--ink-secondary)' }}
              className="inline-flex items-center gap-1.5 text-[11px] font-bold tracking-wide whitespace-nowrap"
            >
              <FileText className="h-3.5 w-3.5" style={{ color: 'var(--cite-ink)' }} />
              참고자료 ({documents.length})
            </span>

            <div className="flex items-center gap-1 shrink-0">
              {treeMode === 'folder' ? (
                <button
                  type="button"
                  onClick={() => {
                    setAddingFolder((v) => !v)
                    setShowUpload(false)
                  }}
                  style={{ color: 'var(--ink-secondary)' }}
                  className="rounded-md p-1 hover:bg-black/5 cursor-pointer"
                  title="새 폴더 추가"
                >
                  <FolderPlus className="h-3.5 w-3.5" />
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => {
                    setAddingTag((v) => !v)
                    setShowUpload(false)
                  }}
                  style={{ color: 'var(--ink-secondary)' }}
                  className="inline-flex items-center gap-0.5 rounded-md px-1.5 py-0.5 text-[11px] font-medium hover:bg-black/5 cursor-pointer"
                  title="새 태그 추가"
                >
                  <Plus className="h-3 w-3" />
                  태그
                </button>
              )}

              <button
                type="button"
                onClick={() => {
                  setShowUpload((v) => !v)
                  setAddingFolder(false)
                  setAddingTag(false)
                }}
                style={{
                  backgroundColor: showUpload ? 'var(--paper-hover)' : 'var(--accent-primary)',
                  color: showUpload ? 'var(--ink-primary)' : '#ffffff',
                }}
                className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-semibold transition cursor-pointer whitespace-nowrap"
              >
                {showUpload ? <X className="h-3 w-3" /> : <Upload className="h-3 w-3" />}
                {showUpload ? '닫기' : '업로드'}
              </button>
            </div>
          </div>

          {/* Folder vs Tag Tree Switcher */}
          <div
            style={{
              backgroundColor: 'var(--paper-hover)',
              borderColor: 'var(--border-hairline)',
            }}
            className="mb-2.5 grid grid-cols-2 rounded-lg border p-0.5 text-[11px] font-semibold"
          >
            <button
              type="button"
              onClick={() => {
                setTreeMode('folder')
                setAddingTag(false)
              }}
              style={
                treeMode === 'folder'
                  ? { backgroundColor: 'var(--paper-surface)', color: 'var(--ink-primary)' }
                  : { color: 'var(--ink-muted)' }
              }
              className={`inline-flex items-center justify-center gap-1 rounded-md py-1 transition cursor-pointer ${
                treeMode === 'folder' ? 'shadow-2xs' : ''
              }`}
            >
              <Folder className="h-3 w-3" />
              폴더별
            </button>
            <button
              type="button"
              onClick={() => {
                setTreeMode('tag')
                setAddingFolder(false)
              }}
              style={
                treeMode === 'tag'
                  ? { backgroundColor: 'var(--paper-surface)', color: 'var(--ink-primary)' }
                  : { color: 'var(--ink-muted)' }
              }
              className={`inline-flex items-center justify-center gap-1 rounded-md py-1 transition cursor-pointer ${
                treeMode === 'tag' ? 'shadow-2xs' : ''
              }`}
            >
              <Hash className="h-3 w-3" />
              태그별
            </button>
          </div>

          {/* Inline New Folder Form */}
          {addingFolder && (
            <form
              onSubmit={handleCreateFolder}
              style={{
                backgroundColor: 'var(--paper-surface)',
                borderColor: 'var(--border-strong)',
              }}
              className="mb-2.5 flex items-center gap-1 rounded-xl border p-1.5 shadow-2xs"
            >
              <input
                value={newFolderPath}
                onChange={(e) => setNewFolderPath(e.target.value)}
                placeholder="예: 전공/컴퓨터구조"
                autoFocus
                className="min-w-0 flex-1 bg-transparent px-1.5 py-0.5 text-[11px] focus:outline-none"
              />
              <button
                type="submit"
                style={{ backgroundColor: 'var(--accent-primary)', color: '#fff' }}
                className="shrink-0 rounded-md px-2 py-1 text-[10px] font-semibold cursor-pointer"
              >
                추가
              </button>
            </form>
          )}

          {/* Inline New Tag Form */}
          {addingTag && (
            <form
              onSubmit={handleCreateTagForm}
              style={{
                backgroundColor: 'var(--paper-surface)',
                borderColor: 'var(--border-strong)',
              }}
              className="mb-2.5 flex items-center gap-1 rounded-xl border p-1.5 shadow-2xs"
            >
              <input
                value={newTagName}
                onChange={(e) => setNewTagName(e.target.value)}
                placeholder="예: Python, C, 교육학"
                autoFocus
                className="min-w-0 flex-1 bg-transparent px-1.5 py-0.5 text-[11px] focus:outline-none"
              />
              <button
                type="submit"
                style={{ backgroundColor: 'var(--accent-primary)', color: '#fff' }}
                className="shrink-0 rounded-md px-2 py-1 text-[10px] font-semibold cursor-pointer"
              >
                추가
              </button>
            </form>
          )}

          {/* Compact Upload Drawer (Popover folder + Popover tag picker — zero bloat!) */}
          {showUpload && (
            <form
              onSubmit={handleUpload}
              style={{
                backgroundColor: 'var(--paper-surface)',
                borderColor: 'var(--border-strong)',
                boxShadow: 'var(--shadow-card)',
              }}
              className="mb-3 rounded-xl border p-2.5 space-y-2"
            >
              <input
                type="file"
                accept=".pdf"
                required
                onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
                className="w-full text-[11px] file:mr-2 file:rounded-md file:border-0 file:bg-stone-100 file:px-2 file:py-1 file:text-[10px] file:font-semibold"
              />
              <input
                value={uploadTitle}
                onChange={(e) => setUploadTitle(e.target.value)}
                placeholder="표시 제목 (비우면 파일명)"
                style={{ borderColor: 'var(--border-hairline)' }}
                className="w-full rounded-lg border px-2 py-1.5 text-[11px] focus:outline-none"
              />

              <div className="space-y-1">
                <label style={{ color: 'var(--ink-muted)' }} className="block text-[10px] font-semibold">
                  폴더 지정
                </label>
                <PopoverSelect
                  value={uploadFolder || folders[0] || '미분류'}
                  options={folderOptions}
                  onChange={setUploadFolder}
                  className="w-full"
                  menuWidthClass="min-w-[190px]"
                />
              </div>

              <div className="space-y-1">
                <label style={{ color: 'var(--ink-muted)' }} className="block text-[10px] font-semibold">
                  태그 (다중 선택 · 새 태그 추가)
                </label>
                <TagPickerPopover
                  availableTags={tags}
                  selectedTags={uploadTags}
                  onChange={setUploadTags}
                  onCreateTag={handleCreateTag}
                  placeholder="전공·과목 태그 선택"
                />
              </div>

              <button
                type="submit"
                disabled={uploading || !uploadFile}
                style={{
                  backgroundColor: 'var(--accent-primary)',
                  color: '#ffffff',
                }}
                className="w-full inline-flex items-center justify-center gap-1 rounded-lg py-1.5 text-xs font-semibold disabled:opacity-40 cursor-pointer"
              >
                {uploading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                {uploading ? '파싱 · 인덱싱 중...' : '업로드'}
              </button>
            </form>
          )}

          {/* Folder Tree OR Tag Tree */}
          {treeMode === 'folder' ? (
            <div className="space-y-1">
              {folderTree.children.size > 0 ? (
                renderFolderNode(folderTree, 0)
              ) : (
                <p
                  style={{ color: 'var(--ink-muted)', borderColor: 'var(--border-strong)' }}
                  className="rounded-lg border border-dashed px-3 py-4 text-center text-[11px]"
                >
                  폴더를 추가하거나 PDF를 업로드하세요
                </p>
              )}
            </div>
          ) : (
            <div className="space-y-1">
              {docsByTag.length === 0 ? (
                <p
                  style={{ color: 'var(--ink-muted)', borderColor: 'var(--border-strong)' }}
                  className="rounded-lg border border-dashed px-3 py-4 text-center text-[11px]"
                >
                  등록된 태그가 없습니다
                </p>
              ) : (
                docsByTag.map(([tag, items]) => {
                  const tKey = `tag:${tag}`
                  const isCollapsed = !!collapsedKeys[tKey]
                  const ids = items.map((d) => d.doc_id)
                  const selCount = ids.filter((id) => selectedDocSet.has(id)).length
                  const allIn = ids.length > 0 && selCount === ids.length
                  const someIn = selCount > 0 && !allIn

                  return (
                    <div key={tKey} className="space-y-0.5">
                      <div
                        onClick={() => toggleCollapse(tKey)}
                        className="group flex items-center gap-1.5 rounded-lg px-1.5 py-1 hover:bg-black/5 transition cursor-pointer"
                      >
                        {isCollapsed ? (
                          <ChevronRight className="h-3.5 w-3.5 shrink-0 opacity-55" />
                        ) : (
                          <ChevronDown className="h-3.5 w-3.5 shrink-0 opacity-55" />
                        )}
                        {ids.length > 0 ? (
                          <CheckBox
                            checked={allIn}
                            indeterminate={someIn}
                            onChange={() => toggleDocGroupSelection(ids)}
                            ariaLabel={`#${tag} 태그 전체 선택`}
                          />
                        ) : (
                          <span className="w-4 shrink-0" />
                        )}
                        <Hash className="h-3 w-3 shrink-0" style={{ color: 'var(--accent-primary)' }} />
                        <span
                          style={{ color: 'var(--ink-primary)' }}
                          className="truncate text-[11.5px] font-semibold flex-1"
                        >
                          {tag}
                        </span>
                        <span style={{ color: 'var(--ink-muted)' }} className="text-[10px] shrink-0">
                          {ids.length}
                        </span>
                        {tag !== '태그 없음' && (
                          <button
                            type="button"
                            onClick={(e) => handleDeleteTag(tag, e)}
                            className="opacity-0 group-hover:opacity-100 rounded p-0.5 text-stone-400 hover:text-rose-600 cursor-pointer shrink-0"
                            title="태그 삭제"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                      {!isCollapsed && (
                        <div className="pl-3 space-y-0.5">
                          {items.length > 0 ? (
                            items.map((doc) => renderDocRow(doc, tKey))
                          ) : (
                            <p style={{ color: 'var(--ink-muted)' }} className="px-2 py-1 text-[10px]">
                              연결된 자료 없음
                            </p>
                          )}
                        </div>
                      )}
                    </div>
                  )
                })
              )}
            </div>
          )}
        </section>

        {/* Study Notes Section */}
        <section style={{ borderColor: 'var(--border-hairline)' }} className="border-t pt-4">
          <div className="mb-2 flex items-center justify-between px-0.5">
            <span
              style={{ color: 'var(--ink-secondary)' }}
              className="inline-flex items-center gap-1.5 text-[11px] font-bold tracking-wide"
            >
              <BookOpen className="h-3.5 w-3.5" style={{ color: 'var(--accent-primary)' }} />
              단권화 노트 ({notes.length})
            </span>
            <button
              type="button"
              onClick={handleNewNote}
              style={{ color: 'var(--accent-primary)' }}
              className="rounded-md p-1 hover:bg-black/5 cursor-pointer"
              title="단권화 노트 추가"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
          </div>

          {notesByFolder.length === 0 ? (
            <p
              style={{ color: 'var(--ink-muted)', borderColor: 'var(--border-strong)' }}
              className="rounded-lg border border-dashed px-3 py-3 text-center text-[11px]"
            >
              채팅에서 [단권화에 담기]를 누르면 노트가 생성됩니다
            </p>
          ) : (
            <div className="space-y-1">
              {notesByFolder.map(([folder, items]) => {
                const nKey = `notefolder:${folder}`
                const isCollapsed = !!collapsedKeys[nKey]
                const ids = items.map((n) => n.note_id)
                const selCount = ids.filter((id) => selectedNoteSet.has(id)).length
                const allIn = ids.length > 0 && selCount === ids.length
                const someIn = selCount > 0 && !allIn

                return (
                  <div key={nKey} className="space-y-0.5">
                    <div
                      onClick={() => toggleCollapse(nKey)}
                      className="flex items-center gap-1.5 rounded-lg px-1.5 py-1 hover:bg-black/5 cursor-pointer"
                    >
                      {isCollapsed ? (
                        <ChevronRight className="h-3.5 w-3.5 shrink-0 opacity-55" />
                      ) : (
                        <ChevronDown className="h-3.5 w-3.5 shrink-0 opacity-55" />
                      )}
                      <CheckBox
                        checked={allIn}
                        indeterminate={someIn}
                        onChange={() => toggleNoteGroupSelection(ids)}
                        ariaLabel={`${folder} 노트 전체 선택`}
                      />
                      <FolderOpen className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--accent-primary)' }} />
                      <span
                        style={{ color: 'var(--ink-primary)' }}
                        className="truncate text-[11.5px] font-semibold flex-1"
                      >
                        {folder}
                      </span>
                      <span style={{ color: 'var(--ink-muted)' }} className="text-[10px]">
                        {ids.length}
                      </span>
                    </div>

                    {!isCollapsed && (
                      <div className="pl-3 space-y-0.5">
                        {items.map((n) => {
                          const isOpen = leftPane?.kind === 'note' && leftPane.noteId === n.note_id
                          const isChecked = selectedNoteSet.has(n.note_id)
                          return (
                            <div
                              key={n.note_id}
                              onClick={() => openNoteInLeft(n.note_id)}
                              style={
                                isOpen
                                  ? {
                                      backgroundColor: 'var(--paper-surface)',
                                      color: 'var(--accent-primary)',
                                      borderColor: 'var(--accent-border)',
                                      boxShadow: 'var(--shadow-card)',
                                    }
                                  : {
                                      color: isChecked ? 'var(--ink-primary)' : 'var(--ink-muted)',
                                      borderColor: 'transparent',
                                    }
                              }
                              className="flex items-center gap-2 rounded-lg border px-2 py-1.5 hover:bg-white/75 transition cursor-pointer"
                            >
                              <CheckBox
                                checked={isChecked}
                                onChange={() => toggleNoteSelection(n.note_id)}
                                ariaLabel={`${n.title} 검색 포함`}
                              />
                              <span className="truncate text-[12px] font-medium flex-1">{n.title}</span>
                            </div>
                          )
                        })}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          )}
        </section>
      </div>
    </aside>
  )
}
