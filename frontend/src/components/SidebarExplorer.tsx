import React, { useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  ArrowUpDown,
  BookOpen,
  Check,
  CheckSquare,
  ChevronDown,
  ChevronRight,
  ChevronsDownUp,
  ChevronsUpDown,
  FileText,
  Folder,
  FolderOpen,
  FolderPlus,
  Hash,
  Loader2,
  Pencil,
  Pin,
  PinOff,
  Plus,
  Search,
  Square,
  Trash2,
  Upload,
  X,
} from 'lucide-react'
import { api } from '../lib/api'
import { useWorkspaceStore } from '../store/useWorkspaceStore'
import type { DocumentItem, StudyNote, SubjectType } from '../types'
import { CheckBox } from './ui/CheckBox'
import { PopoverSelect, type PopoverSelectOption } from './ui/PopoverSelect'
import { TagPickerPopover } from './ui/TagPickerPopover'

type ViewFilter = 'all' | 'pdfs' | 'notes' | 'selected'
type SortMode = 'name_asc' | 'name_desc' | 'recent' | 'selected_first' | 'pages_desc'
type DragItemPayload = { kind: 'pdf' | 'note'; id: string }

const STORAGE_SORT = 'rag_notebook_sidebar_sort_v1'
const STORAGE_COLLAPSED = 'rag_notebook_sidebar_collapsed_v1'
const STORAGE_PINNED = 'rag_notebook_pinned_v1'
const STORAGE_LAST_UPLOAD_FOLDER = 'rag_notebook_last_upload_folder_v1'
const ITEM_DND_MIME = 'application/x-rag-notebook-item'

function isPdfFile(f: File): boolean {
  return f.type === 'application/pdf' || f.name.toLowerCase().endsWith('.pdf')
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

async function extractDroppedPdfs(dt: DataTransfer): Promise<File[]> {
  // Snapshot files and entries SYNCHRONOUSLY before any `await`,
  // because browsers clear DataTransfer items/files after the drop event tick!
  const fallbackFiles = Array.from(dt.files || []).filter(isPdfFile)
  const items = dt.items ? Array.from(dt.items) : []

  type FsEntry = {
    isFile: boolean
    isDirectory: boolean
    file?: (cb: (f: File) => void, err?: () => void) => void
    createReader?: () => { readEntries: (cb: (entries: FsEntry[]) => void, err?: () => void) => void }
  }

  const syncEntries: FsEntry[] = []
  const syncPlainFiles: File[] = []
  for (const it of items) {
    if (it.kind !== 'file') continue
    const entry = (
      it as DataTransferItem & { webkitGetAsEntry?: () => FsEntry | null }
    ).webkitGetAsEntry?.()
    if (entry) {
      syncEntries.push(entry)
    } else {
      const f = it.getAsFile()
      if (f && isPdfFile(f)) syncPlainFiles.push(f)
    }
  }

  if (syncEntries.length === 0) {
    return syncPlainFiles.length > 0 ? syncPlainFiles : fallbackFiles
  }

  const collected: File[] = [...syncPlainFiles]
  const walk = async (entry: FsEntry): Promise<void> => {
    if (entry.isFile && entry.file) {
      await new Promise<void>((resolve) => {
        entry.file!(
          (f) => {
            if (isPdfFile(f)) collected.push(f)
            resolve()
          },
          () => resolve(),
        )
      })
    } else if (entry.isDirectory && entry.createReader) {
      const reader = entry.createReader()
      while (true) {
        const batch = await new Promise<FsEntry[]>((resolve) => {
          reader.readEntries(
            (entries) => resolve(entries),
            () => resolve([]),
          )
        })
        if (batch.length === 0) break
        for (const child of batch) {
          await walk(child)
        }
      }
    }
  }

  for (const entry of syncEntries) {
    await walk(entry)
  }

  return collected.length > 0 ? collected : fallbackFiles
}

const SORT_OPTIONS: Array<{ value: SortMode; label: string }> = [
  { value: 'name_asc', label: '이름순 (가나다)' },
  { value: 'name_desc', label: '이름 역순' },
  { value: 'recent', label: '최신순' },
  { value: 'selected_first', label: '선택된 소스 우선' },
  { value: 'pages_desc', label: '페이지 많은 순' },
]

function loadJsonStorage<T>(key: string, fallback: T): T {
  if (typeof window === 'undefined') return fallback
  try {
    const raw = window.localStorage.getItem(key)
    if (!raw) return fallback
    return JSON.parse(raw) as T
  } catch {
    return fallback
  }
}

function saveJsonStorage(key: string, val: unknown): void {
  if (typeof window === 'undefined') return
  try {
    window.localStorage.setItem(key, JSON.stringify(val))
  } catch {
    // ignore storage quota errors
  }
}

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

function collectFolderKeys(node: FolderTreeNode, acc: string[] = []): string[] {
  for (const child of node.children.values()) {
    acc.push(`folder:${child.fullPath}`)
    collectFolderKeys(child, acc)
  }
  return acc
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
  const showToast = useWorkspaceStore((s) => s.showToast)

  // Search, View Filter, Tag Filter, Sort, Collapse & Pin states
  const [searchQuery, setSearchQuery] = useState('')
  const [viewFilter, setViewFilter] = useState<ViewFilter>('all')
  const [filterTags, setFilterTags] = useState<string[]>([])
  const [sortMode, setSortMode] = useState<SortMode>(() => {
    const saved = loadJsonStorage<string>(STORAGE_SORT, 'name_asc')
    return SORT_OPTIONS.some((o) => o.value === saved) ? (saved as SortMode) : 'name_asc'
  })
  const [collapsedKeys, setCollapsedKeys] = useState<Record<string, boolean>>(() =>
    loadJsonStorage<Record<string, boolean>>(STORAGE_COLLAPSED, {}),
  )
  const [pinnedKeys, setPinnedKeys] = useState<string[]>(() =>
    loadJsonStorage<string[]>(STORAGE_PINNED, []),
  )

  // Popover toggles for Sort & Tag Filter
  const [sortMenuOpen, setSortMenuOpen] = useState(false)
  const [tagFilterOpen, setTagFilterOpen] = useState(false)
  const [newTagInput, setNewTagInput] = useState('')
  const sortMenuRef = useRef<HTMLDivElement | null>(null)
  const tagMenuRef = useRef<HTMLDivElement | null>(null)

  // Drag-to-folder state (internal item move + external OS PDF drop)
  const [draggingItem, setDraggingItem] = useState<DragItemPayload | null>(null)
  const [dropFolderPath, setDropFolderPath] = useState<string | null>(null)
  const [externalFileDragOver, setExternalFileDragOver] = useState(false)
  const [externalDropFolder, setExternalDropFolder] = useState<string | null>(null)
  const [movingItemId, setMovingItemId] = useState<string | null>(null)

  // Quick Folder creation inline bar
  const [addingFolder, setAddingFolder] = useState(false)
  const [newFolderPath, setNewFolderPath] = useState('')

  // Spacious Upload Modal + Non-Blocking Queue Upload State
  const [showUpload, setShowUpload] = useState(false)
  const [uploadFiles, setUploadFiles] = useState<File[]>([])
  const [uploadTitle, setUploadTitle] = useState('')
  const [uploadFolder, setUploadFolder] = useState<string>(() =>
    loadJsonStorage<string>(STORAGE_LAST_UPLOAD_FOLDER, ''),
  )
  const [uploadTags, setUploadTags] = useState<string[]>([])
  const [uploadInlineNewFolder, setUploadInlineNewFolder] = useState('')
  const [showModalNewFolder, setShowModalNewFolder] = useState(false)
  const [fileDropActive, setFileDropActive] = useState(false)

  // Non-blocking FIFO upload queue (never blocks adding more files while another PDF is indexing!)
  type UploadJobItem = {
    file: File
    folder: string
    tags: string[]
    title?: string
  }
  const pendingJobsRef = useRef<UploadJobItem[]>([])
  const queueRunningRef = useRef(false)
  const queueCompletedRef = useRef(0)
  const queueTotalRef = useRef(0)
  const [uploadQueue, setUploadQueue] = useState<{
    active: boolean
    current: number
    total: number
    filename: string
    folder: string
  } | null>(null)

  // Hidden per-folder instant file picker ref
  const folderUploadInputRef = useRef<HTMLInputElement | null>(null)
  const folderUploadTargetRef = useRef<string>('미분류')

  // Inline document metadata editor
  const [editingDocId, setEditingDocId] = useState<string | null>(null)
  const [editFolder, setEditFolder] = useState('')
  const [editTags, setEditTags] = useState<string[]>([])

  // Close Upload modal on Escape
  useEffect(() => {
    if (!showUpload) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setShowUpload(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [showUpload])

  // Close sort / tag popovers on outside click
  useEffect(() => {
    if (!sortMenuOpen && !tagFilterOpen) return
    const onDown = (e: MouseEvent) => {
      if (sortMenuRef.current && !sortMenuRef.current.contains(e.target as Node)) {
        setSortMenuOpen(false)
      }
      if (tagMenuRef.current && !tagMenuRef.current.contains(e.target as Node)) {
        setTagFilterOpen(false)
      }
    }
    window.addEventListener('mousedown', onDown)
    return () => window.removeEventListener('mousedown', onDown)
  }, [sortMenuOpen, tagFilterOpen])

  const selectedDocSet = useMemo(() => new Set(selectedDocIds), [selectedDocIds])
  const selectedNoteSet = useMemo(() => new Set(selectedNoteIds), [selectedNoteIds])
  const pinnedSet = useMemo(() => new Set(pinnedKeys), [pinnedKeys])

  const handleSortChange = (mode: SortMode) => {
    setSortMode(mode)
    saveJsonStorage(STORAGE_SORT, mode)
    setSortMenuOpen(false)
  }

  const toggleCollapse = (key: string) => {
    setCollapsedKeys((prev) => {
      const next = { ...prev, [key]: !prev[key] }
      saveJsonStorage(STORAGE_COLLAPSED, next)
      return next
    })
  }

  const togglePin = (pinKey: string, e: React.MouseEvent) => {
    e.stopPropagation()
    setPinnedKeys((prev) => {
      const next = prev.includes(pinKey) ? prev.filter((k) => k !== pinKey) : [pinKey, ...prev]
      saveJsonStorage(STORAGE_PINNED, next)
      return next
    })
  }

  const toggleFilterTag = (tag: string) => {
    setFilterTags((prev) => (prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag]))
  }

  const isFiltering =
    searchQuery.trim().length > 0 || filterTags.length > 0 || viewFilter === 'selected'

  // Filter + Sort Reference PDFs
  const filteredSortedDocs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    const list = documents.filter((d) => {
      if (viewFilter === 'selected' && !selectedDocSet.has(d.doc_id)) return false
      if (filterTags.length > 0 && !filterTags.every((t) => (d.tags || []).includes(t))) {
        return false
      }
      if (q) {
        const cleanQ = q.replace(/^#/, '')
        const matchTitle = d.title.toLowerCase().includes(cleanQ)
        const matchFolder = (d.folder_path || '').toLowerCase().includes(cleanQ)
        const matchTag = (d.tags || []).some((t) => t.toLowerCase().includes(cleanQ))
        if (!matchTitle && !matchFolder && !matchTag) return false
      }
      return true
    })

    const sorted = [...list]
    sorted.sort((a, b) => {
      if (sortMode === 'selected_first') {
        const sa = selectedDocSet.has(a.doc_id) ? 0 : 1
        const sb = selectedDocSet.has(b.doc_id) ? 0 : 1
        if (sa !== sb) return sa - sb
        return a.title.localeCompare(b.title, 'ko')
      }
      if (sortMode === 'name_desc') return b.title.localeCompare(a.title, 'ko')
      if (sortMode === 'recent') return (b.created_at || '').localeCompare(a.created_at || '')
      if (sortMode === 'pages_desc') {
        if (b.page_count !== a.page_count) return b.page_count - a.page_count
        return a.title.localeCompare(b.title, 'ko')
      }
      return a.title.localeCompare(b.title, 'ko')
    })
    return sorted
  }, [documents, searchQuery, viewFilter, filterTags, sortMode, selectedDocSet])

  // Filter + Sort Study Notes
  const filteredSortedNotes = useMemo(() => {
    if (filterTags.length > 0) return [] // Tags apply to PDFs; keep filtered view crisp
    const q = searchQuery.trim().toLowerCase()
    const list = notes.filter((n) => {
      if (viewFilter === 'selected' && !selectedNoteSet.has(n.note_id)) return false
      if (q) {
        const cleanQ = q.replace(/^#/, '')
        const matchTitle = n.title.toLowerCase().includes(cleanQ)
        const matchFolder = (n.folder_path || '').toLowerCase().includes(cleanQ)
        if (!matchTitle && !matchFolder) return false
      }
      return true
    })

    const sorted = [...list]
    sorted.sort((a, b) => {
      if (sortMode === 'selected_first') {
        const sa = selectedNoteSet.has(a.note_id) ? 0 : 1
        const sb = selectedNoteSet.has(b.note_id) ? 0 : 1
        if (sa !== sb) return sa - sb
        return a.title.localeCompare(b.title, 'ko')
      }
      if (sortMode === 'name_desc') return b.title.localeCompare(a.title, 'ko')
      if (sortMode === 'recent') {
        return (b.updated_at || b.created_at || '').localeCompare(a.updated_at || a.created_at || '')
      }
      return a.title.localeCompare(b.title, 'ko')
    })
    return sorted
  }, [notes, searchQuery, viewFilter, filterTags, sortMode, selectedNoteSet])

  // Show empty registered folders only when not actively filtering
  const folderTree = useMemo(
    () => buildFolderTree(filteredSortedDocs, isFiltering ? [] : folders),
    [filteredSortedDocs, folders, isFiltering],
  )

  const notesByFolder = useMemo(() => {
    const map = new Map<string, StudyNote[]>()
    for (const n of filteredSortedNotes) {
      const f = n.folder_path || '단권화'
      const arr = map.get(f) || []
      arr.push(n)
      map.set(f, arr)
    }
    return Array.from(map.entries()).sort((a, b) => a[0].localeCompare(b[0], 'ko'))
  }, [filteredSortedNotes])

  // Pinned items resolved to live docs & notes
  const pinnedItems = useMemo(() => {
    const docMap = new Map(documents.map((d) => [d.doc_id, d]))
    const noteMap = new Map(notes.map((n) => [n.note_id, n]))
    const items: Array<
      | { key: string; kind: 'pdf'; doc: DocumentItem }
      | { key: string; kind: 'note'; note: StudyNote }
    > = []
    for (const key of pinnedKeys) {
      if (key.startsWith('pdf:')) {
        const doc = docMap.get(key.slice(4))
        if (doc) items.push({ key, kind: 'pdf', doc })
      } else if (key.startsWith('note:')) {
        const note = noteMap.get(key.slice(5))
        if (note) items.push({ key, kind: 'note', note })
      }
    }
    return items
  }, [pinnedKeys, documents, notes])

  // All collapsible folder keys for Expand/Collapse All toggle
  const allCollapsibleKeys = useMemo(() => {
    const keys = collectFolderKeys(folderTree)
    for (const [folder] of notesByFolder) {
      keys.push(`notefolder:${folder}`)
    }
    return keys
  }, [folderTree, notesByFolder])

  const anyCollapsed = allCollapsibleKeys.some((k) => !!collapsedKeys[k])

  const handleToggleAllFolders = () => {
    const next: Record<string, boolean> = {}
    if (!anyCollapsed) {
      for (const k of allCollapsibleKeys) next[k] = true
    }
    setCollapsedKeys(next)
    saveJsonStorage(STORAGE_COLLAPSED, next)
  }

  const folderOptions = useMemo<PopoverSelectOption[]>(() => {
    const all = Array.from(new Set([...folders, '미분류'])).sort((a, b) => a.localeCompare(b, 'ko'))
    return all.map((fp) => ({ value: fp, label: fp }))
  }, [folders])

  const totalCount = documents.length + notes.length
  const selectedCount = selectedDocIds.length + selectedNoteIds.length
  const allChecked = totalCount > 0 && selectedCount === totalCount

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
    if (
      !window.confirm(
        `"${path}" 폴더를 삭제할까요?\n(내부 PDF는 삭제되지 않고 상위 폴더/미분류로 이동됩니다.)`,
      )
    ) {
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

  const handleDeleteTag = async (tag: string, e: React.MouseEvent) => {
    e.stopPropagation()
    if (!window.confirm(`"#${tag}" 태그를 삭제할까요?`)) return
    setFilterTags((prev) => prev.filter((t) => t !== tag))
    await api.deleteTag(tag)
    await Promise.all([refreshDocuments(), refreshTaxonomy()])
  }

  const addPdfFiles = (incoming: FileList | File[]) => {
    const pdfs = Array.from(incoming).filter(isPdfFile)
    if (pdfs.length === 0) return 0
    setUploadFiles((prev) => {
      const seen = new Set(prev.map((f) => `${f.name}:${f.size}`))
      const next = [...prev]
      for (const f of pdfs) {
        const key = `${f.name}:${f.size}`
        if (!seen.has(key)) {
          seen.add(key)
          next.push(f)
        }
      }
      return next
    })
    return pdfs.length
  }

  const processUploadQueue = async () => {
    if (queueRunningRef.current) return
    queueRunningRef.current = true
    const failures: string[] = []
    let successCount = 0
    let lastUploaded: DocumentItem | null = null
    let lastFolder = ''

    try {
      while (pendingJobsRef.current.length > 0) {
        const job = pendingJobsRef.current.shift()!
        queueCompletedRef.current += 1
        lastFolder = job.folder
        setUploadQueue({
          active: true,
          current: queueCompletedRef.current,
          total: queueTotalRef.current,
          filename: job.file.name,
          folder: job.folder,
        })
        try {
          const doc = await api.uploadDocument({
            file: job.file,
            title: job.title?.trim() || undefined,
            subject: inferSubject(job.folder, job.tags),
            folder_path: job.folder,
            tags: job.tags,
            parse_mode: 'auto',
            run_sync: true,
          })
          lastUploaded = doc
          successCount += 1
          // Refresh library right after each file finishes so it appears immediately!
          await Promise.all([refreshDocuments(), refreshTaxonomy()])
        } catch (err) {
          failures.push(`${job.file.name}: ${err instanceof Error ? err.message : '실패'}`)
        }
      }

      if (failures.length > 0) {
        showToast({
          message: `업로드 일부 실패 (${successCount}/${queueTotalRef.current}): ${failures[0]}`,
        })
      } else if (lastUploaded) {
        const docRef = lastUploaded
        if (!useWorkspaceStore.getState().leftPane) {
          openReferencePdfInLeft(docRef.doc_id, docRef.title, 1)
        }
        const routeSummary =
          docRef.ocr_pages > 0
            ? `디지털 ${docRef.digital_pages}p · OCR ${docRef.ocr_pages}p`
            : `디지털 ${docRef.page_count}p`
        showToast({
          message:
            successCount > 1
              ? `PDF ${successCount}개 업로드 완료`
              : `「${docRef.title}」 (${lastFolder} · ${routeSummary}) 완료`,
          actionLabel: '문서 열기',
          onAction: () => openReferencePdfInLeft(docRef.doc_id, docRef.title, 1),
        })
      }
    } finally {
      queueRunningRef.current = false
      queueCompletedRef.current = 0
      queueTotalRef.current = 0
      setUploadQueue(null)
    }
  }

  const enqueueUploads = (
    filesToUpload: File[],
    targetFolderRaw: string,
    tagsToApply: string[],
    singleTitle?: string,
  ) => {
    if (filesToUpload.length === 0) return
    const targetFolder = targetFolderRaw.trim() || folders[0] || '미분류'
    saveJsonStorage(STORAGE_LAST_UPLOAD_FOLDER, targetFolder)

    const wasRunning = queueRunningRef.current
    const jobs: UploadJobItem[] = filesToUpload.map((file) => ({
      file,
      folder: targetFolder,
      tags: tagsToApply,
      title: filesToUpload.length === 1 ? singleTitle : undefined,
    }))
    pendingJobsRef.current.push(...jobs)
    queueTotalRef.current += jobs.length

    if (wasRunning) {
      setUploadQueue((prev) =>
        prev ? { ...prev, total: queueTotalRef.current } : prev,
      )
      showToast({
        message: `대기열에 ${jobs.length}개 추가됨 (현재 업로드 완료 후 자동 처리)`,
      })
    } else {
      void processUploadQueue()
    }
  }

  const handleUpload = (e: React.FormEvent) => {
    e.preventDefault()
    if (uploadFiles.length === 0) return
    const filesCopy = [...uploadFiles]
    const folderCopy = uploadFolder.trim() || folders[0] || '미분류'
    const tagsCopy = [...uploadTags]
    const titleCopy = uploadTitle
    // Close modal immediately and enqueue non-blocking!
    setShowUpload(false)
    setUploadFiles([])
    setUploadTitle('')
    setUploadTags([])
    setShowModalNewFolder(false)
    setUploadInlineNewFolder('')
    enqueueUploads(filesCopy, folderCopy, tagsCopy, titleCopy)
  }

  const isExternalFileDrag = (e: React.DragEvent): boolean =>
    !draggingItem && Array.from(e.dataTransfer.types || []).includes('Files')

  const handleSidebarExternalDrop = async (e: React.DragEvent) => {
    if (!isExternalFileDrag(e)) return
    e.preventDefault()
    e.stopPropagation()
    setExternalFileDragOver(false)
    setExternalDropFolder(null)

    const pdfs = await extractDroppedPdfs(e.dataTransfer)
    if (pdfs.length === 0) {
      showToast({ message: 'PDF 파일(.pdf)만 자료함에 업로드할 수 있습니다.' })
      return
    }
    addPdfFiles(pdfs)
    if (!uploadFolder) {
      setUploadFolder(folders[0] || '미분류')
    }
    setShowUpload(true)
  }

  const handleFolderExternalDrop = async (targetFolder: string, e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    setExternalFileDragOver(false)
    setExternalDropFolder(null)
    setDropFolderPath(null)

    const pdfs = await extractDroppedPdfs(e.dataTransfer)
    if (pdfs.length === 0) {
      showToast({ message: 'PDF 파일(.pdf)만 폴더에 바로 업로드할 수 있습니다.' })
      return
    }
    // Instant 0-click enqueue straight into the dropped folder (even if another upload is running)!
    enqueueUploads(pdfs, targetFolder, [])
  }

  const triggerFolderQuickUpload = (targetFolder: string, e: React.MouseEvent) => {
    e.stopPropagation()
    folderUploadTargetRef.current = targetFolder
    folderUploadInputRef.current?.click()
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

  const handleDeleteNote = async (noteId: string, title: string, e: React.MouseEvent) => {
    e.stopPropagation()
    if (!window.confirm(`"${title}" 단권화 노트를 삭제할까요?`)) return
    await api.deleteNote(noteId)
    await refreshNotes()
  }

  // Drag-and-drop handler: Move PDF or Study Note into target folder
  const handleDropOnFolder = async (targetFolder: string, e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    setDropFolderPath(null)

    let payload = draggingItem
    if (!payload) {
      const raw = e.dataTransfer.getData(ITEM_DND_MIME)
      if (raw) {
        try {
          payload = JSON.parse(raw) as DragItemPayload
        } catch {
          payload = null
        }
      }
    }
    setDraggingItem(null)
    if (!payload) return

    setMovingItemId(payload.id)
    try {
      if (payload.kind === 'pdf') {
        const doc = documents.find((d) => d.doc_id === payload!.id)
        if (!doc || (doc.folder_path || '미분류') === targetFolder) return
        await api.updateDocumentMeta(doc.doc_id, {
          folder_path: targetFolder,
          tags: doc.tags || [],
          subject: inferSubject(targetFolder, doc.tags || []),
        })
        await Promise.all([refreshDocuments(), refreshTaxonomy()])
      } else {
        const note = notes.find((n) => n.note_id === payload!.id)
        if (!note || (note.folder_path || '단권화') === targetFolder) return
        await api.updateNote(note.note_id, { folder_path: targetFolder })
        await refreshNotes()
      }
    } catch (err) {
      alert(err instanceof Error ? err.message : '폴더 이동 실패')
    } finally {
      setMovingItemId(null)
    }
  }

  const startItemDrag = (payload: DragItemPayload, e: React.DragEvent) => {
    e.stopPropagation()
    setDraggingItem(payload)
    e.dataTransfer.effectAllowed = 'move'
    e.dataTransfer.setData(ITEM_DND_MIME, JSON.stringify(payload))
  }

  const endItemDrag = () => {
    setDraggingItem(null)
    setDropFolderPath(null)
  }

  const renderDocRow = (d: DocumentItem, keyPrefix: string) => {
    const isOpen = leftPane?.kind === 'pdf' && leftPane.docId === d.doc_id
    const isChecked = selectedDocSet.has(d.doc_id)
    const isEditing = editingDocId === d.doc_id
    const pinKey = `pdf:${d.doc_id}`
    const isPinned = pinnedSet.has(pinKey)
    const isMoving = movingItemId === d.doc_id

    return (
      <div key={`${keyPrefix}-${d.doc_id}`} className="space-y-1">
        <div
          draggable
          onDragStart={(e) => startItemDrag({ kind: 'pdf', id: d.doc_id }, e)}
          onDragEnd={endItemDrag}
          onClick={() => openReferencePdfInLeft(d.doc_id, d.title, 1)}
          title={`${d.title} (${d.page_count}p) — 드래그하여 다른 폴더로 이동 가능${d.tags.length ? `\n태그: ${d.tags.map((t) => '#' + t).join(' ')}` : ''}`}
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
          className={`group flex items-center gap-2 rounded-lg border px-2 py-2 hover:bg-white transition cursor-pointer ${
            isMoving || draggingItem?.id === d.doc_id ? 'opacity-50' : ''
          }`}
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
                className="truncate text-[13px] font-medium leading-snug"
              >
                {d.title}
              </span>

              <div className="flex items-center gap-0.5 shrink-0">
                <button
                  type="button"
                  onClick={(e) => togglePin(pinKey, e)}
                  style={isPinned ? { color: 'var(--accent-primary)' } : undefined}
                  className={`rounded p-1 cursor-pointer ${
                    isPinned
                      ? 'opacity-100 hover:opacity-75'
                      : 'touch-reveal text-stone-400 hover:text-stone-700'
                  }`}
                  title={isPinned ? '고정 해제' : '상단에 고정'}
                >
                  <Pin className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={(e) => startEditDoc(d, e)}
                  className="touch-reveal rounded p-1 text-stone-400 hover:text-stone-700 cursor-pointer"
                  title="폴더·태그 편집"
                >
                  <Pencil className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={(e) => handleDeleteDoc(d.doc_id, d.title, e)}
                  className="touch-reveal rounded p-1 text-stone-400 hover:text-rose-600 cursor-pointer"
                  title="삭제"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div className="mt-0.5 flex items-center gap-1.5 overflow-hidden">
              <span style={{ color: 'var(--ink-muted)' }} className="shrink-0 text-[11px]">
                {d.page_count}p
              </span>
              {d.tags.length > 0 && (
                <>
                  <span
                    style={{
                      backgroundColor: 'var(--paper-muted)',
                      color: 'var(--ink-secondary)',
                    }}
                    className="truncate max-w-[92px] rounded px-1.5 py-0 text-[10.5px] font-medium"
                  >
                    #{d.tags[0]}
                  </span>
                  {d.tags.length > 1 && (
                    <span
                      style={{ color: 'var(--ink-muted)' }}
                      className="shrink-0 text-[10.5px] font-semibold"
                    >
                      +{d.tags.length - 1}
                    </span>
                  )}
                </>
              )}
            </div>
          </div>
        </div>

        {/* Compact inline metadata editor */}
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
    const entries = Array.from(node.children.values()).sort((a, b) => {
      if (a.name === '미분류') return 1
      if (b.name === '미분류') return -1
      return a.name.localeCompare(b.name, 'ko')
    })

    return entries.map((child) => {
      const cKey = `folder:${child.fullPath}`
      // Auto-expand when user is actively searching/filtering so matches are immediately visible
      const isCollapsed = isFiltering ? false : !!collapsedKeys[cKey]
      const selCount = child.allDocIds.filter((id) => selectedDocSet.has(id)).length
      const allIn = child.allDocIds.length > 0 && selCount === child.allDocIds.length
      const someIn = selCount > 0 && !allIn
      const isDropTarget = dropFolderPath === child.fullPath && draggingItem !== null
      const isExternalTarget = externalDropFolder === child.fullPath

      return (
        <div key={cKey} style={{ paddingLeft: depth > 0 ? 10 : 0 }} className="space-y-0.5">
          <div
            onClick={() => toggleCollapse(cKey)}
            onDragOver={(e) => {
              if (draggingItem) {
                e.preventDefault()
                e.stopPropagation()
                e.dataTransfer.dropEffect = 'move'
                if (dropFolderPath !== child.fullPath) setDropFolderPath(child.fullPath)
              } else if (isExternalFileDrag(e)) {
                e.preventDefault()
                e.stopPropagation()
                e.dataTransfer.dropEffect = 'copy'
                if (!externalFileDragOver) setExternalFileDragOver(true)
                if (externalDropFolder !== child.fullPath) setExternalDropFolder(child.fullPath)
              }
            }}
            onDragLeave={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                setDropFolderPath((prev) => (prev === child.fullPath ? null : prev))
                setExternalDropFolder((prev) => (prev === child.fullPath ? null : prev))
              }
            }}
            onDrop={(e) => {
              if (draggingItem) {
                handleDropOnFolder(child.fullPath, e)
              } else if (isExternalFileDrag(e)) {
                handleFolderExternalDrop(child.fullPath, e)
              }
            }}
            style={
              isDropTarget || isExternalTarget
                ? {
                    backgroundColor: 'var(--accent-soft)',
                    borderColor: 'var(--accent-primary)',
                  }
                : { borderColor: 'transparent' }
            }
            className={`group flex items-center gap-1.5 rounded-lg border px-1.5 py-1.5 transition cursor-pointer ${
              isDropTarget || isExternalTarget ? 'border-dashed' : 'hover:bg-black/5'
            }`}
          >
            {isCollapsed ? (
              <ChevronRight className="h-4 w-4 shrink-0 opacity-55" />
            ) : (
              <ChevronDown className="h-4 w-4 shrink-0 opacity-55" />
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
              <Folder className="h-4 w-4 shrink-0" style={{ color: 'var(--cite-ink)' }} />
            ) : (
              <FolderOpen className="h-4 w-4 shrink-0" style={{ color: 'var(--cite-ink)' }} />
            )}
            <span
              style={{ color: 'var(--ink-primary)' }}
              className="truncate text-[12.5px] font-semibold flex-1"
            >
              {child.name}
            </span>
            {isExternalTarget ? (
              <span
                style={{
                  backgroundColor: 'var(--accent-primary)',
                  color: '#ffffff',
                }}
                className="rounded-full px-2 py-0.5 text-[10px] font-bold shrink-0"
              >
                + 바로 업로드
              </span>
            ) : isDropTarget ? (
              <span
                style={{ color: 'var(--accent-primary)' }}
                className="text-[10.5px] font-bold shrink-0"
              >
                이동
              </span>
            ) : (
              <span style={{ color: 'var(--ink-muted)' }} className="text-[11px] shrink-0">
                {child.allDocIds.length}
              </span>
            )}
            {!isDropTarget && !isExternalTarget && (
              <div className="flex items-center gap-0.5 shrink-0">
                <button
                  type="button"
                  onClick={(e) => triggerFolderQuickUpload(child.fullPath, e)}
                  className="touch-reveal rounded p-1 text-stone-400 hover:text-blue-700 cursor-pointer"
                  title={`"${child.name}" 폴더에 PDF 바로 추가`}
                >
                  <Upload className="h-3.5 w-3.5" />
                </button>
                {child.fullPath !== '미분류' && (
                  <button
                    type="button"
                    onClick={(e) => handleDeleteFolder(child.fullPath, e)}
                    className="touch-reveal rounded p-1 text-stone-400 hover:text-rose-600 cursor-pointer"
                    title="폴더 삭제"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            )}
          </div>

          {!isCollapsed && (
            <div className="pl-3 space-y-0.5">
              {renderFolderNode(child, depth + 1)}
              {child.docs.map((doc) => renderDocRow(doc, cKey))}
              {child.docs.length === 0 && child.children.size === 0 && (
                <p style={{ color: 'var(--ink-muted)' }} className="px-2 py-1 text-[10px]">
                  비어 있음 (여기로 드래그 가능)
                </p>
              )}
            </div>
          )}
        </div>
      )
    })
  }

  const showPdfsSection = viewFilter !== 'notes'
  const showNotesSection = viewFilter !== 'pdfs'

  return (
    <aside
      onDragOver={(e) => {
        if (!isExternalFileDrag(e)) return
        e.preventDefault()
        e.dataTransfer.dropEffect = 'copy'
        if (!externalFileDragOver) setExternalFileDragOver(true)
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
          setExternalFileDragOver(false)
          setExternalDropFolder(null)
        }
      }}
      onDrop={handleSidebarExternalDrop}
      style={{
        backgroundColor: 'var(--paper-muted)',
        borderColor: externalFileDragOver ? 'var(--accent-primary)' : 'var(--border-hairline)',
      }}
      className={`relative flex h-full min-w-0 flex-col text-xs select-none transition-colors ${
        externalFileDragOver ? 'ring-2 ring-inset ring-blue-500/40' : ''
      }`}
    >
      {/* Hidden native file picker for 1-click per-folder quick PDF upload */}
      <input
        ref={folderUploadInputRef}
        type="file"
        accept=".pdf"
        multiple
        className="hidden"
        onChange={(e) => {
          const picked = e.target.files ? Array.from(e.target.files).filter(isPdfFile) : []
          e.target.value = ''
          if (picked.length > 0) {
            enqueueUploads(picked, folderUploadTargetRef.current, [])
          }
        }}
      />
      {/* 1. Top Global Checkbox Counter & Drag Handle */}
      <div
        style={{
          backgroundColor: 'var(--paper-surface)',
          borderColor: 'var(--border-hairline)',
        }}
        className="flex items-center justify-between gap-1.5 border-b px-2.5 py-2 shrink-0"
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

      {/* 2. Pinned Search · Tag Filter · Sort · Collapse-All · View Filter Strip */}
      <div
        style={{
          backgroundColor: 'var(--paper-bg)',
          borderColor: 'var(--border-hairline)',
        }}
        className="border-b px-2.5 py-2 space-y-1.5 shrink-0"
      >
        <div className="flex items-center gap-1">
          {/* Instant Search Input */}
          <div
            style={{
              backgroundColor: 'var(--paper-surface)',
              borderColor: 'var(--border-hairline)',
            }}
            className="flex flex-1 min-w-0 items-center gap-1 rounded-lg border px-2 py-1 focus-within:border-blue-500/50"
          >
            <Search className="h-3.5 w-3.5 shrink-0 opacity-50" />
            <input
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="제목 · 폴더 · #태그"
              style={{ color: 'var(--ink-primary)' }}
              className="min-w-0 flex-1 bg-transparent py-0.5 text-[12.5px] focus:outline-none"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery('')}
                className="text-stone-400 hover:text-stone-700 cursor-pointer"
                title="검색 지우기"
              >
                <X className="h-3 w-3" />
              </button>
            )}
          </div>

          {/* Tag Filter Popover (replaces duplicate Tag Tree!) */}
          <div ref={tagMenuRef} className="relative shrink-0">
            <button
              type="button"
              onClick={() => {
                setTagFilterOpen((v) => !v)
                setSortMenuOpen(false)
              }}
              style={
                filterTags.length > 0
                  ? {
                      backgroundColor: 'var(--accent-soft)',
                      borderColor: 'var(--accent-border)',
                      color: 'var(--accent-primary)',
                    }
                  : {
                      backgroundColor: 'var(--paper-surface)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-secondary)',
                    }
              }
              className="inline-flex items-center gap-0.5 rounded-lg border px-1.5 py-1 text-[11px] font-semibold hover:border-stone-400 cursor-pointer"
              title="태그로 필터링 / 태그 관리"
            >
              <Hash className="h-3 w-3" />
              {filterTags.length > 0 && <span className="text-[10px]">{filterTags.length}</span>}
            </button>

            {tagFilterOpen && (
              <div
                style={{
                  backgroundColor: 'var(--paper-surface)',
                  borderColor: 'var(--border-strong)',
                  boxShadow: 'var(--shadow-float)',
                }}
                className="absolute right-0 top-full z-40 mt-1 w-48 rounded-xl border p-2 space-y-1.5"
              >
                <div className="flex items-center justify-between px-1">
                  <span style={{ color: 'var(--ink-muted)' }} className="text-[10px] font-bold">
                    태그 필터
                  </span>
                  {filterTags.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setFilterTags([])}
                      style={{ color: 'var(--accent-primary)' }}
                      className="text-[10px] font-semibold hover:underline cursor-pointer"
                    >
                      초기화
                    </button>
                  )}
                </div>

                <div className="max-h-40 overflow-y-auto space-y-0.5">
                  {tags.length === 0 ? (
                    <p style={{ color: 'var(--ink-muted)' }} className="px-1 py-2 text-[10px] text-center">
                      등록된 태그 없음
                    </p>
                  ) : (
                    tags.map((t) => {
                      const active = filterTags.includes(t)
                      return (
                        <div
                          key={t}
                          onClick={() => toggleFilterTag(t)}
                          style={
                            active
                              ? { backgroundColor: 'var(--accent-soft)', color: 'var(--accent-primary)' }
                              : { color: 'var(--ink-primary)' }
                          }
                          className="group flex items-center justify-between rounded-md px-2 py-1 text-[11px] hover:bg-black/5 cursor-pointer"
                        >
                          <span className="inline-flex items-center gap-1.5 truncate">
                            <Check className={`h-3 w-3 shrink-0 ${active ? 'opacity-100' : 'opacity-0'}`} />
                            <span className="truncate">#{t}</span>
                          </span>
                          <button
                            type="button"
                            onClick={(e) => handleDeleteTag(t, e)}
                            className="opacity-0 group-hover:opacity-100 rounded p-0.5 text-stone-400 hover:text-rose-600 cursor-pointer"
                            title="태그 삭제"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        </div>
                      )
                    })
                  )}
                </div>

                <form
                  onSubmit={async (e) => {
                    e.preventDefault()
                    if (!newTagInput.trim()) return
                    await handleCreateTag(newTagInput)
                    setNewTagInput('')
                  }}
                  style={{ borderColor: 'var(--border-hairline)' }}
                  className="flex items-center gap-1 border-t pt-1.5"
                >
                  <input
                    value={newTagInput}
                    onChange={(e) => setNewTagInput(e.target.value)}
                    placeholder="새 태그 추가"
                    className="min-w-0 flex-1 rounded border border-stone-200 px-1.5 py-0.5 text-[10.5px] focus:outline-none"
                  />
                  <button
                    type="submit"
                    style={{ backgroundColor: 'var(--accent-primary)', color: '#fff' }}
                    className="rounded px-1.5 py-0.5 text-[10px] font-semibold cursor-pointer"
                  >
                    추가
                  </button>
                </form>
              </div>
            )}
          </div>

          {/* Sort Mode Popover */}
          <div ref={sortMenuRef} className="relative shrink-0">
            <button
              type="button"
              onClick={() => {
                setSortMenuOpen((v) => !v)
                setTagFilterOpen(false)
              }}
              style={
                sortMode !== 'name_asc'
                  ? {
                      backgroundColor: 'var(--accent-soft)',
                      borderColor: 'var(--accent-border)',
                      color: 'var(--accent-primary)',
                    }
                  : {
                      backgroundColor: 'var(--paper-surface)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-secondary)',
                    }
              }
              className="rounded-lg border p-1 hover:border-stone-400 cursor-pointer"
              title={`정렬: ${SORT_OPTIONS.find((o) => o.value === sortMode)?.label}`}
            >
              <ArrowUpDown className="h-3.5 w-3.5" />
            </button>

            {sortMenuOpen && (
              <div
                style={{
                  backgroundColor: 'var(--paper-surface)',
                  borderColor: 'var(--border-strong)',
                  boxShadow: 'var(--shadow-float)',
                }}
                className="absolute right-0 top-full z-40 mt-1 w-40 rounded-xl border p-1 space-y-0.5"
              >
                {SORT_OPTIONS.map((opt) => {
                  const active = sortMode === opt.value
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => handleSortChange(opt.value)}
                      style={
                        active
                          ? { backgroundColor: 'var(--accent-soft)', color: 'var(--accent-primary)' }
                          : { color: 'var(--ink-primary)' }
                      }
                      className="flex w-full items-center justify-between rounded-lg px-2 py-1.5 text-left text-[11px] font-medium hover:bg-black/5 cursor-pointer"
                    >
                      <span>{opt.label}</span>
                      {active && <Check className="h-3 w-3 shrink-0" />}
                    </button>
                  )
                })}
              </div>
            )}
          </div>

          {/* Expand / Collapse All Folders */}
          <button
            type="button"
            onClick={handleToggleAllFolders}
            style={{
              backgroundColor: 'var(--paper-surface)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-secondary)',
            }}
            className="rounded-lg border p-1 hover:border-stone-400 cursor-pointer shrink-0"
            title={anyCollapsed ? '폴더 모두 펼치기' : '폴더 모두 접기'}
          >
            {anyCollapsed ? (
              <ChevronsUpDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronsDownUp className="h-3.5 w-3.5" />
            )}
          </button>
        </div>

        {/* 4-Way Mini Filter Strip: 전체 · 참고자료 · 단권화 · 선택됨 */}
        <div
          style={{
            backgroundColor: 'var(--paper-hover)',
            borderColor: 'var(--border-hairline)',
          }}
          className="grid grid-cols-4 rounded-lg border p-0.5 text-[11.5px] font-semibold"
        >
          {(
            [
              { id: 'all', label: '전체' },
              { id: 'pdfs', label: '참고자료' },
              { id: 'notes', label: '단권화' },
              { id: 'selected', label: '선택됨' },
            ] as Array<{ id: ViewFilter; label: string }>
          ).map((tab) => {
            const active = viewFilter === tab.id
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setViewFilter(tab.id)}
                style={
                  active
                    ? { backgroundColor: 'var(--paper-surface)', color: 'var(--ink-primary)' }
                    : { color: 'var(--ink-muted)' }
                }
                className={`rounded-md py-1.5 transition cursor-pointer whitespace-nowrap ${
                  active ? 'shadow-2xs' : ''
                }`}
              >
                {tab.label}
              </button>
            )
          })}
        </div>

        {/* Active Tag Filter Chips */}
        {filterTags.length > 0 && (
          <div className="flex flex-wrap items-center gap-1 pt-0.5">
            {filterTags.map((t) => (
              <span
                key={t}
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent-primary)',
                  borderColor: 'var(--accent-border)',
                }}
                className="inline-flex items-center gap-0.5 rounded-full border px-2 py-0.5 text-[10px] font-semibold"
              >
                #{t}
                <button
                  type="button"
                  onClick={() => toggleFilterTag(t)}
                  className="hover:opacity-70 cursor-pointer"
                >
                  <X className="h-2.5 w-2.5" />
                </button>
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Non-blocking Smart Drop Guidance Banner (visible while dragging external PDFs over sidebar) */}
      {externalFileDragOver && (
        <div
          style={{
            backgroundColor: 'var(--accent-soft)',
            borderColor: 'var(--accent-primary)',
            color: 'var(--accent-primary)',
          }}
          className="mx-2.5 mt-2 flex items-center gap-2 rounded-xl border border-dashed px-3 py-2 text-[11.5px] font-semibold shrink-0"
        >
          <Upload className="h-4 w-4 shrink-0" />
          <span className="leading-snug">
            {externalDropFolder
              ? `「${externalDropFolder}」 폴더에 놓으면 즉시 업로드됩니다`
              : '여기에 놓으면 업로드 창이 열림 · 폴더 위에 놓으면 즉시 업로드!'}
          </span>
        </div>
      )}

      {/* Scrollable Library Body */}
      <div className="flex-1 overflow-y-auto overflow-x-hidden p-3 space-y-4">
        {/* 3. Pinned Quick-Access Section (Only rendered when user pinned 1+ items) */}
        {pinnedItems.length > 0 && !isFiltering && (
          <section className="space-y-1">
            <div className="flex items-center justify-between px-0.5">
              <span
                style={{ color: 'var(--ink-secondary)' }}
                className="inline-flex items-center gap-1 text-[11.5px] font-bold tracking-wide"
              >
                <Pin className="h-3.5 w-3.5" style={{ color: 'var(--accent-primary)' }} />
                고정됨 ({pinnedItems.length})
              </span>
            </div>

            <div className="space-y-0.5">
              {pinnedItems.map((item) => {
                if (item.kind === 'pdf') {
                  const d = item.doc
                  const isOpen = leftPane?.kind === 'pdf' && leftPane.docId === d.doc_id
                  const isChecked = selectedDocSet.has(d.doc_id)
                  return (
                    <div
                      key={`pin-${item.key}`}
                      onClick={() => openReferencePdfInLeft(d.doc_id, d.title, 1)}
                      style={
                        isOpen
                          ? {
                              backgroundColor: 'var(--paper-surface)',
                              borderColor: 'var(--accent-border)',
                              boxShadow: 'var(--shadow-card)',
                            }
                          : {
                              backgroundColor: 'rgba(255,255,255,0.72)',
                              borderColor: 'transparent',
                            }
                      }
                      className="group flex items-center gap-2 rounded-lg border px-2 py-2 hover:bg-white transition cursor-pointer"
                    >
                      <CheckBox
                        checked={isChecked}
                        onChange={() => toggleDocSelection(d.doc_id)}
                        ariaLabel={`${d.title} 검색 포함`}
                      />
                      <FileText className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--cite-ink)' }} />
                      <span
                        style={{ color: 'var(--ink-primary)' }}
                        className="truncate text-[12.5px] font-medium flex-1"
                      >
                        {d.title}
                      </span>
                      <button
                        type="button"
                        onClick={(e) => togglePin(item.key, e)}
                        className="touch-reveal rounded p-1 text-stone-400 hover:text-stone-700 cursor-pointer shrink-0"
                        title="고정 해제"
                      >
                        <PinOff className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  )
                }

                const n = item.note
                const isOpen = leftPane?.kind === 'note' && leftPane.noteId === n.note_id
                const isChecked = selectedNoteSet.has(n.note_id)
                return (
                  <div
                    key={`pin-${item.key}`}
                    onClick={() => openNoteInLeft(n.note_id)}
                    style={
                      isOpen
                        ? {
                            backgroundColor: 'var(--paper-surface)',
                            borderColor: 'var(--accent-border)',
                            boxShadow: 'var(--shadow-card)',
                          }
                        : {
                            backgroundColor: 'rgba(255,255,255,0.72)',
                            borderColor: 'transparent',
                          }
                    }
                    className="group flex items-center gap-2 rounded-lg border px-2 py-2 hover:bg-white transition cursor-pointer"
                  >
                    <CheckBox
                      checked={isChecked}
                      onChange={() => toggleNoteSelection(n.note_id)}
                      ariaLabel={`${n.title} 검색 포함`}
                    />
                    <BookOpen className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--accent-primary)' }} />
                    <span
                      style={{ color: 'var(--ink-primary)' }}
                      className="truncate text-[12.5px] font-medium flex-1"
                    >
                      {n.title}
                    </span>
                    <button
                      type="button"
                      onClick={(e) => togglePin(item.key, e)}
                      className="touch-reveal rounded p-1 text-stone-400 hover:text-stone-700 cursor-pointer shrink-0"
                      title="고정 해제"
                    >
                      <PinOff className="h-3.5 w-3.5" />
                    </button>
                  </div>
                )
              })}
            </div>
          </section>
        )}

        {/* 4. Reference PDFs Section (Single Unified Folder Tree — Drag-to-Folder Enabled) */}
        {showPdfsSection && (
          <section
            style={
              pinnedItems.length > 0 && !isFiltering
                ? { borderColor: 'var(--border-hairline)' }
                : undefined
            }
            className={pinnedItems.length > 0 && !isFiltering ? 'border-t pt-3' : ''}
          >
            <div className="mb-2 flex items-center justify-between gap-1 px-0.5">
              <span
                style={{ color: 'var(--ink-secondary)' }}
                className="inline-flex items-center gap-1.5 text-[12px] font-bold tracking-wide whitespace-nowrap"
              >
                <FileText className="h-4 w-4" style={{ color: 'var(--cite-ink)' }} />
                참고자료 ({filteredSortedDocs.length}
                {isFiltering ? `/${documents.length}` : ''})
              </span>

              <div className="flex items-center gap-1 shrink-0">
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

                <button
                  type="button"
                  onClick={() => {
                    setAddingFolder(false)
                    if (!uploadFolder) setUploadFolder(folders[0] || '미분류')
                    setShowUpload(true)
                  }}
                  style={{
                    backgroundColor: 'var(--accent-primary)',
                    color: '#ffffff',
                  }}
                  className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-semibold transition hover:opacity-90 cursor-pointer whitespace-nowrap"
                  title="PDF 업로드 (또는 사이드바/폴더로 바로 드래그)"
                >
                  <Upload className="h-3 w-3" />
                  업로드
                </button>
              </div>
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

            {/* Single Clean Nested Folder Tree */}
            <div className="space-y-1">
              {folderTree.children.size > 0 ? (
                renderFolderNode(folderTree, 0)
              ) : (
                <div
                  onClick={() => {
                    if (!uploadFolder) setUploadFolder(folders[0] || '미분류')
                    setShowUpload(true)
                  }}
                  style={{ color: 'var(--ink-muted)', borderColor: 'var(--border-strong)' }}
                  className="rounded-xl border border-dashed px-3 py-5 text-center text-[11.5px] space-y-1 hover:bg-white/60 transition cursor-pointer"
                >
                  <Upload className="mx-auto h-4 w-4 opacity-60" />
                  <p className="font-medium">
                    {isFiltering
                      ? '조건에 맞는 참고자료가 없습니다'
                      : '여기에 PDF를 드래그하거나 클릭해 업로드'}
                  </p>
                </div>
              )}
            </div>
          </section>
        )}

        {/* 5. Study Notes Section (Drag-to-Folder + Pin + Sort + Filter) */}
        {showNotesSection && (
          <section
            style={showPdfsSection ? { borderColor: 'var(--border-hairline)' } : undefined}
            className={showPdfsSection ? 'border-t pt-3.5' : ''}
          >
            <div className="mb-2 flex items-center justify-between px-0.5">
              <span
                style={{ color: 'var(--ink-secondary)' }}
                className="inline-flex items-center gap-1.5 text-[12px] font-bold tracking-wide"
              >
                <BookOpen className="h-4 w-4" style={{ color: 'var(--accent-primary)' }} />
                단권화 노트 ({filteredSortedNotes.length}
                {isFiltering ? `/${notes.length}` : ''})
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
                {isFiltering
                  ? '조건에 맞는 단권화 노트가 없습니다'
                  : '채팅에서 [단권화에 담기]를 누르면 노트가 생성됩니다'}
              </p>
            ) : (
              <div className="space-y-1">
                {notesByFolder.map(([folder, items]) => {
                  const nKey = `notefolder:${folder}`
                  const isCollapsed = isFiltering ? false : !!collapsedKeys[nKey]
                  const ids = items.map((n) => n.note_id)
                  const selCount = ids.filter((id) => selectedNoteSet.has(id)).length
                  const allIn = ids.length > 0 && selCount === ids.length
                  const someIn = selCount > 0 && !allIn
                  const isDropTarget =
                    dropFolderPath === `note:${folder}` && draggingItem?.kind === 'note'

                  return (
                    <div key={nKey} className="space-y-0.5">
                      <div
                        onClick={() => toggleCollapse(nKey)}
                        onDragOver={(e) => {
                          if (draggingItem?.kind !== 'note') return
                          e.preventDefault()
                          e.stopPropagation()
                          e.dataTransfer.dropEffect = 'move'
                          if (dropFolderPath !== `note:${folder}`) {
                            setDropFolderPath(`note:${folder}`)
                          }
                        }}
                        onDragLeave={(e) => {
                          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                            setDropFolderPath((prev) => (prev === `note:${folder}` ? null : prev))
                          }
                        }}
                        onDrop={(e) => handleDropOnFolder(folder, e)}
                        style={
                          isDropTarget
                            ? {
                                backgroundColor: 'var(--accent-soft)',
                                borderColor: 'var(--accent-primary)',
                              }
                            : { borderColor: 'transparent' }
                        }
                        className={`flex items-center gap-1.5 rounded-lg border px-1.5 py-1.5 cursor-pointer ${
                          isDropTarget ? 'border-dashed' : 'hover:bg-black/5'
                        }`}
                      >
                        {isCollapsed ? (
                          <ChevronRight className="h-4 w-4 shrink-0 opacity-55" />
                        ) : (
                          <ChevronDown className="h-4 w-4 shrink-0 opacity-55" />
                        )}
                        <CheckBox
                          checked={allIn}
                          indeterminate={someIn}
                          onChange={() => toggleNoteGroupSelection(ids)}
                          ariaLabel={`${folder} 노트 전체 선택`}
                        />
                        <FolderOpen
                          className="h-4 w-4 shrink-0"
                          style={{ color: 'var(--accent-primary)' }}
                        />
                        <span
                          style={{ color: 'var(--ink-primary)' }}
                          className="truncate text-[12.5px] font-semibold flex-1"
                        >
                          {folder}
                        </span>
                        <span style={{ color: 'var(--ink-muted)' }} className="text-[11px]">
                          {ids.length}
                        </span>
                      </div>

                      {!isCollapsed && (
                        <div className="pl-3 space-y-0.5">
                          {items.map((n) => {
                            const isOpen = leftPane?.kind === 'note' && leftPane.noteId === n.note_id
                            const isChecked = selectedNoteSet.has(n.note_id)
                            const pinKey = `note:${n.note_id}`
                            const isPinned = pinnedSet.has(pinKey)

                            return (
                              <div
                                key={n.note_id}
                                draggable
                                onDragStart={(e) => startItemDrag({ kind: 'note', id: n.note_id }, e)}
                                onDragEnd={endItemDrag}
                                onClick={() => openNoteInLeft(n.note_id)}
                                title={`${n.title} — 드래그하여 다른 폴더로 이동 가능`}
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
                                className="group flex items-center gap-2 rounded-lg border px-2 py-2 hover:bg-white/75 transition cursor-pointer"
                              >
                                <CheckBox
                                  checked={isChecked}
                                  onChange={() => toggleNoteSelection(n.note_id)}
                                  ariaLabel={`${n.title} 검색 포함`}
                                />
                                <span className="truncate text-[13px] font-medium flex-1">
                                  {n.title}
                                </span>
                                <div className="flex items-center gap-0.5 shrink-0">
                                  <button
                                    type="button"
                                    onClick={(e) => togglePin(pinKey, e)}
                                    style={isPinned ? { color: 'var(--accent-primary)' } : undefined}
                                    className={`rounded p-1 cursor-pointer ${
                                      isPinned
                                        ? 'opacity-100 hover:opacity-75'
                                        : 'touch-reveal text-stone-400 hover:text-stone-700'
                                    }`}
                                    title={isPinned ? '고정 해제' : '상단에 고정'}
                                  >
                                    <Pin className="h-3.5 w-3.5" />
                                  </button>
                                  <button
                                    type="button"
                                    onClick={(e) => handleDeleteNote(n.note_id, n.title, e)}
                                    className="touch-reveal rounded p-1 text-stone-400 hover:text-rose-600 cursor-pointer"
                                    title="단권화 삭제"
                                  >
                                    <Trash2 className="h-3.5 w-3.5" />
                                  </button>
                                </div>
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
        )}
      </div>

      {/* Non-Blocking Live Upload Progress Footer */}
      {uploadQueue?.active && (
        <div
          style={{
            backgroundColor: 'var(--paper-surface)',
            borderColor: 'var(--accent-border)',
          }}
          className="border-t px-3 py-2.5 space-y-1.5 shrink-0"
        >
          <div className="flex items-center justify-between gap-2 text-[11.5px] font-semibold">
            <span
              style={{ color: 'var(--accent-primary)' }}
              className="inline-flex items-center gap-1.5 min-w-0"
            >
              <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" />
              <span className="truncate">
                업로드·인덱싱 중 ({uploadQueue.current}/{uploadQueue.total})
              </span>
            </span>
            <span
              style={{
                backgroundColor: 'var(--accent-soft)',
                color: 'var(--accent-primary)',
              }}
              className="rounded px-1.5 py-0 text-[10px] font-bold shrink-0 max-w-[100px] truncate"
            >
              {uploadQueue.folder}
            </span>
          </div>
          <div
            style={{ color: 'var(--ink-secondary)' }}
            className="truncate text-[11px]"
            title={uploadQueue.filename}
          >
            {uploadQueue.filename}
          </div>
          <div
            style={{ backgroundColor: 'var(--paper-muted)' }}
            className="h-1.5 w-full overflow-hidden rounded-full"
          >
            <div
              style={{
                backgroundColor: 'var(--accent-primary)',
                width: `${Math.max(12, Math.round((uploadQueue.current / uploadQueue.total) * 100))}%`,
              }}
              className="h-full rounded-full transition-all duration-300"
            />
          </div>
        </div>
      )}

      {/* Spacious Centered PDF Upload Modal via Portal (Auto-opens on Sidebar Drop or [업로드] click) */}
      {showUpload &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/35 p-4 backdrop-blur-[2px]"
            onClick={() => setShowUpload(false)}
            onDragOver={(e) => {
              if (isExternalFileDrag(e)) {
                e.preventDefault()
                setFileDropActive(true)
              }
            }}
            onDrop={async (e) => {
              if (!isExternalFileDrag(e)) return
              e.preventDefault()
              e.stopPropagation()
              setFileDropActive(false)
              const pdfs = await extractDroppedPdfs(e.dataTransfer)
              addPdfFiles(pdfs)
            }}
          >
            <form
              onSubmit={handleUpload}
              onClick={(e) => e.stopPropagation()}
              style={{
                backgroundColor: 'var(--paper-surface)',
                borderColor: 'var(--border-strong)',
                boxShadow: 'var(--shadow-float)',
              }}
              className="w-full max-w-md rounded-2xl border p-5 space-y-4 text-xs"
            >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <div
                  style={{
                    backgroundColor: 'var(--accent-soft)',
                    color: 'var(--accent-primary)',
                  }}
                  className="flex h-8 w-8 items-center justify-center rounded-xl"
                >
                  <Upload className="h-4 w-4" />
                </div>
                <div>
                  <h2
                    style={{ color: 'var(--ink-primary)' }}
                    className="text-[14px] font-bold leading-tight"
                  >
                    PDF 참고자료 업로드
                  </h2>
                  <p style={{ color: 'var(--ink-muted)' }} className="text-[11px] mt-0.5">
                    여러 PDF나 폴더를 한 번에 끌어다 놓을 수 있습니다
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setShowUpload(false)}
                style={{ color: 'var(--ink-secondary)' }}
                className="rounded-lg p-1.5 hover:bg-black/5 cursor-pointer"
                title="닫기 (Esc)"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Spacious Dropzone */}
            <div
              onDragOver={(e) => {
                if (e.dataTransfer.types.includes('Files')) {
                  e.preventDefault()
                  setFileDropActive(true)
                }
              }}
              onDragLeave={() => setFileDropActive(false)}
              onDrop={async (e) => {
                e.preventDefault()
                e.stopPropagation()
                setFileDropActive(false)
                const pdfs = await extractDroppedPdfs(e.dataTransfer)
                addPdfFiles(pdfs)
              }}
              style={
                fileDropActive
                  ? {
                      backgroundColor: 'var(--accent-soft)',
                      borderColor: 'var(--accent-primary)',
                    }
                  : {
                      backgroundColor: 'var(--paper-bg)',
                      borderColor: 'var(--border-strong)',
                    }
              }
              className="rounded-xl border-2 border-dashed p-4 text-center space-y-2.5 transition"
            >
              <label className="block cursor-pointer space-y-1">
                <Upload
                  className="mx-auto h-5 w-5"
                  style={{ color: 'var(--accent-primary)' }}
                />
                <span
                  style={{ color: 'var(--ink-primary)' }}
                  className="block text-[12.5px] font-semibold"
                >
                  PDF 파일을 여기에 놓거나 클릭해서 선택
                </span>
                <span style={{ color: 'var(--ink-muted)' }} className="block text-[11px]">
                  팁: 특정 폴더 위에 바로 드래그하면 이 창 없이 즉시 업로드됩니다
                </span>
                <input
                  type="file"
                  accept=".pdf"
                  multiple
                  onChange={(e) => {
                    if (e.target.files?.length) addPdfFiles(e.target.files)
                    e.target.value = ''
                  }}
                  className="sr-only"
                />
              </label>

              {uploadFiles.length > 0 && (
                <div className="max-h-36 overflow-y-auto space-y-1 text-left pt-1">
                  {uploadFiles.map((f, idx) => (
                    <div
                      key={`${f.name}-${f.size}-${idx}`}
                      style={{
                        backgroundColor: 'var(--paper-surface)',
                        borderColor: 'var(--border-hairline)',
                      }}
                      className="flex items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 text-[11.5px]"
                    >
                      <FileText
                        className="h-3.5 w-3.5 shrink-0"
                        style={{ color: 'var(--cite-ink)' }}
                      />
                      <span
                        style={{ color: 'var(--ink-primary)' }}
                        className="truncate flex-1 font-medium"
                      >
                        {f.name}
                      </span>
                      <span style={{ color: 'var(--ink-muted)' }} className="shrink-0 text-[10.5px]">
                        {formatFileSize(f.size)}
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          setUploadFiles((prev) => prev.filter((_, i) => i !== idx))
                        }
                        className="rounded p-0.5 text-stone-400 hover:text-rose-600 cursor-pointer shrink-0"
                        title="목록에서 제거"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {uploadFiles.length <= 1 && (
              <div className="space-y-1">
                <label
                  style={{ color: 'var(--ink-secondary)' }}
                  className="block text-[11px] font-semibold"
                >
                  표시 제목 (선택)
                </label>
                <input
                  value={uploadTitle}
                  onChange={(e) => setUploadTitle(e.target.value)}
                  placeholder="비워두면 PDF 파일명이 그대로 사용됩니다"
                  style={{
                    backgroundColor: 'var(--paper-bg)',
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--ink-primary)',
                  }}
                  className="w-full rounded-lg border px-3 py-2 text-[12px] focus:outline-none focus:border-blue-500/60"
                />
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="space-y-1">
                <div className="flex items-center justify-between">
                  <label
                    style={{ color: 'var(--ink-secondary)' }}
                    className="text-[11px] font-semibold"
                  >
                    저장 폴더
                  </label>
                  <button
                    type="button"
                    onClick={() => setShowModalNewFolder((v) => !v)}
                    style={{ color: 'var(--accent-primary)' }}
                    className="text-[10.5px] font-semibold hover:underline cursor-pointer"
                  >
                    {showModalNewFolder ? '취소' : '+ 새 폴더'}
                  </button>
                </div>
                {showModalNewFolder ? (
                  <div className="flex items-center gap-1">
                    <input
                      value={uploadInlineNewFolder}
                      onChange={(e) => setUploadInlineNewFolder(e.target.value)}
                      placeholder="예: 전공/네트워크"
                      autoFocus
                      style={{
                        backgroundColor: 'var(--paper-bg)',
                        borderColor: 'var(--border-strong)',
                      }}
                      className="min-w-0 flex-1 rounded-lg border px-2 py-1.5 text-[11.5px] focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={async () => {
                        const clean = uploadInlineNewFolder.trim()
                        if (!clean) return
                        await api.createFolder(clean)
                        await refreshTaxonomy()
                        setUploadFolder(clean)
                        setUploadInlineNewFolder('')
                        setShowModalNewFolder(false)
                      }}
                      style={{ backgroundColor: 'var(--accent-primary)', color: '#fff' }}
                      className="shrink-0 rounded-lg px-2 py-1.5 text-[11px] font-semibold cursor-pointer"
                    >
                      생성
                    </button>
                  </div>
                ) : (
                  <PopoverSelect
                    value={uploadFolder || folders[0] || '미분류'}
                    options={folderOptions}
                    onChange={setUploadFolder}
                    placement="top"
                    className="w-full"
                    menuWidthClass="min-w-[190px]"
                  />
                )}
              </div>

              <div className="space-y-1">
                <label
                  style={{ color: 'var(--ink-secondary)' }}
                  className="block text-[11px] font-semibold"
                >
                  태그 (선택)
                </label>
                <TagPickerPopover
                  availableTags={tags}
                  selectedTags={uploadTags}
                  onChange={setUploadTags}
                  onCreateTag={handleCreateTag}
                  placeholder="전공·과목 태그 선택"
                  placement="top"
                />
              </div>
            </div>

            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setShowUpload(false)}
                style={{
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--ink-secondary)',
                }}
                className="rounded-xl border px-3.5 py-2 text-xs font-semibold hover:bg-black/5 cursor-pointer"
              >
                취소
              </button>
              <button
                type="submit"
                disabled={uploadFiles.length === 0}
                style={{
                  backgroundColor: 'var(--accent-primary)',
                  color: '#ffffff',
                }}
                className="inline-flex items-center justify-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold shadow-2xs hover:opacity-92 disabled:opacity-40 cursor-pointer"
              >
                <Upload className="h-3.5 w-3.5" />
                {uploadQueue?.active
                  ? uploadFiles.length > 1
                    ? `${uploadFiles.length}개 대기열에 추가`
                    : '대기열에 추가'
                  : uploadFiles.length > 1
                    ? `${uploadFiles.length}개 PDF 바로 업로드`
                    : '바로 업로드'}
              </button>
            </div>
          </form>
        </div>,
        document.body,
      )}
    </aside>
  )
}
