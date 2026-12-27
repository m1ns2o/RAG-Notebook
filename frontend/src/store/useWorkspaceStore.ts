import { create } from 'zustand'
import type {
  BBox,
  CitationRef,
  CropItem,
  DocumentItem,
  HealthInfo,
  PdfJumpTarget,
  QaMessageItem,
  RagModeType,
  SearchScopeType,
  StudyNote,
  SubjectType,
} from '../types'
import { api } from '../lib/api'

export type WorkspacePaneId = 'library' | 'document' | 'chat' | 'citation'

const DEFAULT_PANE_ORDER: WorkspacePaneId[] = ['library', 'chat', 'citation', 'document']
const PANE_ORDER_STORAGE_KEY = 'rag_notebook_pane_order_v2'
const PREFS_STORAGE_KEY = 'rag_notebook_prefs_v1'

interface SavedChatPrefs {
  chatScope: SearchScopeType
  chatMainModel: string
  chatEnableCrossCheck: boolean
  chatAuditorModel: string
  chatRagMode: RagModeType
}

const FALLBACK_CHAT_PREFS: SavedChatPrefs = {
  chatScope: 'all',
  chatMainModel: 'deepseek/deepseek-v4.1-flash-1214',
  chatEnableCrossCheck: true,
  chatAuditorModel: 'z-ai/glm-5.3-flash',
  chatRagMode: 'auto',
}

function loadSavedChatPrefs(): SavedChatPrefs {
  if (typeof window === 'undefined') return { ...FALLBACK_CHAT_PREFS }
  try {
    const raw = window.localStorage.getItem(PREFS_STORAGE_KEY)
    if (!raw) return { ...FALLBACK_CHAT_PREFS }
    const parsed = JSON.parse(raw) as Partial<SavedChatPrefs>
    const validScopes: SearchScopeType[] = ['all', 'pdf', 'note']
    const validRagModes: RagModeType[] = ['auto', 'standard', 'agentic']
    return {
      chatScope: validScopes.includes(parsed.chatScope as SearchScopeType)
        ? (parsed.chatScope as SearchScopeType)
        : FALLBACK_CHAT_PREFS.chatScope,
      chatMainModel:
        typeof parsed.chatMainModel === 'string' && parsed.chatMainModel.trim()
          ? parsed.chatMainModel.trim()
          : FALLBACK_CHAT_PREFS.chatMainModel,
      chatEnableCrossCheck:
        typeof parsed.chatEnableCrossCheck === 'boolean'
          ? parsed.chatEnableCrossCheck
          : FALLBACK_CHAT_PREFS.chatEnableCrossCheck,
      chatAuditorModel:
        typeof parsed.chatAuditorModel === 'string' && parsed.chatAuditorModel.trim()
          ? parsed.chatAuditorModel.trim()
          : FALLBACK_CHAT_PREFS.chatAuditorModel,
      chatRagMode: validRagModes.includes(parsed.chatRagMode as RagModeType)
        ? (parsed.chatRagMode as RagModeType)
        : FALLBACK_CHAT_PREFS.chatRagMode,
    }
  } catch {
    return { ...FALLBACK_CHAT_PREFS }
  }
}

function saveChatPrefs(prefs: SavedChatPrefs): void {
  if (typeof window === 'undefined') return
  try {
    window.localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(prefs))
  } catch {
    // ignore quota errors
  }
}

const initialChatPrefs = loadSavedChatPrefs()

function loadSavedPaneOrder(): WorkspacePaneId[] {
  if (typeof window === 'undefined') return [...DEFAULT_PANE_ORDER]
  try {
    const raw = window.localStorage.getItem(PANE_ORDER_STORAGE_KEY)
    if (!raw) return [...DEFAULT_PANE_ORDER]
    const parsed = JSON.parse(raw)
    if (
      Array.isArray(parsed) &&
      parsed.length === DEFAULT_PANE_ORDER.length &&
      DEFAULT_PANE_ORDER.every((id) => parsed.includes(id))
    ) {
      return parsed as WorkspacePaneId[]
    }
  } catch {
    // ignore invalid storage
  }
  return [...DEFAULT_PANE_ORDER]
}

function savePaneOrder(order: WorkspacePaneId[]): void {
  if (typeof window === 'undefined') return
  try {
    window.localStorage.setItem(PANE_ORDER_STORAGE_KEY, JSON.stringify(order))
  } catch {
    // ignore quota errors
  }
}

export type LeftOpenPane =
  | { kind: 'note'; noteId: string }
  | { kind: 'pdf'; docId: string; docName: string; page: number; nonce: number }
  | null

export interface PendingNoteCitationInsert {
  docId: string
  docName: string
  page: number
  bbox?: BBox | null
  quote: string
  blockId?: string | null
  nonce: number
}

export interface PendingNoteCropInsert {
  cropId: string
  imageUrl: string
  label: string
  docId: string
  docName: string
  page: number
  bbox?: BBox | null
  blockId?: string | null
  nonce: number
}

export interface PendingNoteSectionAppend {
  heading: string
  markdown: string
  citations: CitationRef[]
  nonce: number
}

export interface WorkspaceToast {
  id: number
  message: string
  actionLabel?: string
  onAction?: () => void
}

export interface UploadQueueStatus {
  active: boolean
  current: number
  total: number
  filename: string
  folder: string
}

interface UploadJobItem {
  file: File
  folder: string
  tags: string[]
  title?: string
}

const _pendingUploadJobs: UploadJobItem[] = []
let _uploadQueueRunning = false
let _uploadQueueCompleted = 0
let _uploadQueueTotal = 0

function inferSubjectFromMeta(folder: string, tags: string[]): SubjectType {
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

interface WorkspaceState {
  health: HealthInfo | null
  documents: DocumentItem[]
  notes: StudyNote[]
  crops: CropItem[]
  folders: string[]
  tags: string[]

  // NotebookLM-style checkbox source selection for Chat RAG scope
  selectedDocIds: string[]
  selectedNoteIds: string[]
  selectionInitialized: boolean

  // Spatial layout state
  libraryOpen: boolean
  leftPane: LeftOpenPane
  activeNoteId: string | null
  chatOpen: boolean
  sourcePdfOpen: boolean
  sourcePdfTarget: PdfJumpTarget | null
  paneOrder: WorkspacePaneId[]

  // Preserved Chat session & model settings (survives tab close/reopen & drag reorder)
  chatSessions: Array<{
    session_id: string
    title: string
    created_at?: string
    updated_at: string
    message_count?: number
  }>
  chatSessionId: string | null
  chatMessages: QaMessageItem[]
  chatInitialized: boolean
  chatScope: SearchScopeType
  chatMainModel: string
  chatEnableCrossCheck: boolean
  chatAuditorModel: string
  chatRagMode: RagModeType

  // Reverse bridge signals
  pendingCitationInsert: PendingNoteCitationInsert | null
  pendingCropInsert: PendingNoteCropInsert | null
  pendingSectionAppend: PendingNoteSectionAppend | null
  noteRefreshNonce: number
  toast: WorkspaceToast | null
  uploadQueue: UploadQueueStatus | null

  // Actions
  refreshAll: () => Promise<void>
  refreshDocuments: () => Promise<void>
  refreshNotes: () => Promise<void>
  refreshCrops: () => Promise<void>
  refreshTaxonomy: () => Promise<void>

  // Checkbox selection actions
  toggleDocSelection: (docId: string) => void
  toggleDocGroupSelection: (docIds: string[]) => void
  toggleNoteSelection: (noteId: string) => void
  toggleNoteGroupSelection: (noteIds: string[]) => void
  selectAllSources: () => void
  clearAllSources: () => void

  setLibraryOpen: (open: boolean) => void
  setChatOpen: (open: boolean) => void
  openNoteInLeft: (noteId: string) => void
  openReferencePdfInLeft: (docId: string, docName: string, page?: number) => void
  closeLeftPane: () => void

  setSourcePdfOpen: (open: boolean) => void
  openSourceCitationPdf: (target: Omit<PdfJumpTarget, 'nonce'>) => void

  reorderPanes: (source: WorkspacePaneId, target: WorkspacePaneId, position: 'before' | 'after') => void
  resetPaneOrder: () => void

  setChatSessions: (
    sessions: Array<{
      session_id: string
      title: string
      created_at?: string
      updated_at: string
      message_count?: number
    }>,
  ) => void
  setChatSessionId: (sessionId: string | null) => void
  setChatMessages: (updater: QaMessageItem[] | ((prev: QaMessageItem[]) => QaMessageItem[])) => void
  setChatInitialized: (v: boolean) => void
  setChatScope: (scope: SearchScopeType) => void
  setChatMainModel: (model: string) => void
  setChatEnableCrossCheck: (enabled: boolean) => void
  setChatAuditorModel: (model: string) => void
  setChatRagMode: (mode: RagModeType) => void

  requestInsertCitationIntoNote: (payload: Omit<PendingNoteCitationInsert, 'nonce'>) => void
  clearPendingCitationInsert: () => void
  requestInsertCropIntoNote: (payload: Omit<PendingNoteCropInsert, 'nonce'>) => void
  clearPendingCropInsert: () => void
  requestAppendSectionToNote: (payload: Omit<PendingNoteSectionAppend, 'nonce'>) => void
  clearPendingSectionAppend: () => void
  bumpNoteRefreshNonce: () => void
  showToast: (payload: Omit<WorkspaceToast, 'id'>) => void
  clearToast: () => void
  enqueuePdfUploads: (params: {
    files: File[]
    folder: string
    tags?: string[]
    singleTitle?: string
  }) => void
}

export const useWorkspaceStore = create<WorkspaceState>((set, get) => ({
  health: null,
  documents: [],
  notes: [],
  crops: [],
  folders: [],
  tags: [],

  selectedDocIds: [],
  selectedNoteIds: [],
  selectionInitialized: false,

  libraryOpen: typeof window !== 'undefined' ? window.innerWidth >= 1024 : true,
  leftPane: null,
  activeNoteId: null,
  chatOpen: true,
  sourcePdfOpen: false,
  sourcePdfTarget: null,
  paneOrder: loadSavedPaneOrder(),

  chatSessions: [],
  chatSessionId: null,
  chatMessages: [],
  chatInitialized: false,
  chatScope: initialChatPrefs.chatScope,
  chatMainModel: initialChatPrefs.chatMainModel,
  chatEnableCrossCheck: initialChatPrefs.chatEnableCrossCheck,
  chatAuditorModel: initialChatPrefs.chatAuditorModel,
  chatRagMode: initialChatPrefs.chatRagMode,

  pendingCitationInsert: null,
  pendingCropInsert: null,
  pendingSectionAppend: null,
  noteRefreshNonce: 0,
  toast: null,
  uploadQueue: null,

  refreshAll: async () => {
    const [health, documents, notes, crops, taxonomy] = await Promise.all([
      api.health().catch(() => null),
      api.listDocuments().catch(() => []),
      api.listNotes().catch(() => []),
      api.listCrops().catch(() => []),
      api.getTaxonomy().catch(() => ({ folders: [], tags: [] })),
    ])
    const state = get()
    const nextActiveNote =
      state.activeNoteId && notes.some((n) => n.note_id === state.activeNoteId)
        ? state.activeNoteId
        : notes[0]?.note_id ?? null

    // Initialize all sources checked by default (NotebookLM UX)
    const validDocIds = new Set(documents.map((d) => d.doc_id))
    const validNoteIds = new Set(notes.map((n) => n.note_id))
    const nextSelectedDocs = state.selectionInitialized
      ? state.selectedDocIds.filter((id) => validDocIds.has(id))
      : documents.map((d) => d.doc_id)
    const nextSelectedNotes = state.selectionInitialized
      ? state.selectedNoteIds.filter((id) => validNoteIds.has(id))
      : notes.map((n) => n.note_id)

    set({
      health,
      documents,
      notes,
      crops,
      folders: taxonomy.folders,
      tags: taxonomy.tags,
      activeNoteId: nextActiveNote,
      selectedDocIds: nextSelectedDocs,
      selectedNoteIds: nextSelectedNotes,
      selectionInitialized: true,
    })
  },

  refreshTaxonomy: async () => {
    const taxonomy = await api.getTaxonomy().catch(() => ({ folders: [], tags: [] }))
    set({ folders: taxonomy.folders, tags: taxonomy.tags })
  },

  refreshDocuments: async () => {
    const prevIds = new Set(get().documents.map((d) => d.doc_id))
    const documents = await api.listDocuments()
    const validIds = new Set(documents.map((d) => d.doc_id))
    const newlyAdded = documents.filter((d) => !prevIds.has(d.doc_id)).map((d) => d.doc_id)
    const nextSelected = Array.from(
      new Set([...get().selectedDocIds.filter((id) => validIds.has(id)), ...newlyAdded]),
    )
    set({ documents, selectedDocIds: nextSelected })
  },

  refreshNotes: async () => {
    const prevIds = new Set(get().notes.map((n) => n.note_id))
    const notes = await api.listNotes()
    const validIds = new Set(notes.map((n) => n.note_id))
    const newlyAdded = notes.filter((n) => !prevIds.has(n.note_id)).map((n) => n.note_id)
    const nextSelected = Array.from(
      new Set([...get().selectedNoteIds.filter((id) => validIds.has(id)), ...newlyAdded]),
    )

    const cur = get().activeNoteId
    const nextNoteId =
      cur && notes.some((n) => n.note_id === cur) ? cur : notes[0]?.note_id ?? null
    const curLeft = get().leftPane
    const nextLeft =
      curLeft?.kind === 'note' && !notes.some((n) => n.note_id === curLeft.noteId)
        ? null
        : curLeft
    set({ notes, activeNoteId: nextNoteId, leftPane: nextLeft, selectedNoteIds: nextSelected })
  },

  refreshCrops: async () => {
    const crops = await api.listCrops()
    set({ crops })
  },

  toggleDocSelection: (docId) =>
    set((s) => ({
      selectedDocIds: s.selectedDocIds.includes(docId)
        ? s.selectedDocIds.filter((id) => id !== docId)
        : [...s.selectedDocIds, docId],
    })),

  toggleDocGroupSelection: (docIds) =>
    set((s) => {
      const allSelected = docIds.length > 0 && docIds.every((id) => s.selectedDocIds.includes(id))
      if (allSelected) {
        const drop = new Set(docIds)
        return { selectedDocIds: s.selectedDocIds.filter((id) => !drop.has(id)) }
      }
      return { selectedDocIds: Array.from(new Set([...s.selectedDocIds, ...docIds])) }
    }),

  toggleNoteSelection: (noteId) =>
    set((s) => ({
      selectedNoteIds: s.selectedNoteIds.includes(noteId)
        ? s.selectedNoteIds.filter((id) => id !== noteId)
        : [...s.selectedNoteIds, noteId],
    })),

  toggleNoteGroupSelection: (noteIds) =>
    set((s) => {
      const allSelected = noteIds.length > 0 && noteIds.every((id) => s.selectedNoteIds.includes(id))
      if (allSelected) {
        const drop = new Set(noteIds)
        return { selectedNoteIds: s.selectedNoteIds.filter((id) => !drop.has(id)) }
      }
      return { selectedNoteIds: Array.from(new Set([...s.selectedNoteIds, ...noteIds])) }
    }),

  selectAllSources: () =>
    set((s) => ({
      selectedDocIds: s.documents.map((d) => d.doc_id),
      selectedNoteIds: s.notes.map((n) => n.note_id),
    })),

  clearAllSources: () => set({ selectedDocIds: [], selectedNoteIds: [] }),

  setLibraryOpen: (open) => set({ libraryOpen: open }),
  setChatOpen: (open) => set({ chatOpen: open }),

  openNoteInLeft: (noteId) =>
    set({
      activeNoteId: noteId,
      leftPane: { kind: 'note', noteId },
    }),

  openReferencePdfInLeft: (docId, docName, page = 1) =>
    set({
      leftPane: { kind: 'pdf', docId, docName, page, nonce: Date.now() },
    }),

  closeLeftPane: () => set({ leftPane: null }),

  setSourcePdfOpen: (open) => set({ sourcePdfOpen: open }),

  openSourceCitationPdf: (target) =>
    set({
      sourcePdfOpen: true,
      sourcePdfTarget: {
        ...target,
        nonce: Date.now(),
      },
    }),

  reorderPanes: (source, target, position) =>
    set((s) => {
      if (source === target) return s
      const without = s.paneOrder.filter((id) => id !== source)
      const targetIdx = without.indexOf(target)
      if (targetIdx === -1) return s
      const insertAt = position === 'before' ? targetIdx : targetIdx + 1
      without.splice(insertAt, 0, source)
      savePaneOrder(without)
      return { paneOrder: without }
    }),

  resetPaneOrder: () => {
    const next = [...DEFAULT_PANE_ORDER]
    savePaneOrder(next)
    set({ paneOrder: next })
  },

  setChatSessions: (chatSessions) => set({ chatSessions }),
  setChatSessionId: (chatSessionId) => set({ chatSessionId }),
  setChatMessages: (updater) =>
    set((s) => ({
      chatMessages: typeof updater === 'function' ? updater(s.chatMessages) : updater,
    })),
  setChatInitialized: (chatInitialized) => set({ chatInitialized }),
  setChatScope: (chatScope) =>
    set((s) => {
      saveChatPrefs({
        chatScope,
        chatMainModel: s.chatMainModel,
        chatEnableCrossCheck: s.chatEnableCrossCheck,
        chatAuditorModel: s.chatAuditorModel,
        chatRagMode: s.chatRagMode,
      })
      return { chatScope }
    }),
  setChatMainModel: (chatMainModel) =>
    set((s) => {
      saveChatPrefs({
        chatScope: s.chatScope,
        chatMainModel,
        chatEnableCrossCheck: s.chatEnableCrossCheck,
        chatAuditorModel: s.chatAuditorModel,
        chatRagMode: s.chatRagMode,
      })
      return { chatMainModel }
    }),
  setChatEnableCrossCheck: (chatEnableCrossCheck) =>
    set((s) => {
      saveChatPrefs({
        chatScope: s.chatScope,
        chatMainModel: s.chatMainModel,
        chatEnableCrossCheck,
        chatAuditorModel: s.chatAuditorModel,
        chatRagMode: s.chatRagMode,
      })
      return { chatEnableCrossCheck }
    }),
  setChatAuditorModel: (chatAuditorModel) =>
    set((s) => {
      saveChatPrefs({
        chatScope: s.chatScope,
        chatMainModel: s.chatMainModel,
        chatEnableCrossCheck: s.chatEnableCrossCheck,
        chatAuditorModel,
        chatRagMode: s.chatRagMode,
      })
      return { chatAuditorModel }
    }),
  setChatRagMode: (chatRagMode) =>
    set((s) => {
      saveChatPrefs({
        chatScope: s.chatScope,
        chatMainModel: s.chatMainModel,
        chatEnableCrossCheck: s.chatEnableCrossCheck,
        chatAuditorModel: s.chatAuditorModel,
        chatRagMode,
      })
      return { chatRagMode }
    }),

  requestInsertCitationIntoNote: (payload) => {
    const { activeNoteId, notes } = get()
    const targetId = activeNoteId || notes[0]?.note_id || null
    set({
      leftPane: targetId ? { kind: 'note', noteId: targetId } : get().leftPane,
      pendingCitationInsert: { ...payload, nonce: Date.now() },
    })
  },
  clearPendingCitationInsert: () => set({ pendingCitationInsert: null }),

  requestInsertCropIntoNote: (payload) => {
    const { activeNoteId, notes } = get()
    const targetId = activeNoteId || notes[0]?.note_id || null
    set({
      leftPane: targetId ? { kind: 'note', noteId: targetId } : get().leftPane,
      pendingCropInsert: { ...payload, nonce: Date.now() },
    })
  },
  clearPendingCropInsert: () => set({ pendingCropInsert: null }),

  requestAppendSectionToNote: (payload) => {
    const { activeNoteId, notes } = get()
    const targetId = activeNoteId || notes[0]?.note_id || null
    set({
      leftPane: targetId ? { kind: 'note', noteId: targetId } : get().leftPane,
      pendingSectionAppend: { ...payload, nonce: Date.now() },
    })
  },
  clearPendingSectionAppend: () => set({ pendingSectionAppend: null }),
  bumpNoteRefreshNonce: () => set((s) => ({ noteRefreshNonce: s.noteRefreshNonce + 1 })),

  showToast: (payload) => {
    const id = Date.now()
    set({ toast: { ...payload, id } })
    if (typeof window !== 'undefined') {
      window.setTimeout(() => {
        if (get().toast?.id === id) {
          set({ toast: null })
        }
      }, 5000)
    }
  },
  clearToast: () => set({ toast: null }),

  enqueuePdfUploads: ({ files, folder, tags = [], singleTitle }) => {
    if (files.length === 0) return
    const targetFolder = folder.trim() || get().folders[0] || '미분류'
    try {
      window.localStorage.setItem(
        'rag_notebook_last_upload_folder_v1',
        JSON.stringify(targetFolder),
      )
    } catch {
      // ignore
    }

    const wasRunning = _uploadQueueRunning
    const jobs: UploadJobItem[] = files.map((file) => ({
      file,
      folder: targetFolder,
      tags,
      title: files.length === 1 ? singleTitle : undefined,
    }))
    _pendingUploadJobs.push(...jobs)
    _uploadQueueTotal += jobs.length

    if (wasRunning) {
      set((s) => ({
        uploadQueue: s.uploadQueue ? { ...s.uploadQueue, total: _uploadQueueTotal } : s.uploadQueue,
      }))
      get().showToast({
        message: `대기열에 ${jobs.length}개 추가됨 (현재 업로드 완료 후 자동 처리)`,
      })
      return
    }

    const runQueue = async () => {
      if (_uploadQueueRunning) return
      _uploadQueueRunning = true
      const failures: string[] = []
      let successCount = 0
      let lastUploaded: DocumentItem | null = null
      let lastFolder = ''

      try {
        while (_pendingUploadJobs.length > 0) {
          const job = _pendingUploadJobs.shift()!
          _uploadQueueCompleted += 1
          lastFolder = job.folder
          set({
            uploadQueue: {
              active: true,
              current: _uploadQueueCompleted,
              total: _uploadQueueTotal,
              filename: job.file.name,
              folder: job.folder,
            },
          })
          try {
            const doc = await api.uploadDocument({
              file: job.file,
              title: job.title?.trim() || undefined,
              subject: inferSubjectFromMeta(job.folder, job.tags),
              folder_path: job.folder,
              tags: job.tags,
              parse_mode: 'auto',
              run_sync: true,
            })
            lastUploaded = doc
            successCount += 1
            await Promise.all([get().refreshDocuments(), get().refreshTaxonomy()])
          } catch (err) {
            failures.push(`${job.file.name}: ${err instanceof Error ? err.message : '실패'}`)
          }
        }

        if (failures.length > 0) {
          get().showToast({
            message: `업로드 일부 실패 (${successCount}/${_uploadQueueTotal}): ${failures[0]}`,
          })
        } else if (lastUploaded) {
          const docRef = lastUploaded
          if (!get().leftPane) {
            get().openReferencePdfInLeft(docRef.doc_id, docRef.title, 1)
          }
          const routeSummary =
            docRef.ocr_pages > 0
              ? `디지털 ${docRef.digital_pages}p · OCR ${docRef.ocr_pages}p`
              : `디지털 ${docRef.page_count}p`
          get().showToast({
            message:
              successCount > 1
                ? `PDF ${successCount}개 업로드 완료`
                : `「${docRef.title}」 (${lastFolder} · ${routeSummary}) 완료`,
            actionLabel: '문서 열기',
            onAction: () => get().openReferencePdfInLeft(docRef.doc_id, docRef.title, 1),
          })
        }
      } finally {
        _uploadQueueRunning = false
        _uploadQueueCompleted = 0
        _uploadQueueTotal = 0
        set({ uploadQueue: null })
      }
    }

    void runQueue()
  },
}))
