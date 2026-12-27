import type {
  BBox,
  ChatAttachmentItem,
  CitationRef,
  CropItem,
  CrossCheckResult,
  DocumentItem,
  HealthInfo,
  NoteActionResult,
  NoteRevertResponse,
  NoteRevisionItem,
  OcrBenchmarkResponse,
  OcrProviderType,
  ParseModeType,
  ParsedBlock,
  PdfMergeResponse,
  PythonCheckResult,
  QaMessageItem,
  QaResponse,
  QuizResponse,
  RagModeType,
  RetrievalTrace,
  SearchHit,
  SearchScopeType,
  StudyNote,
  SubjectType,
  SummaryResponse,
  TokenUsageInfo,
} from '../types'

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const data = await res.json()
      if (data?.detail) detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
    } catch {
      const txt = await res.text().catch(() => '')
      if (txt) detail = txt.slice(0, 300)
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => request<HealthInfo>('/api/v1/health'),

  // Taxonomy (Folders & Tags)
  getTaxonomy: () => request<{ folders: string[]; tags: string[] }>('/api/v1/taxonomy'),
  createFolder: (path: string) =>
    request<{ path: string; created: boolean }>('/api/v1/taxonomy/folders', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    }),
  deleteFolder: (path: string) =>
    request<{ deleted: boolean; path: string; reassigned_to: string }>('/api/v1/taxonomy/folders', {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    }),
  createTag: (name: string) =>
    request<{ name: string; created: boolean }>('/api/v1/taxonomy/tags', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    }),
  deleteTag: (name: string) =>
    request<{ deleted: boolean; name: string }>(`/api/v1/taxonomy/tags/${encodeURIComponent(name)}`, {
      method: 'DELETE',
    }),

  // Documents
  listDocuments: () => request<DocumentItem[]>('/api/v1/documents'),
  uploadDocument: async (params: {
    file: File
    title?: string
    subject: SubjectType
    folder_path?: string
    tags?: string[]
    parse_mode: ParseModeType
    ocr_provider?: OcrProviderType
    run_sync?: boolean
  }) => {
    const fd = new FormData()
    fd.append('file', params.file)
    fd.append('title', params.title || '')
    fd.append('subject', params.subject)
    fd.append('folder_path', params.folder_path || '일반')
    fd.append('tags', (params.tags || []).join(','))
    fd.append('parse_mode', params.parse_mode)
    if (params.ocr_provider) fd.append('ocr_provider', params.ocr_provider)
    fd.append('run_sync', String(params.run_sync ?? false))
    return request<DocumentItem>('/api/v1/documents/upload', { method: 'POST', body: fd })
  },
  updateDocumentMeta: (
    docId: string,
    body: { title?: string; subject?: SubjectType; folder_path?: string; tags?: string[] },
  ) =>
    request<DocumentItem>(`/api/v1/documents/${docId}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  getDocument: (docId: string) => request<DocumentItem>(`/api/v1/documents/${docId}`),
  deleteDocument: (docId: string) =>
    request<{ deleted: boolean }>(`/api/v1/documents/${docId}`, { method: 'DELETE' }),
  reparseDocument: (docId: string, parseMode: ParseModeType, ocrProvider?: OcrProviderType) => {
    const q = new URLSearchParams({ parse_mode: parseMode })
    if (ocrProvider) q.set('ocr_provider', ocrProvider)
    return request<DocumentItem>(`/api/v1/documents/${docId}/reparse?${q.toString()}`, {
      method: 'POST',
    })
  },
  listDocumentBlocks: (docId: string, page?: number) => {
    const q = page ? `?page=${page}` : ''
    return request<ParsedBlock[]>(`/api/v1/documents/${docId}/blocks${q}`)
  },
  getDocumentPdfUrl: (docId: string) => `/api/v1/documents/${docId}/file`,

  // Hybrid Search
  search: (body: {
    query: string
    scope: SearchScopeType
    subject?: SubjectType | null
    doc_ids?: string[] | null
    note_ids?: string[] | null
    top_k?: number
    use_reranker?: boolean
  }) =>
    request<{ query: string; hits: SearchHit[]; used_reranker: boolean }>('/api/v1/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  // Notes (단권화)
  listNotes: () => request<StudyNote[]>('/api/v1/notes'),
  createNote: (body: {
    title: string
    folder_path: string
    subject: SubjectType
    content_json?: Record<string, unknown>
    content_md?: string
    citations_map?: Record<string, Record<string, unknown>>
  }) =>
    request<StudyNote>('/api/v1/notes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  getNote: (noteId: string) => request<StudyNote>(`/api/v1/notes/${noteId}`),
  updateNote: (
    noteId: string,
    body: {
      title?: string
      folder_path?: string
      subject?: SubjectType
      content_json?: Record<string, unknown>
      content_md?: string
      citations_map?: Record<string, Record<string, unknown>>
    },
  ) =>
    request<StudyNote>(`/api/v1/notes/${noteId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  deleteNote: (noteId: string) =>
    request<{ deleted: boolean }>(`/api/v1/notes/${noteId}`, { method: 'DELETE' }),
  verifyNoteCitations: (noteId: string) =>
    request<{
      note_id: string
      has_mismatch_warning: boolean
      mismatch_count: number
      citations: Array<Record<string, unknown>>
    }>(`/api/v1/notes/${noteId}/verify-citations`, { method: 'POST' }),
  listNoteRevisions: (noteId: string) =>
    request<NoteRevisionItem[]>(`/api/v1/notes/${noteId}/revisions`),
  revertNoteRevision: (revisionId: string) =>
    request<NoteRevertResponse>(`/api/v1/notes/revisions/${revisionId}/revert`, {
      method: 'POST',
    }),

  // Study Workflows (Q&A / Streaming / Sessions / Summary / Quiz / Python)
  listSessions: () =>
    request<
      Array<{
        session_id: string
        title: string
        created_at?: string
        updated_at: string
        message_count?: number
      }>
    >('/api/v1/study/sessions'),
  renameSession: (sessionId: string, title: string) =>
    request<{ session_id: string; title: string; updated_at: string }>(
      `/api/v1/study/sessions/${sessionId}`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title }),
      },
    ),
  deleteSession: (sessionId: string) =>
    request<{ deleted: boolean; session_id: string }>(`/api/v1/study/sessions/${sessionId}`, {
      method: 'DELETE',
    }),
  listSessionMessages: (sessionId: string) =>
    request<QaMessageItem[]>(`/api/v1/study/sessions/${sessionId}/messages`),
  uploadChatAttachment: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<ChatAttachmentItem>('/api/v1/study/attachments', {
      method: 'POST',
      body: fd,
    })
  },
  getTokenUsage: () =>
    request<{
      messages_tracked: number
      request_tokens: number
      response_tokens: number
      total_tokens: number
      by_model: Record<
        string,
        { messages: number; request_tokens: number; response_tokens: number; total_tokens: number }
      >
    }>('/api/v1/study/usage'),
  streamQa: async (
    body: {
      question: string
      images?: string[]
      attachment_ids?: string[]
      session_id?: string | null
      scope: SearchScopeType
      subject?: SubjectType | null
      doc_ids?: string[] | null
      note_ids?: string[] | null
      top_k?: number
      llm_model?: string | null
      rag_mode?: RagModeType
      enable_python_check?: boolean
      enable_cross_check?: boolean
      auditor_model?: string | null
      use_reranker?: boolean
    },
    handlers: {
      onStatus?: (data: { stage: string; message: string; auditor_model?: string }) => void
      onSession?: (data: {
        session_id: string
        retrieved_count: number
        user_images?: string[]
        user_attachments?: ChatAttachmentItem[]
      }) => void
      onDelta?: (text: string) => void
      onAnswerDone?: (data: {
        session_id: string
        message_id: string
        answer_md: string
        citations: CitationRef[]
        python_check?: PythonCheckResult | null
        note_action_result?: NoteActionResult | null
        retrieval_trace?: RetrievalTrace | null
        usage?: TokenUsageInfo | null
        has_mismatch_warning: boolean
        mismatch_count: number
        retrieved_count: number
        model_used: string
        cross_check_pending: boolean
      }) => void
      onCrossCheck?: (data: {
        session_id: string
        message_id: string
        cross_check: CrossCheckResult
      }) => void
      onError?: (detail: string) => void
    },
  ) => {
    const resp = await fetch('/api/v1/study/qa/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    if (!resp.ok || !resp.body) {
      const txt = await resp.text().catch(() => resp.statusText)
      throw new Error(txt || `HTTP ${resp.status}`)
    }
    const reader = resp.body.getReader()
    const decoder = new TextDecoder('utf-8')
    let buffer = ''

    const dispatchBlock = (block: string) => {
      let evName = 'message'
      const dataLines: string[] = []
      for (const rawLine of block.split(/\r?\n/)) {
        if (rawLine.startsWith('event:')) {
          evName = rawLine.slice(6).trim()
        } else if (rawLine.startsWith('data:')) {
          dataLines.push(rawLine.slice(5).trim())
        }
      }
      if (dataLines.length === 0) return
      let parsed: Record<string, unknown>
      try {
        parsed = JSON.parse(dataLines.join('\n'))
      } catch {
        return
      }
      if (evName === 'status') {
        handlers.onStatus?.(parsed as { stage: string; message: string; auditor_model?: string })
      } else if (evName === 'session') {
        handlers.onSession?.(
          parsed as {
            session_id: string
            retrieved_count: number
            user_images?: string[]
            user_attachments?: ChatAttachmentItem[]
          },
        )
      } else if (evName === 'delta') {
        handlers.onDelta?.(String(parsed.text || ''))
      } else if (evName === 'answer_done') {
        handlers.onAnswerDone?.(
          parsed as Parameters<NonNullable<typeof handlers.onAnswerDone>>[0],
        )
      } else if (evName === 'cross_check') {
        handlers.onCrossCheck?.(
          parsed as Parameters<NonNullable<typeof handlers.onCrossCheck>>[0],
        )
      } else if (evName === 'error') {
        handlers.onError?.(String(parsed.detail || '스트리밍 오류'))
      }
    }

    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const parts = buffer.split(/\r?\n\r?\n/)
      buffer = parts.pop() || ''
      for (const block of parts) {
        if (block.trim()) dispatchBlock(block)
      }
    }
    if (buffer.trim()) dispatchBlock(buffer)
  },
  askQa: (body: {
    question: string
    session_id?: string | null
    scope: SearchScopeType
    subject?: SubjectType | null
    doc_ids?: string[] | null
    note_ids?: string[] | null
    top_k?: number
    llm_model?: string | null
    enable_python_check?: boolean
    enable_cross_check?: boolean
    auditor_model?: string | null
    use_reranker?: boolean
  }) =>
    request<QaResponse>('/api/v1/study/qa', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  crossVerify: (body: {
    question: string
    answer_md: string
    citations: CitationRef[]
    python_check?: PythonCheckResult | null
    auditor_model?: string | null
  }) =>
    request<CrossCheckResult>('/api/v1/study/cross-verify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  generateSummary: (body: {
    doc_id: string
    page_start?: number | null
    page_end?: number | null
    topic?: string | null
    style: 'concept_outline' | 'comparison_table' | 'exam_points'
  }) =>
    request<SummaryResponse>('/api/v1/study/summary', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  generateQuiz: (body: {
    topic?: string | null
    scope: SearchScopeType
    subject?: SubjectType | null
    doc_ids?: string[] | null
    note_ids?: string[] | null
    question_count: number
    question_types: Array<'fill_blank' | 'essay' | 'code_trace' | 'calculation'>
  }) =>
    request<QuizResponse>('/api/v1/study/quiz', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  runPythonVerify: (body: { code: string; expected_answer?: string | null }) =>
    request<PythonCheckResult>('/api/v1/study/python-verify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  // PDF Integrity Tools (Lossless Merge & 300DPI Crop)
  mergePdfs: (body: {
    title: string
    selections: Array<{ doc_id: string; pages: number[]; section_title?: string }>
  }) =>
    request<PdfMergeResponse>('/api/v1/pdf-tools/merge', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  createCrop: (body: {
    doc_id: string
    page: number
    bbox: BBox
    block_id?: string | null
    label?: string
    dpi?: number
  }) =>
    request<CropItem>('/api/v1/pdf-tools/crops', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  listCrops: (docId?: string) => {
    const q = docId ? `?doc_id=${encodeURIComponent(docId)}` : ''
    return request<CropItem[]>(`/api/v1/pdf-tools/crops${q}`)
  },
  deleteCrop: (cropId: string) =>
    request<{ deleted: boolean }>(`/api/v1/pdf-tools/crops/${cropId}`, { method: 'DELETE' }),

  // OCR Benchmark (5-10p Sample Comparison)
  runOcrBenchmark: (body: {
    doc_id: string
    page_start: number
    page_end: number
    providers: OcrProviderType[]
  }) =>
    request<OcrBenchmarkResponse>('/api/v1/ocr-benchmark/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  listOcrBenchmarks: () => request<OcrBenchmarkResponse[]>('/api/v1/ocr-benchmark'),
}
