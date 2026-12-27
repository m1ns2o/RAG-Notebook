export type SubjectType = 'cs' | 'pedagogy' | 'general'
export type OcrProviderType = 'glm_ocr' | 'llamaparse' | 'mistral_ocr'
export type ParseModeType = 'auto' | 'force_pymupdf' | 'force_ocr'
export type SearchScopeType = 'all' | 'pdf' | 'note'
export type RagModeType = 'auto' | 'standard' | 'agentic'
export type VerificationStatus = 'verified' | 'partial' | 'mismatch' | 'unverified'
export type BBox = [number, number, number, number]

export interface HealthInfo {
  status: string
  api_version: string
  bind_host: string
  port: number
  llm_model: string
  auditor_model?: string
  cross_verify_default?: boolean
  llm_provider_sort: string
  ocr_provider: OcrProviderType
  embedding_model: string
  embedding_backend: string
  reranker_enabled: boolean
  reranker_model: string
  keys_configured: {
    openrouter: boolean
    gemini?: boolean
    opengateway?: boolean
    voyage?: boolean
    zai_glm_ocr: boolean
    llamaparse: boolean
    mistral_ocr: boolean
  }
}

export interface DocumentItem {
  doc_id: string
  filename: string
  title: string
  subject: SubjectType
  folder_path: string
  tags: string[]
  file_hash: string
  file_size: number
  page_count: number
  status: 'pending' | 'processing' | 'ready' | 'error'
  ocr_engine: string
  digital_pages: number
  ocr_pages: number
  error_message?: string | null
  created_at: string
}

export interface ParsedBlock {
  block_id: string
  doc_id: string
  page: number
  text: string
  block_type: 'heading' | 'paragraph' | 'table' | 'figure' | 'formula' | 'code' | 'list' | 'other'
  bbox: BBox | null
  parser_source: string
  heading_path: string
  confidence: number
  raw_label?: string | null
}

export interface CitationRef {
  cite_id: string
  source_kind: 'pdf' | 'note'
  doc_id?: string | null
  doc_name?: string | null
  page?: number | null
  block_id?: string | null
  bbox?: BBox | null
  quote: string
  note_id?: string | null
  note_title?: string | null
  section_heading?: string | null
  linked_pdf_citations?: Array<Record<string, unknown>>
  verification_status: VerificationStatus
  match_score: number
  matched_block_id?: string | null
  verification_note?: string | null
}

export interface PythonCheckResult {
  executed: boolean
  code: string
  stdout: string
  stderr: string
  exit_code?: number | null
  elapsed_ms: number
  expected_answer?: string | null
  matches_expected?: boolean | null
  blocked_reason?: string | null
}

export interface CrossCheckIssue {
  severity: 'high' | 'medium' | 'low'
  category: 'misconception' | 'unsupported_claim' | 'omission' | 'calculation' | 'terminology'
  detail: string
  suggestion: string
}

export interface ClaimComparisonItem {
  topic: string
  main_stance: string
  auditor_stance: string
  status: 'match' | 'verify_source' | 'supplement'
  note: string
  evidence_citations?: CitationRef[]
}

export interface CrossCheckResult {
  executed: boolean
  auditor_model: string
  verdict: 'pass' | 'warn' | 'conflict' | 'error'
  summary: string
  independent_mode?: boolean
  claims?: ClaimComparisonItem[]
  re_retrieved_count?: number
  issues: CrossCheckIssue[]
  corrected_points: string[]
  error_message?: string | null
}

export interface StudyNote {
  note_id: string
  title: string
  folder_path: string
  subject: SubjectType
  content_json: Record<string, unknown>
  content_md: string
  citations_map: Record<string, Partial<CitationRef> & Record<string, unknown>>
  created_at: string
  updated_at: string
}

export interface SearchHit {
  chunk_id: string
  source_kind: 'pdf' | 'note'
  source_id: string
  title: string
  subject: SubjectType
  page?: number | null
  heading_path: string
  text: string
  block_ids: string[]
  bbox?: BBox | null
  linked_citations: Array<Record<string, unknown>>
  dense_score: number
  bm25_score: number
  rrf_score: number
  rerank_score?: number | null
}

export interface NoteActionImage {
  crop_id: string
  image_url: string
  label: string
  doc_id: string
  doc_name: string
  page: number
  bbox: BBox
  block_id?: string | null
}

export interface NoteActionResult {
  note_id: string
  note_title: string
  operation?: 'create' | 'append' | 'update_section' | 'replace_text' | 'delete_section'
  created_new: boolean
  section_heading: string
  added_citations_count: number
  added_images: NoteActionImage[]
  revision_id?: string | null
  reverted?: boolean
}

export interface NoteRevisionItem {
  revision_id: string
  note_id: string
  action_type: string
  summary: string
  created_new: boolean
  reverted_at?: string | null
  created_at: string
}

export interface NoteRevertResponse {
  reverted: boolean
  already_reverted: boolean
  revision_id: string
  note_id: string
  note_title: string
  deleted_created_note: boolean
}

export interface RetrievalAxisTrace {
  label: string
  query: string
  hit_count: number
  supplemented: boolean
  supplement_query?: string | null
}

export interface RetrievalTrace {
  mode: 'standard' | 'agentic' | 'compute_solve'
  planner_model: string
  reason: string
  entities: string[]
  axes: RetrievalAxisTrace[]
  supplement_rounds: number
  total_unique_hits: number
}

export interface ChatAttachmentItem {
  attachment_id: string
  filename: string
  kind: 'image' | 'pdf' | 'code' | 'text' | 'docx' | 'hwp' | 'hwpx'
  mime_type: string
  file_size: number
  url: string
  page_count?: number
  text_chars?: number
  preview_image_count?: number
}

export interface TokenUsageInfo {
  request_tokens: number
  response_tokens: number
  total_tokens: number
  tool_calls?: string[]
  harness?: string
}

export interface QaResponse {
  session_id: string
  message_id: string
  answer_md: string
  citations: CitationRef[]
  has_mismatch_warning: boolean
  mismatch_count: number
  python_check?: PythonCheckResult | null
  cross_check?: CrossCheckResult | null
  note_action_result?: NoteActionResult | null
  retrieval_trace?: RetrievalTrace | null
  usage?: TokenUsageInfo | null
  retrieved_count: number
  model_used: string
}

export interface QaMessageItem {
  message_id: string
  session_id: string
  role: 'user' | 'assistant'
  content_md: string
  images?: string[]
  attachments?: ChatAttachmentItem[]
  citations: CitationRef[]
  python_check?: PythonCheckResult | null
  cross_check?: CrossCheckResult | null
  note_action_result?: NoteActionResult | null
  retrieval_trace?: RetrievalTrace | null
  usage?: TokenUsageInfo | null
  has_mismatch_warning: boolean
  model_used: string
  created_at: string
}

export interface SummaryResponse {
  title: string
  summary_md: string
  citations: CitationRef[]
  has_mismatch_warning: boolean
  model_used: string
}

export interface QuizItem {
  question_id: string
  question_type: string
  prompt: string
  model_answer: string
  rubric: string[]
  citations: CitationRef[]
  python_check?: PythonCheckResult | null
}

export interface QuizResponse {
  items: QuizItem[]
  has_mismatch_warning: boolean
  model_used: string
}

export interface CropItem {
  crop_id: string
  doc_id: string
  doc_name: string
  page: number
  block_id?: string | null
  bbox: BBox
  label: string
  image_url: string
  width: number
  height: number
  created_at: string
}

export interface PdfMergeResponse {
  merge_id: string
  filename: string
  total_pages: number
  download_url: string
}

export interface OcrBenchmarkProviderResult {
  provider: string
  status: string
  elapsed_ms: number
  block_count: number
  avg_text_len: number
  bbox_coverage: number
  error?: string | null
  blocks: ParsedBlock[]
}

export interface OcrBenchmarkResponse {
  benchmark_id: string
  doc_id: string
  pages: number[]
  results: OcrBenchmarkProviderResult[]
  created_at: string
}

export interface PdfJumpTarget {
  docId: string
  docName: string
  page: number
  bbox?: BBox | null
  quote?: string
  blockId?: string | null
  overlayBlocks?: ParsedBlock[]
  nonce: number
}
