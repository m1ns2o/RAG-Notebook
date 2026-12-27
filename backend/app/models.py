from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

SubjectType = Literal["cs", "pedagogy", "general"]
BlockType = Literal[
    "heading", "paragraph", "table", "figure", "formula", "code", "list", "other"
]
OcrProviderType = Literal["glm_ocr", "llamaparse", "mistral_ocr"]
ParseModeType = Literal["auto", "force_pymupdf", "force_ocr"]
SearchScopeType = Literal["all", "pdf", "note"]
VerificationStatus = Literal["verified", "partial", "mismatch", "unverified"]

BBox = list[float]  # [x1, y1, x2, y2] normalized in [0.0, 1.0], top-left origin


class ParsedBlock(BaseModel):
    """Canonical OCR/PDF parser output schema across all engines."""

    block_id: str
    doc_id: str
    page: int = Field(ge=1)
    text: str
    block_type: BlockType = "paragraph"
    bbox: BBox | None = None
    parser_source: str = "pymupdf"
    heading_path: str = ""
    confidence: float = 1.0
    raw_label: str | None = None


class DocumentOut(BaseModel):
    doc_id: str
    filename: str
    title: str
    subject: SubjectType
    folder_path: str = "일반"
    tags: list[str] = Field(default_factory=list)
    file_hash: str
    file_size: int
    page_count: int
    status: str
    ocr_engine: str
    digital_pages: int
    ocr_pages: int
    error_message: str | None = None
    created_at: str


class DocumentUpdateRequest(BaseModel):
    title: str | None = None
    subject: SubjectType | None = None
    folder_path: str | None = None
    tags: list[str] | None = None


class CitationRef(BaseModel):
    cite_id: str
    source_kind: Literal["pdf", "note"] = "pdf"
    doc_id: str | None = None
    doc_name: str | None = None
    page: int | None = None
    block_id: str | None = None
    bbox: BBox | None = None
    quote: str = ""
    note_id: str | None = None
    note_title: str | None = None
    section_heading: str | None = None
    linked_pdf_citations: list[dict[str, Any]] = Field(default_factory=list)
    verification_status: VerificationStatus = "unverified"
    match_score: float = 0.0
    matched_block_id: str | None = None
    verification_note: str | None = None


class PythonCheckResult(BaseModel):
    executed: bool = False
    code: str = ""
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    elapsed_ms: int = 0
    expected_answer: str | None = None
    matches_expected: bool | None = None
    blocked_reason: str | None = None


class CrossCheckIssue(BaseModel):
    severity: Literal["high", "medium", "low"] = "medium"
    category: Literal["misconception", "unsupported_claim", "omission", "calculation", "terminology"] = (
        "misconception"
    )
    detail: str
    suggestion: str = ""


class ClaimComparisonItem(BaseModel):
    topic: str
    main_stance: str
    auditor_stance: str
    status: Literal["match", "verify_source", "supplement"] = "match"
    note: str = ""
    evidence_citations: list[CitationRef] = Field(default_factory=list)


class CrossCheckResult(BaseModel):
    executed: bool = True
    auditor_model: str = ""
    verdict: Literal["pass", "warn", "conflict", "error"] = "pass"
    summary: str = ""
    independent_mode: bool = False
    claims: list[ClaimComparisonItem] = Field(default_factory=list)
    re_retrieved_count: int = 0
    issues: list[CrossCheckIssue] = Field(default_factory=list)
    corrected_points: list[str] = Field(default_factory=list)
    error_message: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    scope: SearchScopeType = "all"
    subject: SubjectType | None = None
    doc_ids: list[str] | None = None
    note_ids: list[str] | None = None
    top_k: int = Field(default=8, ge=1, le=30)
    use_reranker: bool = True


class SearchHit(BaseModel):
    chunk_id: str
    source_kind: Literal["pdf", "note"]
    source_id: str
    title: str
    subject: SubjectType
    page: int | None = None
    heading_path: str = ""
    text: str
    block_ids: list[str] = Field(default_factory=list)
    bbox: BBox | None = None
    linked_citations: list[dict[str, Any]] = Field(default_factory=list)
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]
    used_reranker: bool


class ChatAttachmentOut(BaseModel):
    attachment_id: str
    filename: str
    kind: Literal["image", "pdf", "code", "text", "docx", "hwp", "hwpx"]
    mime_type: str
    file_size: int
    url: str
    page_count: int = 0
    text_chars: int = 0
    preview_image_count: int = 0


class TokenUsageOut(BaseModel):
    request_tokens: int = 0
    response_tokens: int = 0
    total_tokens: int = 0
    tool_calls: list[str] = Field(default_factory=list)
    harness: str = "pydantic_ai"


class QaRequest(BaseModel):
    question: str = Field(default="")
    images: list[str] = Field(default_factory=list, max_length=4)
    attachment_ids: list[str] = Field(default_factory=list, max_length=6)
    session_id: str | None = None
    scope: SearchScopeType = "all"
    subject: SubjectType | None = None
    doc_ids: list[str] | None = None
    note_ids: list[str] | None = None
    top_k: int = Field(default=8, ge=1, le=20)
    llm_model: str | None = None
    rag_mode: Literal["auto", "standard", "agentic"] = "auto"
    enable_python_check: bool = True
    enable_cross_check: bool | None = None
    auditor_model: str | None = None
    use_reranker: bool = True


class RetrievalAxisTrace(BaseModel):
    label: str
    query: str
    hit_count: int = 0
    supplemented: bool = False
    supplement_query: str | None = None


class RetrievalTrace(BaseModel):
    mode: Literal["standard", "agentic", "compute_solve"] = "standard"
    planner_model: str = ""
    reason: str = ""
    entities: list[str] = Field(default_factory=list)
    axes: list[RetrievalAxisTrace] = Field(default_factory=list)
    supplement_rounds: int = 0
    total_unique_hits: int = 0


class NoteActionImageOut(BaseModel):
    crop_id: str
    image_url: str
    label: str
    doc_id: str
    doc_name: str
    page: int
    bbox: list[float]
    block_id: str | None = None


class NoteActionResult(BaseModel):
    note_id: str
    note_title: str
    operation: Literal["create", "append", "update_section", "replace_text", "delete_section"] = "append"
    created_new: bool = False
    section_heading: str = ""
    added_citations_count: int = 0
    added_images: list[NoteActionImageOut] = Field(default_factory=list)
    revision_id: str | None = None
    reverted: bool = False


class NoteRevisionOut(BaseModel):
    revision_id: str
    note_id: str
    action_type: str
    summary: str
    created_new: bool = False
    reverted_at: str | None = None
    created_at: str


class NoteRevertResponse(BaseModel):
    reverted: bool
    already_reverted: bool = False
    revision_id: str
    note_id: str
    note_title: str
    deleted_created_note: bool = False


class QaResponse(BaseModel):
    session_id: str
    message_id: str
    answer_md: str
    citations: list[CitationRef]
    has_mismatch_warning: bool = False
    mismatch_count: int = 0
    python_check: PythonCheckResult | None = None
    cross_check: CrossCheckResult | None = None
    note_action_result: NoteActionResult | None = None
    retrieval_trace: RetrievalTrace | None = None
    usage: TokenUsageOut | None = None
    retrieved_count: int = 0
    model_used: str = ""


class CrossVerifyRequest(BaseModel):
    question: str = Field(min_length=1)
    answer_md: str = Field(min_length=1)
    citations: list[CitationRef] = Field(default_factory=list)
    python_check: PythonCheckResult | None = None
    auditor_model: str | None = None


class SummaryRequest(BaseModel):
    doc_id: str
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    topic: str | None = None
    style: Literal["concept_outline", "comparison_table", "exam_points"] = (
        "concept_outline"
    )


class SummaryResponse(BaseModel):
    title: str
    summary_md: str
    citations: list[CitationRef]
    has_mismatch_warning: bool = False
    model_used: str = ""


class QuizRequest(BaseModel):
    topic: str | None = None
    scope: SearchScopeType = "all"
    subject: SubjectType | None = None
    doc_ids: list[str] | None = None
    note_ids: list[str] | None = None
    question_count: int = Field(default=3, ge=1, le=10)
    question_types: list[Literal["fill_blank", "essay", "code_trace", "calculation"]] = Field(
        default_factory=lambda: ["fill_blank", "essay", "code_trace"]
    )


class QuizItem(BaseModel):
    question_id: str
    question_type: str
    prompt: str
    model_answer: str
    rubric: list[str] = Field(default_factory=list)
    citations: list[CitationRef] = Field(default_factory=list)
    python_check: PythonCheckResult | None = None


class QuizResponse(BaseModel):
    items: list[QuizItem]
    has_mismatch_warning: bool = False
    model_used: str = ""


class PythonVerifyRequest(BaseModel):
    code: str = Field(min_length=1)
    expected_answer: str | None = None


class NoteCreateRequest(BaseModel):
    title: str = Field(min_length=1)
    folder_path: str = "일반"
    subject: SubjectType = "general"
    content_json: dict[str, Any] | None = None
    content_md: str = ""
    citations_map: dict[str, dict[str, Any]] = Field(default_factory=dict)


class NoteUpdateRequest(BaseModel):
    title: str | None = None
    folder_path: str | None = None
    subject: SubjectType | None = None
    content_json: dict[str, Any] | None = None
    content_md: str | None = None
    citations_map: dict[str, dict[str, Any]] | None = None


class NoteOut(BaseModel):
    note_id: str
    title: str
    folder_path: str
    subject: SubjectType
    content_json: dict[str, Any]
    content_md: str
    citations_map: dict[str, dict[str, Any]]
    updated_at: str
    created_at: str


class MergePageSelection(BaseModel):
    doc_id: str
    pages: list[int] = Field(min_length=1)
    section_title: str | None = None


class PdfMergeRequest(BaseModel):
    title: str = "단권화_병합본"
    selections: list[MergePageSelection] = Field(min_length=1)


class PdfMergeResponse(BaseModel):
    merge_id: str
    filename: str
    total_pages: int
    download_url: str


class CropCreateRequest(BaseModel):
    doc_id: str
    page: int = Field(ge=1)
    bbox: BBox = Field(min_length=4, max_length=4)
    block_id: str | None = None
    label: str = ""
    dpi: int = Field(default=300, ge=150, le=400)


class CropOut(BaseModel):
    crop_id: str
    doc_id: str
    doc_name: str
    page: int
    block_id: str | None = None
    bbox: BBox
    label: str
    image_url: str
    width: int
    height: int
    created_at: str


class OcrBenchmarkRequest(BaseModel):
    doc_id: str
    page_start: int = Field(default=1, ge=1)
    page_end: int = Field(default=5, ge=1)
    providers: list[OcrProviderType] = Field(default_factory=lambda: ["glm_ocr"])


class OcrBenchmarkProviderResult(BaseModel):
    provider: str
    status: str
    elapsed_ms: int
    block_count: int
    avg_text_len: float
    bbox_coverage: float
    error: str | None = None
    blocks: list[ParsedBlock] = Field(default_factory=list)


class OcrBenchmarkResponse(BaseModel):
    benchmark_id: str
    doc_id: str
    pages: list[int]
    results: list[OcrBenchmarkProviderResult]
    created_at: str
