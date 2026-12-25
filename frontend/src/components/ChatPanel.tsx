import React, { useEffect, useMemo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  AlertTriangle,
  ArrowUp,
  BookPlus,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Loader2,
  MessageSquare,
  Plus,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
  X,
  XCircle,
} from 'lucide-react'
import { api } from '../lib/api'
import { useWorkspaceStore } from '../store/useWorkspaceStore'
import type {
  CitationRef,
  CrossCheckResult,
  PythonCheckResult,
  QaMessageItem,
  SearchScopeType,
} from '../types'
import { CitationChip } from './CitationChip'
import { PopoverSelect, type PopoverSelectOption } from './ui/PopoverSelect'

const MODEL_CATALOG: PopoverSelectOption[] = [
  {
    value: 'deepseek/deepseek-v4.1-flash-1214',
    label: 'DeepSeek V4.1 Flash (1214)',
    badge: '기본·초저가',
    description: '초저가 메인 추론 · $0.02 / $0.10 (1M)',
  },
  {
    value: 'deepseek/deepseek-v4.1-flash',
    label: 'DeepSeek V4.1 Flash',
    badge: '표준',
    description: '표준 별칭 · $0.13 / $0.59 (1M)',
  },
  {
    value: 'deepseek/deepseek-v4-pro',
    label: 'DeepSeek V4 Pro',
    badge: '심층추론',
    description: '고난도 기출·전공 해설 · $0.89 / $1.51 (1M)',
  },
  {
    value: 'z-ai/glm-5.3-flash',
    label: 'GLM-5.3-Flash',
    badge: '교차추천',
    description: 'Z.ai 1M · $0.075 / $0.25 (1M)',
  },
  {
    value: 'z-ai/glm-5.3',
    label: 'GLM-5.3',
    badge: 'Z.ai 풀',
    description: 'Z.ai 플래그십 · $0.45 / $2.00 (1M)',
  },
  {
    value: 'anthropic/claude-haiku-5.5',
    label: 'Claude Haiku 5.5',
    badge: 'Anthropic',
    description: '미국계 이종 초가성비 · $0.10 / $0.50 (1M)',
  },
  {
    value: 'openai/gpt-6-luna',
    label: 'GPT-6 Luna',
    badge: 'OpenAI',
    description: 'OpenAI 최신 초가성비 · $0.10 / $0.50 (1M)',
  },
  {
    value: 'openai/gpt-5-mini',
    label: 'GPT-5 Mini',
    badge: 'OpenAI',
    description: 'OpenAI 균형 추론 · $0.25 / $2.00 (1M)',
  },
  {
    value: 'google/gemini-3.1-flash-lite',
    label: 'Gemini 3.1 Flash Lite',
    badge: 'Google',
    description: 'Google 경량 이종 모델 · $0.25 / $1.50 (1M)',
  },
  {
    value: 'qwen/qwen3.8-flash',
    label: 'Qwen 3.8 Flash',
    badge: 'CS 추론',
    description: 'Alibaba 추론 강점 · $0.15 / $0.47 (1M)',
  },
  {
    value: 'qwen/qwen3.7-plus',
    label: 'Qwen 3.7 Plus',
    badge: '코딩/CS',
    description: '고성능 알고리즘·코드 · $0.32 / $1.28 (1M)',
  },
  {
    value: 'upstage/solar-pro4',
    label: 'Solar Pro 4',
    badge: '한국어',
    description: 'Upstage 한국어·교육학 정밀 · $0.15 / $0.60 (1M)',
  },
]

const MAIN_MODEL_OPTIONS = MODEL_CATALOG
const AUDITOR_OPTIONS = [
  MODEL_CATALOG[3], // z-ai/glm-5.3-flash first
  MODEL_CATALOG[5], // anthropic/claude-haiku-5.5
  MODEL_CATALOG[6], // openai/gpt-6-luna
  MODEL_CATALOG[11], // upstage/solar-pro4
  MODEL_CATALOG[9], // qwen/qwen3.8-flash
  MODEL_CATALOG[8], // google/gemini-3.1-flash-lite
  MODEL_CATALOG[0], // deepseek/deepseek-v4.1-flash-1214
  MODEL_CATALOG[4], // z-ai/glm-5.3
  MODEL_CATALOG[7], // openai/gpt-5-mini
  MODEL_CATALOG[10], // qwen/qwen3.7-plus
]

const QUICK_PROMPTS = [
  {
    label: '핵심 개념 정리',
    prompt: '선택된 자료의 핵심 개념과 출제 포인트를 원본 출처와 함께 체계적으로 정리해줘.',
  },
  {
    label: '비교표 작성',
    prompt: '선택된 자료에 나오는 주요 이론·개념들의 차이점과 특징을 마크다운 비교표로 정리해줘.',
  },
  {
    label: '기출 예상 퀴즈',
    prompt: '선택된 자료와 기출 경향을 바탕으로 실전 서술형·기입형 예상 문제 3문항과 모범답안을 출제해줘.',
  },
  {
    label: '오개념 체크',
    prompt: '선택된 자료에서 수험생들이 자주 혼동하기 쉬운 개념과 주의할 조건들을 원문 근거와 함께 짚어줘.',
  },
]

function renderTextWithInlineCitations(
  text: string,
  citeMap: Map<string, CitationRef>,
): React.ReactNode {
  if (!citeMap.size || !text.includes('[')) return text
  const parts = text.split(/(\[C\d+\])/g)
  if (parts.length === 1) return text
  return parts.map((part, idx) => {
    const m = part.match(/^\[(C\d+)\]$/)
    if (m && citeMap.has(m[1])) {
      return <CitationChip key={`${m[1]}-${idx}`} citation={citeMap.get(m[1])!} inline />
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>
  })
}

function decorateChildren(
  children: React.ReactNode,
  citeMap: Map<string, CitationRef>,
): React.ReactNode {
  return React.Children.map(children, (child) => {
    if (typeof child === 'string') {
      return renderTextWithInlineCitations(child, citeMap)
    }
    return child
  })
}

interface ChatPanelProps {
  onClose?: () => void
  dragHandle?: React.ReactNode
}

export const ChatPanel: React.FC<ChatPanelProps> = ({ onClose, dragHandle }) => {
  const documents = useWorkspaceStore((s) => s.documents)
  const notes = useWorkspaceStore((s) => s.notes)
  const selectedDocIds = useWorkspaceStore((s) => s.selectedDocIds)
  const selectedNoteIds = useWorkspaceStore((s) => s.selectedNoteIds)
  const leftPane = useWorkspaceStore((s) => s.leftPane)
  const sourcePdfOpen = useWorkspaceStore((s) => s.sourcePdfOpen)
  const requestAppendSectionToNote = useWorkspaceStore((s) => s.requestAppendSectionToNote)

  const sessions = useWorkspaceStore((s) => s.chatSessions)
  const setSessions = useWorkspaceStore((s) => s.setChatSessions)
  const sessionId = useWorkspaceStore((s) => s.chatSessionId)
  const setSessionId = useWorkspaceStore((s) => s.setChatSessionId)
  const messages = useWorkspaceStore((s) => s.chatMessages)
  const setMessages = useWorkspaceStore((s) => s.setChatMessages)
  const chatInitialized = useWorkspaceStore((s) => s.chatInitialized)
  const setChatInitialized = useWorkspaceStore((s) => s.setChatInitialized)
  const scope = useWorkspaceStore((s) => s.chatScope)
  const setScope = useWorkspaceStore((s) => s.setChatScope)
  const mainModel = useWorkspaceStore((s) => s.chatMainModel)
  const setMainModel = useWorkspaceStore((s) => s.setChatMainModel)
  const enableCrossCheck = useWorkspaceStore((s) => s.chatEnableCrossCheck)
  const setEnableCrossCheck = useWorkspaceStore((s) => s.setChatEnableCrossCheck)
  const auditorModel = useWorkspaceStore((s) => s.chatAuditorModel)
  const setAuditorModel = useWorkspaceStore((s) => s.setChatAuditorModel)

  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [reauditingMsgId, setReauditingMsgId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (chatInitialized) return
    api
      .listSessions()
      .then((list) => {
        setSessions(list)
        setChatInitialized(true)
        // Auto-load the showcase demo session on first mount so user can immediately click citations
        if (list.length > 0 && !sessionId) {
          const demo = list.find((s) => s.title.includes('[예시]')) || list[0]
          if (demo) {
            setSessionId(demo.session_id)
            api
              .listSessionMessages(demo.session_id)
              .then(setMessages)
              .catch(() => undefined)
          }
        }
      })
      .catch(() => undefined)
  }, [chatInitialized])

  // Auto-switch auditor model if user selects the exact same model as main so cross-check stays cross-family
  const handleChangeMainModel = (nextModel: string) => {
    setMainModel(nextModel)
    if (nextModel === auditorModel) {
      setAuditorModel(
        nextModel === 'z-ai/glm-5.3-flash'
          ? 'deepseek/deepseek-v4.1-flash-1214'
          : 'z-ai/glm-5.3-flash',
      )
    }
  }

  const sessionOptions = useMemo<PopoverSelectOption[]>(
    () => [
      { value: '', label: '새 학습 대화', description: '새로운 질의응답 세션 시작' },
      ...sessions.map((s) => ({
        value: s.session_id,
        label: s.title,
      })),
    ],
    [sessions],
  )

  const activeDocCount = scope === 'note' ? 0 : selectedDocIds.length
  const activeNoteCount = scope === 'pdf' ? 0 : selectedNoteIds.length
  const activeSourceTotal = activeDocCount + activeNoteCount
  const hasAnyMaterial = documents.length + notes.length > 0

  const loadSession = async (sid: string) => {
    setSessionId(sid)
    setError(null)
    try {
      const msgs = await api.listSessionMessages(sid)
      setMessages(msgs)
    } catch {
      setMessages([])
    }
  }

  const startNewChat = () => {
    setSessionId(null)
    setMessages([])
    setError(null)
  }

  const sendQuestion = async (rawText: string) => {
    const q = rawText.trim()
    if (!q || loading) return
    if (hasAnyMaterial && activeSourceTotal === 0) {
      setError('좌측 자료함에서 검색할 참고자료나 단권화 노트를 1개 이상 체크하세요.')
      return
    }
    setError(null)
    setLoading(true)

    const tempUser: QaMessageItem = {
      message_id: `tmp_${Date.now()}`,
      session_id: sessionId || '',
      role: 'user',
      content_md: q,
      citations: [],
      has_mismatch_warning: false,
      model_used: '',
      created_at: new Date().toISOString(),
    }
    setMessages((prev) => [...prev, tempUser])
    setInput('')

    // Pass exact NotebookLM-checked source IDs
    const docIdsPayload = scope === 'note' ? [] : selectedDocIds
    const noteIdsPayload = scope === 'pdf' ? [] : selectedNoteIds

    try {
      const res = await api.askQa({
        question: q,
        session_id: sessionId,
        scope,
        doc_ids: hasAnyMaterial ? docIdsPayload : null,
        note_ids: hasAnyMaterial ? noteIdsPayload : null,
        top_k: 8,
        llm_model: mainModel,
        enable_python_check: true,
        enable_cross_check: enableCrossCheck,
        auditor_model: enableCrossCheck ? auditorModel : null,
        use_reranker: true,
      })
      setSessionId(res.session_id)
      setMessages((prev) => [
        ...prev,
        {
          message_id: res.message_id,
          session_id: res.session_id,
          role: 'assistant',
          content_md: res.answer_md,
          citations: res.citations,
          python_check: res.python_check ?? null,
          cross_check: res.cross_check ?? null,
          has_mismatch_warning: res.has_mismatch_warning,
          model_used: res.model_used,
          created_at: new Date().toISOString(),
        },
      ])
      api.listSessions().then(setSessions).catch(() => undefined)
    } catch (err) {
      setError(err instanceof Error ? err.message : '응답 생성에 실패했습니다.')
    } finally {
      setLoading(false)
    }
  }

  const handleReaudit = async (msgIdx: number, targetModel: string) => {
    const msg = messages[msgIdx]
    if (!msg || msg.role !== 'assistant') return
    const prevUser = [...messages.slice(0, msgIdx)].reverse().find((m) => m.role === 'user')
    setReauditingMsgId(msg.message_id)
    try {
      const res = await api.crossVerify({
        question: prevUser?.content_md || '답변 내용 교차 검증',
        answer_md: msg.content_md,
        citations: msg.citations,
        python_check: msg.python_check ?? null,
        auditor_model: targetModel,
      })
      setMessages((prev) =>
        prev.map((m) => (m.message_id === msg.message_id ? { ...m, cross_check: res } : m)),
      )
    } catch (err) {
      alert(err instanceof Error ? err.message : '교차 감수 실패')
    } finally {
      setReauditingMsgId(null)
    }
  }

  const centeredWidth = !leftPane && !sourcePdfOpen ? 'max-w-3xl mx-auto w-full' : 'w-full'

  return (
    <div style={{ backgroundColor: 'var(--paper-bg)' }} className="flex h-full flex-col">
      {/* Minimal Session Header (Model controls live inside the Chat composer like ChatGPT/Claude) */}
      <div
        style={{
          backgroundColor: 'var(--paper-bg)',
          borderColor: 'var(--border-hairline)',
        }}
        className="flex items-center justify-between gap-2 border-b px-3 py-2"
      >
        <div className="flex items-center gap-1.5 min-w-0">
          {dragHandle}
          <PopoverSelect
            value={sessionId || ''}
            options={sessionOptions}
            onChange={(val) => (val ? loadSession(val) : startNewChat())}
            icon={<MessageSquare className="h-3.5 w-3.5" />}
            placeholder="새 학습 대화"
            menuWidthClass="min-w-[260px]"
          />

          <button
            type="button"
            onClick={startNewChat}
            style={{
              borderColor: 'var(--border-hairline)',
              backgroundColor: 'var(--paper-surface)',
              color: 'var(--ink-secondary)',
            }}
            className="inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-medium hover:border-stone-400 transition cursor-pointer whitespace-nowrap"
            title="새 대화 시작"
          >
            <Plus className="h-3.5 w-3.5" />
            <span>새 대화</span>
          </button>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {/* Quiet Selected Source Scope Indicator */}
          <span
            style={
              activeSourceTotal > 0 || !hasAnyMaterial
                ? {
                    backgroundColor: 'var(--accent-soft)',
                    color: 'var(--accent-primary)',
                  }
                : {
                    backgroundColor: 'var(--warn-bg)',
                    color: 'var(--warn-ink)',
                  }
            }
            className="hidden sm:inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold whitespace-nowrap shrink-0"
          >
            {activeSourceTotal > 0
              ? `선택 소스 · PDF ${activeDocCount} · 노트 ${activeNoteCount}`
              : hasAnyMaterial
                ? '자료함에서 소스를 체크하세요'
                : '자료 없음'}
          </span>

          {onClose && (
            <button
              type="button"
              onClick={onClose}
              style={{ color: 'var(--ink-secondary)' }}
              className="rounded p-1 hover:bg-black/10 cursor-pointer"
              title="대화 패널 닫기"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      {/* Scrollable Conversation Area */}
      <div className="flex-1 overflow-auto px-4 py-6">
        <div className={`${centeredWidth} space-y-6`}>
          {messages.length === 0 && (
            <div className="py-12 text-center space-y-5">
              <div className="space-y-2">
                <h1
                  style={{ color: 'var(--ink-primary)' }}
                  className="text-xl font-bold tracking-tight"
                >
                  원본 근거로 바로 확인하는 학습 대화
                </h1>
                <p
                  style={{ color: 'var(--ink-secondary)' }}
                  className="mx-auto max-w-md text-xs leading-relaxed"
                >
                  좌측 자료함에서 원하는 폴더·태그·파일만 체크해 범위를 좁힐 수 있습니다. 답변 속
                  출처를 클릭하면 우측에 원본 PDF 해당 페이지와 영역 하이라이트가 열립니다.
                </p>
              </div>

              <div className="mx-auto grid max-w-xl grid-cols-1 sm:grid-cols-2 gap-2 text-left">
                {QUICK_PROMPTS.map((qp) => (
                  <button
                    key={qp.label}
                    type="button"
                    onClick={() => sendQuestion(qp.prompt)}
                    style={{
                      backgroundColor: 'var(--paper-surface)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-primary)',
                    }}
                    className="rounded-xl border p-3 text-xs hover:border-stone-400 transition cursor-pointer"
                  >
                    <div className="font-semibold flex items-center gap-1.5 mb-1">
                      <Sparkles className="h-3.5 w-3.5" style={{ color: 'var(--accent-primary)' }} />
                      {qp.label}
                    </div>
                    <p style={{ color: 'var(--ink-secondary)' }} className="line-clamp-2 text-[11px]">
                      {qp.prompt}
                    </p>
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg, idx) => {
            if (msg.role === 'user') {
              return (
                <div key={msg.message_id} className="flex justify-end">
                  <div
                    style={{
                      backgroundColor: 'var(--accent-primary)',
                      color: '#ffffff',
                    }}
                    className="max-w-[82%] rounded-2xl rounded-br-sm px-4 py-2.5 text-sm leading-relaxed whitespace-pre-wrap shadow-2xs"
                  >
                    {msg.content_md}
                  </div>
                </div>
              )
            }

            const citeMap = new Map<string, CitationRef>()
            msg.citations.forEach((c) => citeMap.set(c.cite_id, c))

            return (
              <article
                key={msg.message_id}
                style={{
                  backgroundColor: 'var(--paper-surface)',
                  borderColor: 'var(--border-hairline)',
                }}
                className="rounded-2xl border px-5 py-4 space-y-3.5 shadow-2xs"
              >
                {msg.has_mismatch_warning && (
                  <div
                    style={{
                      backgroundColor: 'var(--danger-bg)',
                      borderColor: 'var(--danger-border)',
                      color: 'var(--danger-ink)',
                    }}
                    className="flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium"
                  >
                    <AlertTriangle className="h-4 w-4 shrink-0" />
                    원문과 일치하지 않는 인용이 포함되었습니다. 출처를 눌러 원본 PDF를 직접
                    확인하세요.
                  </div>
                )}

                <div className="study-prose">
                  <ReactMarkdown
                    remarkPlugins={[remarkGfm]}
                    components={{
                      p: ({ children }) => <p>{decorateChildren(children, citeMap)}</p>,
                      li: ({ children }) => <li>{decorateChildren(children, citeMap)}</li>,
                      td: ({ children }) => <td>{decorateChildren(children, citeMap)}</td>,
                    }}
                  >
                    {msg.content_md}
                  </ReactMarkdown>
                </div>

                {msg.citations.length > 0 && (
                  <div
                    style={{ borderColor: 'var(--border-hairline)' }}
                    className="border-t pt-3 flex flex-wrap gap-1.5"
                  >
                    {msg.citations.map((c) => (
                      <CitationChip key={`${msg.message_id}-${c.cite_id}`} citation={c} />
                    ))}
                  </div>
                )}

                {msg.python_check && <PythonCheckInline result={msg.python_check} />}
                {msg.cross_check && (
                  <CrossCheckInline
                    result={msg.cross_check}
                    busy={reauditingMsgId === msg.message_id}
                    onReaudit={(m) => handleReaudit(idx, m)}
                  />
                )}

                <div
                  style={{ color: 'var(--ink-muted)' }}
                  className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px]"
                >
                  <span>{msg.model_used || mainModel}</span>
                  <div className="flex items-center gap-2">
                    {!msg.cross_check && (
                      <button
                        type="button"
                        disabled={reauditingMsgId === msg.message_id}
                        onClick={() => handleReaudit(idx, auditorModel)}
                        style={{
                          borderColor: 'var(--border-hairline)',
                          color: 'var(--ink-secondary)',
                        }}
                        className="inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium hover:bg-black/5 cursor-pointer"
                      >
                        <ShieldCheck className="h-3 w-3" />
                        교차 감수
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() =>
                        requestAppendSectionToNote({
                          heading: '학습 정리 발췌',
                          markdown: msg.content_md,
                          citations: msg.citations,
                        })
                      }
                      style={{
                        backgroundColor: 'var(--accent-soft)',
                        borderColor: 'var(--accent-border)',
                        color: 'var(--accent-primary)',
                      }}
                      className="inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-[11px] font-semibold hover:brightness-95 cursor-pointer"
                    >
                      <BookPlus className="h-3 w-3" />
                      단권화에 담기
                    </button>
                  </div>
                </div>
              </article>
            )
          })}

          {loading && (
            <div
              style={{ color: 'var(--ink-secondary)' }}
              className="flex items-center gap-2 px-1 text-xs"
            >
              <Loader2 className="h-4 w-4 animate-spin" style={{ color: 'var(--accent-primary)' }} />
              선택된 소스 탐색 · {MAIN_MODEL_OPTIONS.find((m) => m.value === mainModel)?.label || mainModel} 작성
              {enableCrossCheck ? ` · ${AUDITOR_OPTIONS.find((a) => a.value === auditorModel)?.label || auditorModel} 감수` : ''} 중...
            </div>
          )}

          {error && (
            <div
              style={{
                backgroundColor: 'var(--danger-bg)',
                borderColor: 'var(--danger-border)',
                color: 'var(--danger-ink)',
              }}
              className="rounded-xl border px-3.5 py-2.5 text-xs"
            >
              {error}
            </div>
          )}
        </div>
      </div>

      {/* Unified Floating Composer wired to NotebookLM Checkboxes */}
      <div className="px-4 pb-4 pt-2">
        <form
          onSubmit={(e) => {
            e.preventDefault()
            sendQuestion(input)
          }}
          style={{
            backgroundColor: 'var(--paper-surface)',
            borderColor: 'var(--border-strong)',
          }}
          className={`${centeredWidth} rounded-2xl border shadow-xs p-2.5 space-y-2`}
        >
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                sendQuestion(input)
              }
            }}
            rows={2}
            placeholder="질문하거나 요약·비교표·퀴즈를 요청하세요... (Shift+Enter 줄바꿈)"
            style={{ color: 'var(--ink-primary)' }}
            className="w-full resize-none bg-transparent px-1.5 py-1 text-sm focus:outline-none"
          />

          <div
            style={{ borderColor: 'var(--border-hairline)' }}
            className="flex flex-wrap items-center justify-between gap-2 border-t pt-2"
          >
            {/* Far-left: Cross-check toggle -> single horizontal row: Main Model -> Auditor Model (no overflow clip!) */}
            <div className="flex items-center gap-1.5 min-w-0 flex-wrap text-xs">
              <button
                type="button"
                onClick={() => setEnableCrossCheck(!enableCrossCheck)}
                style={
                  enableCrossCheck
                    ? {
                        backgroundColor: 'var(--accent-soft)',
                        borderColor: 'var(--accent-border)',
                        color: 'var(--accent-primary)',
                      }
                    : {
                        backgroundColor: 'var(--paper-bg)',
                        borderColor: 'var(--border-hairline)',
                        color: 'var(--ink-muted)',
                      }
                }
                className="inline-flex shrink-0 items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition hover:brightness-95 cursor-pointer whitespace-nowrap"
                title="이종 모델 교차 검증 켜기/끄기"
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                <span>교차검증</span>
              </button>

              <span
                style={{ backgroundColor: 'var(--border-hairline)' }}
                className="h-4 w-px shrink-0"
              />

              <PopoverSelect
                value={mainModel}
                options={MAIN_MODEL_OPTIONS}
                onChange={handleChangeMainModel}
                prefix="메인"
                icon={<Cpu className="h-3.5 w-3.5" />}
                placement="top"
                searchable
                allowCustomValue
                className="shrink-0"
                menuWidthClass="min-w-[275px]"
              />

              {enableCrossCheck && (
                <>
                  <span style={{ color: 'var(--ink-muted)' }} className="text-[11px] shrink-0 select-none">
                    →
                  </span>
                  <PopoverSelect
                    value={auditorModel}
                    options={AUDITOR_OPTIONS}
                    onChange={setAuditorModel}
                    prefix="감수"
                    placement="top"
                    searchable
                    allowCustomValue
                    className="shrink-0"
                    menuWidthClass="min-w-[275px]"
                  />
                </>
              )}
            </div>

            {/* Right side of Chat composer: Scope pill + Send button */}
            <div className="flex items-center gap-2 shrink-0">
              <div
                style={{
                  backgroundColor: 'var(--paper-muted)',
                  borderColor: 'var(--border-hairline)',
                }}
                className="inline-flex rounded-lg border p-0.5"
              >
                {(
                  [
                    ['all', '전체'],
                    ['pdf', '참고'],
                    ['note', '노트'],
                  ] as const
                ).map(([val, lbl]) => (
                  <button
                    key={val}
                    type="button"
                    onClick={() => setScope(val)}
                    style={
                      scope === val
                        ? { backgroundColor: 'var(--paper-surface)', color: 'var(--ink-primary)' }
                        : { color: 'var(--ink-muted)' }
                    }
                    className={`rounded-md px-2 py-0.5 text-[11px] font-semibold transition cursor-pointer ${
                      scope === val ? 'shadow-2xs' : ''
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>

              <button
                type="submit"
                disabled={loading || !input.trim() || (hasAnyMaterial && activeSourceTotal === 0)}
                style={{
                  backgroundColor: 'var(--accent-primary)',
                  color: '#ffffff',
                }}
                className="inline-flex h-8 w-8 items-center justify-center rounded-xl hover:opacity-90 disabled:opacity-35 transition cursor-pointer shrink-0"
                title="전송"
              >
                <ArrowUp className="h-4 w-4" />
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  )
}

const CrossCheckInline: React.FC<{
  result: CrossCheckResult
  busy?: boolean
  onReaudit?: (targetModel: string) => void
}> = ({ result, busy, onReaudit }) => {
  const [expanded, setExpanded] = useState(result.verdict !== 'pass')

  const palette =
    result.verdict === 'pass'
      ? { bg: 'var(--ok-bg)', border: 'var(--ok-border)', ink: 'var(--ok-ink)', label: '교차 검증 일치' }
      : result.verdict === 'warn'
        ? { bg: 'var(--warn-bg)', border: 'var(--warn-border)', ink: 'var(--warn-ink)', label: '보완 확인 필요' }
        : { bg: 'var(--danger-bg)', border: 'var(--danger-border)', ink: 'var(--danger-ink)', label: '오개념·충돌 주의' }

  const altModel = result.auditor_model.includes('glm')
    ? 'qwen/qwen3.8-flash'
    : 'z-ai/glm-5.3-flash'

  return (
    <div
      style={{
        backgroundColor: palette.bg,
        borderColor: palette.border,
        color: palette.ink,
      }}
      className="rounded-xl border px-3 py-2 text-xs space-y-2"
    >
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="flex items-center gap-1.5 font-semibold text-left cursor-pointer"
        >
          {result.verdict === 'pass' ? (
            <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
          ) : (
            <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
          )}
          <span>{palette.label}</span>
          <span className="font-normal opacity-75">· {result.auditor_model}</span>
          {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
        </button>

        {onReaudit && (
          <button
            type="button"
            disabled={busy}
            onClick={() => onReaudit(altModel)}
            className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium hover:bg-black/5 disabled:opacity-50 cursor-pointer"
          >
            <RefreshCw className={`h-3 w-3 ${busy ? 'animate-spin' : ''}`} />
            {altModel.includes('qwen') ? 'Qwen 재감수' : 'GLM 재감수'}
          </button>
        )}
      </div>

      {expanded && (
        <div className="space-y-1.5 pt-0.5 text-[12px] leading-relaxed">
          {result.summary && <p>{result.summary}</p>}
          {result.error_message && <p className="opacity-85">{result.error_message}</p>}
          {result.issues.length > 0 && (
            <ul className="space-y-1">
              {result.issues.map((iss, i) => (
                <li
                  key={i}
                  className="rounded-lg bg-white/75 px-2.5 py-1.5 border border-black/5"
                >
                  <span className="font-semibold">[{iss.category}]</span> {iss.detail}
                  {iss.suggestion && <div className="text-[11px] opacity-80">→ {iss.suggestion}</div>}
                </li>
              ))}
            </ul>
          )}
          {result.corrected_points.length > 0 && (
            <ul className="list-disc pl-4 space-y-0.5">
              {result.corrected_points.map((pt, i) => (
                <li key={i}>{pt}</li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  )
}

const PythonCheckInline: React.FC<{ result: PythonCheckResult }> = ({ result }) => {
  const passed =
    result.executed &&
    result.exit_code === 0 &&
    !result.blocked_reason &&
    result.matches_expected !== false
  const [open, setOpen] = useState(!passed)

  return (
    <div
      style={
        passed
          ? { backgroundColor: 'var(--ok-bg)', borderColor: 'var(--ok-border)', color: 'var(--ok-ink)' }
          : { backgroundColor: 'var(--danger-bg)', borderColor: 'var(--danger-border)', color: 'var(--danger-ink)' }
      }
      className="rounded-xl border px-3 py-2 text-xs space-y-1.5"
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between font-semibold cursor-pointer"
      >
        <span className="inline-flex items-center gap-1.5">
          {passed ? <CheckCircle2 className="h-3.5 w-3.5" /> : <XCircle className="h-3.5 w-3.5" />}
          <Terminal className="h-3.5 w-3.5 opacity-75" />
          Python 검산 {passed ? '일치' : '불일치/오류'}
          {result.stdout ? ` (결과: ${result.stdout.slice(0, 40)})` : ''}
        </span>
        {open ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
      </button>

      {open && (
        <div className="space-y-1.5 pt-1">
          {result.blocked_reason && <p>{result.blocked_reason}</p>}
          {result.code && (
            <pre className="overflow-x-auto rounded-lg bg-[#1c1b19] p-2.5 font-mono text-[11px] text-[#f4f2ec]">
              {result.code}
            </pre>
          )}
          {result.stdout && (
            <div className="rounded bg-white/80 px-2 py-1 font-mono text-[11px]">
              stdout: {result.stdout}
            </div>
          )}
          {result.stderr && (
            <div className="rounded bg-white/80 px-2 py-1 font-mono text-[11px]">
              stderr: {result.stderr}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
