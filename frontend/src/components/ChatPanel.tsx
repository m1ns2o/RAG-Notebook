import React, { useEffect, useMemo, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  AlertTriangle,
  ArrowUp,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  FileCode2,
  FileText,
  History,
  Image as ImageIcon,
  Loader2,
  Menu,
  MessageSquare,
  Paperclip,
  Pencil,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
  Trash2,
  X,
  XCircle,
} from 'lucide-react'
import { api } from '../lib/api'
import { pdfBridge } from '../lib/pdfBridge'
import { useWorkspaceStore } from '../store/useWorkspaceStore'
import type {
  ChatAttachmentItem,
  CitationRef,
  CrossCheckResult,
  NoteActionResult,
  PythonCheckResult,
  QaMessageItem,
  RetrievalTrace,
  SearchScopeType,
} from '../types'
import { CitationChip, GroupedCitationChip, groupCitationsByPage } from './CitationChip'
import {
  MODEL_CATALOG,
  ModelPairPopover,
  getShortModelName,
} from './ui/ModelPairPopover'
import { PopoverSelect, type PopoverSelectOption } from './ui/PopoverSelect'
import { SaveToNotePopover } from './ui/SaveToNotePopover'

function getDateBucket(iso?: string): '오늘' | '최근 7일' | '이전' {
  if (!iso) return '이전'
  const t = Date.parse(iso)
  if (Number.isNaN(t)) return '이전'
  const diffDays = (Date.now() - t) / (1000 * 60 * 60 * 24)
  if (diffDays < 1) return '오늘'
  if (diffDays < 7) return '최근 7일'
  return '이전'
}

function formatRelativeTime(iso?: string): string {
  if (!iso) return ''
  const t = Date.parse(iso)
  if (Number.isNaN(t)) return ''
  const diffMin = Math.floor((Date.now() - t) / 60000)
  if (diffMin < 1) return '방금 전'
  if (diffMin < 60) return `${diffMin}분 전`
  const diffHr = Math.floor(diffMin / 60)
  if (diffHr < 24) return `${diffHr}시간 전`
  const diffDay = Math.floor(diffHr / 24)
  if (diffDay === 1) return '어제'
  if (diffDay < 7) return `${diffDay}일 전`
  const d = new Date(t)
  return `${d.getMonth() + 1}/${d.getDate()}`
}

const AUDITOR_OPTIONS: PopoverSelectOption[] = MODEL_CATALOG.filter((m) =>
  [
    'gemini/gemini-helium',
    'gemini/gemini-4-neon',
    'gemini/gemini-4-carbon',
    'z-ai/glm-5.3-flash',
    'anthropic/claude-haiku-5.5',
    'openai/gpt-6-luna-pro',
    'qwen/qwen4-35b-a3b',
    'deepseek/deepseek-v4.1-flash-1214',
  ].includes(m.value),
)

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
  // Match consecutive citation clusters like `[C1][C2]`, `[C1], [C2]`, or `[C1]~[C3]` so same-page markers collapse cleanly
  const parts = text.split(/((?:\[C\d+\](?:[\s,~–—\-]*\[C\d+\])*))/g)
  if (parts.length === 1) return text
  return parts.map((part, idx) => {
    if (/^\[C\d+\]/.test(part)) {
      const ids = Array.from(part.matchAll(/\[(C\d+)\]/g), (m) => m[1])
      const resolved = ids.map((id) => citeMap.get(id)).filter((c): c is CitationRef => Boolean(c))
      if (resolved.length > 0) {
        const grouped = groupCitationsByPage(resolved)
        return (
          <React.Fragment key={`cluster-${idx}`}>
            {grouped.map((g, gIdx) => (
              <GroupedCitationChip key={`${idx}-${g.key}-${gIdx}`} citations={g.items} inline />
            ))}
          </React.Fragment>
        )
      }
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

interface AttachedImageItem {
  id: string
  dataUrl: string
  name: string
}

const MAX_ATTACHED_IMAGES = 4
const MAX_ATTACHED_FILES = 6
const MAX_IMAGE_DIM = 1600
const CHAT_FILE_ACCEPT =
  'image/*,.pdf,.hwp,.hwpx,.txt,.md,.markdown,.docx,.py,.c,.h,.cpp,.cc,.java,.js,.jsx,.ts,.tsx,.go,.rs,.sql,.json,.csv,.tsv,.html,.xml,.yaml,.yml,.sh,.log'

function formatTokenShort(n: number): string {
  if (n >= 1000) return `${(n / 1000).toFixed(1)}K`
  return String(n)
}

function fileToOptimizedDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onerror = () => reject(new Error('이미지를 읽을 수 없습니다.'))
    reader.onload = () => {
      const rawUrl = String(reader.result || '')
      if (!rawUrl.startsWith('data:image/')) {
        reject(new Error('이미지 파일만 첨부할 수 있습니다.'))
        return
      }
      // Keep small PNG/JPEG/WebP lossless without re-encoding
      if (file.size <= 1_200_000 && /^data:image\/(png|jpeg|jpg|webp|gif);base64,/i.test(rawUrl)) {
        resolve(rawUrl)
        return
      }
      const img = new Image()
      img.onerror = () => resolve(rawUrl)
      img.onload = () => {
        const w = img.naturalWidth || img.width
        const h = img.naturalHeight || img.height
        const scale = Math.min(1, MAX_IMAGE_DIM / Math.max(w, h, 1))
        const tw = Math.max(1, Math.round(w * scale))
        const th = Math.max(1, Math.round(h * scale))
        const canvas = document.createElement('canvas')
        canvas.width = tw
        canvas.height = th
        const ctx = canvas.getContext('2d')
        if (!ctx) {
          resolve(rawUrl)
          return
        }
        ctx.fillStyle = '#ffffff'
        ctx.fillRect(0, 0, tw, th)
        ctx.drawImage(img, 0, 0, tw, th)
        resolve(canvas.toDataURL('image/jpeg', 0.88))
      }
      img.src = rawUrl
    }
    reader.readAsDataURL(file)
  })
}

interface ChatPanelProps {
  onClose?: () => void
  dragHandle?: React.ReactNode
}

export const ChatPanel: React.FC<ChatPanelProps> = ({ onClose, dragHandle }) => {
  const health = useWorkspaceStore((s) => s.health)
  const documents = useWorkspaceStore((s) => s.documents)
  const notes = useWorkspaceStore((s) => s.notes)
  const selectedDocIds = useWorkspaceStore((s) => s.selectedDocIds)
  const selectedNoteIds = useWorkspaceStore((s) => s.selectedNoteIds)
  const leftPane = useWorkspaceStore((s) => s.leftPane)
  const sourcePdfOpen = useWorkspaceStore((s) => s.sourcePdfOpen)
  const openNoteInLeft = useWorkspaceStore((s) => s.openNoteInLeft)
  const refreshNotes = useWorkspaceStore((s) => s.refreshNotes)
  const refreshCrops = useWorkspaceStore((s) => s.refreshCrops)
  const bumpNoteRefreshNonce = useWorkspaceStore((s) => s.bumpNoteRefreshNonce)
  const showToast = useWorkspaceStore((s) => s.showToast)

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
  const ragMode = useWorkspaceStore((s) => s.chatRagMode)
  const setRagMode = useWorkspaceStore((s) => s.setChatRagMode)

  const [input, setInput] = useState('')
  const [attachedImages, setAttachedImages] = useState<AttachedImageItem[]>([])
  const [attachedFiles, setAttachedFiles] = useState<ChatAttachmentItem[]>([])
  const [uploadingAttachment, setUploadingAttachment] = useState(false)
  const [dragOverImg, setDragOverImg] = useState(false)
  const [lightboxSrc, setLightboxSrc] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [streamStage, setStreamStage] = useState<string>('')
  const [streamingMsgId, setStreamingMsgId] = useState<string | null>(null)
  const [pendingAuditMsgId, setPendingAuditMsgId] = useState<string | null>(null)
  const [reauditingMsgId, setReauditingMsgId] = useState<string | null>(null)
  const [revertingRevId, setRevertingRevId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  // Slide-over Chat History Drawer state (0px width when closed!)
  const [historyOpen, setHistoryOpen] = useState(false)
  const [historyQuery, setHistoryQuery] = useState('')
  const [renamingSessionId, setRenamingSessionId] = useState<string | null>(null)
  const [renameDraft, setRenameDraft] = useState('')
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const addChatFiles = async (files: FileList | File[]) => {
    const all = Array.from(files)
    if (all.length === 0) return

    const imgFiles = all.filter((f) => f.type.startsWith('image/'))
    const docFiles = all.filter((f) => !f.type.startsWith('image/'))

    if (imgFiles.length > 0) {
      const remaining = MAX_ATTACHED_IMAGES - attachedImages.length
      if (remaining <= 0) {
        setError(`이미지는 한 번에 최대 ${MAX_ATTACHED_IMAGES}장까지 첨부할 수 있습니다.`)
      } else {
        const added: AttachedImageItem[] = []
        for (const f of imgFiles.slice(0, remaining)) {
          try {
            const dataUrl = await fileToOptimizedDataUrl(f)
            added.push({
              id: `img_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
              dataUrl,
              name: f.name || '붙여넣은 이미지',
            })
          } catch (err) {
            setError(err instanceof Error ? err.message : '이미지 처리 중 오류가 발생했습니다.')
          }
        }
        if (added.length > 0) {
          setError(null)
          setAttachedImages((prev) => [...prev, ...added].slice(0, MAX_ATTACHED_IMAGES))
        }
      }
    }

    if (docFiles.length > 0) {
      const remainingDocs = MAX_ATTACHED_FILES - attachedFiles.length
      if (remainingDocs <= 0) {
        setError(`첨부 파일은 한 번에 최대 ${MAX_ATTACHED_FILES}개까지 올릴 수 있습니다.`)
        return
      }
      setUploadingAttachment(true)
      setError(null)
      try {
        for (const f of docFiles.slice(0, remainingDocs)) {
          try {
            const uploaded = await api.uploadChatAttachment(f)
            setAttachedFiles((prev) => [...prev, uploaded].slice(0, MAX_ATTACHED_FILES))
          } catch (err) {
            setError(err instanceof Error ? err.message : `${f.name} 첨부 실패`)
          }
        }
      } finally {
        setUploadingAttachment(false)
      }
    }
  }

  useEffect(() => {
    if (!historyOpen) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setHistoryOpen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [historyOpen])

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

  const currentSessionTitle = useMemo(() => {
    if (!sessionId) return '새 학습 대화'
    return sessions.find((s) => s.session_id === sessionId)?.title || '학습 대화'
  }, [sessionId, sessions])

  const groupedSessions = useMemo(() => {
    const q = historyQuery.trim().toLowerCase()
    const filtered = q
      ? sessions.filter((s) => s.title.toLowerCase().includes(q))
      : sessions
    const buckets: Record<'오늘' | '최근 7일' | '이전', typeof sessions> = {
      오늘: [],
      '최근 7일': [],
      이전: [],
    }
    for (const s of filtered) {
      buckets[getDateBucket(s.updated_at)].push(s)
    }
    return (['오늘', '최근 7일', '이전'] as const)
      .filter((label) => buckets[label].length > 0)
      .map((label) => ({ label, items: buckets[label] }))
  }, [sessions, historyQuery])

  const activeDocCount = scope === 'note' ? 0 : selectedDocIds.length
  const activeNoteCount = scope === 'pdf' ? 0 : selectedNoteIds.length
  const activeSourceTotal = activeDocCount + activeNoteCount
  const hasAnyMaterial = documents.length + notes.length > 0

  const loadSession = async (sid: string) => {
    setSessionId(sid)
    setError(null)
    setHistoryOpen(false)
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
    setHistoryOpen(false)
  }

  const handleRenameSession = async (sid: string) => {
    const clean = renameDraft.trim()
    setRenamingSessionId(null)
    if (!clean) return
    try {
      await api.renameSession(sid, clean)
      const list = await api.listSessions()
      setSessions(list)
    } catch (err) {
      alert(err instanceof Error ? err.message : '대화 제목 수정 실패')
    }
  }

  const handleDeleteSession = async (sid: string, title: string, e: React.MouseEvent) => {
    e.stopPropagation()
    if (!window.confirm(`"${title}" 대화를 삭제할까요?`)) return
    try {
      await api.deleteSession(sid)
      const list = await api.listSessions()
      setSessions(list)
      if (sessionId === sid) {
        setSessionId(null)
        setMessages([])
      }
    } catch (err) {
      alert(err instanceof Error ? err.message : '대화 삭제 실패')
    }
  }

  const sendQuestion = async (rawText: string) => {
    const q = rawText.trim()
    const imgsSnapshot = [...attachedImages]
    const filesSnapshot = [...attachedFiles]
    if ((!q && imgsSnapshot.length === 0 && filesSnapshot.length === 0) || loading || uploadingAttachment) {
      return
    }
    const displayPrompt =
      q ||
      (filesSnapshot.length > 0
        ? '첨부된 파일의 내용을 정확하게 분석하고 핵심 풀이·설명해줘.'
        : '첨부된 이미지를 정밀하게 판독하여 단계별로 풀이·설명해줘.')

    setError(null)
    setLoading(true)
    setStreamStage(
      filesSnapshot.length > 0
        ? '첨부 파일 분석 및 풀이 준비 중...'
        : imgsSnapshot.length > 0
          ? '첨부 이미지 멀티모달 분석 준비 중...'
          : '선택된 소스 탐색 및 리랭킹 중...',
    )

    const tempUserId = `tmp_u_${Date.now()}`
    const tempAsstId = `tmp_a_${Date.now()}`
    const tempUser: QaMessageItem = {
      message_id: tempUserId,
      session_id: sessionId || '',
      role: 'user',
      content_md: displayPrompt,
      images: imgsSnapshot.map((i) => i.dataUrl),
      attachments: filesSnapshot,
      citations: [],
      has_mismatch_warning: false,
      model_used: '',
      created_at: new Date().toISOString(),
    }
    const tempAsst: QaMessageItem = {
      message_id: tempAsstId,
      session_id: sessionId || '',
      role: 'assistant',
      content_md: '',
      citations: [],
      has_mismatch_warning: false,
      model_used: mainModel,
      created_at: new Date().toISOString(),
    }
    setMessages((prev) => [...prev, tempUser, tempAsst])
    setStreamingMsgId(tempAsstId)
    setInput('')
    setAttachedImages([])
    setAttachedFiles([])

    const docIdsPayload = scope === 'note' ? [] : selectedDocIds
    const noteIdsPayload = scope === 'pdf' ? [] : selectedNoteIds

    let resolvedMsgId = tempAsstId
    let streamErrored = false

    const scrollToBottom = () => {
      const el = scrollRef.current
      if (el) el.scrollTop = el.scrollHeight
    }
    requestAnimationFrame(scrollToBottom)

    try {
      await api.streamQa(
        {
          question: q,
          images: imgsSnapshot.map((i) => i.dataUrl),
          attachment_ids: filesSnapshot.map((f) => f.attachment_id),
          session_id: sessionId,
          scope,
          doc_ids: hasAnyMaterial ? docIdsPayload : null,
          note_ids: hasAnyMaterial ? noteIdsPayload : null,
          top_k: 8,
          llm_model: mainModel,
          rag_mode: ragMode,
          enable_python_check: true,
          enable_cross_check: enableCrossCheck,
          auditor_model: enableCrossCheck ? auditorModel : null,
          use_reranker: true,
        },
        {
          onStatus: (st) => {
            setStreamStage(st.message || '')
          },
          onSession: (s) => {
            setSessionId(s.session_id)
            if ((s.user_images && s.user_images.length > 0) || (s.user_attachments && s.user_attachments.length > 0)) {
              setMessages((prev) =>
                prev.map((m) =>
                  m.message_id === tempUserId
                    ? {
                        ...m,
                        images: s.user_images && s.user_images.length > 0 ? s.user_images : m.images,
                        attachments:
                          s.user_attachments && s.user_attachments.length > 0
                            ? s.user_attachments
                            : m.attachments,
                      }
                    : m,
                ),
              )
            }
          },
          onDelta: (chunk) => {
            setStreamStage('')
            setMessages((prev) =>
              prev.map((m) =>
                m.message_id === resolvedMsgId
                  ? { ...m, content_md: m.content_md + chunk }
                  : m,
              ),
            )
            requestAnimationFrame(scrollToBottom)
          },
          onAnswerDone: (data) => {
            setSessionId(data.session_id)
            const prevId = resolvedMsgId
            resolvedMsgId = data.message_id
            setStreamingMsgId(null)
            if (data.cross_check_pending) {
              setPendingAuditMsgId(data.message_id)
            }
            setMessages((prev) =>
              prev.map((m) =>
                m.message_id === prevId
                  ? {
                      ...m,
                      message_id: data.message_id,
                      session_id: data.session_id,
                      content_md: data.answer_md,
                      citations: data.citations,
                      python_check: data.python_check ?? null,
                      note_action_result: data.note_action_result ?? null,
                      retrieval_trace: data.retrieval_trace ?? null,
                      usage: data.usage ?? null,
                      has_mismatch_warning: data.has_mismatch_warning,
                      model_used: data.model_used,
                    }
                  : m,
              ),
            )
            if (data.note_action_result) {
              const nr = data.note_action_result
              refreshNotes().catch(() => undefined)
              refreshCrops().catch(() => undefined)
              bumpNoteRefreshNonce()
              const imgNote =
                nr.added_images.length > 0 ? ` · 이미지 ${nr.added_images.length}장` : ''
              const opLabel =
                nr.operation === 'create' || nr.created_new
                  ? '생성 및 추가됨'
                  : nr.operation === 'update_section'
                    ? '섹션 수정됨'
                    : nr.operation === 'replace_text'
                      ? '문구 수정됨'
                      : nr.operation === 'delete_section'
                        ? '섹션 삭제됨'
                        : '자동 추가됨'
              showToast({
                message: `「${nr.note_title}」 ${opLabel}${imgNote}`,
                actionLabel: '노트 열기',
                onAction: () => openNoteInLeft(nr.note_id),
              })
            }
            api.listSessions().then(setSessions).catch(() => undefined)
          },
          onCrossCheck: (data) => {
            setPendingAuditMsgId(null)
            setStreamStage('')
            setMessages((prev) =>
              prev.map((m) =>
                m.message_id === data.message_id
                  ? { ...m, cross_check: data.cross_check }
                  : m,
              ),
            )
          },
          onError: (detail) => {
            streamErrored = true
            setError(detail)
          },
        },
      )
      if (streamErrored) {
        setMessages((prev) =>
          prev.filter((m) => !(m.message_id === resolvedMsgId && !m.content_md.trim())),
        )
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : '응답 생성에 실패했습니다.')
      setMessages((prev) =>
        prev.filter((m) => !(m.message_id === resolvedMsgId && !m.content_md.trim())),
      )
    } finally {
      setLoading(false)
      setStreamStage('')
      setStreamingMsgId(null)
      setPendingAuditMsgId(null)
    }
  }

  const handleRevertNoteAction = async (messageId: string, revisionId: string) => {
    if (revertingRevId) return
    setRevertingRevId(revisionId)
    try {
      const res = await api.revertNoteRevision(revisionId)
      setMessages((prev) =>
        prev.map((m) =>
          m.message_id === messageId && m.note_action_result
            ? { ...m, note_action_result: { ...m.note_action_result, reverted: true } }
            : m,
        ),
      )
      await refreshNotes()
      bumpNoteRefreshNonce()
      showToast({
        message: res.deleted_created_note
          ? `새로 생성된 「${res.note_title}」 노트를 삭제해 되돌렸습니다.`
          : `「${res.note_title}」 변경 직전 상태로 복원했습니다.`,
        actionLabel: res.deleted_created_note ? undefined : '노트 열기',
        onAction: res.deleted_created_note ? undefined : () => openNoteInLeft(res.note_id),
      })
    } catch (err) {
      alert(err instanceof Error ? err.message : '되돌리기 실패')
    } finally {
      setRevertingRevId(null)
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
    <div style={{ backgroundColor: 'var(--paper-bg)' }} className="relative flex h-full flex-col overflow-hidden">
      {/* Smooth Animated Slide-Over Chat History Sidebar (Claude/ChatGPT style · 0px when closed) */}
      <div
        className={`absolute inset-0 z-30 flex transition-opacity duration-200 ${
          historyOpen ? 'opacity-100 pointer-events-auto' : 'opacity-0 pointer-events-none'
        }`}
        aria-hidden={!historyOpen}
      >
        <aside
          style={{
            backgroundColor: 'var(--paper-surface)',
            borderColor: 'var(--border-strong)',
            boxShadow: 'var(--shadow-float)',
          }}
          className={`flex h-full w-72 max-w-[86%] flex-col border-r transition-transform duration-200 ease-out ${
            historyOpen ? 'translate-x-0' : '-translate-x-full'
          }`}
        >
          {/* Drawer Header */}
          <div
            style={{
              backgroundColor: 'var(--paper-bg)',
              borderColor: 'var(--border-hairline)',
            }}
            className="flex items-center justify-between gap-2 border-b px-3 py-2.5"
          >
            <span
              style={{ color: 'var(--ink-primary)' }}
              className="inline-flex items-center gap-1.5 text-[13px] font-bold"
            >
              <History className="h-4 w-4" style={{ color: 'var(--accent-primary)' }} />
              이전 대화
              <span
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent-primary)',
                }}
                className="rounded-full px-1.5 py-0 text-[10.5px] font-bold"
              >
                {sessions.length}
              </span>
            </span>
            <button
              type="button"
              onClick={() => setHistoryOpen(false)}
              style={{ color: 'var(--ink-secondary)' }}
              className="rounded-md p-1 hover:bg-black/10 cursor-pointer"
              title="대화 목록 닫기 (Esc)"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {/* Primary New Chat + Instant Search */}
          <div className="p-2.5 space-y-2 border-b" style={{ borderColor: 'var(--border-hairline)' }}>
            <button
              type="button"
              onClick={startNewChat}
              style={{ backgroundColor: 'var(--accent-primary)', color: '#ffffff' }}
              className="flex w-full items-center justify-center gap-1.5 rounded-xl py-2.5 text-[12.5px] font-semibold shadow-2xs hover:opacity-92 transition cursor-pointer"
            >
              <Plus className="h-4 w-4" />
              새 학습 대화 시작
            </button>
            <div
              style={{
                backgroundColor: 'var(--paper-bg)',
                borderColor: 'var(--border-hairline)',
              }}
              className="flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 focus-within:border-blue-500/50"
            >
              <Search className="h-3.5 w-3.5 shrink-0 opacity-50" />
              <input
                value={historyQuery}
                onChange={(e) => setHistoryQuery(e.target.value)}
                placeholder="대화 제목 검색..."
                style={{ color: 'var(--ink-primary)' }}
                className="min-w-0 flex-1 bg-transparent text-xs focus:outline-none"
              />
              {historyQuery && (
                <button
                  type="button"
                  onClick={() => setHistoryQuery('')}
                  className="text-stone-400 hover:text-stone-700 cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </div>

          {/* Date-Grouped Conversations */}
          <div className="flex-1 overflow-y-auto p-2 space-y-3.5">
            {groupedSessions.length === 0 ? (
              <div className="py-10 text-center space-y-1.5 px-3">
                <MessageSquare className="mx-auto h-6 w-6 opacity-25" />
                <p style={{ color: 'var(--ink-muted)' }} className="text-xs">
                  {historyQuery ? '일치하는 대화가 없습니다' : '저장된 이전 대화가 없습니다'}
                </p>
              </div>
            ) : (
              groupedSessions.map((grp) => (
                <div key={grp.label} className="space-y-1">
                  <div
                    style={{ color: 'var(--ink-muted)' }}
                    className="px-2 text-[11px] font-bold tracking-wide"
                  >
                    {grp.label}
                  </div>
                  {grp.items.map((s) => {
                    const active = s.session_id === sessionId
                    const isRenaming = renamingSessionId === s.session_id
                    const relTime = formatRelativeTime(s.updated_at)
                    return (
                      <div
                        key={s.session_id}
                        onClick={() => !isRenaming && loadSession(s.session_id)}
                        style={
                          active
                            ? {
                                backgroundColor: 'var(--accent-soft)',
                                borderColor: 'var(--accent-border)',
                                borderLeftColor: 'var(--accent-primary)',
                                color: 'var(--accent-primary)',
                              }
                            : {
                                borderColor: 'transparent',
                                color: 'var(--ink-primary)',
                              }
                        }
                        className={`group flex items-center gap-2 rounded-lg border px-2.5 py-2 hover:bg-black/[0.04] transition cursor-pointer ${
                          active ? 'border-l-[3px]' : ''
                        }`}
                      >
                        <MessageSquare
                          className="h-3.5 w-3.5 shrink-0 opacity-60"
                          style={active ? { color: 'var(--accent-primary)', opacity: 1 } : undefined}
                        />
                        {isRenaming ? (
                          <form
                            onSubmit={(e) => {
                              e.preventDefault()
                              handleRenameSession(s.session_id)
                            }}
                            onClick={(e) => e.stopPropagation()}
                            className="flex flex-1 items-center gap-1 min-w-0"
                          >
                            <input
                              value={renameDraft}
                              onChange={(e) => setRenameDraft(e.target.value)}
                              autoFocus
                              onBlur={() => handleRenameSession(s.session_id)}
                              className="min-w-0 flex-1 rounded border border-blue-500/45 bg-white px-1.5 py-0.5 text-xs focus:outline-none"
                            />
                            <button
                              type="submit"
                              className="rounded p-0.5 text-blue-600 hover:bg-blue-50 cursor-pointer"
                            >
                              <Check className="h-3.5 w-3.5" />
                            </button>
                          </form>
                        ) : (
                          <>
                            <div className="min-w-0 flex-1">
                              <div className="flex items-center gap-1.5">
                                <span
                                  className={`truncate text-[13px] leading-snug ${
                                    active ? 'font-bold' : 'font-medium'
                                  }`}
                                >
                                  {s.title}
                                </span>
                                {active && (
                                  <span
                                    style={{
                                      backgroundColor: 'var(--accent-primary)',
                                      color: '#ffffff',
                                    }}
                                    className="shrink-0 rounded px-1 py-0 text-[9.5px] font-bold"
                                  >
                                    현재
                                  </span>
                                )}
                              </div>
                              <div
                                style={{ color: 'var(--ink-muted)' }}
                                className="mt-0.5 flex items-center gap-1.5 text-[10.5px]"
                              >
                                {relTime && <span>{relTime}</span>}
                                {typeof s.message_count === 'number' && (
                                  <span>· 메시지 {s.message_count}개</span>
                                )}
                              </div>
                            </div>
                            <div className="flex items-center gap-0.5 shrink-0">
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation()
                                  setRenamingSessionId(s.session_id)
                                  setRenameDraft(s.title)
                                }}
                                className="touch-reveal rounded p-1 text-stone-400 hover:text-stone-700 cursor-pointer"
                                title="제목 변경"
                              >
                                <Pencil className="h-3.5 w-3.5" />
                              </button>
                              <button
                                type="button"
                                onClick={(e) => handleDeleteSession(s.session_id, s.title, e)}
                                className="touch-reveal rounded p-1 text-stone-400 hover:text-rose-600 cursor-pointer"
                                title="대화 삭제"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          </>
                        )}
                      </div>
                    )
                  })}
                </div>
              ))
            )}
          </div>
        </aside>
        <div
          className="flex-1 bg-black/25 backdrop-blur-[1px]"
          onClick={() => setHistoryOpen(false)}
        />
      </div>

      {/* Clear Chat Header: [☰ 목록] · Current Title · [+ 새 대화] */}
      <div
        style={{
          backgroundColor: 'var(--paper-bg)',
          borderColor: 'var(--border-hairline)',
        }}
        className="flex items-center justify-between gap-2 border-b px-3 py-2 shrink-0"
      >
        <div className="flex items-center gap-1.5 min-w-0">
          {dragHandle}
          <button
            type="button"
            onClick={() => setHistoryOpen((v) => !v)}
            style={
              historyOpen
                ? {
                    backgroundColor: 'var(--accent-primary)',
                    borderColor: 'var(--accent-primary)',
                    color: '#ffffff',
                  }
                : {
                    backgroundColor: 'var(--paper-surface)',
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--ink-primary)',
                  }
            }
            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold hover:border-stone-400 transition cursor-pointer whitespace-nowrap"
            title="이전 대화 사이드바 열기/닫기"
          >
            <Menu className="h-3.5 w-3.5 shrink-0" />
            <span>목록</span>
            {sessions.length > 0 && (
              <span
                style={
                  historyOpen
                    ? { backgroundColor: 'rgba(255,255,255,0.2)', color: '#fff' }
                    : { backgroundColor: 'var(--paper-muted)', color: 'var(--ink-secondary)' }
                }
                className="rounded-full px-1.5 py-0 text-[10px] font-bold"
              >
                {sessions.length}
              </span>
            )}
          </button>

          <button
            type="button"
            onClick={() => setHistoryOpen(true)}
            style={{ color: 'var(--ink-primary)' }}
            className="min-w-0 max-w-[210px] truncate rounded-md px-1.5 py-1 text-left text-[13px] font-semibold hover:bg-black/5 transition cursor-pointer"
            title={`${currentSessionTitle} (클릭하여 이전 대화 전환)`}
          >
            {currentSessionTitle}
          </button>

          <button
            type="button"
            onClick={startNewChat}
            style={{
              borderColor: 'var(--border-hairline)',
              backgroundColor: 'var(--paper-surface)',
              color: 'var(--ink-secondary)',
            }}
            className="inline-flex shrink-0 items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium hover:border-stone-400 transition cursor-pointer whitespace-nowrap"
            title="새 대화 시작"
          >
            <Plus className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">새 대화</span>
          </button>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {/* Quiet Selected Source Scope Indicator */}
          <span
            style={
              activeSourceTotal > 0
                ? {
                    backgroundColor: 'var(--accent-soft)',
                    color: 'var(--accent-primary)',
                  }
                : {
                    backgroundColor: 'var(--paper-muted)',
                    color: 'var(--ink-secondary)',
                  }
            }
            className="hidden sm:inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold whitespace-nowrap shrink-0"
          >
            {activeSourceTotal > 0
              ? `선택 소스 · 참고 ${activeDocCount} · 노트 ${activeNoteCount}`
              : '일반·직접 풀이 모드'}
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
      <div ref={scrollRef} className="flex-1 overflow-auto px-4 py-6">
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
              const userImgs = msg.images || []
              const userAtts = msg.attachments || []
              return (
                <div key={msg.message_id} className="flex justify-end">
                  <div
                    style={{
                      backgroundColor: 'var(--accent-primary)',
                      color: '#ffffff',
                    }}
                    className="max-w-[82%] rounded-2xl rounded-br-sm px-4 py-2.5 text-sm leading-relaxed whitespace-pre-wrap shadow-2xs space-y-2"
                  >
                    {userAtts.length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {userAtts.map((att) => (
                          <a
                            key={att.attachment_id}
                            href={att.url}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex items-center gap-1.5 rounded-lg bg-white/15 px-2.5 py-1 text-[11.5px] font-medium text-white hover:bg-white/25 transition"
                            title="첨부 파일 열기 (자료함 미저장 임시 파일)"
                          >
                            {att.kind === 'code' ? (
                              <FileCode2 className="h-3.5 w-3.5 shrink-0" />
                            ) : (
                              <FileText className="h-3.5 w-3.5 shrink-0" />
                            )}
                            <span className="max-w-[180px] truncate">{att.filename}</span>
                            {att.page_count ? (
                              <span className="text-[10px] opacity-80">{att.page_count}p</span>
                            ) : null}
                          </a>
                        ))}
                      </div>
                    )}
                    {userImgs.length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {userImgs.map((src, iIdx) => (
                          <button
                            key={`${msg.message_id}-img-${iIdx}`}
                            type="button"
                            onClick={() => setLightboxSrc(src)}
                            className="group relative overflow-hidden rounded-lg border border-white/25 bg-black/10 cursor-zoom-in"
                            title="클릭해 크게 보기"
                          >
                            <img
                              src={src}
                              alt={`첨부 이미지 ${iIdx + 1}`}
                              className="max-h-44 max-w-[220px] object-contain transition group-hover:opacity-95"
                            />
                          </button>
                        ))}
                      </div>
                    )}
                    {msg.content_md && <div>{msg.content_md}</div>}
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
                {msg.retrieval_trace &&
                  (msg.retrieval_trace.mode === 'agentic' ||
                    msg.retrieval_trace.mode === 'compute_solve') && (
                    <RetrievalTraceInline trace={msg.retrieval_trace} />
                  )}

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
                    {groupCitationsByPage(msg.citations).map((grp) => (
                      <GroupedCitationChip
                        key={`${msg.message_id}-${grp.key}`}
                        citations={grp.items}
                      />
                    ))}
                  </div>
                )}

                {msg.note_action_result && (
                  <NoteActionResultCard
                    result={msg.note_action_result}
                    reverting={
                      Boolean(msg.note_action_result.revision_id) &&
                      revertingRevId === msg.note_action_result.revision_id
                    }
                    onOpenNote={openNoteInLeft}
                    onRevert={
                      msg.note_action_result.revision_id
                        ? () =>
                            handleRevertNoteAction(
                              msg.message_id,
                              msg.note_action_result!.revision_id!,
                            )
                        : undefined
                    }
                  />
                )}

                {msg.python_check && <PythonCheckInline result={msg.python_check} />}
                {pendingAuditMsgId === msg.message_id && !msg.cross_check && (
                  <div
                    style={{
                      backgroundColor: 'var(--accent-soft)',
                      borderColor: 'var(--accent-border)',
                      color: 'var(--accent-primary)',
                    }}
                    className="flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium"
                  >
                    <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" />
                    <span>
                      이종 모델({getShortModelName(auditorModel)}) 교차 감수 진행 중… 답변과 출처는 지금 바로 확인하실 수 있습니다.
                    </span>
                  </div>
                )}
                {msg.cross_check && (
                  <CrossCheckInline
                    result={msg.cross_check}
                    mainModelName={getShortModelName(msg.model_used || mainModel)}
                    geminiConfigured={Boolean(health?.keys_configured?.gemini)}
                    busy={reauditingMsgId === msg.message_id}
                    onReaudit={(m) => handleReaudit(idx, m)}
                  />
                )}

                {streamingMsgId !== msg.message_id ? (
                  <div
                    style={{ color: 'var(--ink-muted)' }}
                    className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px]"
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <span>{msg.model_used || mainModel}</span>
                      {msg.usage && msg.usage.total_tokens > 0 && (
                        <span
                          style={{
                            backgroundColor: 'var(--paper-muted)',
                            color: 'var(--ink-secondary)',
                          }}
                          className="rounded px-1.5 py-0 text-[10px] tabular-nums"
                          title={`입력 ${msg.usage.request_tokens.toLocaleString()} · 출력 ${msg.usage.response_tokens.toLocaleString()} 토큰`}
                        >
                          {formatTokenShort(msg.usage.request_tokens)}→{formatTokenShort(msg.usage.response_tokens)} tok
                        </span>
                      )}
                      {msg.usage?.tool_calls && msg.usage.tool_calls.length > 0 && (
                        <span
                          style={{
                            backgroundColor: 'var(--accent-soft)',
                            color: 'var(--accent-primary)',
                          }}
                          className="rounded px-1.5 py-0 text-[10px] font-medium"
                          title={`실행된 도구: ${msg.usage.tool_calls.join(', ')}`}
                        >
                          도구 {msg.usage.tool_calls.length}회
                        </span>
                      )}
                    </div>
                    <div className="flex items-center gap-2">
                      {!msg.cross_check && pendingAuditMsgId !== msg.message_id && (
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
                      <SaveToNotePopover
                        payload={{
                          kind: 'section',
                          heading:
                            [...messages.slice(0, idx)]
                              .reverse()
                              .find((m) => m.role === 'user')
                              ?.content_md.slice(0, 48) || '학습 정리 발췌',
                          markdown: msg.content_md,
                          citations: msg.citations,
                        }}
                        placement="top"
                      />
                    </div>
                  </div>
                ) : (
                  <div
                    style={{ color: 'var(--accent-primary)' }}
                    className="flex items-center gap-2 pt-1 text-xs font-medium"
                  >
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    <span>
                      {streamStage || `${getShortModelName(mainModel)} 실시간 작성 중...`}
                    </span>
                  </div>
                )}
              </article>
            )
          })}

          {loading && !streamingMsgId && streamStage && (
            <div
              style={{ color: 'var(--ink-secondary)' }}
              className="flex items-center gap-2 px-1 text-xs"
            >
              <Loader2 className="h-4 w-4 animate-spin" style={{ color: 'var(--accent-primary)' }} />
              {streamStage}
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

      {/* Unified Floating Composer wired to NotebookLM Checkboxes + Multimodal Image Paste/Drop */}
      <div className="px-4 pb-4 pt-2">
        <form
          onSubmit={(e) => {
            e.preventDefault()
            sendQuestion(input)
          }}
          onDragOver={(e) => {
            if (Array.from(e.dataTransfer.types).includes('Files')) {
              e.preventDefault()
              setDragOverImg(true)
            }
          }}
          onDragLeave={() => setDragOverImg(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragOverImg(false)
            if (e.dataTransfer.files?.length) {
              addChatFiles(e.dataTransfer.files)
            }
          }}
          style={{
            backgroundColor: dragOverImg ? 'var(--accent-soft)' : 'var(--paper-surface)',
            borderColor: dragOverImg ? 'var(--accent-primary)' : 'var(--border-strong)',
          }}
          className={`${centeredWidth} @container rounded-2xl border shadow-xs p-2.5 space-y-2 transition-colors ${
            dragOverImg ? 'border-dashed' : ''
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept={CHAT_FILE_ACCEPT}
            multiple
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.length) {
                addChatFiles(e.target.files)
              }
              e.target.value = ''
            }}
          />

          {(attachedImages.length > 0 || attachedFiles.length > 0 || uploadingAttachment) && (
            <div className="flex flex-wrap items-center gap-2 px-1.5 pt-0.5">
              {attachedImages.map((img) => (
                <div
                  key={img.id}
                  style={{ borderColor: 'var(--border-strong)' }}
                  className="group relative h-16 w-16 overflow-hidden rounded-xl border bg-white shadow-2xs"
                >
                  <img
                    src={img.dataUrl}
                    alt={img.name}
                    onClick={() => setLightboxSrc(img.dataUrl)}
                    className="h-full w-full object-cover cursor-zoom-in"
                  />
                  <button
                    type="button"
                    onClick={() =>
                      setAttachedImages((prev) => prev.filter((item) => item.id !== img.id))
                    }
                    className="absolute right-0.5 top-0.5 rounded-full bg-black/65 p-0.5 text-white hover:bg-black cursor-pointer"
                    title="이미지 제거"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
              ))}
              {attachedFiles.map((att) => (
                <div
                  key={att.attachment_id}
                  style={{
                    backgroundColor: 'var(--paper-bg)',
                    borderColor: 'var(--accent-border)',
                    color: 'var(--ink-primary)',
                  }}
                  className="inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-[11.5px] font-medium shadow-2xs"
                >
                  {att.kind === 'code' ? (
                    <FileCode2 className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--accent-primary)' }} />
                  ) : (
                    <FileText className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--accent-primary)' }} />
                  )}
                  <span className="max-w-[160px] truncate" title={att.filename}>
                    {att.filename}
                  </span>
                  {att.page_count ? (
                    <span style={{ color: 'var(--ink-muted)' }} className="text-[10.5px]">
                      {att.page_count}p
                    </span>
                  ) : null}
                  <button
                    type="button"
                    onClick={() =>
                      setAttachedFiles((prev) =>
                        prev.filter((item) => item.attachment_id !== att.attachment_id),
                      )
                    }
                    className="rounded-full p-0.5 text-stone-400 hover:text-rose-600 cursor-pointer"
                    title="첨부 제거"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
              ))}
              {uploadingAttachment && (
                <span
                  style={{ color: 'var(--accent-primary)' }}
                  className="inline-flex items-center gap-1 text-[11px] font-medium"
                >
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  파일 분석 중...
                </span>
              )}
              {!uploadingAttachment && (
                <span style={{ color: 'var(--ink-muted)' }} className="text-[10.5px]">
                  임시 질문 첨부 (자료함 미저장)
                </span>
              )}
            </div>
          )}

          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onPaste={(e) => {
              const items = e.clipboardData?.items
              if (!items) return
              const imgFiles: File[] = []
              for (const item of Array.from(items)) {
                if (item.type.startsWith('image/')) {
                  const f = item.getAsFile()
                  if (f) imgFiles.push(f)
                }
              }
              if (imgFiles.length > 0) {
                e.preventDefault()
                addChatFiles(imgFiles)
              }
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                sendQuestion(input)
              }
            }}
            rows={2}
            placeholder="질문하거나 문제 PDF·HWP/HWPX·코드·사진을 붙여넣기/드래그하세요... (Shift+Enter 줄바꿈)"
            style={{ color: 'var(--ink-primary)' }}
            className="w-full resize-none bg-transparent px-2 py-1 text-[15px] leading-relaxed focus:outline-none"
          />

          <div
            style={{ borderColor: 'var(--border-hairline)' }}
            className="flex items-center justify-between gap-2 border-t pt-2"
          >
            {/* Far-left: Ad-hoc File/Image Attach + Cross-check toggle + Unified Compact Model Pair Popover */}
            <div className="flex items-center gap-1.5 min-w-0 text-xs">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                style={
                  attachedImages.length + attachedFiles.length > 0
                    ? {
                        backgroundColor: 'var(--accent-soft)',
                        borderColor: 'var(--accent-border)',
                        color: 'var(--accent-primary)',
                      }
                    : {
                        backgroundColor: 'var(--paper-bg)',
                        borderColor: 'var(--border-hairline)',
                        color: 'var(--ink-secondary)',
                      }
                }
                className="inline-flex shrink-0 items-center gap-1 rounded-lg border px-2 py-1.5 text-[11.5px] font-semibold transition hover:brightness-95 cursor-pointer whitespace-nowrap"
                title="문제 PDF·HWP·HWPX·DOCX·코드·텍스트·이미지 첨부 (최대 100MB · 자료함 미저장 · 드래그/Ctrl+V 가능)"
              >
                <Paperclip className="h-3.5 w-3.5 shrink-0" />
                <span className="hidden @[520px]:inline">파일·이미지</span>
                {attachedImages.length + attachedFiles.length > 0 && (
                  <span className="font-bold">
                    {attachedImages.length + attachedFiles.length}
                  </span>
                )}
              </button>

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
                className="inline-flex shrink-0 items-center gap-1 rounded-lg border px-2 py-1.5 text-[11.5px] font-semibold transition hover:brightness-95 cursor-pointer whitespace-nowrap"
                title={enableCrossCheck ? '이종 모델 교차 검증 켜짐 (클릭해 끄기)' : '이종 모델 교차 검증 꺼짐 (클릭해 켜기)'}
              >
                <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
                <span className="hidden @[480px]:inline">교차검증</span>
                <span className="hidden @[360px]:inline @[480px]:hidden">교차</span>
              </button>

              <ModelPairPopover
                mainModel={mainModel}
                auditorModel={auditorModel}
                enableCrossCheck={enableCrossCheck}
                ragMode={ragMode}
                onChangeMain={handleChangeMainModel}
                onChangeAuditor={setAuditorModel}
                onToggleCrossCheck={setEnableCrossCheck}
                onChangeRagMode={setRagMode}
              />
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
                disabled={
                  loading ||
                  uploadingAttachment ||
                  (!input.trim() && attachedImages.length === 0 && attachedFiles.length === 0)
                }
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

      {/* Lightbox Modal for Enlarging Attached Chat Images */}
      {lightboxSrc && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs"
          onClick={() => setLightboxSrc(null)}
        >
          <div className="relative max-h-[90vh] max-w-[90vw]" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              onClick={() => setLightboxSrc(null)}
              className="absolute -right-3 -top-3 rounded-full bg-white p-1.5 text-stone-700 shadow-lg hover:bg-stone-100 cursor-pointer"
              title="닫기"
            >
              <X className="h-4 w-4" />
            </button>
            <img
              src={lightboxSrc}
              alt="첨부 이미지 확대 보기"
              className="max-h-[85vh] max-w-[85vw] rounded-xl bg-white object-contain shadow-2xl"
            />
          </div>
        </div>
      )}
    </div>
  )
}

const CrossCheckInline: React.FC<{
  result: CrossCheckResult
  mainModelName?: string
  geminiConfigured?: boolean
  busy?: boolean
  onReaudit?: (targetModel: string) => void
}> = ({ result, mainModelName = '메인', geminiConfigured, busy, onReaudit }) => {
  const claims = result.claims || []
  const hasNonMatch = claims.some((c) => c.status !== 'match')
  const [expanded, setExpanded] = useState(result.verdict !== 'pass' || hasNonMatch)

  const palette =
    result.verdict === 'pass'
      ? { bg: 'var(--ok-bg)', border: 'var(--ok-border)', ink: 'var(--ok-ink)', label: '교차 검증 일치' }
      : result.verdict === 'warn'
        ? { bg: 'var(--warn-bg)', border: 'var(--warn-border)', ink: 'var(--warn-ink)', label: '보완 확인 필요' }
        : { bg: 'var(--danger-bg)', border: 'var(--danger-border)', ink: 'var(--danger-ink)', label: '오개념·충돌 주의' }

  const auditorShort = getShortModelName(result.auditor_model || '감수')
  const altModel =
    geminiConfigured && !result.auditor_model.includes('helium')
      ? 'gemini/gemini-helium'
      : result.auditor_model.includes('glm')
        ? 'qwen/qwen4-35b-a3b'
        : 'z-ai/glm-5.3-flash'
  const altLabel = altModel.includes('helium')
    ? 'Helium 재감수'
    : altModel.includes('qwen')
      ? 'Qwen 재감수'
      : 'GLM 재감수'

  return (
    <div
      style={{
        backgroundColor: palette.bg,
        borderColor: palette.border,
        color: palette.ink,
      }}
      className="rounded-xl border px-3 py-2 text-xs space-y-2"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="flex flex-wrap items-center gap-1.5 font-semibold text-left cursor-pointer"
        >
          {result.verdict === 'pass' ? (
            <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
          ) : (
            <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
          )}
          <span>{palette.label}</span>
          {result.independent_mode && (
            <span className="rounded-full bg-white/75 px-1.5 py-0 text-[10px] font-bold border border-black/10">
              독립 검증
            </span>
          )}
          <span className="font-normal opacity-80">
            · {auditorShort}
            {claims.length > 0 ? ` · ${claims.length}항목` : ''}
            {result.re_retrieved_count ? ` · 원문 재검색 ${result.re_retrieved_count}건` : ''}
          </span>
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
            {altLabel}
          </button>
        )}
      </div>

      {expanded && (
        <div className="space-y-2 pt-0.5 text-[12px] leading-relaxed">
          {result.summary && <p>{result.summary}</p>}
          {result.error_message && <p className="opacity-85">{result.error_message}</p>}

          {/* Claim-by-Claim Independent Comparison Table */}
          {claims.length > 0 && (
            <div className="overflow-x-auto rounded-lg border border-black/10 bg-white/85">
              <table className="w-full border-collapse text-left text-[11.5px]">
                <thead>
                  <tr
                    style={{
                      backgroundColor: 'var(--paper-muted)',
                      color: 'var(--ink-secondary)',
                    }}
                    className="border-b border-black/10"
                  >
                    <th className="px-2.5 py-1.5 font-bold">검증 항목</th>
                    <th className="px-2.5 py-1.5 font-bold">{mainModelName}</th>
                    <th className="px-2.5 py-1.5 font-bold">{auditorShort}</th>
                    <th className="px-2.5 py-1.5 font-bold whitespace-nowrap">판정</th>
                  </tr>
                </thead>
                <tbody style={{ color: 'var(--ink-primary)' }}>
                  {claims.map((cl, idx) => {
                    const badge =
                      cl.status === 'match'
                        ? { bg: 'var(--ok-bg)', ink: 'var(--ok-ink)', border: 'var(--ok-border)', text: '일치' }
                        : cl.status === 'verify_source'
                          ? { bg: 'var(--danger-bg)', ink: 'var(--danger-ink)', border: 'var(--danger-border)', text: '원문 확인' }
                          : { bg: 'var(--warn-bg)', ink: 'var(--warn-ink)', border: 'var(--warn-border)', text: '보완 필요' }
                    const evList = cl.evidence_citations || []
                    return (
                      <tr key={`${cl.topic}-${idx}`} className="border-t border-black/5 align-top">
                        <td className="px-2.5 py-1.5 font-semibold">{cl.topic}</td>
                        <td className="px-2.5 py-1.5">{cl.main_stance}</td>
                        <td className="px-2.5 py-1.5">{cl.auditor_stance}</td>
                        <td className="px-2.5 py-1.5 space-y-1">
                          <span
                            style={{
                              backgroundColor: badge.bg,
                              color: badge.ink,
                              borderColor: badge.border,
                            }}
                            className="inline-block whitespace-nowrap rounded-full border px-2 py-0.5 text-[10.5px] font-bold"
                          >
                            {badge.text}
                          </span>
                          {cl.note && (
                            <div style={{ color: 'var(--ink-secondary)' }} className="text-[10.5px] leading-snug">
                              {cl.note}
                            </div>
                          )}
                          {evList.length > 0 && (
                            <div className="flex flex-wrap gap-1 pt-0.5">
                              {evList.map((ev, eIdx) => (
                                <CitationChip key={`ev-${idx}-${eIdx}`} citation={ev} inline />
                              ))}
                            </div>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}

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

const RetrievalTraceInline: React.FC<{ trace: RetrievalTrace }> = ({ trace }) => {
  const [open, setOpen] = useState(false)
  const isCompute = trace.mode === 'compute_solve'
  return (
    <div
      style={{
        backgroundColor: 'var(--paper-bg)',
        borderColor: 'var(--border-hairline)',
        color: 'var(--ink-secondary)',
      }}
      className="rounded-xl border px-3 py-1.5 text-[11.5px]"
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between gap-2 text-left cursor-pointer"
      >
        <span className="inline-flex flex-wrap items-center gap-1.5 font-semibold min-w-0">
          {isCompute ? (
            <Terminal className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--accent-primary)' }} />
          ) : (
            <Sparkles className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--accent-primary)' }} />
          )}
          <span style={{ color: 'var(--accent-primary)' }}>
            {isCompute ? '직접 풀이 모드' : '심층 탐색'}
          </span>
          <span className="font-normal opacity-80">
            {isCompute
              ? `· Python 실행 검산 + 독립 교차검증${trace.total_unique_hits > 0 ? ` · 참고 ${trace.total_unique_hits}건` : ''}`
              : `· ${trace.axes.length}개 축 · 근거 ${trace.total_unique_hits}건${trace.supplement_rounds > 0 ? ` · 보충 재검색 ${trace.supplement_rounds}회` : ''}`}
          </span>
        </span>
        {open ? <ChevronUp className="h-3.5 w-3.5 shrink-0" /> : <ChevronDown className="h-3.5 w-3.5 shrink-0" />}
      </button>

      {open && (
        <div
          style={{ borderColor: 'var(--border-hairline)' }}
          className="mt-2 border-t pt-2 space-y-1.5 text-[11px]"
        >
          {trace.reason && <p className="leading-relaxed">{trace.reason}</p>}
          {trace.axes.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {trace.axes.map((ax, i) => (
                <span
                  key={`${ax.label}-${i}`}
                  style={
                    ax.supplemented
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
                  className="inline-flex items-center gap-1 rounded-lg border px-2 py-0.5"
                  title={
                    ax.supplemented && ax.supplement_query
                      ? `1차: ${ax.query}\n보충: ${ax.supplement_query}`
                      : `검색어: ${ax.query}`
                  }
                >
                  <span className="font-semibold">{ax.label}</span>
                  <span className="opacity-75">{ax.hit_count}건</span>
                  {ax.supplemented && <span className="text-[10px] font-bold">·보충</span>}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

const NoteActionResultCard: React.FC<{
  result: NoteActionResult
  reverting?: boolean
  onOpenNote: (noteId: string) => void
  onRevert?: () => void
}> = ({ result, reverting, onOpenNote, onRevert }) => {
  const isReverted = Boolean(result.reverted)
  const badgeText = isReverted
    ? '되돌림 완료'
    : result.operation === 'create' || result.created_new
      ? '새 노트 생성'
      : result.operation === 'update_section'
        ? '섹션 수정 완료'
        : result.operation === 'replace_text'
          ? '문구 수정 완료'
          : result.operation === 'delete_section'
            ? '섹션 삭제 완료'
            : '자동 추가 완료'

  return (
    <div
      style={
        isReverted
          ? {
              backgroundColor: 'var(--paper-muted)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-muted)',
            }
          : {
              backgroundColor: 'var(--accent-soft)',
              borderColor: 'var(--accent-border)',
              color: 'var(--accent-primary)',
            }
      }
      className="rounded-xl border px-3.5 py-2.5 text-xs space-y-2 transition-colors"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <BookOpen className="h-4 w-4 shrink-0" />
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5 font-semibold">
              <span className={`truncate ${isReverted ? 'line-through opacity-75' : ''}`}>
                「{result.note_title}」
              </span>
              <span
                style={
                  isReverted
                    ? { backgroundColor: 'var(--border-strong)', color: 'var(--ink-secondary)' }
                    : { backgroundColor: 'var(--accent-primary)', color: '#ffffff' }
                }
                className="rounded-full px-1.5 py-0.5 text-[10px] font-bold"
              >
                {badgeText}
              </span>
            </div>
            <div className="text-[11px] opacity-80 truncate">
              {result.section_heading}
              {result.added_citations_count > 0 && ` · 출처 ${result.added_citations_count}개`}
              {result.added_images.length > 0 && ` · 캡쳐/이미지 ${result.added_images.length}장`}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {onRevert && !isReverted && (
            <button
              type="button"
              disabled={reverting}
              onClick={onRevert}
              style={{
                backgroundColor: 'var(--paper-surface)',
                borderColor: 'var(--border-strong)',
                color: 'var(--ink-secondary)',
              }}
              className="inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11.5px] font-semibold hover:bg-black/5 disabled:opacity-45 transition cursor-pointer"
              title="이 AI 변경 사항을 실행 직전 상태로 원복"
            >
              {reverting ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <RotateCcw className="h-3 w-3" />
              )}
              되돌리기
            </button>
          )}
          {!(isReverted && result.created_new) && (
            <button
              type="button"
              onClick={() => onOpenNote(result.note_id)}
              style={{
                backgroundColor: 'var(--paper-surface)',
                borderColor: isReverted ? 'var(--border-hairline)' : 'var(--accent-border)',
                color: isReverted ? 'var(--ink-secondary)' : 'var(--accent-primary)',
              }}
              className="inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11.5px] font-semibold hover:brightness-95 transition cursor-pointer"
            >
              <ExternalLink className="h-3 w-3" />
              노트 열기
            </button>
          )}
        </div>
      </div>

      {!isReverted && result.added_images.length > 0 && (
        <div className="flex gap-2 overflow-x-auto pb-0.5">
          {result.added_images.map((img) => (
            <button
              key={img.crop_id}
              type="button"
              onClick={() =>
                pdfBridge.openCitation({
                  docId: img.doc_id,
                  docName: img.doc_name,
                  page: img.page,
                  bbox: img.bbox,
                  blockId: img.block_id ?? null,
                  quote: img.label,
                })
              }
              style={{
                backgroundColor: 'var(--paper-surface)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--ink-primary)',
              }}
              className="group flex w-36 shrink-0 flex-col overflow-hidden rounded-lg border text-left hover:shadow-xs transition cursor-pointer"
              title="클릭하여 원본 PDF 페이지로 이동"
            >
              <div className="relative h-20 w-full bg-stone-100 overflow-hidden flex items-center justify-center">
                <img
                  src={img.image_url}
                  alt={img.label}
                  className="max-h-full max-w-full object-contain group-hover:scale-[1.03] transition"
                />
              </div>
              <div className="px-2 py-1 text-[10.5px] flex items-center gap-1 min-w-0">
                <ImageIcon className="h-3 w-3 shrink-0 opacity-60" />
                <span className="truncate font-medium">{img.label}</span>
                <span className="shrink-0 opacity-60">p.{img.page}</span>
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
