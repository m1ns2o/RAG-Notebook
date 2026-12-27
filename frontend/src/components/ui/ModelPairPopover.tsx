import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Check, ChevronDown, Cpu, Search, ShieldCheck, Sparkles } from 'lucide-react'
import type { RagModeType } from '../../types'

export interface ModelCatalogItem {
  value: string
  label: string
  shortLabel: string
  badge: string
  description: string
}

export const MODEL_CATALOG: ModelCatalogItem[] = [
  {
    value: 'deepseek/deepseek-v4.1-flash-eco',
    label: 'DeepSeek V4.1 Flash Eco (OpenGateway)',
    shortLabel: 'DS 4.1 Eco',
    badge: 'OpenGateway·초저가',
    description: 'OpenGateway 90% 할인 · $0.03 / $0.12 (1M) · 이미지 지원',
  },
  {
    value: 'deepseek/deepseek-v4.1-flash-ultrafast',
    label: 'DeepSeek V4.1 Ultrafast (OpenGateway)',
    shortLabel: 'DS 4.1 Ultra',
    badge: 'OpenGateway·고속',
    description: 'OpenGateway 초고속 · $0.18 / $0.72 (1M) · 이미지 지원',
  },
  {
    value: 'deepseek/deepseek-v4.1-flash-1214',
    label: 'DeepSeek V4.1 Flash (1214)',
    shortLabel: 'DS 4.1F',
    badge: '기본·초저가',
    description: 'OpenGateway 키 있으면 Eco 자동 연결 · 미설정 시 OpenRouter',
  },
  {
    value: 'gemini/gemini-helium',
    label: 'Gemini Helium (구글 직접)',
    shortLabel: 'Helium',
    badge: '구글 공식',
    description: 'Google AI Studio 직연동 · $1.50 / $7.50 (1M)',
  },
  {
    value: 'gemini/gemini-4-neon',
    label: 'Gemini 4 Neon (구글 직접)',
    shortLabel: 'Neon 4',
    badge: '구글 고난도',
    description: 'Google AI Studio 심층추론 · $3.00 / $15.00 (1M)',
  },
  {
    value: 'gemini/gemini-4-carbon',
    label: 'Gemini 4 Carbon (구글 직접)',
    shortLabel: 'Carbon 4',
    badge: '구글 최상위',
    description: 'Google AI Studio 플래그십 · $4.00 / $20.00 (1M)',
  },
  {
    value: 'gemini/gemini-3.1-flash-lite',
    label: 'Gemini 3.1 Flash-Lite (구글 직접)',
    shortLabel: 'Gem 3.1FL',
    badge: '구글 초저가',
    description: 'Google AI Studio 초경량 · $0.25 / $1.50 (1M)',
  },
  {
    value: 'deepseek/deepseek-v4-pro',
    label: 'DeepSeek V4 Pro',
    shortLabel: 'DS 4 Pro',
    badge: '심층추론',
    description: '고난도 기출·전공 해설 · $0.89 / $1.51 (1M)',
  },
  {
    value: 'z-ai/glm-5.3-flash',
    label: 'GLM-5.3-Flash',
    shortLabel: 'GLM 5.3F',
    badge: '교차추천',
    description: 'Z.ai 1M 컨텍스트 · $0.075 / $0.25 (1M)',
  },
  {
    value: 'z-ai/glm-5.3',
    label: 'GLM-5.3',
    shortLabel: 'GLM 5.3',
    badge: 'Z.ai 풀',
    description: 'Z.ai 플래그십 · $0.45 / $2.00 (1M)',
  },
  {
    value: 'anthropic/claude-haiku-5.5',
    label: 'Claude Haiku 5.5',
    shortLabel: 'Haiku 5.5',
    badge: 'Anthropic',
    description: '미국계 이종 초가성비 · $0.10 / $0.50 (1M)',
  },
  {
    value: 'openai/gpt-6-luna-pro',
    label: 'GPT-6 Luna Pro',
    shortLabel: 'GPT-6L Pro',
    badge: 'OpenAI',
    description: 'OpenAI 최신 초가성비 · $0.10 / $0.50 (1M)',
  },
  {
    value: 'qwen/qwen4-35b-a3b',
    label: 'Qwen 4 (35B-A3B)',
    shortLabel: 'Qwen 4',
    badge: '초저가 CS',
    description: 'Alibaba 최신 MoE · $0.02 / $0.15 (1M)',
  },
  {
    value: 'upstage/solar-mini-4-5',
    label: 'Solar Mini 4.5',
    shortLabel: 'Solar 4.5m',
    badge: '한국어 경량',
    description: 'Upstage 최신 초저가 · $0.03 / $0.12 (1M)',
  },
]

export const QUICK_PAIR_PRESETS = [
  {
    label: 'Helium + Eco',
    sub: 'Helium ↔ DS Eco',
    main: 'gemini/gemini-helium',
    auditor: 'deepseek/deepseek-v4.1-flash-eco',
  },
  {
    label: 'Eco + Helium',
    sub: 'DS Eco ↔ Helium',
    main: 'deepseek/deepseek-v4.1-flash-eco',
    auditor: 'gemini/gemini-helium',
  },
  {
    label: '초저가 기본',
    sub: 'DS Eco ↔ GLM 5.3F',
    main: 'deepseek/deepseek-v4.1-flash-eco',
    auditor: 'z-ai/glm-5.3-flash',
  },
  {
    label: '미국계 이종',
    sub: 'DS 4.1F ↔ Haiku 5.5',
    main: 'deepseek/deepseek-v4.1-flash-1214',
    auditor: 'anthropic/claude-haiku-5.5',
  },
]

export function getShortModelName(modelId: string): string {
  const found = MODEL_CATALOG.find((m) => m.value === modelId)
  if (found) return found.shortLabel
  const tail = (modelId || '').split('/').pop() || modelId
  return tail.length > 12 ? `${tail.slice(0, 11)}…` : tail
}

export function getFullModelLabel(modelId: string): string {
  return MODEL_CATALOG.find((m) => m.value === modelId)?.label || modelId
}

interface ModelPairPopoverProps {
  mainModel: string
  auditorModel: string
  enableCrossCheck: boolean
  ragMode?: RagModeType
  onChangeMain: (model: string) => void
  onChangeAuditor: (model: string) => void
  onToggleCrossCheck: (enabled: boolean) => void
  onChangeRagMode?: (mode: RagModeType) => void
}

export const ModelPairPopover: React.FC<ModelPairPopoverProps> = ({
  mainModel,
  auditorModel,
  enableCrossCheck,
  ragMode = 'auto',
  onChangeMain,
  onChangeAuditor,
  onToggleCrossCheck,
  onChangeRagMode,
}) => {
  const [open, setOpen] = useState(false)
  const [activeSlot, setActiveSlot] = useState<'main' | 'auditor'>('main')
  const [query, setQuery] = useState('')
  const containerRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!open) {
      setQuery('')
      return
    }
    const onPointerDown = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('mousedown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  const mainShort = getShortModelName(mainModel)
  const auditorShort = getShortModelName(auditorModel)

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return MODEL_CATALOG
    return MODEL_CATALOG.filter(
      (m) =>
        m.label.toLowerCase().includes(q) ||
        m.shortLabel.toLowerCase().includes(q) ||
        m.value.toLowerCase().includes(q) ||
        m.badge.toLowerCase().includes(q) ||
        m.description.toLowerCase().includes(q),
    )
  }, [query])

  const customCandidate =
    query.trim().includes('/') &&
    !MODEL_CATALOG.some((m) => m.value.toLowerCase() === query.trim().toLowerCase())
      ? query.trim()
      : null

  const handleSelectModel = (modelId: string) => {
    if (activeSlot === 'main') {
      onChangeMain(modelId)
      if (!enableCrossCheck) setOpen(false)
    } else {
      onChangeAuditor(modelId)
      if (!enableCrossCheck) onToggleCrossCheck(true)
      setOpen(false)
    }
  }

  const applyPreset = (main: string, auditor: string) => {
    onChangeMain(main)
    onChangeAuditor(auditor)
    if (!enableCrossCheck) onToggleCrossCheck(true)
    setOpen(false)
  }

  const currentSlotValue = activeSlot === 'main' ? mainModel : auditorModel
  const otherSlotValue = activeSlot === 'main' ? auditorModel : mainModel

  const tooltip = enableCrossCheck
    ? `메인: ${getFullModelLabel(mainModel)}\n감수: ${getFullModelLabel(auditorModel)}\n클릭하여 모델 조합 변경`
    : `메인: ${getFullModelLabel(mainModel)} (교차검증 꺼짐)\n클릭하여 모델 변경`

  return (
    <div ref={containerRef} className="relative inline-block min-w-0">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="dialog"
        aria-expanded={open}
        title={tooltip}
        style={{
          backgroundColor: 'var(--paper-surface)',
          borderColor: open ? 'var(--accent-primary)' : 'var(--border-hairline)',
          color: 'var(--ink-primary)',
          boxShadow: open ? '0 0 0 2px rgba(58, 99, 146, 0.16)' : '0 1px 2px rgba(23, 33, 51, 0.04)',
        }}
        className="inline-flex max-w-full items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11.5px] font-semibold transition hover:border-stone-400 cursor-pointer whitespace-nowrap"
      >
        <Cpu className="h-3.5 w-3.5 shrink-0 opacity-70" />
        <span className="truncate">{mainShort}</span>
        {enableCrossCheck && (
          <>
            <span style={{ color: 'var(--ink-muted)' }} className="shrink-0 font-normal">
              ·
            </span>
            <span style={{ color: 'var(--accent-primary)' }} className="truncate">
              {auditorShort}
            </span>
          </>
        )}
        <ChevronDown
          className={`h-3.5 w-3.5 shrink-0 opacity-55 transition-transform duration-150 ${
            open ? 'rotate-180' : ''
          }`}
        />
      </button>

      {open && (
        <div
          role="dialog"
          style={{
            backgroundColor: 'var(--paper-surface)',
            borderColor: 'var(--border-strong)',
            boxShadow: 'var(--shadow-float)',
          }}
          className="absolute left-0 bottom-full z-50 mb-2 w-[320px] max-w-[calc(100vw-2rem)] overflow-hidden rounded-2xl border p-2.5 space-y-2.5"
        >
          {/* Header + Cross-check toggle */}
          <div className="flex items-center justify-between gap-2 px-0.5">
            <span style={{ color: 'var(--ink-primary)' }} className="text-xs font-bold">
              모델 조합 설정
            </span>
            <button
              type="button"
              onClick={() => onToggleCrossCheck(!enableCrossCheck)}
              style={
                enableCrossCheck
                  ? {
                      backgroundColor: 'var(--accent-soft)',
                      borderColor: 'var(--accent-border)',
                      color: 'var(--accent-primary)',
                    }
                  : {
                      backgroundColor: 'var(--paper-muted)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-muted)',
                    }
              }
              className="inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10.5px] font-semibold cursor-pointer"
            >
              <ShieldCheck className="h-3 w-3" />
              교차검증 {enableCrossCheck ? 'ON' : 'OFF'}
            </button>
          </div>

          {/* Agentic Deep-Search Mode Selector (inside popover = 0px composer clutter!) */}
          {onChangeRagMode && (
            <div
              style={{
                backgroundColor: 'var(--paper-bg)',
                borderColor: 'var(--border-hairline)',
              }}
              className="flex items-center justify-between gap-2 rounded-xl border px-2.5 py-1.5"
            >
              <span
                style={{ color: 'var(--ink-secondary)' }}
                className="inline-flex items-center gap-1 text-[11px] font-semibold"
                title="복합 비교·기출 연계 질문 시 자동으로 다중 축 병렬 검색 + 누락 보충 재검색을 수행합니다"
              >
                <Sparkles className="h-3 w-3" style={{ color: 'var(--accent-primary)' }} />
                심층 탐색
              </span>
              <div
                style={{ backgroundColor: 'var(--paper-muted)' }}
                className="inline-flex rounded-lg p-0.5 text-[10.5px] font-semibold"
              >
                {(
                  [
                    ['auto', '자동'],
                    ['agentic', '항상'],
                    ['standard', '끄기'],
                  ] as const
                ).map(([val, lbl]) => (
                  <button
                    key={val}
                    type="button"
                    onClick={() => onChangeRagMode(val)}
                    style={
                      ragMode === val
                        ? { backgroundColor: 'var(--paper-surface)', color: 'var(--accent-primary)' }
                        : { color: 'var(--ink-muted)' }
                    }
                    className={`rounded-md px-2 py-0.5 transition cursor-pointer ${
                      ragMode === val ? 'shadow-2xs' : ''
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* 1-Click Recommended Pair Presets */}
          <div className="grid grid-cols-2 gap-1.5">
            {QUICK_PAIR_PRESETS.map((p) => {
              const isCurrent =
                enableCrossCheck && mainModel === p.main && auditorModel === p.auditor
              return (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => applyPreset(p.main, p.auditor)}
                  style={
                    isCurrent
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
                  className="rounded-lg border px-1.5 py-1.5 text-left transition hover:border-stone-400 cursor-pointer"
                >
                  <div className="flex items-center gap-0.5 text-[10.5px] font-bold leading-tight">
                    <Sparkles className="h-2.5 w-2.5 shrink-0 opacity-75" />
                    <span className="truncate">{p.label}</span>
                  </div>
                  <div className="mt-0.5 truncate text-[9.5px] opacity-75">{p.sub}</div>
                </button>
              )
            })}
          </div>

          {/* Main vs Auditor Slot Tabs */}
          <div
            style={{
              backgroundColor: 'var(--paper-muted)',
              borderColor: 'var(--border-hairline)',
            }}
            className="grid grid-cols-2 rounded-xl border p-0.5 text-[11px] font-semibold"
          >
            <button
              type="button"
              onClick={() => setActiveSlot('main')}
              style={
                activeSlot === 'main'
                  ? { backgroundColor: 'var(--paper-surface)', color: 'var(--ink-primary)' }
                  : { color: 'var(--ink-muted)' }
              }
              className={`rounded-lg px-2 py-1.5 transition cursor-pointer truncate ${
                activeSlot === 'main' ? 'shadow-2xs' : ''
              }`}
            >
              메인 · <span style={{ color: 'var(--accent-primary)' }}>{mainShort}</span>
            </button>
            <button
              type="button"
              onClick={() => setActiveSlot('auditor')}
              style={
                activeSlot === 'auditor'
                  ? { backgroundColor: 'var(--paper-surface)', color: 'var(--ink-primary)' }
                  : { color: 'var(--ink-muted)' }
              }
              className={`rounded-lg px-2 py-1.5 transition cursor-pointer truncate ${
                activeSlot === 'auditor' ? 'shadow-2xs' : ''
              }`}
            >
              감수 ·{' '}
              <span style={{ color: enableCrossCheck ? 'var(--accent-primary)' : 'var(--ink-muted)' }}>
                {enableCrossCheck ? auditorShort : '꺼짐'}
              </span>
            </button>
          </div>

          {/* Search / Custom OpenRouter ID */}
          <div
            style={{
              backgroundColor: 'var(--paper-bg)',
              borderColor: 'var(--border-hairline)',
            }}
            className="flex items-center gap-1.5 rounded-lg border px-2 py-1.5"
          >
            <Search className="h-3.5 w-3.5 shrink-0 opacity-50" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="모델 검색 또는 ID 입력 (gemini/..., openrouter/...)"
              style={{ color: 'var(--ink-primary)' }}
              className="min-w-0 flex-1 bg-transparent text-[11.5px] focus:outline-none"
            />
          </div>

          {/* Scrollable Model Catalog */}
          <div className="max-h-56 overflow-y-auto space-y-0.5 pr-0.5">
            {customCandidate && (
              <button
                type="button"
                onClick={() => handleSelectModel(customCandidate)}
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent-primary)',
                }}
                className="flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-xs font-semibold cursor-pointer"
              >
                <span className="truncate">직접 사용: {customCandidate}</span>
                <span className="shrink-0 text-[10px]">적용</span>
              </button>
            )}

            {filtered.map((m) => {
              const isSelected = m.value === currentSlotValue
              const isOther = enableCrossCheck && m.value === otherSlotValue
              return (
                <button
                  key={m.value}
                  type="button"
                  onClick={() => handleSelectModel(m.value)}
                  style={
                    isSelected
                      ? { backgroundColor: 'var(--accent-soft)', color: 'var(--accent-primary)' }
                      : { color: 'var(--ink-primary)' }
                  }
                  className="flex w-full items-start justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left transition hover:bg-black/[0.04] cursor-pointer"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <span className="truncate text-[12px] font-semibold">{m.label}</span>
                      <span
                        style={{
                          backgroundColor: isSelected ? 'rgba(31,78,67,0.12)' : 'var(--paper-muted)',
                          color: isSelected ? 'var(--accent-primary)' : 'var(--ink-secondary)',
                        }}
                        className="shrink-0 rounded px-1 py-0 text-[9.5px] font-semibold"
                      >
                        {m.badge}
                      </span>
                      {isOther && (
                        <span
                          style={{
                            backgroundColor: 'var(--cite-bg)',
                            color: 'var(--cite-ink)',
                          }}
                          className="shrink-0 rounded px-1 py-0 text-[9.5px] font-bold"
                        >
                          {activeSlot === 'main' ? '감수중' : '메인중'}
                        </span>
                      )}
                    </div>
                    <p style={{ color: 'var(--ink-muted)' }} className="truncate text-[10.5px]">
                      {m.description}
                    </p>
                  </div>
                  {isSelected && <Check className="mt-0.5 h-3.5 w-3.5 shrink-0" />}
                </button>
              )
            })}

            {filtered.length === 0 && !customCandidate && (
              <p style={{ color: 'var(--ink-muted)' }} className="py-4 text-center text-[11px]">
                일치하는 모델이 없습니다 (`provider/model` 직접 입력 가능)
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
