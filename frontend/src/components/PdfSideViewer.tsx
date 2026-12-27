import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as pdfjsLib from 'pdfjs-dist'
import type { PDFDocumentProxy } from 'pdfjs-dist'
import workerSrc from 'pdfjs-dist/build/pdf.worker.min.mjs?url'
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Crop,
  Eye,
  EyeOff,
  FileText,
  Layers,
  ListTree,
  Loader2,
  Maximize2,
  Minimize2,
  Search,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { api } from '../lib/api'
import type { BBox, ParsedBlock, PdfJumpTarget } from '../types'
import { PdfPageCanvas } from './PdfPageCanvas'
import { SaveToNotePopover } from './ui/SaveToNotePopover'

pdfjsLib.GlobalWorkerOptions.workerSrc = workerSrc

const MAX_CACHED_DOCS = 3
const RENDER_WINDOW_BEFORE = 2
const RENDER_WINDOW_AFTER = 3
const MIN_SCALE = 0.1
const MAX_SCALE = 3.0

// Module-level LRU cache per viewer mode so closing/reopening or drag-reordering panes is 0ms instant!
const MODE_DOC_CACHES: Record<'citation' | 'reference', Map<string, PDFDocumentProxy>> = {
  citation: new Map(),
  reference: new Map(),
}

type ZoomMode = 'fit-width' | 'fit-page' | 'manual'

interface PdfSideViewerProps {
  mode: 'citation' | 'reference'
  target: PdfJumpTarget | null
  onClose: () => void
  dragHandle?: React.ReactNode
}

function clampScale(s: number): number {
  return Number(Math.max(MIN_SCALE, Math.min(MAX_SCALE, s)).toFixed(3))
}

export const PdfSideViewer: React.FC<PdfSideViewerProps> = ({
  mode,
  target,
  onClose,
  dragHandle,
}) => {
  // Persistent module-level LRU cache of PDFDocumentProxy so clicking citations or reordering never reloads
  const docCacheRef = useRef<Map<string, PDFDocumentProxy>>(MODE_DOC_CACHES[mode])
  docCacheRef.current = MODE_DOC_CACHES[mode]
  const viewportRef = useRef<HTMLDivElement | null>(null)
  const pagesWrapRef = useRef<HTMLDivElement | null>(null)
  const pinchCommitTimerRef = useRef<number | null>(null)
  const scrollRafRef = useRef<number | null>(null)
  const suppressScrollSyncUntilRef = useRef<number>(0)
  const effectiveScaleRef = useRef<number>(1.0)
  const pendingScaleRef = useRef<number | null>(null)

  const [pdfDoc, setPdfDoc] = useState<PDFDocumentProxy | null>(null)
  const [numPages, setNumPages] = useState<number>(0)
  const [currentPage, setCurrentPage] = useState<number>(1)
  const [pageInputDraft, setPageInputDraft] = useState<string>('1')
  const [jumpNonce, setJumpNonce] = useState<number>(0)
  const [jumpTargetPage, setJumpTargetPage] = useState<number>(0)
  const [basePageSize, setBasePageSize] = useState<{ width: number; height: number }>({
    width: 595,
    height: 842,
  })
  const [pageBaseSizes, setPageBaseSizes] = useState<
    Record<number, { width: number; height: number }>
  >({})
  const [containerSize, setContainerSize] = useState<{ width: number; height: number }>({
    width: 0,
    height: 0,
  })

  // Auto fit-width by default so narrow side panels never clip the right edge of A4 pages
  const [zoomMode, setZoomMode] = useState<ZoomMode>('fit-width')
  const [manualScale, setManualScale] = useState<number>(1.0)
  const [liveZoomRatio, setLiveZoomRatio] = useState<number>(1.0)
  const [expanded, setExpanded] = useState<boolean>(false)
  const [showHighlight, setShowHighlight] = useState<boolean>(true)

  const [loading, setLoading] = useState<boolean>(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [retrySeq, setRetrySeq] = useState<number>(0)

  const [pageBlocks, setPageBlocks] = useState<ParsedBlock[]>([])
  const [allDocBlocks, setAllDocBlocks] = useState<ParsedBlock[] | null>(null)
  const [tocOpen, setTocOpen] = useState<boolean>(false)
  const [tocItems, setTocItems] = useState<Array<{ title: string; page: number; level: number }>>([])
  const [searchOpen, setSearchOpen] = useState<boolean>(false)
  const [searchQuery, setSearchQuery] = useState<string>('')
  const [searchMatchIdx, setSearchMatchIdx] = useState<number>(0)
  const [showBlocksOverlay, setShowBlocksOverlay] = useState<boolean>(false)
  const [cropSelectMode, setCropSelectMode] = useState<boolean>(false)
  const [selectedRegion, setSelectedRegion] = useState<BBox | null>(null)
  const [selectedBlock, setSelectedBlock] = useState<ParsedBlock | null>(null)
  const [highlightMode, setHighlightMode] = useState<
    'bbox' | 'text_fallback' | 'ocr_fallback' | 'none'
  >('none')
  const [forceFallback, setForceFallback] = useState<boolean>(false)

  // Stable callback ref so PdfPageCanvas fallback effect never re-triggers unnecessarily
  const handleHighlightModeDetected = useCallback(
    (m: 'bbox' | 'text_fallback' | 'ocr_fallback' | 'none') => {
      setHighlightMode(m)
    },
    [],
  )

  useEffect(() => {
    return () => {
      if (pinchCommitTimerRef.current) window.clearTimeout(pinchCommitTimerRef.current)
      if (scrollRafRef.current) window.cancelAnimationFrame(scrollRafRef.current)
    }
  }, [])

  // Keep page input box synced with currentPage as user scrolls
  useEffect(() => {
    setPageInputDraft(String(currentPage))
  }, [currentPage])

  // Programmatic jump to a specific page (scrolls viewport cleanly without fighting manual scrolling)
  const jumpToPage = useCallback(
    (pageRaw: number, smooth = false, focusBbox?: BBox | null) => {
      const maxP = Math.max(1, numPages)
      const clamped = Math.max(1, Math.min(pageRaw, maxP))
      setCurrentPage(clamped)
      setPageInputDraft(String(clamped))
      setJumpTargetPage(clamped)
      setJumpNonce((n) => n + 1)
      suppressScrollSyncUntilRef.current = performance.now() + 180

      const scrollNow = () => {
        const vp = viewportRef.current
        const wrap = pagesWrapRef.current
        if (!vp || !wrap) return
        const pageEl = wrap.querySelector<HTMLElement>(`[data-pdf-page="${clamped}"]`)
        if (pageEl) {
          let targetTop = Math.max(0, pageEl.offsetTop - 8)
          if (focusBbox) {
            const boxCenterRatio = (focusBbox[1] + focusBbox[3]) / 2
            targetTop = Math.max(
              0,
              pageEl.offsetTop + boxCenterRatio * pageEl.offsetHeight - vp.clientHeight * 0.42,
            )
          }
          vp.scrollTo({ top: targetTop, behavior: smooth ? 'smooth' : 'auto' })
        }
      }
      requestAnimationFrame(() => requestAnimationFrame(scrollNow))
    },
    [numPages],
  )

  // Cancel any pending programmatic jump the instant the user scrolls/touches manually
  const handleManualUserScrollIntent = useCallback(() => {
    suppressScrollSyncUntilRef.current = 0
    setJumpTargetPage(0)
  }, [])

  // Continuous Infinite Scroll: track viewport scroll position -> update currentPage & render window at 60fps
  const handleViewportScroll = useCallback(() => {
    if (performance.now() < suppressScrollSyncUntilRef.current) return
    if (scrollRafRef.current !== null) return
    scrollRafRef.current = window.requestAnimationFrame(() => {
      scrollRafRef.current = null
      const vp = viewportRef.current
      const wrap = pagesWrapRef.current
      if (!vp || !wrap) return
      const children = wrap.children
      const count = children.length
      if (count === 0) return

      // Find the page intersecting the upper-third focal line of the viewport via binary search (O(log N))
      const anchorY = vp.scrollTop + Math.min(vp.clientHeight * 0.32, 220)
      let lo = 0
      let hi = count - 1
      let best = 0
      while (lo <= hi) {
        const mid = (lo + hi) >> 1
        const el = children[mid] as HTMLElement
        const top = el.offsetTop
        const bottom = top + el.offsetHeight
        if (anchorY < top) {
          hi = mid - 1
        } else if (anchorY > bottom) {
          best = mid
          lo = mid + 1
        } else {
          best = mid
          break
        }
      }
      const nextPage = best + 1
      setCurrentPage((prev) => (prev === nextPage ? prev : nextPage))
    })
  }, [])

  // Close focus-expanded overlay on Escape key
  useEffect(() => {
    if (!expanded) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setExpanded(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [expanded])

  // Track viewport width/height live via ResizeObserver for responsive fit-width / fit-page
  useEffect(() => {
    const el = viewportRef.current
    if (!el) return
    let timerId = 0
    let initialized = false
    const commitSize = () => {
      const w = el.clientWidth
      const h = el.clientHeight
      if (w > 40 && h > 40) {
        initialized = true
        setContainerSize((prev) =>
          Math.abs(prev.width - w) >= 3 || Math.abs(prev.height - h) >= 3
            ? { width: w, height: h }
            : prev,
        )
      }
    }
    const onResize = () => {
      if (timerId) window.clearTimeout(timerId)
      if (!initialized) {
        commitSize()
      } else {
        timerId = window.setTimeout(commitSize, 70)
      }
    }
    commitSize()
    const ro = new ResizeObserver(onResize)
    ro.observe(el)
    return () => {
      if (timerId) window.clearTimeout(timerId)
      ro.disconnect()
    }
  }, [expanded])

  // Compute effective render scale from zoomMode + ACTUAL open viewer viewport size + current page size
  const activePageBaseSize = pageBaseSizes[currentPage] || basePageSize
  const effectiveScale = useMemo(() => {
    if (zoomMode === 'manual') return manualScale
    if (containerSize.width <= 0 || containerSize.height <= 0) return 1.0
    // Account for viewport padding (px-2.5=20, py-2=16), page border (2), vertical margin (my-2.5=20), & scrollbar buffer
    const availW = Math.max(120, containerSize.width - 36)
    const availH = Math.max(120, containerSize.height - 44)
    if (zoomMode === 'fit-width') {
      return clampScale(availW / activePageBaseSize.width)
    }
    // fit-page: fit BOTH width and height cleanly inside the open viewer panel
    return clampScale(
      Math.min(availW / activePageBaseSize.width, availH / activePageBaseSize.height),
    )
  }, [zoomMode, manualScale, containerSize, activePageBaseSize])

  effectiveScaleRef.current = effectiveScale

  // Intercept trackpad pinch-to-zoom (Ctrl+Wheel / Safari GestureEvent) inside PDF viewport ONLY
  // Prevents whole-webpage browser zoom and delivers smooth 60fps PDF-local zoom!
  useEffect(() => {
    const el = viewportRef.current
    if (!el) return

    const schedulePinchZoom = (nextScaleRaw: number) => {
      const base = effectiveScaleRef.current
      const clamped = clampScale(nextScaleRaw)
      pendingScaleRef.current = clamped
      setLiveZoomRatio(clamped / base)

      if (pinchCommitTimerRef.current) {
        window.clearTimeout(pinchCommitTimerRef.current)
      }
      pinchCommitTimerRef.current = window.setTimeout(() => {
        const finalScale = pendingScaleRef.current
        pendingScaleRef.current = null
        if (finalScale !== null) {
          setZoomMode('manual')
          setManualScale(finalScale)
          setLiveZoomRatio(1.0)
        }
      }, 110)
    }

    const onWheel = (e: WheelEvent) => {
      // Trackpad two-finger pinch on Windows/macOS Chromium/Firefox/Edge sets ctrlKey=true
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault()
        e.stopPropagation()
        const current = pendingScaleRef.current ?? effectiveScaleRef.current
        // Smooth exponential zoom sensitivity tuned for trackpad pinch & Ctrl+scroll wheel
        const factor = Math.exp(-e.deltaY * 0.0065)
        schedulePinchZoom(current * factor)
      }
    }

    // Safari / macOS trackpad & iPad pinch GestureEvents
    let gestureStartScale = 1.0
    const onGestureStart = (e: Event) => {
      e.preventDefault()
      gestureStartScale = pendingScaleRef.current ?? effectiveScaleRef.current
    }
    const onGestureChange = (e: Event) => {
      e.preventDefault()
      const ge = e as Event & { scale?: number }
      if (typeof ge.scale === 'number' && ge.scale > 0) {
        schedulePinchZoom(gestureStartScale * ge.scale)
      }
    }
    const onGestureEnd = (e: Event) => {
      e.preventDefault()
    }

    el.addEventListener('wheel', onWheel, { passive: false })
    el.addEventListener('gesturestart', onGestureStart, { passive: false })
    el.addEventListener('gesturechange', onGestureChange, { passive: false })
    el.addEventListener('gestureend', onGestureEnd, { passive: false })
    return () => {
      el.removeEventListener('wheel', onWheel)
      el.removeEventListener('gesturestart', onGestureStart)
      el.removeEventListener('gesturechange', onGestureChange)
      el.removeEventListener('gestureend', onGestureEnd)
    }
  }, [])

  // Load or reuse cached PDFDocumentProxy (with local Korean CMap & standard fonts)
  useEffect(() => {
    if (!target?.docId) {
      setPdfDoc(null)
      setNumPages(0)
      setLoading(false)
      setLoadError(null)
      return
    }
    const docId = target.docId
    let cancelled = false
    let activeTask: ReturnType<typeof pdfjsLib.getDocument> | null = null

    async function measureBaseSize(doc: PDFDocumentProxy) {
      try {
        const p1 = await doc.getPage(1)
        if (cancelled) return
        const vp = p1.getViewport({ scale: 1 })
        if (vp.width > 50 && vp.height > 50) {
          setBasePageSize({ width: vp.width, height: vp.height })
        }
      } catch {
        // keep A4 fallback
      }
    }

    async function loadOrReuse() {
      setLoadError(null)
      const cache = docCacheRef.current
      if (cache.has(docId)) {
        const cached = cache.get(docId)!
        cache.delete(docId)
        cache.set(docId, cached)
        if (!cancelled) {
          setLoading(false)
          setPdfDoc(cached)
          setNumPages(cached.numPages)
          setCurrentPage(Math.max(1, Math.min(target!.page || 1, cached.numPages)))
          setForceFallback(false)
          setShowHighlight(true)
          measureBaseSize(cached)
        }
        return
      }

      setPdfDoc(null)
      setLoading(true)
      try {
        const loadingTask = pdfjsLib.getDocument({
          url: api.getDocumentPdfUrl(docId),
          cMapUrl: '/pdfjs/cmaps/',
          cMapPacked: true,
          standardFontDataUrl: '/pdfjs/standard_fonts/',
          rangeChunkSize: 524288,
          disableAutoFetch: false,
          disableStream: false,
        })
        activeTask = loadingTask
        const loaded = await loadingTask.promise
        if (cancelled) {
          loaded.destroy().catch(() => undefined)
          return
        }

        cache.set(docId, loaded)
        while (cache.size > MAX_CACHED_DOCS) {
          const oldestKey = cache.keys().next().value
          if (oldestKey && oldestKey !== docId) {
            const oldDoc = cache.get(oldestKey)
            cache.delete(oldestKey)
            oldDoc?.destroy().catch(() => undefined)
          } else {
            break
          }
        }

        await measureBaseSize(loaded)
        if (cancelled) return

        setPdfDoc(loaded)
        setNumPages(loaded.numPages)
        setCurrentPage(Math.max(1, Math.min(target!.page || 1, loaded.numPages)))
        setForceFallback(false)
        setShowHighlight(true)
      } catch (err: unknown) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : 'PDF 로딩 실패')
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    loadOrReuse()
    return () => {
      cancelled = true
      if (activeTask) {
        activeTask.destroy().catch(() => undefined)
      }
    }
  }, [target?.docId, retrySeq])

  // If user re-clicks the same reference/citation after a transient load error, retry cleanly
  useEffect(() => {
    if (loadError && target?.docId) {
      setRetrySeq((n) => n + 1)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target?.nonce])

  useEffect(() => {
    if (!target || !pdfDoc) return
    const nextPage = Math.max(1, Math.min(target.page || 1, pdfDoc.numPages))
    setForceFallback(false)
    setShowHighlight(true)
    setSelectedRegion(null)
    setSelectedBlock(null)
    jumpToPage(nextPage, false, mode === 'citation' ? target.bbox : null)
  }, [target?.nonce, target?.page, target?.docId, pdfDoc, jumpToPage, mode])

  useEffect(() => {
    if (!target?.docId || !currentPage) {
      setPageBlocks([])
      return
    }
    // Only fetch per-page blocks when Block Overlay is enabled or Citation fallback needs OCR blocks
    if (!showBlocksOverlay && mode !== 'citation') {
      setPageBlocks([])
      return
    }
    let cancelled = false
    api
      .listDocumentBlocks(target.docId, currentPage)
      .then((blks) => {
        if (!cancelled) setPageBlocks(blks)
      })
      .catch(() => {
        if (!cancelled) setPageBlocks([])
      })
    return () => {
      cancelled = true
    }
  }, [target?.docId, currentPage, showBlocksOverlay, mode])

  // Reset per-document TOC, measured page sizes & search state when switching PDFs
  useEffect(() => {
    setAllDocBlocks(null)
    setPageBaseSizes({})
    setTocItems([])
    setTocOpen(false)
    setSearchQuery('')
    setSearchMatchIdx(0)
  }, [target?.docId])

  // Load all blocks lazily when user opens Search or TOC fallback
  const ensureAllDocBlocks = useCallback(async () => {
    if (!target?.docId) return []
    if (allDocBlocks !== null) return allDocBlocks
    try {
      const blks = await api.listDocumentBlocks(target.docId)
      setAllDocBlocks(blks)
      return blks
    } catch {
      setAllDocBlocks([])
      return []
    }
  }, [target?.docId, allDocBlocks])

  // Extract native PDF outline (bookmarks), falling back to extracted heading blocks
  useEffect(() => {
    if (!tocOpen || !pdfDoc || !target?.docId) return
    let cancelled = false
    async function loadToc() {
      const items: Array<{ title: string; page: number; level: number }> = []
      try {
        const outline = await pdfDoc!.getOutline()
        if (outline && outline.length > 0) {
          const walk = async (
            nodes: Awaited<ReturnType<PDFDocumentProxy['getOutline']>>,
            level: number,
          ) => {
            if (!nodes) return
            for (const node of nodes) {
              try {
                let dest = node.dest
                if (typeof dest === 'string') {
                  dest = await pdfDoc!.getDestination(dest)
                }
                if (Array.isArray(dest) && dest[0]) {
                  const idx = await pdfDoc!.getPageIndex(dest[0])
                  items.push({ title: node.title || `p.${idx + 1}`, page: idx + 1, level })
                }
              } catch {
                // skip unresolvable bookmark
              }
              if (node.items && node.items.length > 0) {
                await walk(node.items, level + 1)
              }
            }
          }
          await walk(outline, 0)
        }
      } catch {
        // ignore outline errors
      }
      if (!cancelled && items.length === 0) {
        const blks = await ensureAllDocBlocks()
        for (const b of blks) {
          if (b.block_type === 'heading' && b.text.trim()) {
            items.push({ title: b.text.trim().slice(0, 64), page: b.page, level: 0 })
          }
        }
      }
      if (!cancelled) setTocItems(items)
    }
    loadToc()
    return () => {
      cancelled = true
    }
  }, [tocOpen, pdfDoc, target?.docId, ensureAllDocBlocks])

  // Ensure blocks loaded when search bar opens
  useEffect(() => {
    if (searchOpen && target?.docId && allDocBlocks === null) {
      ensureAllDocBlocks()
    }
  }, [searchOpen, target?.docId, allDocBlocks, ensureAllDocBlocks])

  // Compute in-PDF search matches across all pages (works on both digital + OCR scanned PDFs!)
  const searchMatches = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    if (!q || !allDocBlocks) return []
    return allDocBlocks.filter((b) => b.text.toLowerCase().includes(q))
  }, [searchQuery, allDocBlocks])

  const activeSearchMatch =
    searchOpen && searchMatches.length > 0
      ? searchMatches[Math.min(searchMatchIdx, searchMatches.length - 1)]
      : null

  const jumpToSearchMatch = useCallback(
    (nextIndex: number) => {
      if (searchMatches.length === 0) return
      const wrapped = ((nextIndex % searchMatches.length) + searchMatches.length) % searchMatches.length
      setSearchMatchIdx(wrapped)
      const hit = searchMatches[wrapped]
      if (hit) jumpToPage(hit.page, false)
    },
    [searchMatches, jumpToPage],
  )

  // Auto-jump to first match when search query changes
  useEffect(() => {
    if (searchOpen && searchMatches.length > 0) {
      setSearchMatchIdx(0)
      jumpToPage(searchMatches[0].page, false)
    }
  }, [searchQuery, searchOpen, searchMatches, jumpToPage])

  const allPageNumbers = useMemo(() => {
    if (numPages <= 0) return []
    const pages: number[] = new Array(numPages)
    for (let i = 0; i < numPages; i++) pages[i] = i + 1
    return pages
  }, [numPages])

  const emptyBlocks = useMemo<ParsedBlock[]>(() => [], [])

  const handleStepZoom = useCallback((delta: number) => {
    const next = clampScale(effectiveScaleRef.current + delta)
    setZoomMode('manual')
    setManualScale(next)
    setLiveZoomRatio(1.0)
  }, [])

  const handleSelectRegion = useCallback((bbox: BBox) => setSelectedRegion(bbox), [])
  const handleClickBlock = useCallback((blk: ParsedBlock) => setSelectedBlock(blk), [])
  const handleBaseSizeMeasured = useCallback(
    (pNum: number, size: { width: number; height: number }) => {
      setPageBaseSizes((prev) => {
        const cur = prev[pNum]
        if (
          cur &&
          Math.abs(cur.width - size.width) < 1 &&
          Math.abs(cur.height - size.height) < 1
        ) {
          return prev
        }
        return { ...prev, [pNum]: size }
      })
    },
    [],
  )

  const benchmarkByPage = useMemo(() => {
    const map = new Map<number, ParsedBlock[]>()
    if (!target?.overlayBlocks?.length) return map
    for (const b of target.overlayBlocks) {
      const arr = map.get(b.page)
      if (arr) arr.push(b)
      else map.set(b.page, [b])
    }
    return map
  }, [target?.overlayBlocks])

  const activeBbox =
    activeSearchMatch && activeSearchMatch.page === currentPage && activeSearchMatch.bbox
      ? activeSearchMatch.bbox
      : mode === 'citation' && !forceFallback && target && target.page === currentPage
        ? target.bbox ?? null
        : null

  const displayPercent = Math.round(effectiveScale * liveZoomRatio * 100)

  const viewerContent = (
    <div
      style={{
        backgroundColor: 'var(--paper-muted)',
        borderColor: 'var(--border-hairline)',
      }}
      className={
        expanded
          ? 'fixed inset-3 sm:inset-5 z-50 flex flex-col overflow-hidden rounded-xl border shadow-2xl'
          : 'flex h-full flex-col'
      }
    >
      {/* Row 1: Document Title & Window Controls */}
      <div
        style={{
          backgroundColor: 'var(--paper-surface)',
          borderColor: 'var(--border-hairline)',
        }}
        className="flex items-center justify-between gap-2 border-b px-2.5 py-1.5"
      >
        <div className="flex items-center gap-1.5 min-w-0">
          {!expanded && dragHandle}
          <span
            style={{
              backgroundColor: mode === 'citation' ? 'var(--cite-bg)' : 'var(--accent-soft)',
              color: mode === 'citation' ? 'var(--cite-ink)' : 'var(--accent-primary)',
            }}
            className="shrink-0 rounded px-1.5 py-0.5 text-[11px] font-bold tracking-tight"
          >
            {mode === 'citation' ? '출처 PDF' : '참고자료'}
          </span>
          <span className="truncate text-[13px] font-semibold" style={{ color: 'var(--ink-primary)' }}>
            {target?.docName || '문서 없음'}
          </span>
          {mode === 'citation' && highlightMode !== 'none' && target?.page === currentPage && (
            <span
              style={{
                backgroundColor: highlightMode === 'bbox' ? 'var(--warn-bg)' : 'var(--accent-soft)',
                color: highlightMode === 'bbox' ? 'var(--warn-ink)' : 'var(--accent-primary)',
              }}
              className="hidden md:inline-block shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold"
            >
              {highlightMode === 'bbox' ? '영역 강조' : '텍스트 매칭'}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            style={
              expanded
                ? { backgroundColor: 'var(--accent-primary)', color: '#fff' }
                : { color: 'var(--ink-secondary)' }
            }
            className="inline-flex items-center gap-1 rounded px-1.5 py-1 text-[11px] font-medium hover:bg-black/5 cursor-pointer"
            title={expanded ? '사이드 패널로 돌아가기 (Esc)' : '크게 보기 (전체화면 오버레이)'}
          >
            {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
            <span className="hidden sm:inline">{expanded ? '축소' : '크게'}</span>
          </button>

          <button
            type="button"
            onClick={() => {
              setExpanded(false)
              onClose()
            }}
            style={{ color: 'var(--ink-secondary)' }}
            className="rounded p-1 hover:bg-black/10 cursor-pointer"
            title="패널 닫기"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Row 2: Compact Reading Controls (Page Stepper · Fit Width / Fit Page · Pinch-safe Zoom · Tools) */}
      <div
        style={{
          backgroundColor: 'var(--paper-bg)',
          borderColor: 'var(--border-hairline)',
        }}
        className="flex flex-wrap items-center justify-between gap-1.5 border-b px-2.5 py-1"
      >
        {/* Page stepper */}
        <div className="flex items-center gap-0.5">
          <button
            type="button"
            disabled={!pdfDoc || currentPage <= 1}
            onClick={() => jumpToPage(currentPage - 1, false)}
            className="rounded p-1.5 hover:bg-black/5 disabled:opacity-30 cursor-pointer"
            title="이전 페이지"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <div className="flex items-center gap-1 text-xs" style={{ color: 'var(--ink-secondary)' }}>
            <input
              type="text"
              inputMode="numeric"
              value={pageInputDraft}
              onChange={(e) => setPageInputDraft(e.target.value.replace(/[^0-9]/g, ''))}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  const v = Number(pageInputDraft)
                  if (!Number.isNaN(v) && v >= 1 && v <= numPages) {
                    jumpToPage(v, false)
                  } else {
                    setPageInputDraft(String(currentPage))
                  }
                }
              }}
              onBlur={() => {
                const v = Number(pageInputDraft)
                if (!Number.isNaN(v) && v >= 1 && v <= numPages && v !== currentPage) {
                  jumpToPage(v, false)
                } else {
                  setPageInputDraft(String(currentPage))
                }
              }}
              style={{ borderColor: 'var(--border-hairline)', backgroundColor: 'var(--paper-surface)' }}
              className="w-11 rounded border px-1 py-0.5 text-center text-xs tabular-nums"
            />
            <span className="text-xs opacity-65 tabular-nums">/ {numPages || '-'}</span>
          </div>
          <button
            type="button"
            disabled={!pdfDoc || currentPage >= numPages}
            onClick={() => jumpToPage(currentPage + 1, false)}
            className="rounded p-1.5 hover:bg-black/5 disabled:opacity-30 cursor-pointer"
            title="다음 페이지"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>

        {/* Fit Width / Fit Page + Zoom controls */}
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => {
              setZoomMode('fit-width')
              setLiveZoomRatio(1.0)
            }}
            style={
              zoomMode === 'fit-width'
                ? { backgroundColor: 'var(--accent-primary)', color: '#fff' }
                : { color: 'var(--ink-secondary)', borderColor: 'var(--border-hairline)' }
            }
            className={`rounded px-2 py-1 text-[11px] font-semibold transition cursor-pointer ${
              zoomMode === 'fit-width' ? '' : 'border hover:bg-black/5'
            }`}
            title="패널 폭에 자동 맞춤 (가로 스크롤 없음)"
          >
            폭맞춤
          </button>
          <button
            type="button"
            onClick={() => {
              setZoomMode('fit-page')
              setLiveZoomRatio(1.0)
            }}
            style={
              zoomMode === 'fit-page'
                ? { backgroundColor: 'var(--accent-primary)', color: '#fff' }
                : { color: 'var(--ink-secondary)', borderColor: 'var(--border-hairline)' }
            }
            className={`rounded px-2 py-1 text-[11px] font-semibold transition cursor-pointer ${
              zoomMode === 'fit-page' ? '' : 'border hover:bg-black/5'
            }`}
            title="한 페이지 전체 맞춤"
          >
            쪽맞춤
          </button>

          <span className="mx-0.5 h-4 w-px" style={{ backgroundColor: 'var(--border-hairline)' }} />

          <button
            type="button"
            onClick={() => handleStepZoom(-0.15)}
            className="rounded p-1.5 hover:bg-black/5 cursor-pointer"
            title="축소 (트랙패드 핀치 / Ctrl+휠 가능)"
          >
            <ZoomOut className="h-4 w-4" />
          </button>
          <span
            className="w-10 text-center text-xs tabular-nums select-none"
            style={{ color: 'var(--ink-secondary)' }}
            title="트랙패드 두 손가락 확대/축소 또는 Ctrl+휠로 PDF만 확대할 수 있습니다"
          >
            {displayPercent}%
          </span>
          <button
            type="button"
            onClick={() => handleStepZoom(0.15)}
            className="rounded p-1.5 hover:bg-black/5 cursor-pointer"
            title="확대 (트랙패드 핀치 / Ctrl+휠 가능)"
          >
            <ZoomIn className="h-4 w-4" />
          </button>
        </div>

        {/* TOC / Search / Highlight / Blocks / Crop tools */}
        <div className="flex items-center gap-0.5">
          <button
            type="button"
            disabled={!pdfDoc}
            onClick={() => {
              setTocOpen((v) => !v)
              setSearchOpen(false)
            }}
            style={
              tocOpen
                ? { backgroundColor: 'var(--accent-primary)', color: '#fff' }
                : { color: 'var(--ink-secondary)' }
            }
            className="rounded p-1.5 hover:bg-black/5 disabled:opacity-30 cursor-pointer"
            title="목차 (TOC) 점프"
          >
            <ListTree className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            disabled={!pdfDoc}
            onClick={() => {
              setSearchOpen((v) => !v)
              setTocOpen(false)
            }}
            style={
              searchOpen
                ? { backgroundColor: 'var(--accent-primary)', color: '#fff' }
                : { color: 'var(--ink-secondary)' }
            }
            className="rounded p-1.5 hover:bg-black/5 disabled:opacity-30 cursor-pointer"
            title="문서 내 키워드 검색 (디지털 + OCR 스캔 모두 지원)"
          >
            <Search className="h-3.5 w-3.5" />
          </button>
          {mode === 'citation' && (
            <button
              type="button"
              onClick={() => setShowHighlight((v) => !v)}
              style={
                showHighlight
                  ? { backgroundColor: 'var(--cite-bg)', color: 'var(--cite-ink)' }
                  : { color: 'var(--ink-muted)' }
              }
              className="rounded p-1 hover:bg-black/5 cursor-pointer"
              title={showHighlight ? '출처 강조 숨기기' : '출처 강조 표시'}
            >
              {showHighlight ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            </button>
          )}
          <button
            type="button"
            onClick={() => setShowBlocksOverlay((v) => !v)}
            style={
              showBlocksOverlay
                ? { backgroundColor: 'var(--accent-primary)', color: '#fff' }
                : { color: 'var(--ink-secondary)' }
            }
            className="rounded p-1 hover:bg-black/5 cursor-pointer"
            title="파싱 블록 표시 (클릭해 단권화에 인용)"
          >
            <Layers className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setCropSelectMode((v) => !v)
              setSelectedRegion(null)
            }}
            style={
              cropSelectMode
                ? { backgroundColor: 'var(--accent-primary)', color: '#fff' }
                : { color: 'var(--ink-secondary)' }
            }
            className="rounded p-1 hover:bg-black/5 cursor-pointer"
            title="영역 드래그 → 단권화에 인용/이미지 발췌"
          >
            <Crop className="h-3.5 w-3.5" />
          </button>

          {mode === 'citation' && target?.quote && target.page === currentPage && activeBbox && (
            <button
              type="button"
              onClick={() => setForceFallback(true)}
              style={{ color: 'var(--ink-secondary)', borderColor: 'var(--border-hairline)' }}
              className="rounded border px-1.5 py-0.5 text-[10px] hover:bg-black/5 cursor-pointer"
              title="좌표가 어긋나면 텍스트 매칭으로 재탐색"
            >
              위치보정
            </button>
          )}
        </div>
      </div>

      {/* In-PDF Keyword Search Strip (works across all digital & GLM-OCR pages with bbox highlight!) */}
      {searchOpen && pdfDoc && (
        <div
          style={{
            backgroundColor: 'var(--paper-surface)',
            borderColor: 'var(--border-hairline)',
          }}
          className="flex items-center gap-1.5 border-b px-3 py-1.5 text-xs"
        >
          <Search className="h-3.5 w-3.5 shrink-0 opacity-50" />
          <input
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault()
                jumpToSearchMatch(searchMatchIdx + (e.shiftKey ? -1 : 1))
              } else if (e.key === 'Escape') {
                setSearchOpen(false)
              }
            }}
            placeholder="문서 내 키워드 검색 (Enter 다음, Shift+Enter 이전)"
            autoFocus
            style={{ color: 'var(--ink-primary)' }}
            className="min-w-0 flex-1 bg-transparent text-xs focus:outline-none"
          />
          {searchQuery.trim() && (
            <span style={{ color: 'var(--ink-muted)' }} className="shrink-0 text-[11px] tabular-nums">
              {searchMatches.length > 0 ? `${searchMatchIdx + 1} / ${searchMatches.length}` : '0건'}
            </span>
          )}
          <button
            type="button"
            disabled={searchMatches.length === 0}
            onClick={() => jumpToSearchMatch(searchMatchIdx - 1)}
            className="rounded p-1 hover:bg-black/5 disabled:opacity-30 cursor-pointer"
            title="이전 일치"
          >
            <ChevronUp className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            disabled={searchMatches.length === 0}
            onClick={() => jumpToSearchMatch(searchMatchIdx + 1)}
            className="rounded p-1 hover:bg-black/5 disabled:opacity-30 cursor-pointer"
            title="다음 일치"
          >
            <ChevronDown className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setSearchOpen(false)
              setSearchQuery('')
            }}
            className="rounded p-1 hover:bg-black/5 cursor-pointer"
            title="검색 닫기"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Collapsible PDF Table of Contents (Bookmarks or Extracted Headings) */}
      {tocOpen && pdfDoc && (
        <div
          style={{
            backgroundColor: 'var(--paper-surface)',
            borderColor: 'var(--border-strong)',
          }}
          className="max-h-56 overflow-y-auto border-b px-3 py-2 space-y-0.5 text-xs"
        >
          <div className="mb-1 flex items-center justify-between">
            <span style={{ color: 'var(--ink-muted)' }} className="text-[11px] font-bold">
              목차 ({tocItems.length})
            </span>
            <button
              type="button"
              onClick={() => setTocOpen(false)}
              className="rounded p-0.5 hover:bg-black/5 cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
          {tocItems.length === 0 ? (
            <p style={{ color: 'var(--ink-muted)' }} className="py-2 text-center text-[11px]">
              이 PDF에는 목차(북마크) 또는 추출된 제목 블록이 없습니다.
            </p>
          ) : (
            tocItems.map((it, i) => (
              <button
                key={`${it.page}-${i}`}
                type="button"
                onClick={() => {
                  jumpToPage(it.page, false)
                  setTocOpen(false)
                }}
                style={{
                  paddingLeft: `${8 + Math.min(it.level, 3) * 14}px`,
                  color: it.page === currentPage ? 'var(--accent-primary)' : 'var(--ink-primary)',
                  backgroundColor: it.page === currentPage ? 'var(--accent-soft)' : 'transparent',
                }}
                className="flex w-full items-center justify-between gap-2 rounded-md py-1 pr-2 text-left text-[12px] hover:bg-black/5 cursor-pointer"
              >
                <span className="truncate">{it.title}</span>
                <span style={{ color: 'var(--ink-muted)' }} className="shrink-0 text-[10.5px]">
                  p.{it.page}
                </span>
              </button>
            ))
          )}
        </div>
      )}

      {/* Citation Quote Strip (Citation mode only) */}
      {mode === 'citation' && target?.quote && target.page === currentPage && (
        <div
          style={{
            backgroundColor: 'var(--warn-bg)',
            borderColor: 'var(--warn-border)',
            color: 'var(--warn-ink)',
          }}
          className="flex items-start justify-between gap-2 border-b px-3 py-1.5 text-xs"
        >
          <p className="line-clamp-2 leading-snug">
            <span className="font-semibold">p.{currentPage} 발췌: </span>
            {target.quote}
          </p>
          <SaveToNotePopover
            payload={{
              kind: 'citation',
              docId: target.docId,
              docName: target.docName,
              page: currentPage,
              bbox: activeBbox,
              quote: target.quote || '',
              blockId: target.blockId ?? null,
            }}
            buttonLabel="단권화에 인용"
            savedLabel="인용됨"
            placement="bottom"
            variant="primary"
          />
        </div>
      )}

      {/* Drag Region / Block Selection Action Bar */}
      {(selectedRegion || selectedBlock) && target && (
        <div
          style={{
            backgroundColor: 'var(--accent-soft)',
            borderColor: 'var(--accent-border)',
            color: 'var(--accent-primary)',
          }}
          className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-1.5 text-xs"
        >
          <span className="truncate max-w-[200px] font-medium">
            {selectedBlock ? selectedBlock.text.slice(0, 48) : `p.${currentPage} 영역 선택됨`}
          </span>
          <div className="flex items-center gap-1.5">
            <SaveToNotePopover
              payload={{
                kind: 'citation',
                docId: target.docId,
                docName: target.docName,
                page: currentPage,
                bbox: selectedBlock?.bbox ?? selectedRegion,
                quote: selectedBlock?.text ?? `${target.docName} p.${currentPage}`,
                blockId: selectedBlock?.block_id ?? null,
              }}
              buttonLabel="단권화 인용"
              savedLabel="인용됨"
              placement="bottom"
              variant="primary"
              onSaved={() => {
                setSelectedRegion(null)
                setSelectedBlock(null)
              }}
            />
            {(selectedBlock?.bbox || selectedRegion) && (
              <SaveToNotePopover
                payload={{
                  kind: 'crop',
                  docId: target.docId,
                  docName: target.docName,
                  page: currentPage,
                  bbox: (selectedBlock?.bbox || selectedRegion)!,
                  label: selectedBlock ? `${target.docName} p.${currentPage}` : undefined,
                  blockId: selectedBlock?.block_id ?? null,
                }}
                buttonLabel="이미지 발췌"
                savedLabel="발췌됨"
                placement="bottom"
                variant="outline"
                onSaved={() => {
                  setSelectedRegion(null)
                  setSelectedBlock(null)
                  setCropSelectMode(false)
                }}
              />
            )}
            <button
              type="button"
              onClick={() => {
                setSelectedRegion(null)
                setSelectedBlock(null)
              }}
              className="rounded p-0.5 hover:bg-black/5 cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Scrollable PDF Viewport (Continuous Virtualized Infinite Scroll + Local Trackpad Pinch) */}
      <div
        ref={viewportRef}
        data-pdf-viewport="true"
        onScroll={handleViewportScroll}
        onWheel={handleManualUserScrollIntent}
        onTouchStart={handleManualUserScrollIntent}
        onPointerDown={handleManualUserScrollIntent}
        className="flex-1 overflow-auto px-2.5 py-2 overscroll-contain"
        style={{ touchAction: 'pan-x pan-y' }}
      >
        {!target && (
          <div
            className="flex h-full flex-col items-center justify-center p-6 text-center"
            style={{ color: 'var(--ink-muted)' }}
          >
            <FileText className="h-8 w-8 mb-2 opacity-40" />
            <p className="text-xs font-medium">
              {mode === 'citation'
                ? '출처 칩을 클릭하면 해당 원본 PDF 페이지가 여기에 열립니다.'
                : '좌측 자료함에서 참고자료 PDF를 선택하세요.'}
            </p>
          </div>
        )}

        {loading && (
          <div
            className="flex h-40 items-center justify-center gap-2 text-xs"
            style={{ color: 'var(--ink-secondary)' }}
          >
            <Loader2 className="h-4 w-4 animate-spin" />
            원본 PDF 불러오는 중...
          </div>
        )}

        {loadError && (
          <div
            style={{
              backgroundColor: 'var(--danger-bg)',
              borderColor: 'var(--danger-border)',
              color: 'var(--danger-ink)',
            }}
            className="m-3 rounded-lg border p-3 text-xs space-y-2"
          >
            <div>PDF를 불러오지 못했습니다: {loadError}</div>
            <button
              type="button"
              onClick={() => setRetrySeq((n) => n + 1)}
              style={{
                backgroundColor: 'var(--paper-surface)',
                borderColor: 'var(--danger-border)',
                color: 'var(--danger-ink)',
              }}
              className="rounded border px-2 py-1 text-[11px] font-medium hover:opacity-85 cursor-pointer"
            >
              다시 불러오기
            </button>
          </div>
        )}

        {pdfDoc && !loading && !loadError && (
          <div
            ref={pagesWrapRef}
            style={
              liveZoomRatio !== 1.0
                ? {
                    transform: `scale(${liveZoomRatio})`,
                    transformOrigin: 'top center',
                    willChange: 'transform',
                  }
                : undefined
            }
          >
            {allPageNumbers.map((pNum) => {
              const inWindow =
                pNum >= currentPage - RENDER_WINDOW_BEFORE &&
                pNum <= currentPage + RENDER_WINDOW_AFTER
              const pageHighlightBbox =
                activeSearchMatch && activeSearchMatch.page === pNum && activeSearchMatch.bbox
                  ? activeSearchMatch.bbox
                  : mode === 'citation' && !forceFallback && target && target.page === pNum
                    ? target.bbox ?? null
                    : null
              return (
                <PdfPageCanvas
                  key={`${mode}-${target?.docId}-${pNum}`}
                  pdfDoc={pdfDoc}
                  pageNumber={pNum}
                  scale={effectiveScale}
                  estimatedSize={basePageSize}
                  isActive={pNum === currentPage}
                  isInRenderWindow={inWindow}
                  jumpNonce={pNum === jumpTargetPage ? jumpNonce : 0}
                  highlightBbox={pageHighlightBbox}
                  showHighlight={showHighlight}
                  fallbackQuote={mode === 'citation' && pNum === target?.page ? target?.quote : undefined}
                  pageBlocks={pNum === currentPage ? pageBlocks : emptyBlocks}
                  showBlocksOverlay={showBlocksOverlay}
                  benchmarkBlocks={benchmarkByPage.get(pNum)}
                  cropSelectMode={cropSelectMode && pNum === currentPage}
                  onSelectRegion={handleSelectRegion}
                  onClickBlock={handleClickBlock}
                  onBaseSizeMeasured={handleBaseSizeMeasured}
                  onHighlightModeDetected={pNum === target?.page ? handleHighlightModeDetected : undefined}
                />
              )
            })}
          </div>
        )}
      </div>
    </div>
  )

  return (
    <>
      {expanded && (
        <div
          className="fixed inset-0 z-40 bg-black/45 backdrop-blur-[1px]"
          onClick={() => setExpanded(false)}
        />
      )}
      {viewerContent}
    </>
  )
}
