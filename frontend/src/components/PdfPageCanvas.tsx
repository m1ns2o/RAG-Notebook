import React, { useEffect, useRef, useState } from 'react'
import * as pdfjsLib from 'pdfjs-dist'
import type { PDFDocumentProxy, PDFPageProxy, RenderTask } from 'pdfjs-dist'
import type { BBox, ParsedBlock } from '../types'

interface PdfPageCanvasProps {
  pdfDoc: PDFDocumentProxy
  pageNumber: number
  scale: number
  estimatedSize?: { width: number; height: number }
  isActive: boolean
  isInRenderWindow: boolean
  jumpNonce?: number
  highlightBbox: BBox | null
  showHighlight?: boolean
  fallbackQuote?: string
  pageBlocks: ParsedBlock[]
  showBlocksOverlay: boolean
  benchmarkBlocks?: ParsedBlock[]
  cropSelectMode: boolean
  onSelectRegion?: (bbox: BBox) => void
  onClickBlock?: (block: ParsedBlock) => void
  onHighlightModeDetected?: (mode: 'bbox' | 'text_fallback' | 'ocr_fallback' | 'none') => void
  onBaseSizeMeasured?: (pageNumber: number, size: { width: number; height: number }) => void
}

function normStr(s: string): string {
  return (s || '').replace(/[\s.,;:!?()[\]{}"'`~·•\-]+/g, '').toLowerCase()
}

export const PdfPageCanvas: React.FC<PdfPageCanvasProps> = React.memo(({
  pdfDoc,
  pageNumber,
  scale,
  estimatedSize,
  isActive,
  isInRenderWindow,
  jumpNonce = 0,
  highlightBbox,
  showHighlight = true,
  fallbackQuote,
  pageBlocks,
  showBlocksOverlay,
  benchmarkBlocks,
  cropSelectMode,
  onSelectRegion,
  onClickBlock,
  onHighlightModeDetected,
  onBaseSizeMeasured,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const renderTaskRef = useRef<RenderTask | null>(null)
  const activeRenderPromiseRef = useRef<Promise<void>>(Promise.resolve())
  const measuredBaseRef = useRef<{ width: number; height: number } | null>(null)

  const [viewportSize, setViewportSize] = useState<{ width: number; height: number }>(() => ({
    width: Math.floor((estimatedSize?.width ?? 595) * scale),
    height: Math.floor((estimatedSize?.height ?? 842) * scale),
  }))

  // Keep placeholder / unrendered page dimensions synchronized immediately with scale & base page size
  useEffect(() => {
    const base = measuredBaseRef.current ?? estimatedSize ?? { width: 595, height: 842 }
    const nextW = Math.floor(base.width * scale)
    const nextH = Math.floor(base.height * scale)
    setViewportSize((prev) =>
      Math.abs(prev.width - nextW) >= 1 || Math.abs(prev.height - nextH) >= 1
        ? { width: nextW, height: nextH }
        : prev,
    )
  }, [scale, estimatedSize?.width, estimatedSize?.height])
  const [renderError, setRenderError] = useState<string | null>(null)
  const [renderRetry, setRenderRetry] = useState<number>(0)
  const [fallbackRects, setFallbackRects] = useState<BBox[]>([])
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null)
  const [dragCurrent, setDragCurrent] = useState<{ x: number; y: number } | null>(null)

  // Effect A: Strictly serialized PDF canvas rendering ONLY.
  // Never re-runs when pageBlocks, highlightBbox, or callbacks change — prevents mid-draw cancellation & blank canvas!
  useEffect(() => {
    let cancelled = false
    const canvas = canvasRef.current

    if (!isInRenderWindow) {
      if (renderTaskRef.current) {
        try {
          renderTaskRef.current.cancel()
        } catch {
          // ignore
        }
        renderTaskRef.current = null
      }
      if (canvas) {
        canvas.width = 0
        canvas.height = 0
      }
      return
    }

    const runRender = async () => {
      // Wait for any previous render() on this exact canvas to fully settle before touching canvas!
      if (renderTaskRef.current) {
        try {
          renderTaskRef.current.cancel()
        } catch {
          // ignore
        }
      }
      await activeRenderPromiseRef.current.catch(() => undefined)
      if (cancelled) return

      setRenderError(null)
      try {
        const page: PDFPageProxy = await pdfDoc.getPage(pageNumber)
        if (cancelled) return

        const baseVp = page.getViewport({ scale: 1 })
        const prevBase = measuredBaseRef.current
        measuredBaseRef.current = { width: baseVp.width, height: baseVp.height }
        if (
          !prevBase ||
          Math.abs(prevBase.width - baseVp.width) >= 1 ||
          Math.abs(prevBase.height - baseVp.height) >= 1
        ) {
          onBaseSizeMeasured?.(pageNumber, { width: baseVp.width, height: baseVp.height })
        }
        const viewport = page.getViewport({ scale })
        setViewportSize({ width: Math.floor(viewport.width), height: Math.floor(viewport.height) })

        const targetCanvas = canvasRef.current
        if (!targetCanvas || cancelled) return

        // Crisp Retina rendering capped at 2.0x DPR (full sharpness + 36% faster fill & Jetsam-safe)
        const dpr = Math.min(window.devicePixelRatio || 1, 2.0)
        const pixelW = Math.max(1, Math.floor(viewport.width * dpr))
        const pixelH = Math.max(1, Math.floor(viewport.height * dpr))

        targetCanvas.width = pixelW
        targetCanvas.height = pixelH
        targetCanvas.style.width = `${viewport.width}px`
        targetCanvas.style.height = `${viewport.height}px`

        const ctx = targetCanvas.getContext('2d', { alpha: false })
        if (!ctx || cancelled) return

        ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
        // Always initialize clean paper white so alpha:false canvas never flashes dark/blank
        ctx.fillStyle = '#ffffff'
        ctx.fillRect(0, 0, viewport.width, viewport.height)

        const task = page.render({ canvasContext: ctx, viewport })
        renderTaskRef.current = task
        await task.promise
        if (renderTaskRef.current === task) {
          renderTaskRef.current = null
        }
      } catch (err: unknown) {
        const name = err instanceof Error ? err.name : ''
        const msg = err instanceof Error ? err.message : String(err)
        if (name === 'RenderingCancelledException' || msg.includes('Rendering cancelled')) {
          return
        }
        if (!cancelled) {
          console.error(`[PdfPageCanvas] page ${pageNumber} render error:`, err)
          setRenderError(msg || '페이지 렌더링 오류')
        }
      }
    }

    const promise = runRender()
    activeRenderPromiseRef.current = promise

    return () => {
      cancelled = true
      if (renderTaskRef.current) {
        try {
          renderTaskRef.current.cancel()
        } catch {
          // ignore
        }
      }
    }
  }, [pdfDoc, pageNumber, scale, isInRenderWindow, renderRetry])

  // Effect B: Independent Tier-2 fallback text matching (scale-invariant, never interrupts canvas rendering)
  useEffect(() => {
    let cancelled = false
    if (!isActive) return

    if (highlightBbox) {
      setFallbackRects([])
      onHighlightModeDetected?.('bbox')
      return
    }

    if (!fallbackQuote || fallbackQuote.trim().length < 3) {
      setFallbackRects([])
      onHighlightModeDetected?.('none')
      return
    }

    async function computeFallback() {
      try {
        const page = await pdfDoc.getPage(pageNumber)
        if (cancelled) return
        const baseViewport = page.getViewport({ scale: 1 })
        const matched = await findFallbackTextRects(page, baseViewport, fallbackQuote!, pageBlocks)
        if (!cancelled) {
          setFallbackRects(matched.rects)
          onHighlightModeDetected?.(matched.mode)
        }
      } catch {
        if (!cancelled) {
          setFallbackRects([])
          onHighlightModeDetected?.('none')
        }
      }
    }

    computeFallback()
    return () => {
      cancelled = true
    }
  }, [pdfDoc, pageNumber, isActive, highlightBbox, fallbackQuote, pageBlocks, onHighlightModeDetected])

  const lastScrolledJumpNonceRef = useRef<number>(0)

  // Auto-scroll highlighted bbox ONCE per explicit programmatic jump — NEVER fights manual scrolling!
  useEffect(() => {
    if (!isActive || jumpNonce <= 0 || jumpNonce === lastScrolledJumpNonceRef.current) return
    const targetBox = highlightBbox || fallbackRects[0]
    if (!targetBox || !containerRef.current) return
    lastScrolledJumpNonceRef.current = jumpNonce
    const vp = containerRef.current.closest('[data-pdf-viewport="true"]') as HTMLElement | null
    if (vp) {
      const boxCenterRatio = (targetBox[1] + targetBox[3]) / 2
      const desiredTop =
        containerRef.current.offsetTop +
        boxCenterRatio * containerRef.current.offsetHeight -
        vp.clientHeight * 0.42
      vp.scrollTop = Math.max(0, desiredTop)
    }
  }, [isActive, jumpNonce, highlightBbox, fallbackRects])

  // Pointer drag selection for 300DPI crop / reverse citation (works with mouse + iPad touch!)
  const getNormalizedPoint = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height))
    return { x, y }
  }

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!cropSelectMode) return
    e.currentTarget.setPointerCapture(e.pointerId)
    const pt = getNormalizedPoint(e)
    setDragStart(pt)
    setDragCurrent(pt)
  }

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!cropSelectMode || !dragStart) return
    setDragCurrent(getNormalizedPoint(e))
  }

  const handlePointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!cropSelectMode || !dragStart || !dragCurrent) return
    e.currentTarget.releasePointerCapture(e.pointerId)
    const x1 = Math.min(dragStart.x, dragCurrent.x)
    const y1 = Math.min(dragStart.y, dragCurrent.y)
    const x2 = Math.max(dragStart.x, dragCurrent.x)
    const y2 = Math.max(dragStart.y, dragCurrent.y)
    setDragStart(null)
    setDragCurrent(null)
    if (x2 - x1 >= 0.015 && y2 - y1 >= 0.01) {
      onSelectRegion?.([
        Number(x1.toFixed(5)),
        Number(y1.toFixed(5)),
        Number(x2.toFixed(5)),
        Number(y2.toFixed(5)),
      ])
    }
  }

  const activeDragRect: BBox | null =
    dragStart && dragCurrent
      ? [
          Math.min(dragStart.x, dragCurrent.x),
          Math.min(dragStart.y, dragCurrent.y),
          Math.max(dragStart.x, dragCurrent.x),
          Math.max(dragStart.y, dragCurrent.y),
        ]
      : null

  const vw = viewportSize.width
  const vh = viewportSize.height

  return (
    <div
      ref={containerRef}
      data-pdf-page={pageNumber}
      style={{ width: vw, height: vh, boxSizing: 'content-box', isolation: 'isolate' }}
      className={`relative mx-auto my-2.5 shadow-sm bg-white border transition ${
        isActive ? 'border-blue-500/45 ring-1 ring-blue-500/15' : 'border-slate-300/70'
      }`}
    >
      {/* Page number pill */}
      <div className="absolute top-1.5 right-1.5 z-20 rounded bg-slate-900/60 px-1.5 py-0.5 text-[10px] font-medium text-white select-none pointer-events-none">
        p.{pageNumber}
      </div>

      {isInRenderWindow ? (
        <canvas ref={canvasRef} className="block select-none" />
      ) : (
        <div className="flex h-full w-full items-center justify-center bg-white text-[11px] text-slate-300 select-none">
          p.{pageNumber}
        </div>
      )}

      {renderError && (
        <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-2 bg-white/90 p-4 text-center text-xs text-red-700">
          <span>p.{pageNumber} 렌더링 실패: {renderError}</span>
          <button
            type="button"
            onClick={() => setRenderRetry((n) => n + 1)}
            className="rounded border border-red-300 bg-white px-2.5 py-1 text-[11px] font-medium hover:bg-red-50 cursor-pointer"
          >
            페이지 다시 그리기
          </button>
        </div>
      )}

      {/* Layer 1: True-paper Highlighter Fill (mix-blend-mode: multiply keeps black text 100% crisp & pure black!) */}
      {showHighlight && (highlightBbox || fallbackRects.length > 0) && (
        <svg
          width={vw}
          height={vh}
          viewBox={`0 0 ${vw} ${vh}`}
          style={{ mixBlendMode: 'multiply' }}
          className="absolute inset-0 pointer-events-none"
        >
          {highlightBbox && (
            <rect
              x={highlightBbox[0] * vw}
              y={highlightBbox[1] * vh}
              width={Math.max(8, (highlightBbox[2] - highlightBbox[0]) * vw)}
              height={Math.max(8, (highlightBbox[3] - highlightBbox[1]) * vh)}
              fill="#f2dc7e"
              fillOpacity={0.44}
              rx={3}
              className="pdf-bbox-highlight"
            />
          )}

          {!highlightBbox &&
            fallbackRects.map((rect, i) => (
              <rect
                key={`fb-fill-${i}`}
                x={rect[0] * vw}
                y={rect[1] * vh}
                width={Math.max(8, (rect[2] - rect[0]) * vw)}
                height={Math.max(8, (rect[3] - rect[1]) * vh)}
                fill="#9dc2e6"
                fillOpacity={0.38}
                rx={2}
                className="pdf-bbox-highlight"
              />
            ))}
        </svg>
      )}

      {/* Layer 2: Crisp Borders, Block Outlines, Benchmark Boxes & Interactive Drag Crop */}
      <svg
        width={vw}
        height={vh}
        viewBox={`0 0 ${vw} ${vh}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        className={`absolute inset-0 z-10 ${
          cropSelectMode ? 'cursor-crosshair touch-none' : 'pointer-events-none'
        }`}
      >
        {/* Optional parsed block outlines for 1-click cite/crop */}
        {showBlocksOverlay &&
          pageBlocks.map((blk) => {
            if (!blk.bbox) return null
            const [x1, y1, x2, y2] = blk.bbox
            return (
              <g
                key={blk.block_id}
                className="pointer-events-auto cursor-pointer"
                onClick={() => onClickBlock?.(blk)}
              >
                <rect
                  x={x1 * vw}
                  y={y1 * vh}
                  width={(x2 - x1) * vw}
                  height={(y2 - y1) * vh}
                  fill="#3b82f6"
                  fillOpacity={0.05}
                  stroke="#3b82f6"
                  strokeOpacity={0.45}
                  strokeWidth={1}
                  rx={3}
                />
                <title>{`[${blk.block_type}] ${blk.text.slice(0, 120)}`}</title>
              </g>
            )
          })}

        {/* Optional OCR Benchmark comparison boxes */}
        {benchmarkBlocks &&
          benchmarkBlocks.map((blk) => {
            if (!blk.bbox) return null
            const [x1, y1, x2, y2] = blk.bbox
            return (
              <g key={`bmk-${blk.block_id}`}>
                <rect
                  x={x1 * vw}
                  y={y1 * vh}
                  width={(x2 - x1) * vw}
                  height={(y2 - y1) * vh}
                  fill="#10b981"
                  fillOpacity={0.1}
                  stroke="#059669"
                  strokeWidth={1.5}
                  strokeDasharray="4 2"
                  rx={2}
                />
                <text
                  x={x1 * vw + 3}
                  y={Math.max(12, y1 * vh + 11)}
                  fill="#065f46"
                  fontSize="10"
                  fontWeight="600"
                >
                  {blk.block_type}
                </text>
              </g>
            )
          })}

        {/* Mildliner-style low-glare frame + left accent bar for instant visual lock-on */}
        {showHighlight && highlightBbox && (
          <g data-primary-highlight="true">
            <rect
              x={highlightBbox[0] * vw}
              y={highlightBbox[1] * vh}
              width={Math.max(8, (highlightBbox[2] - highlightBbox[0]) * vw)}
              height={Math.max(8, (highlightBbox[3] - highlightBbox[1]) * vh)}
              fill="none"
              stroke="#bfa04b"
              strokeOpacity={0.72}
              strokeWidth={1.35}
              rx={3}
            />
            <rect
              x={Math.max(0, highlightBbox[0] * vw - 1)}
              y={highlightBbox[1] * vh}
              width={3.5}
              height={Math.max(8, (highlightBbox[3] - highlightBbox[1]) * vh)}
              fill="#c69b3a"
              fillOpacity={0.85}
              rx={1.5}
            />
          </g>
        )}

        {/* Clear calm frame around fallback rects */}
        {showHighlight &&
          !highlightBbox &&
          fallbackRects.map((rect, i) => (
            <rect
              key={`fb-stroke-${i}`}
              data-primary-highlight={i === 0 ? 'true' : undefined}
              x={rect[0] * vw}
              y={rect[1] * vh}
              width={Math.max(8, (rect[2] - rect[0]) * vw)}
              height={Math.max(8, (rect[3] - rect[1]) * vh)}
              fill="none"
              stroke="#4a7ab0"
              strokeOpacity={0.7}
              strokeWidth={1.25}
              strokeDasharray="4 2"
              rx={2}
            />
          ))}

        {/* Active interactive drag crop box */}
        {activeDragRect && (
          <rect
            x={activeDragRect[0] * vw}
            y={activeDragRect[1] * vh}
            width={(activeDragRect[2] - activeDragRect[0]) * vw}
            height={(activeDragRect[3] - activeDragRect[1]) * vh}
            fill="#0ea5e9"
            fillOpacity={0.14}
            stroke="#0284c7"
            strokeWidth={1.75}
            strokeDasharray="6 3"
          />
        )}
      </svg>
    </div>
  )
})

async function findFallbackTextRects(
  page: PDFPageProxy,
  viewport: ReturnType<PDFPageProxy['getViewport']>,
  quote: string,
  pageBlocks: ParsedBlock[],
): Promise<{ rects: BBox[]; mode: 'text_fallback' | 'ocr_fallback' | 'none' }> {
  const nq = normStr(quote)
  if (!nq) return { rects: [], mode: 'none' }

  // 1. Try PDF.js native text layer matching first
  try {
    const textContent = await page.getTextContent()
    const items = textContent.items as Array<{
      str?: string
      transform?: number[]
      width?: number
      height?: number
    }>
    const matchedBoxes: BBox[] = []
    const tokens = quote
      .split(/\s+/)
      .map((t) => normStr(t))
      .filter((t) => t.length >= 2)

    for (const item of items) {
      if (!item.str || !item.transform) continue
      const ni = normStr(item.str)
      if (!ni) continue
      const hit =
        (ni.length >= 4 && (nq.includes(ni) || ni.includes(nq.slice(0, Math.min(20, nq.length))))) ||
        tokens.some((tok) => tok.length >= 3 && ni.includes(tok))
      if (!hit) continue

      const tx = pdfjsLib.Util.transform(viewport.transform, item.transform)
      const fontHeight = Math.hypot(tx[2], tx[3]) || (item.height || 12) * viewport.scale
      const x1 = tx[4] / viewport.width
      const y2 = tx[5] / viewport.height
      const y1 = (tx[5] - fontHeight) / viewport.height
      const x2 = (tx[4] + (item.width || item.str.length * 6) * viewport.scale) / viewport.width
      matchedBoxes.push([
        Math.max(0, Math.min(1, x1)),
        Math.max(0, Math.min(1, y1)),
        Math.max(0, Math.min(1, x2)),
        Math.max(0, Math.min(1, y2)),
      ])
    }

    if (matchedBoxes.length > 0) {
      const limited = matchedBoxes.slice(0, 12)
      return { rects: limited, mode: 'text_fallback' }
    }
  } catch {
    // ignore text layer errors on image-only scans
  }

  // 2. Fallback to OCR/parsed blocks on the same page
  let bestBlock: ParsedBlock | null = null
  let bestScore = 0
  for (const blk of pageBlocks) {
    if (!blk.bbox) continue
    const nb = normStr(blk.text)
    if (!nb) continue
    if (nb.includes(nq) || nq.includes(nb)) {
      bestBlock = blk
      bestScore = 100
      break
    }
    const words = quote.split(/\s+/).filter((w) => w.length >= 2)
    if (words.length > 0) {
      const hits = words.filter((w) => nb.includes(normStr(w))).length
      const sc = (hits / words.length) * 100
      if (sc > bestScore) {
        bestScore = sc
        bestBlock = blk
      }
    }
  }

  if (bestBlock?.bbox && bestScore >= 35) {
    return { rects: [bestBlock.bbox], mode: 'ocr_fallback' }
  }

  return { rects: [], mode: 'none' }
}
