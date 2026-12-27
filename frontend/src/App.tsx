import React, { useEffect, useMemo, useState } from 'react'
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'
import {
  BookOpen,
  FileText,
  GripVertical,
  MessageSquare,
  PanelLeft,
  RotateCcw,
} from 'lucide-react'
import { isNativePdfBridgeAvailable } from './lib/pdfBridge'
import { useWorkspaceStore, type WorkspacePaneId } from './store/useWorkspaceStore'
import { ChatPanel } from './components/ChatPanel'
import { NoteEditorPanel } from './components/NoteEditorPanel'
import { PdfSideViewer } from './components/PdfSideViewer'
import { SidebarExplorer } from './components/SidebarExplorer'

const DEFAULT_ORDER_KEY = 'library|chat|citation|document'

const PANE_LABELS: Record<WorkspacePaneId, string> = {
  library: '자료함',
  document: '문서',
  chat: '대화',
  citation: '출처 PDF',
}

function computeDefaultSizes(visible: WorkspacePaneId[]): Record<WorkspacePaneId, number> {
  const sizes: Record<WorkspacePaneId, number> = {
    library: 20,
    document: 35,
    chat: 35,
    citation: 42,
  }
  if (visible.length === 1) {
    sizes[visible[0]] = 100
    return sizes
  }
  const hasLib = visible.includes('library')
  const others = visible.filter((id) => id !== 'library')
  const libSize = hasLib ? 22 : 0
  if (hasLib) sizes.library = libSize
  const remaining = 100 - libSize

  if (others.length === 1) {
    sizes[others[0]] = remaining
  } else if (others.length === 2) {
    if (others.includes('citation')) {
      const citSize = hasLib ? 41 : 48
      const otherId = others.find((id) => id !== 'citation')!
      sizes.citation = citSize
      sizes[otherId] = remaining - citSize
    } else {
      const half = Math.floor(remaining / 2)
      sizes[others[0]] = half
      sizes[others[1]] = remaining - half
    }
  } else if (others.length === 3) {
    const base = Math.floor(remaining / 3)
    const extra = remaining - base * 3
    others.forEach((id, idx) => {
      sizes[id] = base + (idx === 1 ? extra : 0)
    })
  }
  return sizes
}

export function App() {
  const libraryOpen = useWorkspaceStore((s) => s.libraryOpen)
  const setLibraryOpen = useWorkspaceStore((s) => s.setLibraryOpen)
  const leftPane = useWorkspaceStore((s) => s.leftPane)
  const closeLeftPane = useWorkspaceStore((s) => s.closeLeftPane)
  const chatOpen = useWorkspaceStore((s) => s.chatOpen)
  const setChatOpen = useWorkspaceStore((s) => s.setChatOpen)
  const sourcePdfOpen = useWorkspaceStore((s) => s.sourcePdfOpen)
  const setSourcePdfOpen = useWorkspaceStore((s) => s.setSourcePdfOpen)
  const sourcePdfTarget = useWorkspaceStore((s) => s.sourcePdfTarget)
  const paneOrder = useWorkspaceStore((s) => s.paneOrder)
  const reorderPanes = useWorkspaceStore((s) => s.reorderPanes)
  const resetPaneOrder = useWorkspaceStore((s) => s.resetPaneOrder)
  const toast = useWorkspaceStore((s) => s.toast)
  const clearToast = useWorkspaceStore((s) => s.clearToast)
  const uploadQueue = useWorkspaceStore((s) => s.uploadQueue)
  const refreshAll = useWorkspaceStore((s) => s.refreshAll)

  const [isNarrow, setIsNarrow] = useState<boolean>(
    typeof window !== 'undefined' ? window.innerWidth < 1024 : false,
  )
  const [draggingPane, setDraggingPane] = useState<WorkspacePaneId | null>(null)
  const [dropTarget, setDropTarget] = useState<{
    paneId: WorkspacePaneId
    side: 'before' | 'after'
  } | null>(null)

  const nativeBridge = isNativePdfBridgeAvailable()

  useEffect(() => {
    refreshAll()
  }, [refreshAll])

  // Smart auto-collapse for iPad 13" Portrait (1024px) & Landscape (1366px):
  // - On Portrait (<1200px), keep max 2 active reading panes side-by-side (~512px each)
  // - On Landscape (<1480px), 3 panes fit nicely (~260 + 520 + 580px), collapse library only if all 4 open
  useEffect(() => {
    if (isNarrow || nativeBridge || !libraryOpen) return
    const activeMainCount = Number(Boolean(leftPane)) + Number(chatOpen) + Number(sourcePdfOpen)
    if (window.innerWidth < 1200 && activeMainCount >= 2) {
      setLibraryOpen(false)
    } else if (window.innerWidth < 1480 && activeMainCount >= 3) {
      setLibraryOpen(false)
    }
  }, [sourcePdfOpen, leftPane, isNarrow, nativeBridge])

  useEffect(() => {
    const onResize = () => setIsNarrow(window.innerWidth < 1024)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])

  const visiblePanes = useMemo<WorkspacePaneId[]>(() => {
    return paneOrder.filter((id) => {
      if (id === 'library') return libraryOpen
      if (id === 'document') return Boolean(leftPane)
      if (id === 'chat') return chatOpen
      if (id === 'citation') return !nativeBridge && sourcePdfOpen
      return false
    })
  }, [paneOrder, libraryOpen, leftPane, chatOpen, sourcePdfOpen, nativeBridge])

  const defaultSizes = useMemo(() => computeDefaultSizes(visiblePanes), [visiblePanes])
  const isCustomOrder = paneOrder.join('|') !== DEFAULT_ORDER_KEY

  const renderDragHandle = (paneId: WorkspacePaneId) => (
    <span
      draggable
      onDragStart={(e) => {
        setDraggingPane(paneId)
        e.dataTransfer.effectAllowed = 'move'
        e.dataTransfer.setData('text/plain', paneId)
      }}
      onDragEnd={() => {
        setDraggingPane(null)
        setDropTarget(null)
      }}
      style={{ color: 'var(--ink-muted)' }}
      className="inline-flex shrink-0 items-center justify-center rounded p-0.5 hover:bg-black/5 cursor-grab active:cursor-grabbing"
      title={`${PANE_LABELS[paneId]} 패널을 드래그하여 순서를 변경할 수 있습니다`}
    >
      <GripVertical className="h-3.5 w-3.5" />
    </span>
  )

  const renderPaneBody = (paneId: WorkspacePaneId) => {
    const handle = !isNarrow ? renderDragHandle(paneId) : undefined
    if (paneId === 'library') {
      return <SidebarExplorer dragHandle={handle} onClose={() => setLibraryOpen(false)} />
    }
    if (paneId === 'document' && leftPane) {
      return leftPane.kind === 'note' ? (
        <NoteEditorPanel noteId={leftPane.noteId} onClose={closeLeftPane} dragHandle={handle} />
      ) : (
        <PdfSideViewer
          mode="reference"
          target={{
            docId: leftPane.docId,
            docName: leftPane.docName,
            page: leftPane.page,
            nonce: leftPane.nonce,
          }}
          onClose={closeLeftPane}
          dragHandle={handle}
        />
      )
    }
    if (paneId === 'chat') {
      return <ChatPanel onClose={() => setChatOpen(false)} dragHandle={handle} />
    }
    if (paneId === 'citation') {
      return (
        <PdfSideViewer
          mode="citation"
          target={sourcePdfTarget}
          onClose={() => setSourcePdfOpen(false)}
          dragHandle={handle}
        />
      )
    }
    return null
  }

  return (
    <div
      style={{ backgroundColor: 'var(--paper-bg)' }}
      className="safe-area-shell flex h-[100dvh] w-screen flex-col overflow-hidden"
    >
      {/* Minimal Editorial Top Header (48px — Apple HIG touch-comfortable on iPad 13") */}
      <header
        style={{
          backgroundColor: 'var(--paper-surface)',
          borderColor: 'var(--border-hairline)',
        }}
        className="flex h-12 shrink-0 items-center justify-between gap-2 border-b px-3.5"
      >
        <div className="flex items-center gap-2.5 min-w-0">
          <button
            type="button"
            onClick={() => setLibraryOpen(!libraryOpen)}
            style={
              libraryOpen
                ? { backgroundColor: 'var(--accent-soft)', color: 'var(--accent-primary)' }
                : { color: 'var(--ink-secondary)' }
            }
            className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[13px] font-semibold hover:bg-black/5 transition cursor-pointer"
            title="자료함 열기/접기"
          >
            <PanelLeft className="h-4 w-4" />
            <span className="hidden sm:inline">자료함</span>
          </button>

          <span
            style={{ color: 'var(--ink-primary)' }}
            className="font-bold tracking-tight text-[15px] select-none"
          >
            RAG-Notebook
          </span>
        </div>

        <div className="flex items-center gap-2">
          {!isNarrow && isCustomOrder && (
            <button
              type="button"
              onClick={resetPaneOrder}
              style={{
                borderColor: 'var(--border-hairline)',
                color: 'var(--ink-muted)',
              }}
              className="inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium hover:bg-black/5 transition cursor-pointer"
              title="패널 순서를 기본 배치로 되돌리기"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span className="hidden md:inline">배치 초기화</span>
            </button>
          )}

          {/* Chat Tab Toggle Pill */}
          <button
            type="button"
            onClick={() => setChatOpen(!chatOpen)}
            style={
              chatOpen
                ? {
                    backgroundColor: 'var(--accent-soft)',
                    borderColor: 'var(--accent-border)',
                    color: 'var(--accent-primary)',
                  }
                : {
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--ink-secondary)',
                  }
            }
            className="inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[12.5px] font-semibold transition cursor-pointer"
            title="대화 패널 열기/닫기"
          >
            <MessageSquare className="h-3.5 w-3.5" />
            <span>대화 {chatOpen ? '닫기' : '열기'}</span>
          </button>

          {/* Show source PDF toggle pill only if a citation has been loaded or pane is open */}
          {!nativeBridge && (sourcePdfTarget || sourcePdfOpen) && (
            <button
              type="button"
              onClick={() => setSourcePdfOpen(!sourcePdfOpen)}
              style={
                sourcePdfOpen
                  ? {
                      backgroundColor: 'var(--cite-bg)',
                      borderColor: 'var(--cite-border)',
                      color: 'var(--cite-ink)',
                    }
                  : {
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-secondary)',
                    }
              }
              className="inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[12.5px] font-semibold transition cursor-pointer"
              title="출처 PDF 패널 열기/접기"
            >
              <FileText className="h-3.5 w-3.5" />
              <span>출처 PDF {sourcePdfOpen ? '접기' : '열기'}</span>
            </button>
          )}
        </div>
      </header>

      {/* Main Responsive Workbench */}
      <div className="relative flex flex-1 min-h-0 overflow-hidden">
        {!isNarrow ? (
          visiblePanes.length > 0 ? (
            <PanelGroup
              key={visiblePanes.join('|')}
              direction="horizontal"
              className="h-full w-full"
            >
              {visiblePanes.map((paneId, idx) => {
                const isDropHere = dropTarget?.paneId === paneId && draggingPane !== paneId
                const isLibrary = paneId === 'library'
                return (
                  <React.Fragment key={paneId}>
                    {idx > 0 && (
                      <PanelResizeHandle
                        style={{ backgroundColor: 'var(--border-hairline)' }}
                        className="w-[1px] hover:w-1 hover:bg-blue-500/40 transition cursor-col-resize"
                      />
                    )}
                    <Panel
                      id={paneId}
                      order={idx + 1}
                      defaultSize={defaultSizes[paneId]}
                      minSize={isLibrary ? 17 : 24}
                      maxSize={isLibrary && visiblePanes.length > 1 ? 34 : 100}
                      className={isLibrary ? 'min-w-[255px]' : 'min-w-0'}
                    >
                      <div
                        className={`relative h-full w-full transition-opacity ${
                          draggingPane === paneId ? 'opacity-55' : 'opacity-100'
                        }`}
                        onDragOver={(e) => {
                          if (!draggingPane || draggingPane === paneId) return
                          e.preventDefault()
                          e.dataTransfer.dropEffect = 'move'
                          const rect = e.currentTarget.getBoundingClientRect()
                          const side: 'before' | 'after' =
                            e.clientX < rect.left + rect.width / 2 ? 'before' : 'after'
                          setDropTarget((prev) =>
                            prev && prev.paneId === paneId && prev.side === side
                              ? prev
                              : { paneId, side },
                          )
                        }}
                        onDragLeave={(e) => {
                          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                            setDropTarget((prev) => (prev?.paneId === paneId ? null : prev))
                          }
                        }}
                        onDrop={(e) => {
                          e.preventDefault()
                          if (!draggingPane || draggingPane === paneId) return
                          const rect = e.currentTarget.getBoundingClientRect()
                          const side: 'before' | 'after' =
                            e.clientX < rect.left + rect.width / 2 ? 'before' : 'after'
                          reorderPanes(draggingPane, paneId, side)
                          setDraggingPane(null)
                          setDropTarget(null)
                        }}
                      >
                        {renderPaneBody(paneId)}

                        {/* Live Drag-and-Drop Edge Insertion Indicator */}
                        {isDropHere && (
                          <div className="pointer-events-none absolute inset-0 z-30 bg-blue-600/[0.05]">
                            <div
                              style={{ backgroundColor: 'var(--accent-primary)' }}
                              className={`absolute top-0 bottom-0 w-1 ${
                                dropTarget.side === 'before' ? 'left-0' : 'right-0'
                              }`}
                            />
                            <div
                              style={{
                                backgroundColor: 'var(--accent-primary)',
                                color: '#ffffff',
                              }}
                              className={`absolute top-3 rounded-full px-2.5 py-1 text-[11px] font-semibold shadow-md ${
                                dropTarget.side === 'before' ? 'left-3' : 'right-3'
                              }`}
                            >
                              여기에 배치 ({dropTarget.side === 'before' ? '왼쪽' : '오른쪽'})
                            </div>
                          </div>
                        )}
                      </div>
                    </Panel>
                  </React.Fragment>
                )
              })}
            </PanelGroup>
          ) : (
            /* Empty Workspace Quick Recovery Card */
            <div className="flex flex-1 flex-col items-center justify-center gap-4 p-8 text-center">
              <div className="space-y-1">
                <p style={{ color: 'var(--ink-primary)' }} className="text-sm font-semibold">
                  열려 있는 패널이 없습니다
                </p>
                <p style={{ color: 'var(--ink-muted)' }} className="text-xs">
                  필요한 패널을 열어 학습을 계속하세요.
                </p>
              </div>
              <div className="flex flex-wrap items-center justify-center gap-2">
                <button
                  type="button"
                  onClick={() => setChatOpen(true)}
                  style={{ backgroundColor: 'var(--accent-primary)', color: '#ffffff' }}
                  className="inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold hover:opacity-90 cursor-pointer"
                >
                  <MessageSquare className="h-3.5 w-3.5" />
                  대화 열기
                </button>
                <button
                  type="button"
                  onClick={() => setLibraryOpen(true)}
                  style={{
                    backgroundColor: 'var(--paper-surface)',
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--ink-primary)',
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold hover:bg-black/5 cursor-pointer"
                >
                  <PanelLeft className="h-3.5 w-3.5" />
                  자료함 열기
                </button>
                {!nativeBridge && sourcePdfTarget && (
                  <button
                    type="button"
                    onClick={() => setSourcePdfOpen(true)}
                    style={{
                      backgroundColor: 'var(--cite-bg)',
                      borderColor: 'var(--cite-border)',
                      color: 'var(--cite-ink)',
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold cursor-pointer"
                  >
                    <FileText className="h-3.5 w-3.5" />
                    출처 PDF 열기
                  </button>
                )}
              </div>
            </div>
          )
        ) : (
          /* iPad Portrait / Narrow Screen: Overlay Library + Active Chat/Doc + Slide-Over Citation PDF */
          <div className="relative flex flex-1 min-w-0 h-full">
            {libraryOpen && (
              <div
                className="absolute inset-0 z-30 flex"
                onClick={() => setLibraryOpen(false)}
              >
                <div className="h-full w-64 shadow-xl" onClick={(e) => e.stopPropagation()}>
                  <SidebarExplorer onClose={() => setLibraryOpen(false)} />
                </div>
                <div className="flex-1 bg-black/20" />
              </div>
            )}

            <div className="flex-1 min-w-0 h-full">
              {leftPane ? (
                leftPane.kind === 'note' ? (
                  <NoteEditorPanel noteId={leftPane.noteId} onClose={closeLeftPane} />
                ) : (
                  <PdfSideViewer
                    mode="reference"
                    target={{
                      docId: leftPane.docId,
                      docName: leftPane.docName,
                      page: leftPane.page,
                      nonce: leftPane.nonce,
                    }}
                    onClose={closeLeftPane}
                  />
                )
              ) : chatOpen ? (
                <ChatPanel onClose={() => setChatOpen(false)} />
              ) : (
                <div className="flex h-full flex-col items-center justify-center gap-3 p-6 text-center">
                  <p style={{ color: 'var(--ink-secondary)' }} className="text-xs">
                    대화 또는 자료함을 열어 학습을 시작하세요.
                  </p>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setChatOpen(true)}
                      style={{ backgroundColor: 'var(--accent-primary)', color: '#ffffff' }}
                      className="rounded-lg px-3 py-1.5 text-xs font-semibold cursor-pointer"
                    >
                      대화 열기
                    </button>
                    <button
                      type="button"
                      onClick={() => setLibraryOpen(true)}
                      style={{
                        backgroundColor: 'var(--paper-surface)',
                        borderColor: 'var(--border-hairline)',
                        color: 'var(--ink-primary)',
                      }}
                      className="rounded-lg border px-3 py-1.5 text-xs font-semibold cursor-pointer"
                    >
                      자료함 열기
                    </button>
                  </div>
                </div>
              )}
            </div>

            {leftPane && chatOpen && (
              <button
                type="button"
                onClick={closeLeftPane}
                style={{
                  backgroundColor: 'var(--accent-primary)',
                  color: '#ffffff',
                }}
                className="fixed bottom-4 right-4 z-20 inline-flex items-center gap-1.5 rounded-full px-3.5 py-2 text-xs font-semibold shadow-lg cursor-pointer"
              >
                <BookOpen className="h-3.5 w-3.5" />
                대화로 돌아가기
              </button>
            )}

            {/* Slide-Over Citation Source PDF */}
            {!nativeBridge && sourcePdfOpen && (
              <div className="fixed inset-0 z-40 flex">
                <div className="flex-1 bg-black/30" onClick={() => setSourcePdfOpen(false)} />
                <div className="h-full w-[88vw] max-w-[680px] shadow-2xl">
                  <PdfSideViewer
                    mode="citation"
                    target={sourcePdfTarget}
                    onClose={() => setSourcePdfOpen(false)}
                  />
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Persistent Global Upload Progress Pill (stays visible even when Sidebar auto-collapses!) */}
      {uploadQueue?.active && !libraryOpen && (
        <div
          style={{
            backgroundColor: 'var(--paper-surface)',
            borderColor: 'var(--accent-border)',
            boxShadow: 'var(--shadow-float)',
          }}
          className={`fixed right-5 z-50 w-72 max-w-[85vw] rounded-xl border px-3.5 py-2.5 space-y-1.5 ${
            toast ? 'bottom-16' : 'bottom-5'
          }`}
        >
          <div className="flex items-center justify-between gap-2 text-[11.5px] font-semibold">
            <span
              style={{ color: 'var(--accent-primary)' }}
              className="inline-flex items-center gap-1.5 min-w-0"
            >
              <span className="inline-block h-2 w-2 rounded-full animate-pulse" style={{ backgroundColor: 'var(--accent-primary)' }} />
              <span className="truncate">
                업로드·인덱싱 중 ({uploadQueue.current}/{uploadQueue.total})
              </span>
            </span>
            <span
              style={{
                backgroundColor: 'var(--accent-soft)',
                color: 'var(--accent-primary)',
              }}
              className="rounded px-1.5 py-0 text-[10px] font-bold shrink-0 max-w-[96px] truncate"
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

      {/* Subtle Bottom-Right Confirmation Toast (e.g. silent background Save-to-Note) */}
      {toast && (
        <div
          style={{
            backgroundColor: 'var(--ink-primary)',
            color: '#ffffff',
            boxShadow: 'var(--shadow-float)',
          }}
          className="fixed bottom-5 right-5 z-50 flex items-center gap-3 rounded-xl px-4 py-2.5 text-xs font-medium"
        >
          <span>{toast.message}</span>
          {toast.actionLabel && toast.onAction && (
            <button
              type="button"
              onClick={() => {
                toast.onAction?.()
                clearToast()
              }}
              style={{ backgroundColor: 'var(--accent-primary)', color: '#ffffff' }}
              className="rounded-md px-2.5 py-1 text-[11px] font-semibold hover:opacity-90 cursor-pointer"
            >
              {toast.actionLabel}
            </button>
          )}
        </div>
      )}
    </div>
  )
}

export default App
