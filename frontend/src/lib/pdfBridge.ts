import type { BBox, ParsedBlock } from '../types'
import { useWorkspaceStore } from '../store/useWorkspaceStore'

export interface OpenPdfCitationPayload {
  docId: string
  docName: string
  page: number
  bbox?: BBox | null
  quote?: string
  blockId?: string | null
  overlayBlocks?: ParsedBlock[]
}

export interface NativePdfInsertPayload {
  docId: string
  docName: string
  page: number
  bbox?: BBox | null
  quote: string
  blockId?: string | null
  cropId?: string | null
  cropImageUrl?: string | null
  cropLabel?: string | null
}

declare global {
  interface Window {
    webkit?: {
      messageHandlers?: {
        pdfBridge?: {
          postMessage: (msg: unknown) => void
        }
      }
    }
    __ragNotebookNative?: {
      insertFromNativePdf: (payload: NativePdfInsertPayload) => void
    }
  }
}

export function isNativePdfBridgeAvailable(): boolean {
  if (typeof window === 'undefined') return false
  const params = new URLSearchParams(window.location.search)
  if (params.get('viewer') === 'native' && window.webkit?.messageHandlers?.pdfBridge) {
    return true
  }
  return Boolean(window.webkit?.messageHandlers?.pdfBridge)
}

export const pdfBridge = {
  openCitation(payload: OpenPdfCitationPayload): void {
    if (isNativePdfBridgeAvailable()) {
      window.webkit?.messageHandlers?.pdfBridge?.postMessage({
        action: 'openCitation',
        pdfUrl: `${window.location.origin}/api/v1/documents/${payload.docId}/file`,
        ...payload,
      })
      return
    }

    // Auto-expands Right Source Citation PDF pane & jumps to exact page + bbox
    useWorkspaceStore.getState().openSourceCitationPdf({
      docId: payload.docId,
      docName: payload.docName,
      page: Math.max(1, payload.page || 1),
      bbox: payload.bbox ?? null,
      quote: payload.quote || '',
      blockId: payload.blockId ?? null,
      overlayBlocks: payload.overlayBlocks,
    })
  },
}

if (typeof window !== 'undefined') {
  window.__ragNotebookNative = {
    insertFromNativePdf(payload: NativePdfInsertPayload) {
      const store = useWorkspaceStore.getState()
      if (payload.cropId && payload.cropImageUrl) {
        store.requestInsertCropIntoNote({
          cropId: payload.cropId,
          imageUrl: payload.cropImageUrl,
          label: payload.cropLabel || `${payload.docName} p.${payload.page}`,
          docId: payload.docId,
          docName: payload.docName,
          page: payload.page,
          bbox: payload.bbox ?? null,
          blockId: payload.blockId ?? null,
        })
      } else {
        store.requestInsertCitationIntoNote({
          docId: payload.docId,
          docName: payload.docName,
          page: payload.page,
          bbox: payload.bbox ?? null,
          quote: payload.quote,
          blockId: payload.blockId ?? null,
        })
      }
    },
  }
}
