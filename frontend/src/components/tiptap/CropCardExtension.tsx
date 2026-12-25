import React from 'react'
import { mergeAttributes, Node } from '@tiptap/core'
import { NodeViewWrapper, ReactNodeViewRenderer } from '@tiptap/react'
import type { NodeViewProps } from '@tiptap/react'
import { ExternalLink, Image as ImageIcon } from 'lucide-react'
import { pdfBridge } from '../../lib/pdfBridge'
import type { BBox } from '../../types'

const CropCardView: React.FC<NodeViewProps> = ({ node }) => {
  const { cropId, imageUrl, label, docId, docName, page, bbox, blockId } = node.attrs

  const handleJump = (e: React.MouseEvent) => {
    e.preventDefault()
    e.stopPropagation()
    let parsedBbox: BBox | null = null
    if (Array.isArray(bbox) && bbox.length === 4) {
      parsedBbox = bbox as BBox
    } else if (typeof bbox === 'string' && bbox) {
      try {
        const arr = JSON.parse(bbox)
        if (Array.isArray(arr) && arr.length === 4) parsedBbox = arr as BBox
      } catch {
        parsedBbox = null
      }
    }
    if (docId && page) {
      pdfBridge.openCitation({
        docId: String(docId),
        docName: String(docName || '원본 PDF'),
        page: Number(page),
        bbox: parsedBbox,
        quote: String(label || ''),
        blockId: blockId ? String(blockId) : null,
      })
    }
  }

  return (
    <NodeViewWrapper className="my-3">
      <figure
        contentEditable={false}
        className="overflow-hidden rounded-lg border border-slate-200 bg-white shadow-xs"
      >
        <div className="flex items-center justify-between border-b border-slate-100 bg-slate-50 px-3 py-1.5 text-xs">
          <div className="flex items-center gap-1.5 font-medium text-slate-700 truncate">
            <ImageIcon className="h-3.5 w-3.5 text-sky-600 shrink-0" />
            <span className="truncate">{label || `크롭 (${docName} p.${page})`}</span>
          </div>
          <button
            type="button"
            onClick={handleJump}
            className="inline-flex items-center gap-1 rounded bg-sky-50 px-2 py-0.5 text-[11px] font-semibold text-sky-700 hover:bg-sky-100 cursor-pointer shrink-0"
          >
            <ExternalLink className="h-3 w-3" />
            원본 p.{page} 점프
          </button>
        </div>
        <div className="bg-white p-2 flex justify-center">
          <img
            src={imageUrl}
            alt={label || cropId}
            onClick={handleJump}
            className="max-h-96 w-auto rounded cursor-pointer border border-slate-100"
          />
        </div>
      </figure>
    </NodeViewWrapper>
  )
}

export const CropCardExtension = Node.create({
  name: 'cropCard',
  group: 'block',
  atom: true,
  selectable: true,

  addAttributes() {
    return {
      cropId: { default: '' },
      imageUrl: { default: '' },
      label: { default: '' },
      docId: { default: '' },
      docName: { default: '' },
      page: { default: 1 },
      bbox: { default: null },
      blockId: { default: null },
      citeId: { default: '' },
    }
  },

  parseHTML() {
    return [{ tag: 'div[data-type="crop-card"]' }]
  },

  renderHTML({ HTMLAttributes }) {
    return ['div', mergeAttributes(HTMLAttributes, { 'data-type': 'crop-card' })]
  },

  addNodeView() {
    return ReactNodeViewRenderer(CropCardView)
  },
})
