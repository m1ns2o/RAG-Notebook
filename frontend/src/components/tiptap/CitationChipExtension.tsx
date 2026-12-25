import React from 'react'
import { mergeAttributes, Node } from '@tiptap/core'
import { NodeViewWrapper, ReactNodeViewRenderer } from '@tiptap/react'
import type { NodeViewProps } from '@tiptap/react'
import { FileText } from 'lucide-react'
import { pdfBridge } from '../../lib/pdfBridge'
import type { BBox } from '../../types'

const CitationChipView: React.FC<NodeViewProps> = ({ node }) => {
  const { citeId, docId, docName, page, blockId, bbox, quote, label } = node.attrs

  const handleClick = (e: React.MouseEvent) => {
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
        quote: String(quote || ''),
        blockId: blockId ? String(blockId) : null,
      })
    }
  }

  return (
    <NodeViewWrapper as="span" className="inline-block mx-0.5 align-baseline">
      <button
        type="button"
        contentEditable={false}
        onClick={handleClick}
        title={quote ? `원문 발췌: "${quote}"\n클릭하여 우측 출처 PDF p.${page} 열기` : `출처 PDF p.${page} 열기`}
        data-cite-id={citeId}
        style={{
          backgroundColor: 'var(--cite-bg)',
          borderColor: 'var(--cite-border)',
          color: 'var(--cite-ink)',
        }}
        className="inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-xs font-medium hover:brightness-95 transition cursor-pointer select-none"
      >
        <FileText className="h-3 w-3 shrink-0" />
        <span>{label || `${docName || 'PDF'} p.${page}`}</span>
      </button>
    </NodeViewWrapper>
  )
}

export const CitationChipExtension = Node.create({
  name: 'citationChip',
  group: 'inline',
  inline: true,
  atom: true,
  selectable: true,

  addAttributes() {
    return {
      citeId: { default: '' },
      docId: { default: '' },
      docName: { default: '' },
      page: { default: 1 },
      blockId: { default: null },
      bbox: { default: null },
      quote: { default: '' },
      label: { default: '' },
    }
  },

  parseHTML() {
    return [{ tag: 'span[data-type="citation-chip"]' }]
  },

  renderHTML({ HTMLAttributes }) {
    return [
      'span',
      mergeAttributes(HTMLAttributes, { 'data-type': 'citation-chip' }),
      HTMLAttributes.label || `[${HTMLAttributes.docName} p.${HTMLAttributes.page}]`,
    ]
  },

  addNodeView() {
    return ReactNodeViewRenderer(CitationChipView)
  },
})
