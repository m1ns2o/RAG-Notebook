import React from 'react'
import { mergeAttributes, Node } from '@tiptap/core'
import { NodeViewWrapper, ReactNodeViewRenderer } from '@tiptap/react'
import type { NodeViewProps } from '@tiptap/react'
import { Link2 } from 'lucide-react'
import { useWorkspaceStore } from '../../store/useWorkspaceStore'

const WikiLinkView: React.FC<NodeViewProps> = ({ node }) => {
  const { noteId, title } = node.attrs
  const openNoteInLeft = useWorkspaceStore((s) => s.openNoteInLeft)

  const handleClick = (e: React.MouseEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (noteId) {
      openNoteInLeft(String(noteId))
    }
  }

  return (
    <NodeViewWrapper as="span" className="inline-block mx-0.5 align-baseline">
      <button
        type="button"
        contentEditable={false}
        onClick={handleClick}
        style={{
          backgroundColor: 'var(--accent-soft)',
          borderColor: 'var(--accent-border)',
          color: 'var(--accent-primary)',
        }}
        className="inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-xs font-medium hover:brightness-95 cursor-pointer select-none"
      >
        <Link2 className="h-3 w-3" />
        <span>[[{title || '노트'}]]</span>
      </button>
    </NodeViewWrapper>
  )
}

export const WikiLinkExtension = Node.create({
  name: 'wikiLink',
  group: 'inline',
  inline: true,
  atom: true,

  addAttributes() {
    return {
      noteId: { default: '' },
      title: { default: '' },
    }
  },

  parseHTML() {
    return [{ tag: 'span[data-type="wiki-link"]' }]
  },

  renderHTML({ HTMLAttributes }) {
    return [
      'span',
      mergeAttributes(HTMLAttributes, { 'data-type': 'wiki-link' }),
      `[[${HTMLAttributes.title}]]`,
    ]
  },

  addNodeView() {
    return ReactNodeViewRenderer(WikiLinkView)
  },
})
