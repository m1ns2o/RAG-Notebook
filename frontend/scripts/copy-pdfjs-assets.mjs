import { cpSync, existsSync, mkdirSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = dirname(fileURLToPath(import.meta.url))
const root = resolve(__dirname, '..')
const pdfjsRoot = resolve(root, 'node_modules/pdfjs-dist')
const outRoot = resolve(root, 'public/pdfjs')

for (const folder of ['cmaps', 'standard_fonts']) {
  const src = resolve(pdfjsRoot, folder)
  const dst = resolve(outRoot, folder)
  if (!existsSync(src)) {
    console.warn(`[copy-pdfjs-assets] Missing ${src}, skipping`)
    continue
  }
  mkdirSync(dst, { recursive: true })
  cpSync(src, dst, { recursive: true, force: true })
}
