from __future__ import annotations

import re
from functools import lru_cache

TECH_TOKEN_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9\+\#\-_/.]*[A-Za-z0-9\+\#]|[A-Za-z0-9]+|[가-힣]{2,}"
)
HANGUL_RE = re.compile(r"[가-힣]+")

# Keep meaningful Korean morpheme tags (nouns, verbs, adjectives, foreign, numbers)
KEEP_POS_PREFIXES = ("NN", "NP", "VV", "VA", "XR", "SL", "SN", "SH")


@lru_cache(maxsize=1)
def _get_kiwi():
    try:
        from kiwipiepy import Kiwi

        return Kiwi()
    except Exception:
        return None


def tokenize_for_fts(text: str) -> str:
    """
    Produce Korean-morphological + CS/Pedagogy technical tokens for SQLite FTS5 BM25.
    Examples:
      - '비고츠키의 근접발달영역(ZPD)' -> '비고츠키 근접발달영역 근접 발달 영역 zpd'
      - 'B+트리와 TCP/IP 3-way handshake' -> 'b+트리 b트리 tcp/ip tcp ip 3-way handshake'
    """
    if not text:
        return ""

    tokens: list[str] = []
    seen_window: list[str] = []

    def add(tok: str) -> None:
        t = tok.strip().lower()
        if not t or len(t) > 64:
            return
        # Strip surrounding punctuation while preserving internal +, #, -, /
        t = t.strip(".,;:!?()[]{}<>\"'`~")
        if len(t) < 1:
            return
        tokens.append(t)

    # 1. Extract technical / alphanumeric / Hangul surface tokens
    for m in TECH_TOKEN_RE.finditer(text):
        raw = m.group(0)
        add(raw)
        # Split composite technical terms like TCP/IP, 3-way, B+트리
        if any(sep in raw for sep in ("/", "-", "_", ".")):
            for part in re.split(r"[/\-_.]+", raw):
                if len(part) >= 2:
                    add(part)
        if "+" in raw:
            add(raw.replace("+", "plus"))
            add(raw.replace("+", ""))

    # 2. Korean morphological analysis via kiwipiepy
    kiwi = _get_kiwi()
    if kiwi is not None and HANGUL_RE.search(text):
        try:
            for tok in kiwi.tokenize(text):
                if tok.tag.startswith(KEEP_POS_PREFIXES):
                    form = tok.form.strip()
                    if len(form) >= 2 or tok.tag in ("SL", "SN", "SH"):
                        add(form)
        except Exception:
            pass

    # Deduplicate adjacent repeats while keeping term frequency for BM25
    cleaned: list[str] = []
    for t in tokens:
        if not cleaned or cleaned[-1] != t:
            cleaned.append(t)
    return " ".join(cleaned)


def tokenize_for_fts_batch(texts: list[str]) -> list[str]:
    """
    High-throughput batch FTS tokenizer leveraging kiwipiepy's native C++ multi-threaded
    batch `kiwi.tokenize(iterable)` API when processing many document chunks at once.
    """
    if not texts:
        return []
    if len(texts) == 1:
        return [tokenize_for_fts(texts[0])]

    kiwi = _get_kiwi()
    hangul_indices: list[int] = []
    hangul_inputs: list[str] = []
    if kiwi is not None:
        for idx, txt in enumerate(texts):
            if txt and HANGUL_RE.search(txt):
                hangul_indices.append(idx)
                hangul_inputs.append(txt)

    kiwi_map: dict[int, list[str]] = {}
    if kiwi is not None and hangul_inputs:
        try:
            for idx, tok_list in zip(hangul_indices, kiwi.tokenize(hangul_inputs)):
                morphs: list[str] = []
                for tok in tok_list:
                    if tok.tag.startswith(KEEP_POS_PREFIXES):
                        form = tok.form.strip()
                        if len(form) >= 2 or tok.tag in ("SL", "SN", "SH"):
                            morphs.append(form)
                kiwi_map[idx] = morphs
        except Exception:
            kiwi_map = {}

    out: list[str] = []
    for idx, text in enumerate(texts):
        if not text:
            out.append("")
            continue
        tokens: list[str] = []

        def add(tok: str) -> None:
            t = tok.strip().lower()
            if not t or len(t) > 64:
                return
            t = t.strip(".,;:!?()[]{}<>\"'`~")
            if len(t) >= 1:
                tokens.append(t)

        for m in TECH_TOKEN_RE.finditer(text):
            raw = m.group(0)
            add(raw)
            if any(sep in raw for sep in ("/", "-", "_", ".")):
                for part in re.split(r"[/\-_.]+", raw):
                    if len(part) >= 2:
                        add(part)
            if "+" in raw:
                add(raw.replace("+", "plus"))
                add(raw.replace("+", ""))

        for form in kiwi_map.get(idx, ()):
            add(form)

        cleaned: list[str] = []
        for t in tokens:
            if not cleaned or cleaned[-1] != t:
                cleaned.append(t)
        out.append(" ".join(cleaned))
    return out


def build_fts5_match_query(query: str) -> str:
    """Build a safe SQLite FTS5 MATCH expression combining Korean morphemes and technical terms."""
    tok_str = tokenize_for_fts(query)
    if not tok_str:
        return ""
    unique_terms: list[str] = []
    seen: set[str] = set()
    for t in tok_str.split():
        # FTS5 safe token escaping via double quotes
        safe = t.replace('"', "").strip()
        if len(safe) < 1 or safe in seen:
            continue
        seen.add(safe)
        unique_terms.append(f'"{safe}"')
        if len(unique_terms) >= 24:
            break
    return " OR ".join(unique_terms)
