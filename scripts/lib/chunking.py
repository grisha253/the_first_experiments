import re


def chunk_fixed(text: str, size: int, overlap: int = 0) -> list[str]:
    if size is None or size >= len(text):
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_recursive(text: str, size: int, overlap: int = 0,
                    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ")) -> list[str]:
    if len(text) <= size:
        return [text]

    def split(t: str, seps: tuple[str, ...]) -> list[str]:
        if len(t) <= size:
            return [t]
        if not seps:
            return chunk_fixed(t, size, overlap)
        sep, rest = seps[0], seps[1:]
        parts = t.split(sep)
        out: list[str] = []
        buf = ""
        for p in parts:
            piece = (buf + sep + p) if buf else p
            if len(piece) <= size:
                buf = piece
            else:
                if buf:
                    out.append(buf)
                if len(p) > size:
                    out.extend(split(p, rest))
                    buf = ""
                else:
                    buf = p
        if buf:
            out.append(buf)
        if overlap > 0 and len(out) > 1:
            with_overlap = [out[0]]
            for i in range(1, len(out)):
                prev_tail = out[i - 1][-overlap:]
                with_overlap.append(prev_tail + " " + out[i])
            out = with_overlap
        return out

    return split(text, separators)


_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def chunk_sentences(text: str, n_sentences: int = 2) -> list[str]:
    sents = [s for s in _SENT_RE.split(text.strip()) if s.strip()]
    if not sents:
        return [text]
    if n_sentences <= 1:
        return sents
    chunks = []
    for i in range(0, len(sents), n_sentences):
        chunks.append(" ".join(sents[i:i + n_sentences]))
    return chunks


def chunk(text: str, method: str, **params) -> list[str]:
    if not text or not text.strip():
        return [text or ""]
    if method == "full":
        return [text]
    if method == "fixed":
        return chunk_fixed(text, params["size"], params.get("overlap", 0))
    if method == "recursive":
        return chunk_recursive(text, params["size"], params.get("overlap", 0))
    if method == "sentence":
        return chunk_sentences(text, params.get("n", 2))
    raise ValueError(f"unknown chunking method: {method}")
