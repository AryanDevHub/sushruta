"""Section-aware chunking with document char offsets.

Measured on pqa_labeled 2026-09-11: 3.36 sections/context, 200 words mean,
398 max, p95 288 (scripts/probe_dataset.py). So at max_tokens=512 nearly every
document is a single chunk. Span-level citation therefore comes from the
char_start/char_end offsets carried on each chunk, not from small chunks.
"""


def _split_long(text, base_start, max_tokens, overlap):
    """Split one oversized section on whitespace with overlap, keeping offsets."""
    words, out, i = text.split(), [], 0
    # offset of each word in `text`
    offsets, cursor = [], 0
    for w in words:
        cursor = text.index(w, cursor)
        offsets.append(cursor)
        cursor += len(w)
    while i < len(words):
        j = min(i + max_tokens, len(words))
        start = offsets[i]
        end = offsets[j - 1] + len(words[j - 1])
        out.append((text[start:end], base_start + start, base_start + end))
        if j >= len(words):
            break
        i = j - overlap
    return out


def chunk_doc(doc, max_tokens=512, overlap=64):
    """Greedily pack whole sections into chunks of <= max_tokens whitespace words.

    Each chunk carries char_start/char_end into doc['text'], so any citation can
    be resolved back to a real character range of the source document.
    """
    chunks, buf = [], []  # buf: list of sections in the current chunk
    buf_len = 0

    def flush():
        nonlocal buf, buf_len
        if not buf:
            return
        start, end = buf[0]["char_start"], buf[-1]["char_end"]
        chunks.append({
            "chunk_id": f"{doc['doc_id']}#c{len(chunks)}",
            "doc_id": doc["doc_id"],
            "source": doc.get("source", ""),
            "pubid": doc.get("pubid", ""),
            "labels": [s["label"] for s in buf],
            "text": doc["text"][start:end],
            "char_start": start,
            "char_end": end,
        })
        buf, buf_len = [], 0

    for sec in doc["sections"]:
        n = len(sec["text"].split())
        if n > max_tokens:
            flush()
            for text, cs, ce in _split_long(sec["text"], sec["char_start"], max_tokens, overlap):
                chunks.append({
                    "chunk_id": f"{doc['doc_id']}#c{len(chunks)}",
                    "doc_id": doc["doc_id"],
                    "source": doc.get("source", ""),
                    "pubid": doc.get("pubid", ""),
                    "labels": [sec["label"]],
                    "text": text,
                    "char_start": cs,
                    "char_end": ce,
                })
            continue
        if buf_len + n > max_tokens:
            flush()
        buf.append(sec)
        buf_len += n
    flush()
    return chunks


def chunk_corpus(docs, max_tokens=512, overlap=64):
    out = []
    for d in docs:
        out.extend(chunk_doc(d, max_tokens, overlap))
    return out
