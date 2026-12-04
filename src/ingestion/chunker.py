"""Section-aware chunking for oncology documents preserving provenance metadata."""

from biomed_rag.chunking import _split_long

from .models import ChunkMetadata, OncologyChunk, OncologyDocument


def _build_chunk(
    doc: OncologyDocument,
    chunk_idx: int,
    text: str,
    char_start: int,
    char_end: int,
    headings: list[str],
) -> dict:
    heading_str = " / ".join(h for h in headings if h) or "Body"
    meta = ChunkMetadata(
        source_title=doc.title,
        url=doc.url,
        publication_date=doc.pub_date,
        section_heading=heading_str,
    )
    chunk = OncologyChunk(
        chunk_id=f"{doc.doc_id}#c{chunk_idx}",
        doc_id=doc.doc_id,
        source=doc.source,
        title=doc.title,
        url=doc.url,
        pub_date=doc.pub_date,
        section_heading=heading_str,
        chunk_text=text,
        text=text,
        char_start=char_start,
        char_end=char_end,
        labels=headings or [heading_str],
        metadata=meta,
    )
    return chunk.model_dump()


def chunk_oncology_doc(
    doc: OncologyDocument, max_tokens: int = 512, overlap: int = 64
) -> list[dict]:
    """Pack sections into chunks of <= max_tokens words while preserving offsets & metadata."""
    chunks: list[dict] = []
    buf = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        start, end = buf[0].char_start, buf[-1].char_end
        headings = [s.section_heading for s in buf if s.section_heading]
        chunks.append(
            _build_chunk(doc, len(chunks), doc.text[start:end], start, end, headings)
        )
        buf, buf_len = [], 0

    for sec in doc.sections:
        n = len(sec.text.split())
        if n > max_tokens:
            flush()
            for text, cs, ce in _split_long(sec.text, sec.char_start, max_tokens, overlap):
                headings = [sec.section_heading] if sec.section_heading else []
                chunks.append(_build_chunk(doc, len(chunks), text, cs, ce, headings))
            continue
        if buf_len + n > max_tokens:
            flush()
        buf.append(sec)
        buf_len += n
    flush()
    return chunks


def chunk_oncology_corpus(
    docs: list[OncologyDocument], max_tokens: int = 512, overlap: int = 64
) -> list[dict]:
    """Chunk a list of OncologyDocument instances into metadata-rich chunk dicts."""
    out: list[dict] = []
    for doc in docs:
        out.extend(chunk_oncology_doc(doc, max_tokens=max_tokens, overlap=overlap))
    return out
