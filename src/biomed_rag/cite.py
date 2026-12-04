"""
Block 3 — prompt, structured citations, span resolution.

SEAM 2: a citation is a record
{"sentence", "chunk_id", "char_start", "char_end", "quote", "resolved"}
with offsets into the source document's flat text. Rendered `[n]` markers are
derived from those records, never the other way round, so the Day-2 manual
labels and a later automated citation-precision pass score the same objects.
"""
import json
import re

ABSTAIN_TEXT = "The retrieved passages do not support an answer to this question."

PROMPT = """You are a biomedical question-answering system. Answer ONLY from the numbered passages below.

Rules:
1. Use no outside knowledge. If the passages do not support an answer, abstain.
2. Every sentence of the answer must cite exactly one passage id.
3. For each sentence, give a short verbatim quote (5-25 words) copied EXACTLY from that passage, which supports the sentence.
4. Give an overall verdict on the question: "yes", "no", or "maybe".
5. Reply with JSON only, no prose outside the JSON.

JSON schema:
{{"abstain": false, "decision": "yes|no|maybe", "sentences": [{{"text": "<one answer sentence>", "chunk_id": "<passage id>", "quote": "<verbatim span from that passage>"}}]}}
To abstain: {{"abstain": true, "reason": "<short reason>", "sentences": []}}

Passages:
{passages}

Question: {question}

JSON:"""


def build_prompt(question, chunks):
    passages = "\n\n".join(
        f"[{c['chunk_id']}]\n{c['text']}" for c in chunks
    ) or "(no passages retrieved)"
    return PROMPT.format(passages=passages, question=question)


def _extract_json(raw):
    """First balanced {...} block. Models add stray prose despite instructions."""
    start = raw.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(raw[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(raw[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _norm(s):
    return re.sub(r"\s+", " ", s or "").strip().lower()


def _locate(quote, chunk):
    """Map a quote to (char_start, char_end) in the source document.

    Whitespace-insensitive match against the chunk text; offsets are returned in
    the document's coordinate space so a citation resolves to a real span.
    Falls back to the whole chunk with resolved=False when the quote is not a
    verbatim span (the model paraphrased) — that is itself a citation defect and
    must stay visible rather than be silently repaired.
    """
    text = chunk["text"]
    flat = _norm(text)
    q = _norm(quote)
    if q and q in flat:
        # map normalised position back to raw offsets
        pos, raw_i, seen = flat.index(q), 0, 0
        while raw_i < len(text) and seen < pos:
            if not (text[raw_i].isspace() and raw_i + 1 < len(text) and text[raw_i + 1].isspace()):
                seen += 1
            raw_i += 1
        start = max(0, raw_i)
        # walk forward over as many normalised chars as the quote holds
        end, seen = start, 0
        while end < len(text) and seen < len(q):
            if not (text[end].isspace() and end + 1 < len(text) and text[end + 1].isspace()):
                seen += 1
            end += 1
        return chunk["char_start"] + start, chunk["char_start"] + end, True
    return chunk["char_start"], chunk["char_end"], False


def parse_answer(raw, chunks):
    """Parse a model reply into an answer record with structured citations."""
    by_id = {c["chunk_id"]: c for c in chunks}
    obj = _extract_json(raw)
    if obj is None:
        return {
            "abstained": True, "abstain_reason": "unparseable model output",
            "answer_text": ABSTAIN_TEXT, "citations": [], "decision": "",
            "parse_ok": False, "raw": raw,
        }
    if obj.get("abstain"):
        return {
            "abstained": True, "abstain_reason": obj.get("reason", ""),
            "answer_text": ABSTAIN_TEXT, "citations": [], "decision": "",
            "parse_ok": True, "raw": raw,
        }

    decision = str(obj.get("decision", "")).strip().lower()
    if decision not in ("yes", "no", "maybe"):
        decision = ""
    citations, rendered = [], []
    for s in obj.get("sentences", []) or []:
        # Models sometimes return bare strings instead of the objects the schema
        # asks for. A sentence with no passage id is an uncited sentence, which
        # is a citation defect and is recorded as one rather than dropped.
        if isinstance(s, str):
            s = {"text": s, "chunk_id": "", "quote": ""}
        elif not isinstance(s, dict):
            continue
        sent = (s.get("text") or "").strip()
        if not sent:
            continue
        cid = (s.get("chunk_id") or "").strip().strip("[]")
        chunk = by_id.get(cid)
        if chunk is None:
            citations.append({
                "sentence": sent, "chunk_id": cid, "char_start": None, "char_end": None,
                "quote": (s.get("quote") or "").strip(), "resolved": False,
                "error": "chunk_id not in retrieved set",
            })
            rendered.append(sent)
            continue
        cs, ce, ok = _locate(s.get("quote"), chunk)
        citations.append({
            "sentence": sent, "chunk_id": cid, "doc_id": chunk["doc_id"],
            "pubid": chunk.get("pubid", ""), "char_start": cs, "char_end": ce,
            "quote": (s.get("quote") or "").strip(), "resolved": ok,
        })
        rendered.append(f"{sent} [{len(citations)}]")

    if not citations:
        return {
            "abstained": True, "abstain_reason": "no cited sentences returned",
            "answer_text": ABSTAIN_TEXT, "citations": [], "decision": decision,
            "parse_ok": True, "raw": raw,
        }
    return {
        "abstained": False, "abstain_reason": "", "answer_text": " ".join(rendered),
        "citations": citations, "decision": decision, "parse_ok": True, "raw": raw,
    }


CLOSED_BOOK_PROMPT = """You are a biomedical question-answering system. No passages are available, so answer from your own knowledge.

Give an overall verdict on the question: "yes", "no", or "maybe". Reply with JSON only.

JSON schema:
{{"abstain": false, "decision": "yes|no|maybe", "sentences": [{{"text": "<one answer sentence>", "chunk_id": "", "quote": ""}}]}}

Question: {question}

JSON:"""


def build_closed_book_prompt(question):
    """No-retrieval arm: no passages, so no citation is possible by construction."""
    return CLOSED_BOOK_PROMPT.format(question=question)
