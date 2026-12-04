"""One question through one arm: retrieve -> prompt -> parse -> answer record."""
from . import cite


def retrieve(retriever, question, k):
    if retriever is None:
        return []
    return retriever.search([question], k=k)[0]


def answer_question(question, arm, retriever, generator, cfg):
    k = cfg["retrieval"]["k"]
    chunks = retrieve(retriever, question, k)
    if arm == "none":
        prompt = cite.build_closed_book_prompt(question)
    else:
        prompt = cite.build_prompt(question, chunks)
    raw = generator.generate(prompt)
    rec = cite.parse_answer(raw, chunks)
    rec.update({
        "arm": arm,
        "question": question,
        "retrieved": [
            {"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "pubid": c.get("pubid", ""),
             "score": c.get("score"), "text": c["text"],
             "char_start": c["char_start"], "char_end": c["char_end"]}
            for c in chunks
        ],
    })
    return rec
