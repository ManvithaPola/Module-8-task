"""
diagnose.py - walk the RAG pipeline in order and report the FIRST stage where the evidence was lost.

    Source document -> Parsed text -> Chunks -> Metadata -> Query -> Top-50 candidates -> Top-k
                    -> Final prompt/context -> Answer

Used by part_b_grounding.py (B.6).  Every check is computed from the live pipeline objects, nothing is hard-coded.
"""

from __future__ import annotations

from rag_pipeline import Pipeline, doc_ranking
from rag_utils import (
    ABSTAIN_MESSAGE, build_context, expand_query, load_documents, metadata_filter, tokenize, verify_answer,
)

STAGES = ["Source document", "Parsed text", "Chunks", "Metadata", "Query", "Top-50 candidates", "Top-k",
          "Final prompt/context", "Answer"]


def diagnose(pipe: Pipeline, e: dict, use_llm: bool = False) -> dict:
    """Returns {first_failed_stage, taxonomy, checks:[(stage, ok, detail)], answer, hits, ...}."""
    q, cfg = e["question"], pipe.cfg
    expected = [x for x in e["expected_answer_contains"] if x != "ABSTAIN"]
    checks, first = [], None

    def record(stage, ok, detail):
        nonlocal first
        checks.append((stage, ok, detail))
        if not ok and first is None:
            first = stage

    res = pipe.answer(q, use_llm=use_llm)
    ranked, hits = res["ranked"], res["hits"]

    if not e["relevant_docs"]:  # unanswerable: the only correct behaviour is to abstain
        abstained = "don't know" in res["answer"].lower()
        record("Source document", True, "no relevant document exists in the corpus for this question (expected)")
        top = ", ".join(f"[{c['doc_id']}] {c['section'].split('>')[-1].strip()} (score {s:.3f})" for c, s in hits[:3])
        record("Top-k", True, f"retrieval returned weakly related chunks: {top}")
        record("Answer", abstained, f"answer = {res['answer'][:110]!r}; gate={res['gate']}, best reranker score={res['best_score']:.3f}"
                                      f" vs threshold {cfg.threshold}")
        return {"first_failed_stage": first, "checks": checks, "answer": res["answer"], "hits": hits, "res": res}

    # ---- 1. source document
    docs = {d["doc_id"]: d for d in pipe.docs}
    missing = [d for d in e["relevant_docs"] if d not in docs]
    record("Source document", not missing, f"relevant docs ingested: {[d for d in e['relevant_docs'] if d in docs]} missing: {missing}")
    # ---- 2. parsed text: is the expected fact present in the parsed body?
    fact_docs = [d for d in e["relevant_docs"] if d in docs and all(x.lower() in docs[d]["text"].lower() for x in expected)]
    # a fact may legitimately be spread over docs, so look per phrase
    present = {x: [d for d in e["relevant_docs"] if d in docs and x.lower() in docs[d]["text"].lower()] for x in expected}
    record("Parsed text", all(present.values()), f"expected phrases found in parsed docs: {present}")
    # ---- 3. chunks: is there a chunk that holds the phrase (with its heading / subject)?
    ev_chunks = [c for c in pipe.chunks if c["doc_id"] in e["relevant_docs"] and any(x.lower() in c["text"].lower() for x in expected)]
    record("Chunks", bool(ev_chunks), f"chunks containing the fact: {[(c['doc_id'], c['section']) for c in ev_chunks][:3]}")
    # ---- 4. metadata / access filter
    where = metadata_filter(cfg.role, cfg.active_only)
    ok_meta = [c for c in ev_chunks if where(c)]
    record("Metadata", bool(ok_meta), f"evidence chunks passing status/access filter: {len(ok_meta)}/{len(ev_chunks)}")
    # ---- 5. query: lexical bridge between question and evidence chunk
    qtok = {t for qq in pipe.queries_for(q) for t in tokenize(qq)}   # tokens of the query/queries actually sent to the retrievers
    best_overlap = max((len(qtok & set(tokenize(c["text"]))) for c in ok_meta), default=0)
    record("Query", best_overlap > 0, f"question tokens {sorted(qtok)}; best token overlap with an evidence chunk = {best_overlap}")
    # ---- 6. top-50 candidates (the whole eligible corpus is < 50 chunks; also report the real candidate depth)
    full = Pipeline(cfg.__class__(**{**cfg.__dict__, "candidate_k": 50, "top_n": 50, "threshold": None}))
    full_ranked = full.retrieve(q)
    ev_ids = {c["chunk_id"] for c in ok_meta}
    rank_full = next((i for i, (c, _) in enumerate(full_ranked, 1) if c["chunk_id"] in ev_ids), None)
    in_cand = any(c["chunk_id"] in ev_ids for c, _ in ranked)
    record("Top-50 candidates", rank_full is not None and rank_full <= 50,
           f"best evidence chunk rank in the top-50 candidate list = {rank_full}; inside the {cfg.candidate_k}-deep candidate pool: {in_cand}")
    # ---- 7. top-k passed to the generator
    in_topk = any(c["chunk_id"] in ev_ids for c, _ in hits)
    record("Top-k", in_topk, f"evidence chunk within the top-{cfg.top_n} chunks passed on: {in_topk} "
                              f"(top-{cfg.top_n}: {[c['doc_id'] + ' / ' + c['section'].split('>')[-1].strip() for c, _ in hits]})")
    # ---- 7b. relevance gate (reranker score of the best chunk vs the abstention threshold / entity guard)
    gate_ok = res["gate"] == "generated"
    record("Relevance gate", gate_ok, f"gate = {res['gate']}; best reranker score {res['best_score']:.3f} vs threshold {cfg.threshold} "
                                      f"(a correct chunk is in context but the gate withheld generation)" if not gate_ok else
                                      f"gate passed (best reranker score {res['best_score']:.3f} >= threshold {cfg.threshold})")
    # ---- 8. final prompt / context
    ctx = build_context(hits)
    in_ctx = all(x.lower() in ctx.lower() for x in expected)
    record("Final prompt/context", in_ctx, f"expected phrases present in the prompt's <evidence> block: {in_ctx}; gate={res['gate']} "
                                            f"(best reranker score {res['best_score']:.3f}, threshold {cfg.threshold})")
    # ---- 9. answer
    ok_ans = all(x.lower() in res["answer"].lower() for x in expected)
    record("Answer", ok_ans, f"answer = {res['answer'][:160]!r}")
    return {"first_failed_stage": first, "checks": checks, "answer": res["answer"], "hits": hits, "res": res, "rank_full": rank_full}


def to_taxonomy(stage: str | None, e: dict, result: dict) -> str:
    """Map the first failing pipeline stage to the assignment's failure taxonomy."""
    gate = result["res"]["gate"]
    if stage is None:
        return "-"
    if not e["relevant_docs"]:
        return "Unsupported generation"
    return {"Source document": "Missing source", "Parsed text": "Parsing", "Chunks": "Chunking", "Metadata": "Metadata",
            "Query": "Query", "Top-50 candidates": "Recall", "Top-k": "Ranking", "Relevance gate": "Ranking",
            "Final prompt/context": "Context assembly",
            "Answer": "Reasoning" if gate == "generated" else "Context assembly"}[stage]


def render(e: dict, d: dict) -> str:
    lines = [f"{e['id']}: {e['question']}", f"  expected: {e['expected_answer_contains']}   relevant docs: {e['relevant_docs']}"]
    for stage, ok, detail in d["checks"]:
        lines.append(f"  [{'ok  ' if ok else 'FAIL'}] {stage:<20} {detail}")
    lines.append(f"  => FIRST FAILED STAGE: {d['first_failed_stage']}")
    return "\n".join(lines)
