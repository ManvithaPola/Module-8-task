"""
rag_pipeline.py - a configurable version of the Demo-4 pipeline plus the evaluation helpers used by
05_rag_eval.py, rag_experiments.py (Part A) and part_b_grounding.py (Part B).

Every knob that Part A tunes is a field of RAGConfig, so an experiment changes exactly ONE field:

    chunking / chunk_size / chunk_overlap   -> A1
    retriever                               -> A2   (dense | bm25 | hybrid | hybrid_rerank)
    top_n (chunks passed to the LLM)        -> A3
    rrf_k / query_mode                      -> A4   (RRF constant | query expansion off/multi)
    threshold / answerer                    -> Part B

STARTER_CONFIG reproduces the behaviour of the unmodified starter (04_end_to_end_rag.py).
FINAL_CONFIG is the winning configuration selected in Part A + the Part B additions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from rag_utils import (
    ABSTAIN_MESSAGE, DATA_DIR, KB_DIR, Reranker, VectorIndex, bm25_search, expand_query_glossary, generate_answer,
    get_embedder, load_documents, make_chunks, metadata_filter, multi_query, rrf, unknown_entities,
)


@dataclass(frozen=True)
class RAGConfig:
    chunking: str = "heading"        # "heading" | "fixed"
    chunk_size: int = 25             # words (fixed chunking only)
    chunk_overlap: int = 5           # words (fixed chunking only)
    retriever: str = "hybrid_rerank"  # dense | bm25 | hybrid | hybrid_rerank
    candidate_k: int = 6             # depth of every first-stage ranking and of the fused candidate pool
    rrf_k: int = 60                  # Reciprocal Rank Fusion constant
    query_mode: str = "multi"        # "off" = original question only, "multi" = starter multi_query(),
                                     # "glossary" = one query: question + SYNONYMS + DOMAIN_SYNONYMS (Part B.6 fix)
    top_n: int = 3                   # chunks passed on to context construction / generation
    threshold: float | None = None   # abstain (skip generation) if best reranker score < threshold
    answerer: str = "v1"             # extractive answerer version (offline stand-in for the LLM)
    role: str = "customer"
    active_only: bool = True         # hard filter: superseded documents are never retrievable
    entity_guard: bool = False       # Part B.6 fix: abstain if the question names an entity absent from the corpus
    rerank_plural_fix: bool = False  # Part B.6 fix: 'batteries' == 'battery' inside the reranker's relevance score

    def label(self) -> str:
        chunk = "heading" if self.chunking == "heading" else f"fixed {self.chunk_size}/{self.chunk_overlap}"
        extra = (" | entity_guard" if self.entity_guard else "") + (" | rerank_plural_fix" if self.rerank_plural_fix else "")
        return (f"chunking={chunk} | retriever={self.retriever} | cand={self.candidate_k} | rrf_k={self.rrf_k} | "
                f"query={self.query_mode} | top_n={self.top_n} | threshold={self.threshold} | answerer={self.answerer}{extra}")


STARTER_CONFIG = RAGConfig()  # == 04_end_to_end_rag.py defaults (top_k=6, top_n=3, heading, multi_query, rrf 60)

# Part A winner (A1 heading | A2 dense | A3 top-k 5 | A4 expansion off) = PART_A_WINNER (answerer still the starter's v1)
PART_A_WINNER = RAGConfig(chunking="heading", retriever="dense", candidate_k=8, rrf_k=60, query_mode="off",
                          top_n=5, threshold=None, answerer="v1")
# Part B.1-B.4: + improved answerer v2 + abstention threshold calibrated on THIS configuration (results/B4_*)
PART_B_CONFIG = replace(PART_A_WINNER, answerer="v2", threshold=0.373)
# Part B.6: + three stage-specific fixes (entity guard, domain glossary query, reranker plural fix); the threshold is
# re-calibrated because the reranker / query changed (results/B4_threshold_after_fixes.txt)
FINAL_CONFIG = replace(PART_B_CONFIG, query_mode="glossary", entity_guard=True, rerank_plural_fix=True, threshold=0.3685)

_CACHE: dict = {}


def load_eval(path: Path | None = None) -> list[dict]:
    return json.loads((path or DATA_DIR / "eval_set.json").read_text(encoding="utf-8"))


class Pipeline:
    """Ingest -> chunk -> embed/index -> retrieve (dense/BM25/RRF) -> rerank -> threshold -> generate."""

    def __init__(self, config: RAGConfig = STARTER_CONFIG, kb_dir: Path = KB_DIR):
        self.cfg = config
        key = (str(kb_dir), config.chunking, config.chunk_size, config.chunk_overlap)
        if key not in _CACHE:  # chunking + embedding is the slow part; reuse it between experiments
            docs = load_documents(kb_dir)
            chunks = make_chunks(docs, strategy=config.chunking, size=config.chunk_size, overlap=config.chunk_overlap)
            embedder = get_embedder([c["text"] for c in chunks])
            _CACHE[key] = (docs, chunks, embedder, VectorIndex(chunks, embedder))
        self.docs, self.chunks, self.embedder, self.index = _CACHE[key]
        self.reranker = Reranker(plural_fix=config.rerank_plural_fix)

    # ---------------------------------------------------------------- retrieval
    def _where(self, role: str | None = None):
        return metadata_filter(role or self.cfg.role, self.cfg.active_only)

    def queries_for(self, question: str) -> list[str]:
        mode = self.cfg.query_mode
        if mode == "multi":
            return multi_query(question)
        if mode == "glossary":
            return [expand_query_glossary(question)]
        return [question]

    def retrieve(self, question: str, role: str | None = None) -> list[tuple[dict, float]]:
        """Ranked (chunk, score) list, at most candidate_k long. The score is the reranker score for
        hybrid_rerank, the fused RRF score for hybrid, the cosine / BM25 score for dense / bm25."""
        cfg, where = self.cfg, self._where(role)
        queries = self.queries_for(question)
        dense_rankings, sparse_rankings = [], []
        for q in queries:
            if cfg.retriever != "bm25":
                dense_rankings.append([c for c, _ in self.index.search(q, cfg.candidate_k, where)])
            if cfg.retriever != "dense":
                sparse_rankings.append([c for c, _ in bm25_search(self.chunks, q, cfg.candidate_k, where)])
        if cfg.retriever == "dense" and len(queries) == 1:
            return self.index.search(queries[0], cfg.candidate_k, where)
        if cfg.retriever == "bm25" and len(queries) == 1:
            return bm25_search(self.chunks, queries[0], cfg.candidate_k, where)
        fused = rrf(dense_rankings + sparse_rankings, k=cfg.rrf_k)[: cfg.candidate_k]
        if cfg.retriever == "hybrid_rerank":
            return self.reranker.rerank(question, fused, top_n=cfg.candidate_k)
        return fused

    def gate_score(self, question: str, hits) -> float:
        """Best reranker score among the chunks that would be sent to the generator.
        The reranker is used here as a RELEVANCE SCORER for the abstention gate; it does not reorder `hits`
        (A2 showed the stand-in reranker lowers Recall@3, so ranking order comes from the retriever)."""
        if not hits:
            return 0.0
        q = expand_query_glossary(question) if self.cfg.query_mode == "glossary" else question
        return max(s for _, s in self.reranker.rerank(q, hits, top_n=len(hits)))

    def unknown_entities(self, question: str, role: str | None = None) -> list[str]:
        where = self._where(role)
        corpus = " ".join(c["text"].lower() for c in self.chunks if where(c))
        return unknown_entities(question, corpus)

    def best_score(self, hits, question: str | None = None) -> float:
        if question is not None:
            return self.gate_score(question, hits)
        return hits[0][1] if hits else 0.0

    # ---------------------------------------------------------------- generation
    def answer(self, question: str, role: str | None = None, use_llm: bool = False) -> dict:
        ranked = self.retrieve(question, role)
        hits = ranked[: self.cfg.top_n]
        best = self.gate_score(question, hits)
        if self.cfg.entity_guard:
            unknown = self.unknown_entities(question, role)
            if unknown:
                return {"answer": ABSTAIN_MESSAGE, "engine": f"entity guard (unknown entity {unknown}; generation skipped)",
                        "hits": hits, "ranked": ranked, "best_score": best, "gate": "abstained_by_entity_guard"}
        if self.cfg.threshold is not None and best < self.cfg.threshold:
            return {"answer": ABSTAIN_MESSAGE, "engine": "threshold gate (generation skipped)", "hits": hits,
                    "ranked": ranked, "best_score": best, "gate": "abstained_by_threshold"}
        ext_q = expand_query_glossary(question) if self.cfg.query_mode == "glossary" else None
        text, engine = generate_answer(question, hits, use_llm=use_llm, answerer=self.cfg.answerer, extractive_question=ext_q)
        return {"answer": text, "engine": engine, "hits": hits, "ranked": ranked, "best_score": best, "gate": "generated"}


# --------------------------------------------------------------------------------------
# Metrics (same definitions as the starter's 05_rag_eval.py)
# --------------------------------------------------------------------------------------
def doc_ranking(chunk_list) -> list[str]:
    """Chunks -> unique doc IDs in rank order (several chunks can come from one doc)."""
    return list(dict.fromkeys(c["doc_id"] for c in chunk_list))


def recall_at_k(ranked, relevant, k=3) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr(ranked, relevant) -> float:
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1 / i
    return 0.0


def retrieval_metrics(pipe: Pipeline, eval_set: list[dict], k: int = 3, chunk_cut: int | None = None) -> dict:
    """Recall@k and MRR over ANSWERABLE questions only (unanswerable ones have no relevant docs).
    Default = starter definition: chunks -> unique doc ranking, then take the first k DOCS.
    chunk_cut=K (used by A3) first keeps only the top-K CHUNKS, i.e. exactly what the LLM would receive."""
    rows = []
    for e in eval_set:
        if not e["relevant_docs"]:
            continue
        chunk_list = [c for c, _ in pipe.retrieve(e["question"])]
        if chunk_cut is not None:
            chunk_list = chunk_list[:chunk_cut]
        ranked = doc_ranking(chunk_list)
        rows.append({"id": e["id"], "category": e.get("category", ""), "recall": recall_at_k(ranked, e["relevant_docs"], k),
                     "mrr": mrr(ranked, e["relevant_docs"]), "ranked_docs": ranked})
    n = len(rows)
    return {"recall": sum(r["recall"] for r in rows) / n, "mrr": sum(r["mrr"] for r in rows) / n, "n": n, "rows": rows}


def judge_answer(e: dict, answer: str, hits) -> tuple[bool, str]:
    """Starter pass/fail logic + failure attribution (retrieval miss vs generation miss)."""
    if e["expected_answer_contains"] == ["ABSTAIN"]:
        ok = "don't know" in answer.lower()
        return ok, "PASS (abstained)" if ok else "FAIL - answered an unanswerable question (unsupported generation)"
    found = {c["doc_id"] for c, _ in hits}
    retrieval_ok = bool(found & set(e["relevant_docs"]))
    ok = all(x.lower() in answer.lower() for x in e["expected_answer_contains"])
    if ok:
        return True, "PASS"
    if "don't know" in answer.lower() and retrieval_ok:
        return False, "FAIL - UNNECESSARY ABSTENTION (right evidence retrieved; gate / answerer refused)"
    if not retrieval_ok:
        return False, "FAIL - RETRIEVAL miss (fix chunking / query / ranking)"
    return False, "FAIL - GENERATION miss (evidence was there; fix prompt / context assembly)"


def answer_metrics(pipe: Pipeline, eval_set: list[dict], use_llm: bool = False) -> dict:
    rows, passed = [], 0
    for e in eval_set:
        r = pipe.answer(e["question"], use_llm=use_llm)
        ok, verdict = judge_answer(e, r["answer"], r["hits"])
        passed += ok
        ctx_words = sum(len(c["text"].split()) for c, _ in r["hits"])
        rows.append({"id": e["id"], "category": e.get("category", ""), "ok": ok, "verdict": verdict,
                     "answer": r["answer"], "engine": r["engine"], "gate": r["gate"], "best_score": r["best_score"],
                     "context_words": ctx_words, "hits": r["hits"]})
    return {"pass_rate": passed / len(eval_set), "passed": passed, "n": len(eval_set), "rows": rows}


def abstention_metrics(rows: list[dict], eval_set: list[dict]) -> dict:
    """Abstention accuracy: unanswerable -> must abstain; answerable -> must NOT abstain."""
    by_id = {e["id"]: e for e in eval_set}
    un = [r for r in rows if by_id[r["id"]]["expected_answer_contains"] == ["ABSTAIN"]]
    an = [r for r in rows if by_id[r["id"]]["expected_answer_contains"] != ["ABSTAIN"]]
    abst = lambda r: "don't know" in r["answer"].lower()
    ok_un = sum(abst(r) for r in un)
    wrong_an = sum(abst(r) for r in an)
    return {"unanswerable_n": len(un), "unanswerable_abstained": ok_un, "answerable_n": len(an),
            "answerable_wrongly_abstained": wrong_an,
            "accuracy": (ok_un + (len(an) - wrong_an)) / max(1, len(un) + len(an))}


def by_category(rows: list[dict], key: str) -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault(r.get("category") or "-", []).append(r[key])
    return {c: sum(v) / len(v) for c, v in out.items()}


def fmt_table(headers: list[str], rows: list[list], align: str | None = None) -> str:
    """Markdown table."""
    align = align or ("l" + "r" * (len(headers) - 1))
    sep = "|".join(":---" if a == "l" else "---:" for a in align)
    lines = ["| " + " | ".join(headers) + " |", "|" + sep + "|"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


