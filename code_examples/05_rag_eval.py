"""
DEMO 5 - EVALUATING RAG: measure RETRIEVAL separately from ANSWER quality.

Run:  python 05_rag_eval.py                      (final configuration; Claude if configured, else the offline answerer)
      python 05_rag_eval.py --no-llm             (force the offline extractive answerer)
      python 05_rag_eval.py --config starter     (the ORIGINAL starter pipeline, for the baseline comparison)
      python 05_rag_eval.py --config part_a      (Part A winner: heading / dense / top-k 5, starter answerer)

  Retrieval metrics (did we FIND the right evidence?)
    Recall@K : fraction of the relevant docs that appear in the top K
    MRR      : 1 / rank of the first relevant doc (rewards putting it at the top)
  Answer metrics (did we USE the evidence correctly?)
    correctness : expected fact present in the answer
    abstention  : unanswerable questions must get "I don't know"
  Failure attribution: retrieval miss  vs  generation miss -> fix the right stage.

Rule from the curriculum: change ONE variable at a time (chunking, top-k, hybrid, reranking).
The controlled A1-A4 experiments live in rag_experiments.py; Part B steps live in part_b_grounding.py.

PART 1 below is the starter's retrieval table (unchanged logic). PART 2 runs the selected pipeline configuration.
"""

import argparse

from rag_pipeline import (
    FINAL_CONFIG, PART_A_WINNER, STARTER_CONFIG, Pipeline, abstention_metrics, answer_metrics, by_category, load_eval,
)
from rag_utils import (
    DATA_DIR, KB_DIR, Reranker, VectorIndex, banner, bm25_search, get_embedder, load_documents, make_chunks, rrf,
)

ap = argparse.ArgumentParser()
ap.add_argument("--no-llm", action="store_true")
ap.add_argument("--config", default="final", choices=["starter", "part_a", "final"])
args = ap.parse_args()

K = 3
EVAL = load_eval()
answerable = [e for e in EVAL if e["relevant_docs"]]

docs = load_documents(KB_DIR)
public_active = lambda c: c["meta"].get("access") == "public" and c["meta"].get("status") == "active"
reranker = Reranker()


def build(strategy):
    chunks = make_chunks(docs, strategy=strategy, size=25, overlap=5)
    return chunks, VectorIndex(chunks, get_embedder([c["text"] for c in chunks]))


def retrievers(chunks, index):
    dense = lambda q: [c for c, _ in index.search(q, 8, public_active)]
    sparse = lambda q: [c for c, _ in bm25_search(chunks, q, 8, public_active)]
    hybrid = lambda q: [c for c, _ in rrf([dense(q), sparse(q)])[:8]]
    rerank = lambda q: [c for c, _ in reranker.rerank(q, [(c, 0) for c in hybrid(q)], top_n=8)]
    return {"dense only": dense, "BM25 only": sparse, "hybrid (RRF)": hybrid, "hybrid + rerank": rerank}


def doc_ranking(chunk_list):
    """Chunks -> unique doc IDs in rank order (several chunks can come from one doc)."""
    return list(dict.fromkeys(c["doc_id"] for c in chunk_list))


def recall_at_k(ranked, relevant, k=K):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr(ranked, relevant):
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1 / i
    return 0.0


banner(f"PART 1 - RETRIEVAL QUALITY  (Recall@{K}, MRR on {len(answerable)} answerable questions)")
print(f"{'chunking':<12}{'retriever':<18}{'Recall@'+str(K):>10}{'MRR':>8}")
for strategy in ["fixed", "heading"]:
    chunks, index = build(strategy)
    for name, fn in retrievers(chunks, index).items():
        r = [recall_at_k(doc_ranking(fn(e["question"])), e["relevant_docs"]) for e in answerable]
        m = [mrr(doc_ranking(fn(e["question"])), e["relevant_docs"]) for e in answerable]
        print(f"{strategy:<12}{name:<18}{sum(r)/len(r):>10.2f}{sum(m)/len(m):>8.2f}")

cfg = {"starter": STARTER_CONFIG, "part_a": PART_A_WINNER, "final": FINAL_CONFIG}[args.config]
banner(f"PART 2 - ANSWER QUALITY + FAILURE ATTRIBUTION  (config={args.config})\n  {cfg.label()}")
use_llm = not args.no_llm
pipe = Pipeline(cfg)
res = answer_metrics(pipe, EVAL, use_llm=use_llm)
for r, e in zip(res["rows"], EVAL):
    print(f"{r['id']:<4} {r['verdict']}\n     Q: {e['question']}\n     A: {r['answer'][:140]}")
engine = res["rows"][-1]["engine"]
print(f"\nAnswer pass rate: {res['passed']}/{len(EVAL)}   (engine: {engine})")

banner("PART 3 - ABSTENTION + CATEGORY BREAKDOWN")
am = abstention_metrics(res["rows"], EVAL)
print(f"unanswerable abstained      : {am['unanswerable_abstained']}/{am['unanswerable_n']}")
print(f"answerable wrongly abstained: {am['answerable_wrongly_abstained']}/{am['answerable_n']}")
print(f"abstention accuracy         : {am['accuracy']:.3f}")
print("answer pass rate by category:", {k: round(v, 2) for k, v in by_category(res["rows"], "ok").items()})
