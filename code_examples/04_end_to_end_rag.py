"""
DEMO 4 - END-TO-END RAG PIPELINE with citations, abstention and permission filters.

    Ingest -> parse/chunk -> embed/index -> retrieve (hybrid) -> rerank
           -> abstention gate -> construct evidence context -> answer + cite (or abstain)

Run:
  python 04_end_to_end_rag.py                       # interactive chat
  python 04_end_to_end_rag.py "How long is the battery warranty?"
  python 04_end_to_end_rag.py --show-prompt "Is shipping free for 1200 rupees?"
  python 04_end_to_end_rag.py --role hr "How many days of annual leave do employees get?"
  python 04_end_to_end_rag.py --role support "Up to what amount can an agent approve as goodwill credit?"
  python 04_end_to_end_rag.py --no-llm "..."        # force the offline extractive answerer
  python 04_end_to_end_rag.py --config starter "..."  # the ORIGINAL starter behaviour (default: final)

Try these to see abstention and access control:
  "Does NovaMart sell gift cards?"                       -> should abstain
  "How many days of annual leave do employees get?"      -> customer: abstain, hr: answers

--config final  = the winning Part A configuration + Part B answerer + abstention threshold
--config starter = unmodified starter pipeline (kept so the baseline stays reproducible)
"""

import argparse
from dataclasses import replace

from rag_pipeline import FINAL_CONFIG, STARTER_CONFIG, Pipeline
from rag_utils import ROLE_ACCESS, SYSTEM_PROMPT, banner, build_context

CONFIGS = {"starter": STARTER_CONFIG, "final": FINAL_CONFIG}


class RAGPipeline:
    """Backwards-compatible wrapper (the original script exposed RAGPipeline(top_k, top_n))."""

    def __init__(self, top_k: int | None = None, top_n: int | None = None, config=STARTER_CONFIG):
        cfg = config
        if top_k is not None:
            cfg = replace(cfg, candidate_k=top_k)
        if top_n is not None:
            cfg = replace(cfg, top_n=top_n)
        self.pipe = Pipeline(cfg)
        self.cfg = cfg
        self.docs, self.chunks = self.pipe.docs, self.pipe.chunks
        self.embedder, self.reranker = self.pipe.embedder, self.pipe.reranker

    def retrieve(self, question: str, role: str = "customer"):
        return self.pipe.retrieve(question, role)[: self.cfg.top_n]

    def ask(self, question: str, role: str = "customer", use_llm: bool = True, show_prompt: bool = False):
        res = self.pipe.answer(question, role, use_llm=use_llm)
        hits = res["hits"]
        print("\n  Evidence retrieved (score = " + ("reranker score" if self.cfg.retriever == "hybrid_rerank" else "retriever score") + "):")
        for c, s in hits:
            print(f"    {s:6.3f}  [{c['doc_id']}] {c['section']}  (status={c['meta'].get('status')}, access={c['meta'].get('access')})")
        if self.cfg.threshold is not None:
            print(f"  best score {res['best_score']:.3f} vs abstention threshold {self.cfg.threshold}  -> {res['gate']}")
        if show_prompt:
            print("\n  ---------------- PROMPT SENT TO THE LLM ----------------")
            if res["gate"] != "generated":
                print("  (not sent: the retrieval-stage threshold gate abstained before generation)")
            print("  SYSTEM:\n    " + SYSTEM_PROMPT.replace("\n", "\n    "))
            print("  USER:\n    " + (build_context(hits) + f"\n\nQuestion: {question}").replace("\n", "\n    "))
            print("  --------------------------------------------------------")
        print(f"\n  Answer ({res['engine']}):\n  {res['answer']}\n")
        return res["answer"], hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--role", default="customer", choices=sorted(ROLE_ACCESS))
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--config", default="final", choices=sorted(CONFIGS))
    ap.add_argument("--threshold", type=float, default=None, help="override the abstention threshold")
    args = ap.parse_args()

    cfg = CONFIGS[args.config]
    if args.threshold is not None:
        cfg = replace(cfg, threshold=args.threshold)
    rag = RAGPipeline(config=cfg)
    banner(f"NovaMart RAG assistant  |  {len(rag.docs)} docs, {len(rag.chunks)} chunks  |  role={args.role}  |  config={args.config}")
    print(f"  embedder: {rag.embedder.name}\n  reranker: {rag.reranker.name}\n  settings: {cfg.label()}")

    if args.question:
        rag.ask(" ".join(args.question), args.role, not args.no_llm, args.show_prompt)
    else:
        print("  Type a question (blank line to quit).")
        while True:
            q = input("\nYou: ").strip()
            if not q:
                break
            rag.ask(q, args.role, not args.no_llm, args.show_prompt)
