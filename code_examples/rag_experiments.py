"""
rag_experiments.py - Part A of the assignment: controlled experiments A1-A4.

Run:  python rag_experiments.py                  (prints everything and writes ../results/A*.txt|md|json)
      python rag_experiments.py --results-dir X

Rules followed (README section 4):
  * ONE variable changes per experiment, the others stay at the CONTROL values (or at the winner of the
    previous experiment: A1 -> A2 -> A3 -> A4 are run sequentially, each inheriting the earlier winners).
  * Recall@3 / MRR are computed on ANSWERABLE questions only; unanswerable ones are scored by abstention.
  * After every experiment the retrieved chunks of 2-3 questions whose result changed are printed.
  * Offline stand-ins (char-n-gram embedder, lexical reranker, extractive answerer) are used when
    sentence-transformers / anthropic are not installed; the stand-ins are printed in the header.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from rag_pipeline import (
    STARTER_CONFIG, Pipeline, RAGConfig, answer_metrics, by_category, fmt_table, load_eval, retrieval_metrics,
)

CONTROL = RAGConfig(chunking="heading", retriever="hybrid_rerank", candidate_k=8, rrf_k=60, query_mode="off",
                    top_n=3, threshold=None, answerer="v1")


class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        text = " ".join(str(x) for x in a)
        print(text)
        self.f.write(text + "\n")

    def close(self):
        self.f.close()


def short(c, s):
    return f"{s:6.3f}  [{c['doc_id']}] {c['section'][:48]:<48} | {c['text'].replace(chr(10), ' ')[-60:]}"


def inspect_changes(out, title, cfg_a, cfg_b, eval_set, label_a, label_b, k=3, chunk_cut=None, max_q=3):
    """Print the retrieved chunks of up to `max_q` questions whose Recall/MRR differ between two configs."""
    pa, pb = Pipeline(cfg_a), Pipeline(cfg_b)
    ma = {r["id"]: r for r in retrieval_metrics(pa, eval_set, k, chunk_cut)["rows"]}
    mb = {r["id"]: r for r in retrieval_metrics(pb, eval_set, k, chunk_cut)["rows"]}
    changed = [i for i in ma if (ma[i]["recall"], round(ma[i]["mrr"], 3)) != (mb[i]["recall"], round(mb[i]["mrr"], 3))]
    out(f"\n  >> Retrieved-chunk inspection: {title}  ({len(changed)} question(s) changed between '{label_a}' and '{label_b}')")
    if not changed:
        out("     no question changed rank/recall; nothing to inspect (the metric difference is zero).")
        return changed
    # prefer a mix of improvements and regressions
    changed.sort(key=lambda i: (mb[i]["mrr"] + mb[i]["recall"]) - (ma[i]["mrr"] + ma[i]["recall"]))
    pick = list(dict.fromkeys([changed[0], changed[-1]] + changed))[:max_q]
    byq = {e["id"]: e for e in eval_set}
    for qid in pick:
        e = byq[qid]
        out(f"\n     {qid} ({e.get('category')}): {e['question']}   relevant={e['relevant_docs']}")
        for lab, p, m in ((label_a, pa, ma), (label_b, pb, mb)):
            chunks = p.retrieve(e["question"])
            chunks = chunks[:chunk_cut] if chunk_cut else chunks[:3]
            out(f"       {lab}: recall@{k}={m[qid]['recall']:.2f} mrr={m[qid]['mrr']:.2f}  docs={m[qid]['ranked_docs'][:4]}")
            for c, s in chunks:
                out("         " + short(c, s))
    return changed


TOL_RECALL = 1 / 24 + 1e-9   # one answerable question (n = 24) -> a one-question difference is treated as noise
TOL_MRR = 0.05


def pick_winner(rows, key_fn, tie_order, tolerance=False):
    """Default: best (key) wins, ties -> simplest. With tolerance=True (used for A1/A2/A4, where differences
    of a single question out of 24 are noise): every row within ONE question of the best Recall@3 and within 0.05
    of the best MRR is 'tied'; ties are resolved by end-to-end answer pass rate, then by simplicity.
    (Rule introduced after the first run - see results/first_run_retrieval_only_selection/ and report.md.)"""
    if tolerance:
        br, bm = max(r["recall"] for r in rows), max(r["mrr"] for r in rows)
        tied = [r for r in rows if r["recall"] >= br - TOL_RECALL and r["mrr"] >= bm - TOL_MRR]
        tied.sort(key=lambda r: (-r.get("passed", 0), tie_order.index(r["name"])))
        return tied[0], len(tied) > 1
    best = max(key_fn(r) for r in rows)
    tied = [r for r in rows if key_fn(r) == best]
    tied.sort(key=lambda r: tie_order.index(r["name"]))
    return tied[0], len(tied) > 1


def main(results: Path) -> None:
    results.mkdir(parents=True, exist_ok=True)
    eval_set = load_eval()
    n_ans = sum(1 for e in eval_set if e["relevant_docs"])
    p0 = Pipeline(CONTROL)
    header = (f"Embedder: {p0.embedder.name}\nReranker: {p0.reranker.name}\nLLM     : offline extractive answerer (no LLM)\n"
              f"Eval set: {len(eval_set)} questions ({n_ans} answerable, {len(eval_set) - n_ans} unanswerable)\n"
              f"CONTROL : {CONTROL.label()}")
    summary = {}

    # ------------------------------------------------------------------ BASELINE (starter pipeline, same data)
    out = Tee(results / "A1_baseline_starter_pipeline_expanded_eval.txt")
    out("BASELINE = starter 04_end_to_end pipeline (STARTER_CONFIG) measured on the expanded corpus + eval set\n" + header)
    base_cfg = STARTER_CONFIG
    bp = Pipeline(base_cfg)
    base_ret = retrieval_metrics(bp, eval_set, 3)
    base_ans = answer_metrics(bp, eval_set)
    out(f"\nBASELINE config: {base_cfg.label()}")
    out(f"Recall@3 = {base_ret['recall']:.3f}   MRR = {base_ret['mrr']:.3f}   (n={base_ret['n']} answerable)")
    out(f"Answer pass rate = {base_ans['passed']}/{base_ans['n']} = {base_ans['pass_rate']:.3f}")
    out("\nPer-question (baseline):")
    for r, rr in zip(base_ans["rows"], [None] * len(base_ans["rows"])):
        out(f"  {r['id']:<4} {r['category']:<17} {r['verdict']}")
    out("\nAnswer pass rate by category: " + json.dumps({k: round(v, 2) for k, v in by_category(base_ans['rows'], 'ok').items()}))
    out.close()
    summary["baseline"] = {"config": base_cfg.label(), "recall3": base_ret["recall"], "mrr": base_ret["mrr"],
                           "pass_rate": base_ans["pass_rate"], "passed": base_ans["passed"], "n": base_ans["n"]}
    b_rec, b_mrr = base_ret["recall"], base_ret["mrr"]

    # ------------------------------------------------------------------ A1 chunking
    out = Tee(results / "A1_chunking.txt")
    out("A1 - CHUNKING STRATEGY (only `chunking` / size / overlap change)\n" + header)
    out("Hypothesis: see results/A_hypotheses_written_before_running.md (heading >= fixed 25/5 >= fixed 25/0)")
    a1 = {"Fixed 25 / 0": replace(CONTROL, chunking="fixed", chunk_size=25, chunk_overlap=0),
          "Fixed 25 / 5": replace(CONTROL, chunking="fixed", chunk_size=25, chunk_overlap=5),
          "Heading": replace(CONTROL, chunking="heading")}
    rows = []
    for name, cfg in a1.items():
        p = Pipeline(cfg)
        m = retrieval_metrics(p, eval_set, 3)
        a = answer_metrics(p, eval_set)
        rows.append({"name": name, "recall": m["recall"], "mrr": m["mrr"], "chunks": len(p.chunks), "cfg": cfg, "m": m,
                     "passed": a["passed"]})
    win, tie = pick_winner(rows, None, ["Heading", "Fixed 25 / 5", "Fixed 25 / 0"], tolerance=True)
    out("\n" + fmt_table(["A1 chunking setting", "#chunks", "Recall@3", "MRR", "Δ Recall@3 vs baseline", "Δ MRR vs baseline", "Answer pass rate (starter answerer)"],
                         [[r["name"], r["chunks"], f"{r['recall']:.3f}", f"{r['mrr']:.3f}", f"{r['recall'] - b_rec:+.3f}", f"{r['mrr'] - b_mrr:+.3f}", f"{r['passed']}/30"] for r in rows]))
    out("\nSelection rule: candidates within one question (0.042) of the best Recall@3 and within 0.05 MRR are 'tied' (n=24 is small);"
        " ties go to the higher end-to-end answer pass rate, then to the simpler option.")
    out(f"\n(baseline = starter pipeline: Recall@3 {b_rec:.3f}, MRR {b_mrr:.3f})")
    out("\nPer-category Recall@3:")
    for r in rows:
        out(f"  {r['name']:<14}" + json.dumps({k: round(v, 2) for k, v in by_category(r['m']['rows'], 'recall').items()}))
    best_ret = max(rows, key=lambda r: (r["recall"], r["mrr"]))
    inspect_changes(out, "best-retrieval vs winning chunking", best_ret["cfg"], win["cfg"], eval_set, best_ret["name"], win["name"])
    ans_rows = {r["name"]: answer_metrics(Pipeline(r["cfg"]), eval_set) for r in rows}
    flips = [i for i, (x, y) in enumerate(zip(ans_rows[best_ret["name"]]["rows"], ans_rows[win["name"]]["rows"])) if x["ok"] != y["ok"]]
    out(f"\n  >> Answers that differ between '{best_ret['name']}' and '{win['name']}': {len(flips)} questions (showing up to 3)")
    qmap = {e["id"]: e for e in eval_set}
    for i in flips[:3]:
        x, y = ans_rows[best_ret["name"]]["rows"][i], ans_rows[win["name"]]["rows"][i]
        out(f"     {x['id']}: {qmap[x['id']]['question']}")
        out(f"        {best_ret['name']}: {'PASS' if x['ok'] else 'FAIL'}  {x['answer'][:100]}")
        out(f"        {win['name']}: {'PASS' if y['ok'] else 'FAIL'}  {y['answer'][:100]}")
    out(f"\nWINNER A1: {win['name']}" + ("  (tie broken toward the simpler/cheaper option)" if tie else ""))
    out.close()
    summary["A1"] = {r["name"]: {"recall3": r["recall"], "mrr": r["mrr"], "chunks": r["chunks"]} for r in rows} | {"winner": win["name"]}
    current = win["cfg"]

    # ------------------------------------------------------------------ A2 retriever
    out = Tee(results / "A2_retriever.txt")
    out("A2 - RETRIEVER (only `retriever` changes; chunking = A1 winner)\n" + header)
    out(f"Inherited: {current.label()}")
    names = {"Dense only": "dense", "BM25 only": "bm25", "Hybrid (RRF)": "hybrid", "Hybrid + reranker": "hybrid_rerank"}
    rows = []
    for name, r_ in names.items():
        cfg = replace(current, retriever=r_)
        pp = Pipeline(cfg)
        m = retrieval_metrics(pp, eval_set, 3)
        a = answer_metrics(pp, eval_set)
        rows.append({"name": name, "recall": m["recall"], "mrr": m["mrr"], "cfg": cfg, "m": m, "passed": a["passed"]})
    win, tie = pick_winner(rows, None, ["BM25 only", "Dense only", "Hybrid (RRF)", "Hybrid + reranker"], tolerance=True)
    out("\n" + fmt_table(["A2 retriever", "Recall@3", "MRR", "Δ Recall@3 vs baseline", "Δ MRR vs baseline", "Answer pass rate (starter answerer)"],
                         [[r["name"], f"{r['recall']:.3f}", f"{r['mrr']:.3f}", f"{r['recall'] - b_rec:+.3f}", f"{r['mrr'] - b_mrr:+.3f}", f"{r['passed']}/30"] for r in rows]))
    out("\nSelection rule: same tolerance rule as A1 (within one question / 0.05 MRR = tied; ties -> answer pass rate -> cheaper retriever).")
    out("\nPer-category Recall@3:")
    for r in rows:
        out(f"  {r['name']:<18}" + json.dumps({k: round(v, 2) for k, v in by_category(r['m']['rows'], 'recall').items()}))
    byname = {r["name"]: r for r in rows}
    inspect_changes(out, "Dense only vs BM25 only", byname["Dense only"]["cfg"], byname["BM25 only"]["cfg"], eval_set, "Dense only", "BM25 only")
    inspect_changes(out, "Hybrid (RRF) vs Hybrid + reranker", byname["Hybrid (RRF)"]["cfg"], byname["Hybrid + reranker"]["cfg"], eval_set,
                    "Hybrid (RRF)", "Hybrid + reranker")
    out(f"\nWINNER A2: {win['name']}" + ("  (tie broken toward the cheaper option)" if tie else ""))
    out.close()
    summary["A2"] = {r["name"]: {"recall3": r["recall"], "mrr": r["mrr"]} for r in rows} | {"winner": win["name"]}
    current = win["cfg"]

    # ------------------------------------------------------------------ A3 top-k passed to the LLM
    out = Tee(results / "A3_topk.txt")
    out("A3 - NUMBER OF CHUNKS PASSED TO THE LLM / CONTEXT (only `top_n` changes; candidate depth stays 8)\n" + header)
    out(f"Inherited: {current.label()}")
    rows = []
    for k in (1, 3, 5, 8):
        cfg = replace(current, top_n=k)
        p = Pipeline(cfg)
        m = retrieval_metrics(p, eval_set, k=k, chunk_cut=k)
        a = answer_metrics(p, eval_set)
        answerable_rows = [r for r in a["rows"] if r["category"] != "unanswerable"]
        un_rows = [r for r in a["rows"] if r["category"] == "unanswerable"]
        qmap = {e["id"]: e for e in eval_set}
        # context precision: share of passed chunks that come from a relevant document (answerable questions)
        prec = []
        for r in answerable_rows:
            rel = set(qmap[r["id"]]["relevant_docs"])
            prec.append(sum(c["doc_id"] in rel for c, _ in r["hits"]) / max(1, len(r["hits"])))
        rows.append({"name": f"top-k = {k}", "k": k, "recall": m["recall"], "mrr": m["mrr"], "pass": a["pass_rate"], "passed": a["passed"],
                     "words": sum(r["context_words"] for r in a["rows"]) / len(a["rows"]), "prec": sum(prec) / len(prec),
                     "un_ok": sum(r["ok"] for r in un_rows), "un_n": len(un_rows), "an_ok": sum(r["ok"] for r in answerable_rows),
                     "an_n": len(answerable_rows), "cfg": cfg, "a": a, "m": m})
    # A3 rule: highest answer pass rate; among those, any k whose Recall@K is within one question of the best is
    # "tied" -> choose the smallest k (cheapest context, highest context precision).
    best_pass = max(r["passed"] for r in rows)
    top_pass = [r for r in rows if r["passed"] == best_pass]
    best_rec = max(r["recall"] for r in top_pass)
    tied = sorted([r for r in top_pass if r["recall"] >= best_rec - TOL_RECALL], key=lambda r: r["k"])
    win, tie = tied[0], len(tied) > 1
    out("\n" + fmt_table(["A3 top-k to LLM", "Recall@K", "MRR", "Answer pass rate", "Answerable passed", "Unanswerable abstained", "Avg context words (~tokens x1.3)", "Context precision"],
                         [[r["name"], f"{r['recall']:.3f}", f"{r['mrr']:.3f}", f"{r['passed']}/30 = {r['pass']:.3f}", f"{r['an_ok']}/{r['an_n']}",
                           f"{r['un_ok']}/{r['un_n']}", f"{r['words']:.0f} (~{r['words'] * 1.3:.0f})", f"{r['prec']:.2f}"] for r in rows]))
    out("\nContext precision = share of the chunks passed to the generator that belong to a relevant document (answerable questions only).")
    out("Recall@K here is computed on the top-K CHUNKS (what the LLM receives), not on K documents.")
    out("\nPer-question PASS/FAIL by top-k:")
    ids = [r_["id"] for r_ in rows[0]["a"]["rows"]]
    out("  id    " + "  ".join(f"k={r['k']}" for r in rows))
    for i, qid in enumerate(ids):
        out(f"  {qid:<5} " + "  ".join(("PASS" if r["a"]["rows"][i]["ok"] else "FAIL").ljust(4) + " " for r in rows))
    byk = {r["k"]: r for r in rows}
    # inspect answers that flipped between k=3 and k=8, and k=1 vs k=3
    for lo, hi in ((1, 3), (3, 8)):
        flips = [i for i in range(len(ids)) if byk[lo]["a"]["rows"][i]["ok"] != byk[hi]["a"]["rows"][i]["ok"]]
        out(f"\n  >> Answers that changed between k={lo} and k={hi}: {len(flips)}")
        qmap = {e["id"]: e for e in eval_set}
        for i in flips[:3]:
            qid = ids[i]
            out(f"\n     {qid} ({qmap[qid].get('category')}): {qmap[qid]['question']}  relevant={qmap[qid]['relevant_docs']}")
            for kk in (lo, hi):
                r = byk[kk]["a"]["rows"][i]
                out(f"       k={kk}: {'PASS' if r['ok'] else 'FAIL'}  answer: {r['answer'][:110]}")
                for c, s in r["hits"]:
                    out("          " + short(c, s))
    out(f"\nWINNER A3: {win['name']}" + ("  (tie broken toward the smaller / cheaper context)" if tie else ""))
    out.close()
    summary["A3"] = {r["name"]: {"recall_at_k": r["recall"], "mrr": r["mrr"], "pass_rate": r["pass"], "passed": r["passed"], "avg_context_words": r["words"],
                                 "context_precision": r["prec"]} for r in rows} | {"winner": win["name"]}
    current = win["cfg"]

    # ------------------------------------------------------------------ A4 RRF constant (+ supplementary query expansion)
    out = Tee(results / "A4_rrf_constant_and_query_expansion.txt")
    out("A4 - RRF CONSTANT (option 1, pre-registered) + A4b query expansion OFF vs ON (option 2)\n" + header)
    out(f"Inherited from A1-A3: {current.label()}")
    stack_has_rrf = current.retriever.startswith("hybrid")
    out(f"\nThe A2 winner is '{current.retriever}'. " + (
        "RRF is part of that stack, so A4 runs inside it." if stack_has_rrf else
        "RRF is NOT executed by a dense-only stack, so an RRF-constant sweep inside it would be vacuous.\n"
        "A4 option 1 therefore runs on the hybrid (RRF) retriever (the only place where k exists), with every other setting\n"
        "equal to the A1-A3 winners. A4b (option 2, query expansion) runs inside the actual winning stack."))
    rrf_base = current if stack_has_rrf else replace(current, retriever="hybrid")
    out("\nA4 (option 1): only rrf_k changes.  Base: " + rrf_base.label())
    rows = []
    for k in (1, 10, 60, 100):
        cfg = replace(rrf_base, rrf_k=k)
        p = Pipeline(cfg)
        m = retrieval_metrics(p, eval_set, 3)
        a = answer_metrics(p, eval_set)
        rows.append({"name": f"k = {k}", "k": k, "recall": m["recall"], "mrr": m["mrr"], "pass": a["pass_rate"], "passed": a["passed"], "cfg": cfg, "m": m})
    win, tie = pick_winner(rows, None, ["k = 60", "k = 10", "k = 100", "k = 1"], tolerance=True)
    out("\n" + fmt_table(["A4 RRF constant", "Recall@3", "MRR", "Answer pass rate", "Δ Recall@3 vs baseline", "Δ MRR vs baseline"],
                         [[r["name"], f"{r['recall']:.3f}", f"{r['mrr']:.3f}", f"{r['passed']}/30", f"{r['recall'] - b_rec:+.3f}", f"{r['mrr'] - b_mrr:+.3f}"] for r in rows]))
    byk = {r["k"]: r for r in rows}
    inspect_changes(out, "RRF k=1 vs k=100", byk[1]["cfg"], byk[100]["cfg"], eval_set, "k=1", "k=100")
    out(f"\nWINNER A4 (RRF k): {win['name']}" + ("  (tie -> conventional default 60 preferred)" if tie else ""))
    rrf_win = win
    # A4-sensitivity: with a reranker behind the fusion, the reranker reorders the pool (k then matters even less).
    out("\nA4-sensitivity: hybrid + reranker, only rrf_k changes (does k stay visible when a reranker reorders the pool?)")
    rows_h = []
    for k in (1, 10, 60, 100):
        cfg = replace(rrf_base, retriever="hybrid_rerank", rrf_k=k)
        m = retrieval_metrics(Pipeline(cfg), eval_set, 3)
        rows_h.append([f"k = {k}", f"{m['recall']:.3f}", f"{m['mrr']:.3f}"])
    out(fmt_table(["hybrid + rerank, RRF constant", "Recall@3", "MRR"], rows_h))
    # A4b query expansion
    out("\nA4b (option 2): query expansion OFF vs ON inside the winning stack (only `query_mode` changes; rrf_k = A4 winner)")
    cur = replace(current, rrf_k=rrf_win["k"])
    out("  Base: " + cur.label())
    rows_q = []
    for name, mode in (("Expansion OFF (original question only)", "off"), ("Expansion ON (starter multi_query + SYNONYMS)", "multi")):
        cfg = replace(cur, query_mode=mode)
        p = Pipeline(cfg)
        m = retrieval_metrics(p, eval_set, 3)
        a = answer_metrics(p, eval_set)
        rows_q.append({"name": name, "mode": mode, "recall": m["recall"], "mrr": m["mrr"], "passed": a["passed"], "cfg": cfg, "m": m})
    out(fmt_table(["A4b query expansion", "Recall@3", "MRR", "Answer pass rate"],
                  [[r["name"], f"{r['recall']:.3f}", f"{r['mrr']:.3f}", f"{r['passed']}/30"] for r in rows_q]))
    for r in rows_q:
        out(f"  per-category Recall@3 [{r['mode']}]: " + json.dumps({k: round(v, 2) for k, v in by_category(r['m']['rows'], 'recall').items()}))
    inspect_changes(out, "expansion OFF vs ON", rows_q[0]["cfg"], rows_q[1]["cfg"], eval_set, "OFF", "ON")
    qwin, qtie = pick_winner([dict(r, name=r["mode"]) for r in rows_q], None, ["off", "multi"], tolerance=True)
    out(f"\nWINNER A4b (query expansion): {qwin['mode']}" + ("  (tie -> OFF, cheaper)" if qtie else ""))
    out.close()
    summary["A4"] = {r["name"]: {"recall3": r["recall"], "mrr": r["mrr"], "pass_rate": r["pass"]} for r in rows} | {"winner": rrf_win["name"]}
    summary["A4_plain_hybrid"] = {n: {"recall3": a, "mrr": b} for n, a, b in rows_h}
    summary["A4b"] = {r["name"]: {"recall3": r["recall"], "mrr": r["mrr"], "passed": r["passed"]} for r in rows_q} | {"winner": qwin["mode"]}

    final = replace(cur, query_mode=qwin["mode"])
    summary["winning_config"] = {"chunking": final.chunking, "chunk_size": final.chunk_size, "chunk_overlap": final.chunk_overlap,
                                 "retriever": final.retriever, "top_n": final.top_n, "rrf_k": final.rrf_k, "query_mode": final.query_mode,
                                 "candidate_k": final.candidate_k, "label": final.label()}
    fm = retrieval_metrics(Pipeline(final), eval_set, 3)
    fa = answer_metrics(Pipeline(final), eval_set)
    summary["winning_config"] |= {"recall3": fm["recall"], "mrr": fm["mrr"], "pass_rate": fa["pass_rate"], "passed": fa["passed"]}
    (results / "A_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    out = Tee(results / "A5_winning_configuration.txt")
    out(header)
    out("\nWINNING CONFIGURATION (selected sequentially A1 -> A2 -> A3 -> A4/A4b):")
    out("  " + final.label())
    out(f"  Recall@3 = {fm['recall']:.3f}   MRR = {fm['mrr']:.3f}   answer pass rate (starter answerer, no threshold) = {fa['passed']}/30")
    out(f"  Baseline (starter pipeline): Recall@3 = {b_rec:.3f}   MRR = {b_mrr:.3f}   answer pass rate = {summary['baseline']['passed']}/30")
    out.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    main(Path(ap.parse_args().results_dir))
