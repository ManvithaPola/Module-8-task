# NovaMart RAG, Retrieval & Knowledge Graph: final retrieval report

**Setup.** 13 KB documents (8 original + 5 new; 2 superseded), 30 labelled questions (24 answerable, 6 unanswerable). Embedder: char-n-gram TF-IDF stand-in. Reranker: lexical-overlap stand-in. LLM: offline extractive answerer (`sentence-transformers` / `anthropic` not installed), so numbers will change with real models. All figures are from `results/`; reproduce with `run_all.ps1`.

## 1. Summary
- **Chunking:** heading-based (one chunk per `##` section, 39 chunks). Fixed 25-word chunks cut sentences, so answers could not be cited (pass rate 7-9/30 vs 16/30).
- **Retriever stack:** dense top-8 with hard `status=active` and role filters. The reranker does not order results (A2: Recall@3 fell to 0.854); its score is used only as an abstention gate. Also an entity guard and a small domain-glossary query rewrite.
- **Top-k / threshold:** 5 chunks to the generator; abstain if best reranker score < **0.3685**. The margin to the nearest question is only 0.0005, so re-calibrate whenever any component changes.

## 2. Baseline vs final
| Metric | Baseline (starter) | Final | Change |
|---|---:|---:|---:|
| Recall@3 (24 answerable) | 0.875 | 0.979 | +0.104 |
| MRR (24 answerable) | 0.854 | 1.000 | +0.146 |
| Answer pass rate (30) | 16/30 = 0.533 | 27/30 = 0.900 | +0.367 |
| Abstention accuracy (30) | 24/30 = 0.800 | 29/30 = 0.967 | +0.167 |

Baseline = unmodified starter code on the expanded corpus and eval set. All 23 non-abstaining final answers pass the rule-based citation check. Groundedness of 10 chosen answers: **8 correct and grounded, 0 correct but ungrounded, 2 incorrect** (Q6, Q22; rule-based checker plus manual reading, no LLM judge).

## 3. What worked / what did not
One variable per experiment (`results/A1-A4`). **A1** (Recall@3 / MRR / pass): fixed 25/0 0.896 / 0.816 / 7, fixed 25/5 0.896 / 0.837 / 9, heading 0.854 / 0.854 / 16. Retrieval alone favoured fixed chunks by one question (Q11), but 9 answers differed and heading won end to end (Q13: fixed returned the shipping fee, heading the COD limit). I added a "within one question = tie" rule after this run; the retrieval-only first run is kept in `results/first_run_...`. **A2:** dense 0.938 / 0.946, BM25 0.896 / 0.878, hybrid 0.938 / 0.910, hybrid+rerank 0.854 / 0.854. My hypothesis that hybrid would beat the single retrievers was not supported (it tied dense on recall, lower MRR), so the cheaper dense stack won. **A3:** pass rate was flat at 16/30 for k = 1, 3, 5, 8: extra context fixed answerable questions (11 to 13 of 24) but broke unanswerable ones (5/6 to 3/6 abstained). Recall@K rose 0.896 to 1.000 while context precision fell 0.92 to 0.34; k = 5 is the smallest k within one question of the best recall. **A4** (RRF constant, run on the hybrid stack because a dense-only stack never calls RRF): k = 10/60/100 identical (0.938 / 0.910), k = 1 MRR 0.938 (Q23 only). Supplementary expansion ON vs OFF: MRR 0.967 vs 0.946 (Q1), recall unchanged, so OFF. Part B lifted the pass rate 16 to 23 (better answerer + gate) and to 27 with three stage-specific fixes. Those were designed after seeing the failures and tested on the same 30 questions, so final numbers are optimistic. Still failing: Q6 (recall exception outranked), Q22, Q23 (paraphrases).

## 4. Representative failures
- **Q26 "Do you deliver to Nepal?"** answered with an unrelated pickup sentence (reranker score 0.581, above any usable threshold). First failed stage: *Unsupported generation*. Fix: entity guard (capitalised entity absent from the corpus triggers abstention). Now abstains.
- **Q4 "How long is the battery warranty?"** wrongly abstained. The chunk was rank 2 and in context, but the reranker scored 0.363 < 0.373 because `tokenize()` maps "batteries" to "batterie". First failed stage: *Ranking (relevance gate)*. Fix: plural normalisation in the reranker, then re-calibrate. Now correct; without re-calibration the same fixes broke Q2.
- **Graph, stale edge (MH1).** Ignoring `valid_to` returned Pune Hub (stock left 2025-05-31) and a NovaWatch S path (BOM ended 2025-02-28): 4 warehouses instead of 2. Fix: temporal filter on every hop. Found by fault injection, not in the production configuration.

## 5. When would you NOT use a graph here?
On MH1-MH3 (warehouses of recalled stock, customers at the Bangalore Warehouse, warehouses with VoltCell components) the graph was correct 3/3 and vector/hybrid 0/3, at ~57 vs ~175 context tokens. But that gap exists only because the warehouse, BOM and order facts live in CSV, not in any document; it says nothing about text questions. On the 30 policy, price and FAQ questions the text pipeline reaches 27/30 and a graph adds nothing. The graph costs an ontology (6 relations), alias tables with false-merge guards (a fuzzy matcher merged "Bengaluru North Hub" into the wrong warehouse), per-hop permission policy, and fresh feeds (a stale stock edge gives wrong answers). Use it for stable multi-hop entity questions such as recalls; keep hybrid RAG for policy lookup. Graph fixtures are synthetic.

## 6. Next steps
1. Re-run Parts A-B with a real embedder, cross-encoder and LLM; re-calibrate the threshold.
2. Build a held-out set of at least 150 questions (these 30 were used for tuning) and bootstrap the threshold.
3. Fix residual failures: LLM query rewriting for paraphrases (Q22, Q23) and exception-aware answering (Q6).
4. CI gate on graph loading: fail on unresolved references and stale feeds.
5. Add guarded text-to-Cypher and a real vector store behind the same `Pipeline` interface.
