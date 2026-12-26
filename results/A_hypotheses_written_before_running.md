# Hypotheses for A1-A4 (written BEFORE the experiments were run)

Setup that is fixed for every experiment unless it is the variable under test
(see `rag_experiments.py::CONTROL`): hybrid + rerank retriever, candidate depth 8 per ranker, RRF k=60,
query expansion off, top_n=3 chunks, starter extractive answerer ("v1"), hard filter public + status=active,
eval set = `data/eval_set.json` (30 questions, 24 answerable). Embedder / reranker / LLM are the offline
stand-ins (char-n-gram TF-IDF, lexical-overlap reranker, extractive answerer) because
`sentence-transformers` and `anthropic` are not installed in this environment.

Evidence from the baseline run on the expanded set (unmodified starter code, `A1_baseline_05_..._expanded_data...txt`)
that motivated the hypotheses: `heading + hybrid + rerank` had the LOWEST Recall@3 (0.85) of the eight
chunking/retriever combinations, and plain hybrid / dense reached 0.94.

| ID | Variable changed | Hypothesis (prediction) |
|---|---|---|
| A1 | chunking: fixed 25/0, fixed 25/5, heading | Heading chunks keep a fact together with its section title (a "contextual header"), so heading >= fixed 25/5 >= fixed 25/0 on MRR. Overlap 5 will give a small gain over overlap 0 because some facts straddle a 25-word boundary. |
| A2 | retriever: dense, BM25, hybrid RRF, hybrid + rerank | Hybrid should match or beat each single retriever on Recall@3. The reranker here is only a lexical-overlap stand-in, so I expect it NOT to beat plain hybrid on Recall@3 (it may raise or lower MRR). Dense alone should miss exact-identifier questions less than expected because the stand-in embedding is character n-grams (spelling-based). |
| A3 | chunks passed to generation (top-k): 1, 3, 5, 8 | k=1 lowers Recall and answer pass rate (Q6 needs two documents). Recall@K rises monotonically with K. Answer pass rate will peak at a small K (3-5) and fall or stay flat at 8 because the extractive answerer has more distractor sentences to choose from (and unanswerable questions have more chances to find a spurious overlap). |
| A4 | RRF constant k: 1, 10, 60, 100 (chosen option 1) | Small effect (<= 0.03 Recall@3 and MRR): there are only 2 rankings of depth 8, and a reranker reorders the fused pool anyway. k=1 weights the top ranks more strongly and may differ slightly from k=60/100. Supplementary A4b: query expansion ON (starter `multi_query`) should help questions that contain a SYNONYMS phrase (money back, delivery, cost, laptop/phone) and be neutral otherwise; it does NOT cover the new paraphrase questions because SYNONYMS was deliberately not extended with eval-question vocabulary (avoids tuning on the test set). |
