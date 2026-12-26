# Module 8 submission: RAG, Retrieval & Knowledge Graphs (NovaMart)

Everything runs **offline on plain Python 3.10+ (tested on 3.13) with no installs**. The optional packages
(`sentence-transformers`, `anthropic`) are not installed here, so the documented stand-ins are used:
char-n-gram TF-IDF embedder, lexical-overlap reranker, offline extractive answerer. Final write-up: `report.md`.

## Setup and run (Windows PowerShell)
```powershell
cd "<path>\Module 8"
python --version                                   # 3.10+
cd code_examples
python validate_data.py                            # data checks (expect: ALL CHECKS PASSED)
python -m unittest -v test_module8                 # 13 regression tests (expect: Ran 13 tests ... OK)

# the starter scripts (still work)
python 01_revision_chunking_embeddings.py
python 02_why_rag.py
python 03_retrieval_strategies.py
python 04_end_to_end_rag.py --no-llm --show-prompt "Is shipping free for 1200 rupees?"
python 04_end_to_end_rag.py --no-llm "Do you deliver to Nepal?"                       # abstains
python 04_end_to_end_rag.py --no-llm --role hr "How many days of annual leave do employees get?"
python 05_rag_eval.py --no-llm                     # final configuration
python 05_rag_eval.py --no-llm --config starter    # the ORIGINAL starter pipeline
python 06_knowledge_graph_rag.py                   # graph demo (role support_agent)
python 06_knowledge_graph_rag.py --role customer   # restricted role

# the assignment work
python rag_experiments.py                          # Part A: A1-A4 -> ../results/A*.txt
python part_b_grounding.py --step all              # Part B: B1-B6 -> ../results/B*.txt|md
python 06_knowledge_graph_rag.py --save            # Part C -> ../results/C*.txt|md

# or everything at once (writes every file in results/)
cd ..
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
powershell -ExecutionPolicy Bypass -File .\run_baseline.ps1    # re-creates the unmodified-starter baseline outputs
```
Optional upgrades (numbers will change; re-run `rag_experiments.py` and `part_b_grounding.py --step threshold`, then update the thresholds in
`rag_pipeline.py`): `pip install sentence-transformers anthropic` and set `ANTHROPIC_API_KEY`.

## Expected key output
| Command | What you should see |
|---|---|
| `validate_data.py` | 28 PASS lines, `ALL CHECKS PASSED` |
| `05_rag_eval.py --no-llm --config starter` | Part 2: `Answer pass rate: 16/30` (baseline), abstention accuracy 0.800 |
| `05_rag_eval.py --no-llm` | `Answer pass rate: 27/30`, abstention accuracy 0.967 |
| `rag_experiments.py` | A1 winner Heading, A2 winner Dense only, A3 winner top-k = 5, A4 winner k = 60 (A4b expansion OFF) |
| `part_b_grounding.py --step threshold` | thresholds 0.373 (before fixes) and 0.3685 (after fixes) |
| `part_b_grounding.py --step grounded` | 8 correct & grounded / 0 correct but ungrounded / 2 incorrect |
| `06_knowledge_graph_rag.py --demo multihop` | `correct answers: vector/hybrid 0/3, graph-assisted 3/3` |
| `06_knowledge_graph_rag.py --demo permissions` | customer / support_agent roles get the exact abstention; one `LEAK` line from the final-node-only ablation |

## Layout
```
Module 8/
├── code_examples/          starter scripts (extended) + data + new modules
│   ├── rag_utils.py            shared utilities (prompt, build_context, answerer v1/v2, verify_answer, filters, glossary ...)
│   ├── rag_pipeline.py         RAGConfig / Pipeline / metrics; STARTER_CONFIG, PART_A_WINNER, PART_B_CONFIG, FINAL_CONFIG
│   ├── rag_experiments.py      Part A  (A1-A4)
│   ├── part_b_grounding.py     Part B  (security demos, threshold, groundedness, failures)
│   ├── diagnose.py             stage-by-stage failure diagnosis used by B.6
│   ├── 01..06_*.py             starter demos (04, 05, 06 extended)
│   ├── validate_data.py, test_module8.py
│   └── data/ knowledge_base (13 md: 8 original + 5 new), eval_set.json (30 q), graph/ (4 original CSV + warehouses.csv, product_warehouses.csv, multihop_questions.json)
├── baseline_starter/       UNMODIFIED starter code + original data (baseline reproduction)
├── results/                every output (see map below)
├── report.md               2-page final report
├── run_all.ps1, run_baseline.ps1
```

## Deliverable -> file map
| Requirement | File(s) |
|---|---|
| A.1 baseline | `results/A1_baseline_*.txt`, `results/A1_baseline_starter_pipeline_expanded_eval.txt` |
| A.2 new documents (5, incl. superseded POL-SHIP-v2) | `code_examples/data/knowledge_base/{payments_faq,emi_policy,exchange_policy,shipping_policy_v2_old,support_playbook}.md` |
| A.3 eval set (30 q) | `code_examples/data/eval_set.json`, `results/00_validate_data.txt` |
| A.4 hypotheses (written before running) | `results/A_hypotheses_written_before_running.md` |
| A1 / A2 / A3 / A4 tables + chunk inspection | `results/A1_chunking.txt`, `A2_retriever.txt`, `A3_topk.txt`, `A4_rrf_constant_and_query_expansion.txt` |
| A.5 winner | `results/A5_winning_configuration.txt`, `A_summary.json` |
| First run with retrieval-only selection (kept for transparency) | `results/first_run_retrieval_only_selection/` |
| B.1-B.3 prompt, citations, filters, injection | `results/B1_B3_citations_authority_access_injection.txt`, `04_show_prompt_shipping.txt`, `04_role_*.txt` |
| B.4 threshold score printout | `results/B4_threshold_scores.txt` (before fixes), `B4_threshold_after_fixes.txt` (final) |
| B.5 groundedness (10 answers, 3 counts) | `results/B5_groundedness.md` |
| B.6 three failure write-ups | `results/B6_failure_analyses.md` |
| Baseline vs final comparison | `results/B_final_evaluation.txt`, `B_final_summary.json` |
| C.1-C.2 ontology + CSV construction | `results/C1_C2_graph_construction.txt` |
| C.3 alias resolution | `results/C3_alias_resolution.txt` |
| C.4 rejected invalid triples | `results/C4_invalid_triples_ontology_validation.txt` |
| C.5 hand-derived expected answers (written before running) | `code_examples/data/graph/multihop_questions.json` |
| C.6 comparison table (6 rows) + serialised paths | `results/C5_C6_multihop_comparison.txt`, `C6_multihop_comparison_table.md` |
| C.7 permissions | `results/C7_permission_aware_traversal.txt`, `C_full_run_customer.txt` |
| C.8 graph failure analysis | `results/C8_graph_failure_analysis.md` |

## Honest limitations
* Offline stand-ins, not neural models; real embedder / cross-encoder / LLM would change every number. The Anthropic code path in `generate_answer()` was **not exercised** (no SDK/key).
* 30 questions (24 answerable) is small: one question = 0.042 Recall. The abstention threshold has a 0.0005 margin to the nearest question.
* The three Part B.6 fixes were designed after seeing the failures and evaluated on the same questions (optimistic). Remaining failures: Q6, Q22, Q23.
* The groundedness check is rule-based (+ manual reading), not an LLM judge. Extractive answers are verbatim, so "correct but ungrounded" is hard to produce offline; the checker was validated with 5 synthetic defective answers.
* The graph fixtures `warehouses.csv` / `product_warehouses.csv` are **synthetic** (labelled `data_origin=synthetic`); graph failure analyses are fault-injection runs, not natural failures.
* Original `eval_set.json` entries Q1-Q10 were kept; only an optional `category` field was added to them.
* The report is ~910 words with two small tables; two pages is an estimate (no renderer was available to count pages).
