# B.6 - Diagnosis of three failing questions (first failed pipeline stage)

```
Embedder: char-ngram TF-IDF (stand-in for a neural embedding model)
Reranker: lexical-overlap reranker (stand-in for a cross-encoder)
LLM     : offline extractive answerer (no LLM: anthropic SDK / API key not available)
Eval    : 30 questions (24 answerable, 6 unanswerable)
BEFORE  : chunking=heading | retriever=dense | cand=8 | rrf_k=60 | query=off | top_n=5 | threshold=0.373 | answerer=v2
AFTER   : chunking=heading | retriever=dense | cand=8 | rrf_k=60 | query=glossary | top_n=5 | threshold=0.3685 | answerer=v2 | entity_guard | rerank_plural_fix
```

Pipeline walked in order: Source document -> Parsed text -> Chunks -> Metadata -> Query -> Top-50 candidates -> Top-k -> Final prompt/context -> Answer.
All stage checks below were computed by `diagnose.py` from the live pipeline (not hand-written).

## Q26: Do you deliver to Nepal?

- **Expected answer**: ['ABSTAIN'] (relevant docs: none - must abstain)
- **Retrieved evidence (top 3, BEFORE the fix)**: [POL-SHIP] Delivery times (retriever score 0.281); [FAQ-PAYMENTS] Cash on delivery limits (retriever score 0.181); [POL-EXCHANGE-v1] Pickup and payment (retriever score 0.147)
- **Reranker relevance score of the best chunk (gate input)**: 0.581  (threshold 0.373)
- **Answer given (BEFORE)**: `The old device is picked up when the new device is delivered. [POL-EXCHANGE-v1]`
- **First failed stage**: **Answer**  ->  taxonomy: **Unsupported generation**
- **Evidence supporting the diagnosis** (stage checks):

```
Q26: Do you deliver to Nepal?
  expected: ['ABSTAIN']   relevant docs: []
  [ok  ] Source document      no relevant document exists in the corpus for this question (expected)
  [ok  ] Top-k                retrieval returned weakly related chunks: [POL-SHIP] Delivery times (score 0.281), [FAQ-PAYMENTS] Cash on delivery limits (score 0.181), [POL-EXCHANGE-v1] Pickup and payment (score 0.147)
  [FAIL] Answer               answer = 'The old device is picked up when the new device is delivered. [POL-EXCHANGE-v1]'; gate=generated, best reranker score=0.581 vs threshold 0.373
  => FIRST FAILED STAGE: Answer
```
- **Fix aimed at that stage**: Unsupported-generation fix: entity guard. If the question names an entity (capitalised word / code) that does not occur anywhere in the corpus the user may read, abstain instead of answering from a weakly related chunk.  (config flag: `entity_guard`)
- **Result after the fix**: answer = `I don't know based on the available documents.`  ->  PASS  (top 3 after: [POL-SHIP] Delivery times (retriever score 0.281); [FAQ-PAYMENTS] Cash on delivery limits (retriever score 0.181); [POL-EXCHANGE-v1] Pickup and payment (retriever score 0.147); gate score 0.581, threshold 0.3685, gate result: abstained_by_entity_guard)

## Q25: Is there an extra charge for paying with banknotes at my doorstep?

- **Expected answer**: ['40 rupees'] (relevant docs: ['FAQ-PAYMENTS'])
- **Retrieved evidence (top 3, BEFORE the fix)**: [POL-SHIP] Shipping charges (retriever score 0.215); [NOTICE-RECALL-2025-03] What customers should do (retriever score 0.128); [POL-EMI-v1] Fees and foreclosure (retriever score 0.114)
- **Reranker relevance score of the best chunk (gate input)**: 0.686  (threshold 0.373)
- **Answer given (BEFORE)**: `Orders below 999 rupees pay a flat 49 rupee shipping fee. [POL-SHIP] Express delivery costs an extra 149 rupees. [POL-SHIP]`
- **First failed stage**: **Query**  ->  taxonomy: **Query**
- **Evidence supporting the diagnosis** (stage checks):

```
Q25: Is there an extra charge for paying with banknotes at my doorstep?
  expected: ['40 rupees']   relevant docs: ['FAQ-PAYMENTS']
  [ok  ] Source document      relevant docs ingested: ['FAQ-PAYMENTS'] missing: []
  [ok  ] Parsed text          expected phrases found in parsed docs: {'40 rupees': ['FAQ-PAYMENTS']}
  [ok  ] Chunks               chunks containing the fact: [('FAQ-PAYMENTS', 'Payment Methods FAQ > Cash on delivery limits')]
  [ok  ] Metadata             evidence chunks passing status/access filter: 1/1
  [FAIL] Query                question tokens ['banknote', 'charge', 'doorstep', 'extra', 'pay']; best token overlap with an evidence chunk = 0
  [ok  ] Top-50 candidates    best evidence chunk rank in the top-50 candidate list = 24; inside the 8-deep candidate pool: False
  [FAIL] Top-k                evidence chunk within the top-5 chunks passed on: False (top-5: ['POL-SHIP / Shipping charges', 'NOTICE-RECALL-2025-03 / What customers should do', 'POL-EMI-v1 / Fees and foreclosure', 'POL-REFUND-v2 / Electronics', 'FAQ-PAYMENTS / Accepted payment methods'])
  [ok  ] Relevance gate       gate passed (best reranker score 0.686 >= threshold 0.373)
  [FAIL] Final prompt/context expected phrases present in the prompt's <evidence> block: False; gate=generated (best reranker score 0.686, threshold 0.373)
  [FAIL] Answer               answer = 'Orders below 999 rupees pay a flat 49 rupee shipping fee. [POL-SHIP] Express delivery costs an extra 149 rupees. [POL-SHIP]'
  => FIRST FAILED STAGE: Query
```
- **Fix aimed at that stage**: Query-stage fix: query rewriting with a small domain glossary (customer wording -> document wording: banknote/doorstep -> cash on delivery/COD). Also makes the extractive answerer coverage synonym-aware.  (config flag: `query_mode`)
- **Result after the fix**: answer = `COD is not offered for orders above 10,000 rupees. [FAQ-PAYMENTS] A COD handling fee of 40 rupees applies to every COD order. [FAQ-PAYMENTS] NovaMart accepts UPI, credit cards, debit cards, net banking and cash on delivery (COD). [FAQ-PAYMENTS]`  ->  PASS  (top 3 after: [FAQ-PAYMENTS] Cash on delivery limits (retriever score 0.480); [FAQ-PAYMENTS] Accepted payment methods (retriever score 0.320); [POL-SHIP] Delivery times (retriever score 0.317); gate score 0.644, threshold 0.3685, gate result: generated)

## Q4: How long is the battery warranty?

- **Expected answer**: ['6 months'] (relevant docs: ['POL-WARRANTY'])
- **Retrieved evidence (top 3, BEFORE the fix)**: [POL-WARRANTY] Claiming warranty (retriever score 0.508); [POL-WARRANTY] Coverage period (retriever score 0.474); [POL-WARRANTY] What is not covered (retriever score 0.436)
- **Reranker relevance score of the best chunk (gate input)**: 0.363  (threshold 0.373)
- **Answer given (BEFORE)**: `I don't know based on the available documents.`
- **First failed stage**: **Relevance gate**  ->  taxonomy: **Ranking**
- **Evidence supporting the diagnosis** (stage checks):

```
Q4: How long is the battery warranty?
  expected: ['6 months']   relevant docs: ['POL-WARRANTY']
  [ok  ] Source document      relevant docs ingested: ['POL-WARRANTY'] missing: []
  [ok  ] Parsed text          expected phrases found in parsed docs: {'6 months': ['POL-WARRANTY']}
  [ok  ] Chunks               chunks containing the fact: [('POL-WARRANTY', 'Warranty Terms > Coverage period')]
  [ok  ] Metadata             evidence chunks passing status/access filter: 1/1
  [ok  ] Query                question tokens ['battery', 'long', 'warranty']; best token overlap with an evidence chunk = 1
  [ok  ] Top-50 candidates    best evidence chunk rank in the top-50 candidate list = 2; inside the 8-deep candidate pool: True
  [ok  ] Top-k                evidence chunk within the top-5 chunks passed on: True (top-5: ['POL-WARRANTY / Claiming warranty', 'POL-WARRANTY / Coverage period', 'POL-WARRANTY / What is not covered', 'CAT-PRODUCTS / NovaWatch S', 'CAT-PRODUCTS / NovaPhone 12'])
  [FAIL] Relevance gate       gate = abstained_by_threshold; best reranker score 0.363 vs threshold 0.373 (a correct chunk is in context but the gate withheld generation)
  [ok  ] Final prompt/context expected phrases present in the prompt's <evidence> block: True; gate=abstained_by_threshold (best reranker score 0.363, threshold 0.373)
  [FAIL] Answer               answer = "I don't know based on the available documents."
  => FIRST FAILED STAGE: Relevance gate
```
- **Fix aimed at that stage**: Ranking-stage fix: the reranker's relevance score treated 'batteries' and 'battery' as different words (tokenize() stems 'batteries' to 'batterie'); normalise ies->y inside the reranker, then re-calibrate the threshold.  (config flag: `rerank_plural_fix`)
- **Result after the fix**: answer = `Batteries are covered for 6 months. [POL-WARRANTY]`  ->  PASS  (top 3 after: [POL-WARRANTY] Claiming warranty (retriever score 0.508); [POL-WARRANTY] Coverage period (retriever score 0.474); [POL-WARRANTY] What is not covered (retriever score 0.436); gate score 0.585, threshold 0.3685, gate result: generated)

## Effect of the fixes on the whole evaluation set (no regression check)

| Configuration | Pass rate | Unanswerable abstained | Answerable abstained | Newly passing vs Part B | Newly failing vs Part B |
|:---|---:|---:|---:|:---|:---|
| Part B config (answerer v2 + gate, before fixes) | 23/30 | 5/6 | 4/24 | - | - |
| + entity guard only | 24/30 | 6/6 | 4/24 | Q26 | - |
| + domain-glossary query only | 24/30 | 5/6 | 3/24 | Q11, Q25 | Q2 |
| + reranker plural fix only | 24/30 | 5/6 | 3/24 | Q4 | - |
| all three fixes, threshold NOT re-calibrated (0.373) | 26/30 | 6/6 | 2/24 | Q4, Q11, Q25, Q26 | Q2 |
| all three fixes, threshold re-calibrated (final) | 27/30 | 6/6 | 1/24 | Q4, Q11, Q25, Q26 | - |

### Remaining failures in the FINAL configuration (not fixed - reported honestly)

- **Q6** (normal): My power bank is recalled, can I still get a refund after 2 months?  -> first failed stage: Answer (Reasoning); answer: `Electronics (laptops, phones, tablets, power banks and smart watches) can be returned within 15 days of delivery. [POL-R`
- **Q22** (paraphrase): What do I get for trading in my used smartphone?  -> first failed stage: Answer (Reasoning); answer: `Customers can exchange an old smartphone or laptop when buying a new smartphone or laptop from NovaMart. [POL-EXCHANGE-v`
- **Q23** (paraphrase): Can I settle a purchase in smaller monthly chunks instead of paying at once?  -> first failed stage: Relevance gate (Ranking); answer: `I don't know based on the available documents.`

**Caveat (overfitting risk):** the three fixes were designed AFTER seeing these failures and are evaluated on the same 30 questions. The improvement on Q26/Q25/Q4 therefore demonstrates that the fix addresses the diagnosed stage, not that it generalises; the 'newly failing' column above is the only regression evidence available. A held-out question set is the next step.
