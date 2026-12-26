# B.5 - Groundedness check of 10 answers (final configuration)

```
Embedder: char-ngram TF-IDF (stand-in for a neural embedding model)
Reranker: lexical-overlap reranker (stand-in for a cross-encoder)
LLM     : offline extractive answerer (no LLM: anthropic SDK / API key not available)
Eval    : 30 questions (24 answerable, 6 unanswerable)
Config  : chunking=heading | retriever=dense | cand=8 | rrf_k=60 | query=glossary | top_n=5 | threshold=0.3685 | answerer=v2 | entity_guard | rerank_plural_fix
```

**Method (no LLM judge was used):** a rule-based checker `rag_utils.verify_answer()` + my manual reading of the table below.
Per answer, separately: (1) *Correct?* - expected phrase present (or exact abstention for unanswerable questions); (2) *Every claim supported by the cited evidence?* - each sentence must carry a `[doc_id]` that is in the prompt context, whose document is `active`, and >= 80% of the sentence's content words must occur in the cited chunk(s); (3) *Cited document really contains the fact* - the cited chunk text is printed so it can be checked by eye.
The ten questions were picked by category before the answers were generated: 2 old-version traps (Q1, Q17), 2 paraphrases (Q22, Q24), 2 exact identifiers (Q19, Q21), 2 hard normal questions (Q6 multi-document exception, Q12 multi-sentence), 2 unanswerable (Q26, Q9).

| Question | Category | Short answer | Correct? | Every claim supported by cited evidence? | Verdict |
|:---|:---|:---|:---|:---|:---|
| Q1 | old_version_trap | Electronics (laptops, phones, tablets, power banks and smart watches) can be returned within 15 days of delivery. [POL-REFUND-v2] | Yes | Yes | Correct & grounded |
| Q17 | old_version_trap | If a parcel is marked delivered but not received, raise a ticket within 48 hours. [POL-SHIP] | Yes | Yes | Correct & grounded |
| Q22 | paraphrase | Customers can exchange an old smartphone or laptop when buying a new smartphone or laptop from NovaMart. [POL-EXCHANGE-v1] Electronics (laptops, ph... | No | Yes | Incorrect |
| Q24 | paraphrase | If money is debited but the order is not confirmed, the amount is returned to the source account within 7 business days. [FAQ-PAYMENTS] | Yes | Yes | Correct & grounded |
| Q19 | exact_identifier | NovaMart is recalling products that contain lithium battery cells model VC-18650-B made by the supplier VoltCell Ltd. [NOTICE-RECALL-2025-03] | Yes | Yes | Correct & grounded |
| Q21 | exact_identifier | Price: 6,499 rupees. [CAT-PRODUCTS] | Yes | Yes | Correct & grounded |
| Q6 | normal | Electronics (laptops, phones, tablets, power banks and smart watches) can be returned within 15 days of delivery. [POL-REFUND-v2] | No | Yes | Incorrect |
| Q12 | normal | If an EMI order is returned, the processing fee is not refunded. [POL-EMI-v1] EMI is available on orders of 10,000 rupees or more. [POL-EMI-v1] The... | Yes | Yes | Correct & grounded |
| Q26 | unanswerable | I don't know based on the available documents. | Yes | n/a (abstained: no claims) | Correct & grounded |
| Q9 | unanswerable | I don't know based on the available documents. | Yes | n/a (abstained: no claims) | Correct & grounded |

## Final counts (10 answers)

- **Correct & grounded: 8**
- **Correct but ungrounded: 0**
- **Incorrect: 2**

## Per-answer evidence (cited chunk text and per-sentence support)

### Q1 - How many days do I have to return a laptop?
- expected: ['15 days']  | answer: `Electronics (laptops, phones, tablets, power banks and smart watches) can be returned within 15 days of delivery. [POL-REFUND-v2]`  | gate: generated
- sentence: "Electronics (laptops, phones, tablets, power banks and smart watches) can be returned within 15 days of delive"  cited=['POL-REFUND-v2']  citation_valid=True  support=1.0
  - cited chunk [POL-REFUND-v2] `Refund Policy > Electronics`: 'Electronics (laptops, phones, tablets, power banks and smart watches) can be returned within 15 days of delivery.\nOpened electronics are charged a 10% restocking fee.'

### Q17 - How long do I have to report a parcel that was marked delivered but never arrived?
- expected: ['48 hours']  | answer: `If a parcel is marked delivered but not received, raise a ticket within 48 hours. [POL-SHIP]`  | gate: generated
- sentence: "If a parcel is marked delivered but not received, raise a ticket within 48 hours."  cited=['POL-SHIP']  citation_valid=True  support=1.0
  - cited chunk [POL-SHIP] `Shipping Policy > Lost parcels`: 'If a parcel is marked delivered but not received, raise a ticket within 48 hours.'
  - cited chunk [POL-SHIP] `Shipping Policy > Delivery times`: 'Standard delivery takes 3 to 5 business days. Express delivery takes 1 business day in metro cities.'

### Q22 - What do I get for trading in my used smartphone?
- expected: ['Exchange value']  | answer: `Customers can exchange an old smartphone or laptop when buying a new smartphone or laptop from NovaMart. [POL-EXCHANGE-v1] Electronics (laptops, phones, tablets, power banks and smart watches) can be returned within 15 days of delivery. [POL-REFUND-v2]`  | gate: generated
- sentence: "Customers can exchange an old smartphone or laptop when buying a new smartphone or laptop from NovaMart."  cited=['POL-EXCHANGE-v1']  citation_valid=True  support=1.0
- sentence: "Electronics (laptops, phones, tablets, power banks and smart watches) can be returned within 15 days of delive"  cited=['POL-REFUND-v2']  citation_valid=True  support=1.0
  - cited chunk [POL-EXCHANGE-v1] `Exchange Policy > Eligible devices`: 'Customers can exchange an old smartphone or laptop when buying a new smartphone or laptop from NovaMart.\nTablets and smart watches are not accepted for exchange.'
  - cited chunk [POL-EXCHANGE-v1] `Exchange Policy > How exchange value is calculated`: 'Exchange value is a percentage of the original purchase price of the old device: 50% if the device is under 12 months old, 30% if it is 12 to 24 months old, and 10% if it is older than 24 months.\nA cr'
  - cited chunk [POL-REFUND-v2] `Refund Policy > Electronics`: 'Electronics (laptops, phones, tablets, power banks and smart watches) can be returned within 15 days of delivery.\nOpened electronics are charged a 10% restocking fee.'

### Q24 - My account was charged but the order never went through, when will the money be reversed?
- expected: ['7 business days']  | answer: `If money is debited but the order is not confirmed, the amount is returned to the source account within 7 business days. [FAQ-PAYMENTS]`  | gate: generated
- sentence: "If money is debited but the order is not confirmed, the amount is returned to the source account within 7 busi"  cited=['FAQ-PAYMENTS']  citation_valid=True  support=1.0
  - cited chunk [FAQ-PAYMENTS] `Payment Methods FAQ > Failed payments`: 'If money is debited but the order is not confirmed, the amount is returned to the source account within 7 business days.'

### Q19 - Who manufactures the VC-18650-B cell?
- expected: ['VoltCell']  | answer: `NovaMart is recalling products that contain lithium battery cells model VC-18650-B made by the supplier VoltCell Ltd. [NOTICE-RECALL-2025-03]`  | gate: generated
- sentence: "NovaMart is recalling products that contain lithium battery cells model VC-18650-B made by the supplier VoltCe"  cited=['NOTICE-RECALL-2025-03']  citation_valid=True  support=1.0
  - cited chunk [NOTICE-RECALL-2025-03] `Safety Recall Notice > Summary`: 'NovaMart is recalling products that contain lithium battery cells model VC-18650-B made by the supplier VoltCell Ltd.\nSome cells manufactured between March and June 2025 may overheat while charging.'

### Q21 - What is the price of the NovaWatch S?
- expected: ['6,499']  | answer: `Price: 6,499 rupees. [CAT-PRODUCTS]`  | gate: generated
- sentence: "Price: 6,499 rupees."  cited=['CAT-PRODUCTS']  citation_valid=True  support=1.0
  - cited chunk [CAT-PRODUCTS] `Product Catalogue 2025 > NovaWatch S`: 'A fitness smart watch with heart-rate tracking and a 7-day battery. Price: 6,499 rupees.'
  - cited chunk [CAT-PRODUCTS] `Product Catalogue 2025 > NovaPhone 12`: 'A 6.5-inch smartphone with a 5000 mAh battery and fast charging. Price: 24,999 rupees.'
  - cited chunk [CAT-PRODUCTS] `Product Catalogue 2025 > NovaBook Air 14`: 'A thin 14-inch laptop with 16 GB RAM and an 18-hour battery. Price: 64,999 rupees.'
  - cited chunk [CAT-PRODUCTS] `Product Catalogue 2025 > NovaPower 20K`: 'A 20,000 mAh power bank with two USB-C ports. Price: 2,199 rupees.'

### Q6 - My power bank is recalled, can I still get a refund after 2 months?
- expected: ['no time limit']  | answer: `Electronics (laptops, phones, tablets, power banks and smart watches) can be returned within 15 days of delivery. [POL-REFUND-v2]`  | gate: generated
- sentence: "Electronics (laptops, phones, tablets, power banks and smart watches) can be returned within 15 days of delive"  cited=['POL-REFUND-v2']  citation_valid=True  support=1.0
  - cited chunk [POL-REFUND-v2] `Refund Policy > Electronics`: 'Electronics (laptops, phones, tablets, power banks and smart watches) can be returned within 15 days of delivery.\nOpened electronics are charged a 10% restocking fee.'
  - cited chunk [POL-REFUND-v2] `Refund Policy > Recalled products`: 'Products under an official safety recall are always eligible for a full refund, with no time limit and no restocking fee.'
  - cited chunk [POL-REFUND-v2] `Refund Policy > How refunds are paid`: 'Refunds are paid back to the original payment method within 5 business days.\nStore-credit refunds are issued instantly.'

### Q12 - What is the minimum order value for EMI?
- expected: ['10,000']  | answer: `If an EMI order is returned, the processing fee is not refunded. [POL-EMI-v1] EMI is available on orders of 10,000 rupees or more. [POL-EMI-v1] The order must be paid with a credit card issued by a partner bank. [POL-EMI-v1]`  | gate: generated
- sentence: "If an EMI order is returned, the processing fee is not refunded."  cited=['POL-EMI-v1']  citation_valid=True  support=1.0
- sentence: "EMI is available on orders of 10,000 rupees or more."  cited=['POL-EMI-v1']  citation_valid=True  support=1.0
- sentence: "The order must be paid with a credit card issued by a partner bank."  cited=['POL-EMI-v1']  citation_valid=True  support=1.0
  - cited chunk [POL-EMI-v1] `EMI / Instalment Policy > Returns on EMI orders`: 'If an EMI order is returned, the processing fee is not refunded.'
  - cited chunk [POL-EMI-v1] `EMI / Instalment Policy > Eligibility`: 'EMI is available on orders of 10,000 rupees or more. The order must be paid with a credit card issued by a partner bank.\nDebit cards, UPI and cash on delivery are not eligible for EMI.'

### Q26 - Do you deliver to Nepal?
- expected: ['ABSTAIN']  | answer: `I don't know based on the available documents.`  | gate: abstained_by_entity_guard
- abstained, no factual claims to check. Evidence that WAS retrieved: [POL-SHIP] Delivery times, [FAQ-PAYMENTS] Cash on delivery limits, [POL-EXCHANGE-v1] Pickup and payment

### Q9 - Does NovaMart sell gift cards?
- expected: ['ABSTAIN']  | answer: `I don't know based on the available documents.`  | gate: abstained_by_threshold
- abstained, no factual claims to check. Evidence that WAS retrieved: [NOTICE-RECALL-2025-03] Summary, [FAQ-PAYMENTS] Accepted payment methods, [FAQ-SECURITY] Suspicious activity

## Sanity test of the checker itself (synthetic answers, NOT part of the 10)

- missing citation                                     all_cited=False all_supported=False -> flagged as defective: True
- wrong / invented citation                            all_cited=True  all_supported=False -> flagged as defective: True
- cites a real doc that does not contain the claim     all_cited=True  all_supported=False -> flagged as defective: True
- correct fact + fabricated extra sentence             all_cited=True  all_supported=False -> flagged as defective: True
- cites a superseded document                          all_cited=True  all_supported=False -> flagged as defective: True
