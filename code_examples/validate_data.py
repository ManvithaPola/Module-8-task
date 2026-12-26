"""
validate_data.py - programmatic checks for the Part A data requirements (README A.2 / A.3) and graph CSVs.

Run:  python validate_data.py        (exit code 0 = everything passes, 1 = at least one check failed)
"""

import csv
import json
import sys
from collections import Counter

from rag_utils import DATA_DIR, KB_DIR, REQUIRED_FIELDS, load_documents, validate_metadata

ORIGINAL_DOCS = {"HR-LEAVE", "CAT-PRODUCTS", "NOTICE-RECALL-2025-03", "POL-REFUND-v1", "POL-REFUND-v2", "FAQ-SECURITY", "POL-SHIP", "POL-WARRANTY"}
ORIGINAL_QUESTIONS = {f"Q{i}" for i in range(1, 11)}
ok = True


def check(cond, msg):
    global ok
    print(("PASS  " if cond else "FAIL  ") + msg)
    ok &= bool(cond)


docs = load_documents(KB_DIR)
ids = {d["doc_id"] for d in docs}
problems = validate_metadata(docs)
check(not problems, f"all {len(docs)} knowledge-base documents have the 7 front-matter fields, valid dates/status, unique ids {problems or ''}")
check(ORIGINAL_DOCS <= ids, "all 8 original documents retained")
new = [d for d in docs if d["doc_id"] not in ORIGINAL_DOCS]
check(len(new) >= 4, f"at least 4 new documents ({len(new)}): {[d['doc_id'] for d in new]}")
check(any(d["meta"]["status"] == "superseded" for d in new), "at least one NEW document is status=superseded")
check(all(all(d["meta"].get(f) for f in REQUIRED_FIELDS) for d in new), "every new document has all 7 required fields")
check(all("\n## " in "\n" + d["text"] for d in new), "every new document uses '##' headings")

eval_set = json.loads((DATA_DIR / "eval_set.json").read_text(encoding="utf-8"))
qids = [e["id"] for e in eval_set]
check(len(set(qids)) == len(qids), "evaluation ids are unique")
check(len(eval_set) >= 20, f"at least 20 evaluation questions ({len(eval_set)})")
check(ORIGINAL_QUESTIONS <= set(qids), "original Q1-Q10 retained")
check(all(set(e) >= {"id", "question", "relevant_docs", "expected_answer_contains"} for e in eval_set), "every question has the required schema fields")
cats = Counter(e.get("category") for e in eval_set)
print("      category counts:", dict(cats))
check(cats["paraphrase"] >= 3, f"paraphrase >= 3 ({cats['paraphrase']})")
check(cats["exact_identifier"] >= 2, f"exact_identifier >= 2 ({cats['exact_identifier']})")
check(cats["old_version_trap"] >= 2, f"old_version_trap >= 2 ({cats['old_version_trap']})")
check(cats["unanswerable"] >= 3, f"unanswerable >= 3 ({cats['unanswerable']})")
check(all(d in ids for e in eval_set for d in e["relevant_docs"]), "every relevant_docs id exists in the knowledge base")
un = [e for e in eval_set if e.get("category") == "unanswerable"]
check(all(e["relevant_docs"] == [] and e["expected_answer_contains"] == ["ABSTAIN"] for e in un), "unanswerable questions: relevant_docs=[] and ['ABSTAIN']")
check(all(e["relevant_docs"] for e in eval_set if e.get("category") != "unanswerable"), "every answerable question names at least one relevant document")
bydoc = {d["doc_id"]: d["text"].lower() for d in docs}
missing = [e["id"] for e in eval_set if e["relevant_docs"] and not all(any(x.lower() in bydoc[doc] for doc in e["relevant_docs"]) for x in e["expected_answer_contains"])]
check(not missing, f"every expected phrase occurs in its relevant document(s) (so the question IS answerable from them) {missing or ''}")
sup = {d["doc_id"] for d in docs if d["meta"]["status"] == "superseded"}
check(not any(set(e["relevant_docs"]) & sup for e in eval_set), "no evaluation question lists a superseded document as relevant")
trap_missing = [e["id"] for e in eval_set if e.get("category") == "old_version_trap" and not any(e["expected_answer_contains"][0].lower() in bydoc[s] for s in sup)]
check(len(trap_missing) == len([e for e in eval_set if e.get("category") == "old_version_trap"]), "the expected phrase of an old_version_trap question does NOT occur in any superseded document (the trap is real)")

G = DATA_DIR / "graph"
for f in ["components.csv", "orders.csv", "product_components.csv", "suppliers.csv"]:
    check((G / f).exists(), f"original graph CSV retained: {f}")
for f in ["warehouses.csv", "product_warehouses.csv"]:
    rows = list(csv.DictReader(open(G / f, encoding="utf-8")))
    check(bool(rows) and "source" in rows[0], f"new graph CSV {f}: {len(rows)} rows, has a 'source' column")
pw = list(csv.DictReader(open(G / "product_warehouses.csv", encoding="utf-8")))
check({"valid_from", "valid_to"} <= set(pw[0]) and any(r["valid_to"] for r in pw), "product_warehouses.csv has temporal fields and at least one expired edge")
check(all(r["data_origin"] == "synthetic" for r in pw), "fixture rows are labelled data_origin=synthetic")
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
