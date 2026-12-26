"""
DEMO 6 - KNOWLEDGE GRAPH + GraphRAG for a MULTI-HOP question.

Run:  python 06_knowledge_graph_rag.py
      python 06_knowledge_graph_rag.py --role customer     (see graph permissions block PII edges)

Question: "Which customers are affected by the recall from VoltCell?"
  Needs 3 hops:  Supplier -SUPPLIES-> Component -USED_IN-> Product <-PURCHASED- Customer
  No single text chunk contains this answer, so vector search alone cannot answer it.

What the demo shows (curriculum Module 8, KG sections):
  * Ontology: allowed entity types + relationship types, validated on every edge
  * Deterministic construction from structured master data (CSV = Module 6 pipeline output)
  * Entity resolution: 'Volt Cell Limited' / 'VoltCell' -> one canonical node SUP-01
  * 'LLM-extracted' triples from text, validated against the ontology (a bad one is rejected)
  * Provenance on every edge + temporal validity (valid_from / valid_to)
  * Entity linking, bounded k-hop traversal, permission checks during traversal
  * Serialising paths as compact triples for the LLM, and the equivalent Cypher query
"""

import csv
import sys
from datetime import date

from rag_utils import (
    DATA_DIR, KB_DIR, VectorIndex, banner, generate_answer, get_embedder, load_documents, make_chunks,
)

G = DATA_DIR / "graph"
ROLE = sys.argv[sys.argv.index("--role") + 1] if "--role" in sys.argv else "support_agent"
QUESTION = "Which customers are affected by the recall from VoltCell?"

# ------------------------------------------------------------------ 1. ONTOLOGY (schema)
ONTOLOGY = {
    "SUPPLIES": ("Supplier", "Component"),
    "USED_IN": ("Component", "Product"),
    "PURCHASED": ("Customer", "Product"),
    "AFFECTS": ("Recall", "Component"),
}
SENSITIVE_EDGES = {"PURCHASED"}  # customer purchase history = personal data


class KnowledgeGraph:
    def __init__(self):
        self.nodes, self.edges, self.alias = {}, [], {}

    def add_node(self, nid, ntype, name, **props):
        self.nodes[nid] = {"id": nid, "type": ntype, "name": name, **props}
        self.alias[name.lower()] = nid

    def resolve(self, mention: str):
        """Entity resolution / linking: map any surface form to a canonical node ID."""
        return self.alias.get(mention.strip().lower())

    def add_edge(self, src, rel, dst, source, method="deterministic", confidence=1.0, valid_from=None, valid_to=None):
        s_type, d_type = self.nodes[src]["type"], self.nodes[dst]["type"]
        if ONTOLOGY.get(rel) != (s_type, d_type):  # ontology validation
            raise ValueError(f"ontology violation: ({s_type})-[{rel}]->({d_type}) is not allowed")
        self.edges.append(dict(src=src, rel=rel, dst=dst, source=source, method=method,
                               confidence=confidence, valid_from=valid_from, valid_to=valid_to))

    def out(self, nid, rel):
        return [e for e in self.edges if e["src"] == nid and e["rel"] == rel]

    def inc(self, nid, rel):
        return [e for e in self.edges if e["dst"] == nid and e["rel"] == rel]


def read(name):
    with open(G / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def d(s):
    return date.fromisoformat(s) if s else None


kg = KnowledgeGraph()

banner("STEP 1 - Deterministic construction from structured master data")
for r in read("suppliers.csv"):
    kg.add_node(r["supplier_id"], "Supplier", r["name"])
    for a in r["aliases"].split("|"):
        kg.alias[a.lower()] = r["supplier_id"]  # entity-resolution table
for r in read("components.csv"):
    kg.add_node(r["component_id"], "Component", r["name"])
    sup = kg.resolve(r["supplier_name"])
    print(f"  entity resolution: '{r['supplier_name']}' -> {sup} ({kg.nodes[sup]['name']})")
    kg.add_edge(sup, "SUPPLIES", r["component_id"], source="components.csv")
products = {r["product"] for r in read("product_components.csv")} | {r["product"] for r in read("orders.csv")}
for p in sorted(products):
    kg.add_node("PRD-" + p.replace(" ", "_"), "Product", p)
for r in read("product_components.csv"):
    kg.add_edge(r["component_id"], "USED_IN", kg.resolve(r["product"]), source=r["source"],
                valid_from=d(r["valid_from"]), valid_to=d(r["valid_to"]))
for r in read("orders.csv"):
    if not kg.resolve(r["customer_name"]):
        kg.add_node(r["customer_id"], "Customer", r["customer_name"])
    kg.add_edge(r["customer_id"], "PURCHASED", kg.resolve(r["product"]), source=r["order_id"],
                valid_from=d(r["order_date"]))
print(f"  graph: {len(kg.nodes)} nodes, {len(kg.edges)} edges")

banner("STEP 2 - 'LLM extraction' from unstructured text, validated against the ontology")
kg.add_node("RCL-2025-03", "Recall", "Battery recall 2025-03", window_from=date(2025, 3, 1), window_to=date(2025, 6, 30))
# In production an LLM reads recall_notice_2025.md and proposes these triples (structured output).
extracted = [
    ("RCL-2025-03", "AFFECTS", "VC-18650-B battery cell", 0.94),
    ("VoltCell Ltd", "SUPPLIES", "NovaBook Air 14", 0.41),  # hallucinated: Supplier->Product not allowed
]
for s, rel, o, conf in extracted:
    src = s if s in kg.nodes else kg.resolve(s)
    dst = kg.resolve(o)
    try:
        kg.add_edge(src, rel, dst, source="NOTICE-RECALL-2025-03", method="llm_extraction", confidence=conf)
        print(f"  ACCEPTED  ({s})-[{rel}]->({o})  conf={conf}")
    except ValueError as err:
        print(f"  REJECTED  ({s})-[{rel}]->({o})  conf={conf}  <- {err}")

banner(f"STEP 3 - GraphRAG retrieval   role={ROLE}\n  Q: {QUESTION}")
# 3a. Entity linking: find graph entities mentioned in the question
linked = [nid for alias, nid in kg.alias.items() if alias in QUESTION.lower()]
supplier = linked[0]
print(f"  entity linking: 'VoltCell' -> {supplier}")

# 3b. Bounded traversal (max 3 hops) with relationship-type, temporal and permission filters
paths, blocked = [], 0
recall = kg.nodes["RCL-2025-03"]
recalled = {e["dst"] for e in kg.out("RCL-2025-03", "AFFECTS")}
for e1 in kg.out(supplier, "SUPPLIES"):                                    # hop 1
    if e1["dst"] not in recalled:
        continue
    for e2 in kg.out(e1["dst"], "USED_IN"):                                # hop 2
        vt = e2["valid_to"]
        if vt and vt < recall["window_from"]:                              # expired edge
            print(f"  skip expired edge: {kg.nodes[e1['dst']]['name']} USED_IN "
                  f"{kg.nodes[e2['dst']]['name']} (valid_to {vt})")
            continue
        for e3 in kg.inc(e2["dst"], "PURCHASED"):                          # hop 3
            if e3["rel"] in SENSITIVE_EDGES and ROLE != "support_agent":   # permission during traversal
                blocked += 1
                continue
            if e3["valid_from"] < recall["window_from"]:                   # bought before bad batch
                continue
            paths.append((e1, e2, e3))

# 3c. Serialise as compact triples WITH provenance (not a raw graph dump)
n = lambda i: kg.nodes[i]["name"]
lines = []
for e1, e2, e3 in paths:
    lines.append(f"({n(e3['src'])}) -PURCHASED[{e3['source']}, {e3['valid_from']}]-> ({n(e3['dst'])}) "
                 f"<-USED_IN[{e2['source']}]- ({n(e2['src'])}) <-SUPPLIES- ({n(e1['src'])}); "
                 f"({n(e2['src'])}) is AFFECTED by recall NOTICE-RECALL-2025-03")
print("\n  Evidence paths sent to the LLM:")
for l in lines or ["  (none)"]:
    print("   ", l)
if blocked:
    print(f"\n  {blocked} PURCHASED edges hidden: role '{ROLE}' may not traverse customer personal data.")

graph_chunk = {"chunk_id": "GRAPH#1", "doc_id": "KG-PATHS", "section": "graph evidence",
               "text": "graph evidence\n" + "\n".join(lines), "meta": {"status": "active", "effective_date": "2025-09-20"}}
answer, engine = generate_answer(QUESTION, [(graph_chunk, 1.0)])
if engine.startswith("extractive"):
    # Graph results are already structured: without an LLM we can still format them directly.
    answer = (
        "Affected customers: " + "; ".join(
            f"{n(e3['src'])} ({n(e3['dst'])}, order {e3['source']})" for e1, e2, e3 in paths
        ) + " [KG-PATHS]"
        if paths else "I don't know based on the available documents."
    )
    engine = "deterministic formatting of graph paths (no LLM)"
print(f"\n  Graph-assisted answer ({engine}):\n  {answer}")
print("  Ground truth: Asha Rao, Meera Iyer, Sneha Patil (Rahul's watch uses the new cell; Arjun &")
print("  Fatima bought before the faulty March-June 2025 batch).")

banner("STEP 4 - Baseline: vector-only RAG on the same question")
docs = load_documents(KB_DIR)
chunks = make_chunks(docs)
index = VectorIndex(chunks, get_embedder([c["text"] for c in chunks]))
hits = index.search(QUESTION, k=3)
for c, s in hits:
    print(f"  {s:.3f} [{c['doc_id']}] {c['section']}")
ans, engine = generate_answer(QUESTION, hits)
print(f"\n  Vector-only answer ({engine}):\n  {ans}")
print("  -> The text says WHICH cell is recalled, but no chunk links cells -> products -> customers.")

banner("Equivalent Cypher (read-only, parameterised - what text-to-Cypher should produce)")
print("""  MATCH (s:Supplier {id:$supplier})-[:SUPPLIES]->(c:Component)<-[:AFFECTS]-(r:Recall {id:$recall}),
        (c)-[u:USED_IN]->(p:Product)<-[o:PURCHASED]-(cu:Customer)
  WHERE (u.valid_to IS NULL OR u.valid_to >= r.window_from) AND o.date >= r.window_from
  RETURN cu.name, p.name, o.order_id LIMIT 100""")
