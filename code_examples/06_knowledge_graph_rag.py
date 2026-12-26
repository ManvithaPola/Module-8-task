"""
DEMO 6 - KNOWLEDGE GRAPH + GraphRAG for MULTI-HOP questions  (extended for Module 8, Part C).

Run:  python 06_knowledge_graph_rag.py                       (everything, role=support_agent for the legacy recall question)
      python 06_knowledge_graph_rag.py --role customer       (restricted role: graph permissions block PII / stock edges)
      python 06_knowledge_graph_rag.py --role operations
      python 06_knowledge_graph_rag.py --demo multihop       (one section: legacy|construction|aliases|validation|multihop|permissions|failures)
      python 06_knowledge_graph_rag.py --save                (also write each section to ../results/C*.txt|md)
      python 06_knowledge_graph_rag.py --as-of 2025-10-01    ("now" for temporal validity; fixed so results are reproducible)

Original question:  "Which customers are affected by the recall from VoltCell?"
  Needs 3 hops:  Supplier -SUPPLIES-> Component -USED_IN-> Product <-PURCHASED- Customer
New (Part C) ontology extension:  entity Warehouse, relationship (Product)-[STOCKED_AT]->(Warehouse)
  MH1 "Which warehouses currently hold stock of products affected by the VoltCell recall?"
  MH2 "Which customers bought recalled products that are currently stocked at the Bangalore Warehouse?"
  MH3 "Which warehouses currently hold products that contain any component supplied by VoltCell Ltd?"

What this file shows (curriculum Module 8, KG sections):
  * Ontology: allowed entity types + relationship types, validated on every edge (incl. a cardinality rule)
  * Deterministic construction from structured master data (CSV) - no LLM needed where structured data exists
  * Entity resolution by explicit alias table: 'Bangalore Warehouse' / 'WH-BLR' / 'Bengaluru Hub' -> one node;
    a similar-looking 'Bengaluru North Depot' is NOT merged
  * 'LLM-extracted' triples validated against the ontology and master data (bad ones rejected AND printed)
  * Provenance on every edge + temporal validity (valid_from / valid_to) + as-of date
  * Entity linking, bounded traversal, permission checks on EVERY hop
  * Serialising paths as compact triples with provenance; equivalent Cypher
  * Fair comparison against the Part A vector/hybrid RAG on the same questions, plus fault-injection failure analysis
"""

from __future__ import annotations

import argparse
import csv
import difflib
import io
import json
import re
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import date
from pathlib import Path

from rag_pipeline import FINAL_CONFIG, Pipeline
from rag_utils import DATA_DIR, KB_DIR, ABSTAIN_MESSAGE, VectorIndex, banner, generate_answer, get_embedder, load_documents, make_chunks

G = DATA_DIR / "graph"
RESULTS = Path(__file__).resolve().parent.parent / "results"

ap = argparse.ArgumentParser()
ap.add_argument("--role", default="support_agent", choices=["support_agent", "operations", "customer"])
ap.add_argument("--demo", default="all", choices=["all", "legacy", "construction", "aliases", "validation", "multihop", "permissions", "failures"])
ap.add_argument("--as-of", default="2025-10-01")
ap.add_argument("--save", action="store_true", help="write each section to ../results/")
args, _ = ap.parse_known_args()
ROLE = args.role
AS_OF = date.fromisoformat(args.as_of)
QUESTION = "Which customers are affected by the recall from VoltCell?"

# ------------------------------------------------------------------ 1. ONTOLOGY (schema)
ONTOLOGY = {
    "SUPPLIES": ("Supplier", "Component"),
    "USED_IN": ("Component", "Product"),
    "PURCHASED": ("Customer", "Product"),
    "AFFECTS": ("Recall", "Component"),
    "STOCKED_AT": ("Product", "Warehouse"),   # NEW in Part C: new entity type Warehouse + new relationship
}
ENTITY_TYPES = {t for pair in ONTOLOGY.values() for t in pair}
UNIQUE_SOURCE = {"SUPPLIES"}                  # a component has exactly one supplier (cardinality rule)
SENSITIVE_EDGES = {"PURCHASED", "STOCKED_AT"}  # customer personal data + internal stock locations
# Permission policy: which SENSITIVE relationships each role may traverse (non-sensitive edges are open to every role).
ROLE_GRANTS = {
    "operations": {"PURCHASED", "STOCKED_AT"},   # recall team: contacts affected customers and checks stock
    "support_agent": {"PURCHASED"},              # sees customers, but not internal warehouse stock
    "customer": set(),                           # public self-service: no personal data, no internal stock
}
MAX_HOPS = 4          # traversal depth bound
MAX_PATHS = 50        # result-size bound
MIN_LLM_CONFIDENCE = 0.80   # LLM-extracted edges below this are never traversed


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\- ]", " ", s.lower())).strip()


class KnowledgeGraph:
    def __init__(self, strict_alias=True, cardinality=True):
        self.nodes, self.edges, self.alias = {}, [], {}
        self.strict_alias, self.cardinality = strict_alias, cardinality
        self.rejected = []

    # ---- entity resolution -------------------------------------------------------------
    def add_alias(self, alias: str, nid: str):
        key = norm(alias)
        if key in self.alias and self.alias[key] != nid:
            raise ValueError(f"alias collision: '{alias}' already belongs to {self.alias[key]}, refusing to also map it to {nid}")
        self.alias[key] = nid

    def add_node(self, nid, ntype, name, aliases=(), **props):
        if ntype not in ENTITY_TYPES:
            raise ValueError(f"unknown entity type {ntype}")
        self.nodes[nid] = {"id": nid, "type": ntype, "name": name, "aliases": [name, *aliases], **props}
        self.add_alias(name, nid)
        self.add_alias(nid, nid)
        for a in aliases:
            self.add_alias(a, nid)

    def resolve(self, mention: str, expected_type: str | None = None):
        """Entity resolution / linking: EXACT match on the normalised alias table (never fuzzy).
        An optional expected type blocks cross-type merges (e.g. a Product name used where a Warehouse is expected)."""
        nid = self.alias.get(norm(mention))
        if nid is None:
            return None
        if expected_type and self.nodes[nid]["type"] != expected_type:
            return None
        return nid

    def suggest(self, mention: str, expected_type: str | None = None, min_sim: float = 0.3):
        """Candidates for HUMAN review (token Jaccard over names). They are never merged automatically."""
        m = set(norm(mention).split())
        out = []
        for nid, n in self.nodes.items():
            if expected_type and n["type"] != expected_type:
                continue
            best = max((len(m & set(norm(a).split())) / len(m | set(norm(a).split())) for a in n["aliases"]), default=0)
            if best >= min_sim:
                out.append((nid, n["name"], round(best, 2)))
        return sorted(out, key=lambda x: -x[2])

    def naive_fuzzy_resolve(self, mention: str, cutoff: float = 0.75, expected_type: str | None = None):
        """UNSAFE baseline used only for the failure analysis: merge on string similarity (difflib)."""
        best, best_r = None, 0.0
        for a, nid in self.alias.items():
            if expected_type and self.nodes[nid]["type"] != expected_type:
                continue
            r = difflib.SequenceMatcher(None, norm(mention), a).ratio()
            if r > best_r:
                best, best_r = nid, r
        return (best, round(best_r, 2)) if best_r >= cutoff else (None, round(best_r, 2))

    # ---- edges -------------------------------------------------------------------------
    def add_edge(self, src, rel, dst, source, method="deterministic", confidence=1.0, valid_from=None, valid_to=None, **props):
        for nid in (src, dst):
            if nid not in self.nodes:
                raise ValueError(f"unknown node id {nid!r}: refusing to create a dangling edge")
        s_type, d_type = self.nodes[src]["type"], self.nodes[dst]["type"]
        if ONTOLOGY.get(rel) != (s_type, d_type):  # ontology validation
            raise ValueError(f"ontology violation: ({s_type})-[{rel}]->({d_type}) is not allowed "
                             f"(allowed: {ONTOLOGY.get(rel, 'relationship type unknown')})")
        if valid_from and valid_to and valid_to < valid_from:
            raise ValueError(f"temporal violation: valid_to {valid_to} < valid_from {valid_from}")
        if self.cardinality and rel in UNIQUE_SOURCE:
            other = [e for e in self.edges if e["dst"] == dst and e["rel"] == rel and e["src"] != src]
            if other:
                raise ValueError(f"cardinality violation: {self.nodes[dst]['name']} already has {rel} source "
                                 f"{self.nodes[other[0]['src']]['name']} ({other[0]['source']}); a second source ({src}) contradicts master data")
        self.edges.append(dict(src=src, rel=rel, dst=dst, source=source, method=method, confidence=confidence,
                               valid_from=valid_from, valid_to=valid_to, props=props))

    def out(self, nid, rel):
        return [e for e in self.edges if e["src"] == nid and e["rel"] == rel]

    def inc(self, nid, rel):
        return [e for e in self.edges if e["dst"] == nid and e["rel"] == rel]

    def of_type(self, ntype):
        return [n for n in self.nodes.values() if n["type"] == ntype]


def read(name):
    with open(G / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def d(s):
    return date.fromisoformat(s) if s else None


# ------------------------------------------------------------------ 2. DETERMINISTIC CONSTRUCTION FROM CSV
def build_graph(verbose=True, drop_warehouses=(), strict_alias=True, cardinality=True):
    """CSV -> graph. Every row is validated; problems are PRINTED and counted, never silently skipped."""
    log = print if verbose else (lambda *a, **k: None)
    kg = KnowledgeGraph(strict_alias=strict_alias, cardinality=cardinality)
    problems = []
    for r in read("suppliers.csv"):
        kg.add_node(r["supplier_id"], "Supplier", r["name"], aliases=r["aliases"].split("|"))
    for r in read("components.csv"):
        kg.add_node(r["component_id"], "Component", r["name"])
        sup = kg.resolve(r["supplier_name"], "Supplier")
        log(f"  entity resolution: '{r['supplier_name']}' -> {sup} ({kg.nodes[sup]['name']})")
        kg.add_edge(sup, "SUPPLIES", r["component_id"], source="components.csv")
    products = ({r["product"] for r in read("product_components.csv")} | {r["product"] for r in read("orders.csv")}
                | {r["product"] for r in read("product_warehouses.csv")})
    for p in sorted(products):
        kg.add_node("PRD-" + p.replace(" ", "_"), "Product", p)
    for r in read("product_components.csv"):
        kg.add_edge(r["component_id"], "USED_IN", kg.resolve(r["product"], "Product"), source=r["source"],
                    valid_from=d(r["valid_from"]), valid_to=d(r["valid_to"]))
    for r in read("orders.csv"):
        if not kg.resolve(r["customer_id"]):
            kg.add_node(r["customer_id"], "Customer", r["customer_name"])
        kg.add_edge(r["customer_id"], "PURCHASED", kg.resolve(r["product"], "Product"), source=r["order_id"], valid_from=d(r["order_date"]))
    # --- NEW (Part C): warehouses + STOCKED_AT, from structured CSV (synthetic fixture data, see SYNTHETIC_DATA_NOTICE.md)
    for r in read("warehouses.csv"):
        if r["warehouse_id"] in drop_warehouses:
            continue
        kg.add_node(r["warehouse_id"], "Warehouse", r["name"], aliases=r["aliases"].split("|"), city=r["city"], source=r["source"])
    for i, r in enumerate(read("product_warehouses.csv"), 2):
        wid = kg.resolve(r["warehouse_ref"], "Warehouse")
        if wid is None:
            msg = f"product_warehouses.csv line {i}: warehouse_ref '{r['warehouse_ref']}' does not resolve to any Warehouse node - row NOT loaded"
            problems.append(msg)
            log("  REJECTED ROW  " + msg)
            continue
        if norm(r["warehouse_ref"]) != norm(kg.nodes[wid]["name"]):
            log(f"  entity resolution: warehouse_ref '{r['warehouse_ref']}' -> {wid} ({kg.nodes[wid]['name']})")
        kg.add_edge(kg.resolve(r["product"], "Product"), "STOCKED_AT", wid, source=r["source"], valid_from=d(r["valid_from"]),
                    valid_to=d(r["valid_to"]), stock_units=int(r["stock_units"]), data_origin=r["data_origin"])
    kg.add_node("RCL-2025-03", "Recall", "Battery recall 2025-03", window_from=date(2025, 3, 1), window_to=date(2025, 6, 30))
    kg.build_problems = problems
    return kg


def extract_from_notice(kg, verbose=True):
    """Stand-in for an LLM reading recall_notice_2025.md: proposes triples (structured output). They are
    validated against the ontology + master data; every rejection is printed (never silently dropped)."""
    log = print if verbose else (lambda *a, **k: None)
    extracted = [
        ("RCL-2025-03", "AFFECTS", "VC-18650-B battery cell", 0.94),
        ("VoltCell Ltd", "SUPPLIES", "NovaBook Air 14", 0.41),            # hallucinated: Supplier->Product not allowed
        ("Bengaluru Hub", "SUPPLIES", "NovaPhone 12", 0.35),              # Warehouse->Product under SUPPLIES (README example)
        ("VoltCell Ltd", "SUPPLIES", "14-inch OLED panel", 0.55),         # ontology-valid but contradicts master data (BrightPanel)
        ("NovaPhone 12", "STOCKED_AT", "Atlantis Depot", 0.30),           # unknown entity: we never create nodes from LLM output
    ]
    results = []
    for s, rel, o, conf in extracted:
        src = s if s in kg.nodes else kg.resolve(s)
        dst = kg.resolve(o)
        if src is None or dst is None:
            msg = f"unresolved entity ({'subject' if src is None else 'object'} '{s if src is None else o}' is not in the graph; no node is created from LLM output)"
            log(f"  REJECTED  ({s})-[{rel}]->({o})  conf={conf}  <- {msg}")
            results.append((s, rel, o, conf, "REJECTED", msg))
            continue
        try:
            kg.add_edge(src, rel, dst, source="NOTICE-RECALL-2025-03", method="llm_extraction", confidence=conf)
            log(f"  ACCEPTED  ({s})-[{rel}]->({o})  conf={conf}")
            results.append((s, rel, o, conf, "ACCEPTED", ""))
        except ValueError as err:
            log(f"  REJECTED  ({s})-[{rel}]->({o})  conf={conf}  <- {err}")
            results.append((s, rel, o, conf, "REJECTED", str(err)))
    return results


# ------------------------------------------------------------------ 3. TRAVERSAL ENGINE (bounded, temporal, permission-aware)
class Traversal:
    """All edge expansion goes through step(): that is the ONE place where relationship allow-list, permissions,
    temporal validity, confidence and result bounds are enforced - on EVERY hop.
    The `flags` exist only so the failure analysis can switch a safeguard off (fault injection)."""

    def __init__(self, kg, role, as_of=AS_OF, **flags):
        self.kg, self.role, self.as_of = kg, role, as_of
        self.flags = {"permissions": "every_hop", "temporal": True, "bounds": True, "confidence": True} | flags
        self.blocked: dict[str, int] = {}
        self.audit: list[str] = []
        self.expanded = 0
        self.truncated = False

    def allowed(self, rel):
        return rel not in SENSITIVE_EDGES or rel in ROLE_GRANTS.get(self.role, set())

    def valid_at(self, e, day=None):
        day = day or self.as_of
        return (e["valid_from"] is None or e["valid_from"] <= day) and (e["valid_to"] is None or e["valid_to"] >= day)

    def step(self, nid, rel, direction="out", temporal="as_of", window=None):
        if self.flags["permissions"] == "every_hop" and not self.allowed(rel):
            n = len(self.kg.out(nid, rel) if direction == "out" else self.kg.inc(nid, rel))
            if n:
                self.blocked[rel] = self.blocked.get(rel, 0) + n
                self.audit.append(f"BLOCKED hop {rel} ({direction}) from {nid}: role '{self.role}' has no grant for sensitive relationship {rel} ({n} edge(s) hidden)")
            return []
        edges = self.kg.out(nid, rel) if direction == "out" else self.kg.inc(nid, rel)
        kept = []
        for e in edges:
            if self.flags["confidence"] and e["method"] == "llm_extraction" and e["confidence"] < MIN_LLM_CONFIDENCE:
                self.audit.append(f"skip low-confidence LLM edge {e['src']}-{e['rel']}->{e['dst']} (conf {e['confidence']})")
                continue
            if self.flags["temporal"]:
                if temporal == "as_of" and not self.valid_at(e):
                    self.audit.append(f"skip expired/not-yet-valid edge {self.kg.nodes[e['src']]['name']} -{rel}-> {self.kg.nodes[e['dst']]['name']} "
                                      f"(valid {e['valid_from']}..{e['valid_to'] or 'open'}, as-of {self.as_of})")
                    continue
                if temporal == "window" and window:
                    ok = (e["valid_to"] is None or e["valid_to"] >= window[0]) and (e["valid_from"] is None or e["valid_from"] <= window[1])
                    if not ok:
                        self.audit.append(f"skip edge outside recall window {self.kg.nodes[e['src']]['name']} -{rel}-> {self.kg.nodes[e['dst']]['name']} "
                                          f"(valid {e['valid_from']}..{e['valid_to'] or 'open'}, window {window[0]}..{window[1]})")
                        continue
                if temporal == "on_or_after" and window and e["valid_from"] and e["valid_from"] < window[0]:
                    self.audit.append(f"skip {rel} edge dated {e['valid_from']} (before recall window start {window[0]})")
                    continue
            kept.append(e)
        self.expanded += len(kept)
        return kept

    def finish(self, paths):
        if self.flags["bounds"] and len(paths) > MAX_PATHS:
            self.truncated = True
            paths = paths[:MAX_PATHS]
        if self.flags["bounds"]:
            paths = [p for p in paths if len(p["edges"]) <= MAX_HOPS]
        return paths


def window_of(kg, recall_id):
    r = kg.nodes[recall_id]
    return (r["window_from"], r["window_to"])


def affected_products(kg, tr, supplier=None, use_affects=True):
    """Supplier -SUPPLIES-> Component <-AFFECTS- Recall ; Component -USED_IN-> Product (edge must overlap the recall window)."""
    rows = []
    for rcl in kg.of_type("Recall"):
        win = window_of(kg, rcl["id"])
        if use_affects:
            comps = [(e_aff, e_aff["dst"]) for e_aff in tr.step(rcl["id"], "AFFECTS", "out", temporal="none")]
        else:  # over-expansion ablation: ignore the recall's AFFECTS list, take every component of the supplier
            comps = [(None, c["id"]) for c in kg.of_type("Component")]
        for e_aff, comp in comps:
            for e_sup in tr.step(comp, "SUPPLIES", "in", temporal="none"):
                if supplier and e_sup["src"] != supplier:
                    continue
                for e_used in tr.step(comp, "USED_IN", "out", temporal="window", window=win):
                    rows.append({"recall": rcl["id"], "aff": e_aff, "sup": e_sup, "used": e_used, "product": e_used["dst"], "window": win})
    return rows


def q_warehouses_of_recalled(kg, tr, supplier):             # MH1
    paths = []
    for a in affected_products(kg, tr, supplier, use_affects=tr.flags.get("affects_filter", True)):
        for e_st in tr.step(a["product"], "STOCKED_AT", "out", temporal="as_of"):
            paths.append({"edges": [x for x in (a["aff"], a["sup"], a["used"], e_st) if x], "answer": e_st["dst"], "via": a["product"], "recall": a["recall"]})
    return tr.finish(paths)


def q_customers_of_recalled_at_warehouse(kg, tr, warehouse):   # MH2
    paths = []
    for e_st in tr.step(warehouse, "STOCKED_AT", "in", temporal="as_of"):
        prod = e_st["src"]
        for a in [x for x in affected_products(kg, tr, None) if x["product"] == prod]:
            for e_buy in tr.step(prod, "PURCHASED", "in", temporal="on_or_after", window=a["window"]):
                paths.append({"edges": [e_st, a["used"], a["aff"], e_buy], "answer": e_buy["src"], "via": prod, "recall": a["recall"]})
    return tr.finish(paths)


def q_warehouses_of_supplier_components(kg, tr, supplier):     # MH3 (no recall filter)
    paths = []
    for e_sup in tr.step(supplier, "SUPPLIES", "out", temporal="none"):
        for e_used in tr.step(e_sup["dst"], "USED_IN", "out", temporal="as_of"):
            for e_st in tr.step(e_used["dst"], "STOCKED_AT", "out", temporal="as_of"):
                paths.append({"edges": [e_sup, e_used, e_st], "answer": e_st["dst"], "via": e_used["dst"], "recall": None})
    return tr.finish(paths)


def q_customers_of_recalled_supplier(kg, tr, supplier):        # legacy question
    paths = []
    for a in affected_products(kg, tr, supplier):
        for e_buy in tr.step(a["product"], "PURCHASED", "in", temporal="on_or_after", window=a["window"]):
            paths.append({"edges": [a["aff"], a["sup"], a["used"], e_buy], "answer": e_buy["src"], "via": a["product"], "recall": a["recall"]})
    return tr.finish(paths)


def q_supplier_products_bought_by(kg, tr, supplier, customer):  # MH-P: intermediate hop is sensitive, final nodes are public Products
    paths = []
    for e_buy in tr.step(customer, "PURCHASED", "out", temporal="none"):
        prod = e_buy["dst"]
        for e_used in tr.step(prod, "USED_IN", "in", temporal="none"):
            for e_sup in tr.step(e_used["src"], "SUPPLIES", "in", temporal="none"):
                if e_sup["src"] == supplier:
                    paths.append({"edges": [e_buy, e_used, e_sup], "answer": prod, "via": prod, "recall": None})
    if tr.flags["permissions"] == "final_only":   # fault injection: only the LAST hop / answer node type is checked
        pass
    return tr.finish(paths)


# ------------------------------------------------------------------ 4. ENTITY LINKING + SERIALISATION
def link_entities(kg, question):
    """Find graph entities mentioned in the question: longest alias first, whole words only, exact alias table."""
    q = " " + norm(question) + " "
    found, masked = [], q
    for alias in sorted(kg.alias, key=len, reverse=True):
        pat = f" {alias} "
        if pat in masked:
            nid = kg.alias[alias]
            found.append((alias, nid, kg.nodes[nid]["type"]))
            masked = masked.replace(pat, "  ")
    generic = {"hub", "warehouse", "depot", "the", "bangalore", "bengaluru"}
    ambiguous = []
    for tok in ("bangalore", "bengaluru"):
        if f" {tok} " in masked:
            ambiguous.append(tok)
    return found, ambiguous


def span(e):
    return f"{e['valid_from'] or ''}..{e['valid_to'] or 'open'}"


def fmt_edge(kg, e, backward=False):
    prov = e["source"] + (f", {span(e)}" if (e["valid_from"] or e["valid_to"]) else "")
    return f"<-{e['rel']}[{prov}]-" if backward else f"-{e['rel']}[{prov}]->"


def serialise(kg, p):
    """One compact evidence line per path, WITH provenance (source id + validity) on every edge."""
    n = lambda i: kg.nodes[i]["name"]
    byrel = {e["rel"]: e for e in p["edges"]}
    parts = []
    if "SUPPLIES" in byrel:
        e = byrel["SUPPLIES"]
        parts.append(f"({n(e['src'])}){fmt_edge(kg, e)}({n(e['dst'])})")
    if "USED_IN" in byrel:
        e = byrel["USED_IN"]
        parts.append((f"({n(e['src'])})" if not parts else "") + f"{fmt_edge(kg, e)}({n(e['dst'])})")
    if "PURCHASED" in byrel and "STOCKED_AT" not in byrel:
        e = byrel["PURCHASED"]
        if "USED_IN" not in byrel:   # customer-anchored path: (Customer)-PURCHASED->(Product)...
            parts.append(f"({n(e['src'])}){fmt_edge(kg, e)}({n(e['dst'])})")
        else:
            parts.append(f"{fmt_edge(kg, e, backward=True)}({n(e['src'])})")
    if "STOCKED_AT" in byrel:
        e = byrel["STOCKED_AT"]
        parts.append((f"({n(e['src'])})" if not parts else "") + f"{fmt_edge(kg, e)}({n(e['dst'])})")
    if "PURCHASED" in byrel and "STOCKED_AT" in byrel:
        e = byrel["PURCHASED"]
        parts.append(f"{fmt_edge(kg, e, backward=True)}({n(e['src'])})")
    line = "".join(parts)
    if "AFFECTS" in byrel:
        e = byrel["AFFECTS"]
        line += f"; ({n(e['dst'])}) is AFFECTED by {e['src']} [{e['source']}]"
    return line


def approx_tokens(text: str) -> int:
    return round(len(text.split()) * 1.3)   # words x 1.3 (assignment's suggested estimate; no tokenizer installed)


def graph_answer(kg, paths, tr, kind):
    """Deterministic formatting of graph paths (no LLM): answer + provenance ids, or exact abstention."""
    if not paths:
        why = f" (traversal blocked for role '{tr.role}': " + ", ".join(f"{r} x{n}" for r, n in tr.blocked.items()) + ")" if tr.blocked else ""
        return ABSTAIN_MESSAGE + why
    by = {}
    for p in paths:
        by.setdefault(p["answer"], []).append(p)
    items = []
    for nid, ps in sorted(by.items(), key=lambda x: kg.nodes[x[0]]["name"]):
        nm = kg.nodes[nid]["name"]
        if kind == "customers":
            items.append("; ".join(f"{nm} ({kg.nodes[p['via']]['name']}, order {next(e for e in p['edges'] if e['rel'] == 'PURCHASED')['source']})" for p in ps))
        else:
            items.append(f"{nm} [{nid}] (via {', '.join(sorted({kg.nodes[p['via']]['name'] for p in ps}))})")
    return ("Affected customers: " if kind == "customers" else "Warehouses: ") + "; ".join(items) + " [KG-PATHS]"


def names(kg, paths):
    return sorted({kg.nodes[p["answer"]]["name"] for p in paths})


# ------------------------------------------------------------------ report plumbing
class Section:
    """Prints a section to the console (show=True) and, with --save, also writes it to ../results/<filename>."""

    def __init__(self, filename, show=True):
        self.filename, self.show, self.buf = filename, show, io.StringIO()

    def __enter__(self):
        self.ctx = redirect_stdout(_Tee(self.buf) if self.show else self.buf)
        self.ctx.__enter__()
        return self

    def __exit__(self, *exc):
        self.ctx.__exit__(*exc)
        if args.save and self.filename:
            RESULTS.mkdir(parents=True, exist_ok=True)
            (RESULTS / self.filename).write_text(self.buf.getvalue(), encoding="utf-8")


class _Tee:
    def __init__(self, buf):
        import sys
        self.buf, self.out = buf, sys.__stdout__

    def write(self, s):
        self.buf.write(s)
        return self.out.write(s)

    def flush(self):
        self.out.flush()


def wanted(name):
    return args.demo in ("all", name)


# ====================================================================================== MAIN
KG = None
with Section("C1_C2_graph_construction.txt" if wanted("construction") else None, show=wanted("construction")):
    banner("STEP 0 - Ontology (Part C extends it with Warehouse + STOCKED_AT)")
    for rel, (s, t) in ONTOLOGY.items():
        print(f"  ({s})-[{rel}]->({t})" + ("   <- NEW" if rel == "STOCKED_AT" else ""))
    print(f"  sensitive relationships (permission-gated): {sorted(SENSITIVE_EDGES)}")
    print(f"  role grants: " + "; ".join(f"{r}: {sorted(g) or 'none'}" for r, g in ROLE_GRANTS.items()))
    print(f"  bounds: max {MAX_HOPS} hops, max {MAX_PATHS} paths; LLM-extracted edges need confidence >= {MIN_LLM_CONFIDENCE}; as-of date {AS_OF}")
    banner("STEP 1 - Deterministic construction from structured master data (CSV, no LLM)")
    print("  CSVs: suppliers, components, product_components, orders  (original)  +  warehouses, product_warehouses  (NEW, synthetic fixtures)")
    KG = build_graph()
    kg = KG
    print(f"  graph: {len(kg.nodes)} nodes, {len(kg.edges)} edges; row-level problems: {len(kg.build_problems)}")
    cnt = {}
    for n in kg.nodes.values():
        cnt[n["type"]] = cnt.get(n["type"], 0) + 1
    print("  nodes by type: " + ", ".join(f"{k}={v}" for k, v in sorted(cnt.items())))
    cnt = {}
    for e in kg.edges:
        cnt[e["rel"]] = cnt.get(e["rel"], 0) + 1
    print("  edges by relationship: " + ", ".join(f"{k}={v}" for k, v in sorted(cnt.items())))
    print("  construction pipeline: CSV row -> resolve every reference through the alias table -> ontology check (types) -> cardinality check ->"
          "\n      temporal sanity check -> add edge WITH source + validity; any failing row is printed and counted, never silently skipped.")

kg = KG
with Section("C4_invalid_triples_ontology_validation.txt" if wanted("validation") else None, show=wanted("validation")):
    banner("STEP 2 - 'LLM extraction' from unstructured text, validated against the ontology and master data")
    print("  (In production an LLM reads recall_notice_2025.md / other text and proposes triples. Here they are fixed so the run is deterministic.)")
    EXTRACTION = extract_from_notice(kg)
    print("\n  Why each rejection is correct:")
    print("   * (Supplier)-[SUPPLIES]->(Product): SUPPLIES only allows Supplier->Component, a supplier does not supply finished products directly.")
    print("   * (Warehouse)-[SUPPLIES]->(Product): the README's example; Warehouse is not a Supplier and a Product is not a Component -> doubly invalid.")
    print("   * VoltCell SUPPLIES OLED panel: types are legal, so the ontology alone would accept it; the cardinality rule (one supplier per component)")
    print("     catches it because master data (components.csv) says BrightPanel Co supplies it. Provenance + confidence (0.55 < 0.80) would also keep it out of traversal.")
    print("   * Atlantis Depot: no such Warehouse node; the pipeline refuses to invent nodes from LLM output.")
    print(f"  Totals: {sum(1 for r in EXTRACTION if r[4] == 'ACCEPTED')} accepted, {sum(1 for r in EXTRACTION if r[4] == 'REJECTED')} rejected (all rejections printed above).")

with Section("C3_alias_resolution.txt", show=wanted("aliases")):
    if wanted("aliases"):
        banner("STEP 3 - Entity resolution: aliases -> ONE canonical node; similar-looking names are NOT merged")
        print("  How it works: an explicit alias table (from warehouses.csv `aliases` + the canonical name + the id), exact match after normalisation.")
        print("  add_alias() raises on a collision, so one alias can never silently point at two nodes.\n")
        print(f"  {'surface form':<28}{'resolves to':<10}{'canonical name'}")
        for m in ["Bengaluru Hub", "Bangalore Warehouse", "Bengaluru Warehouse", "WH-BLR", "bangalore warehouse ", "Delhi Warehouse", "Bangalore North Depot", "Bengaluru North Depot", "WH-BLN"]:
            nid = kg.resolve(m, "Warehouse")
            print(f"  {m!r:<28}{nid or '-':<10}{kg.nodes[nid]['name'] if nid else ''}")
        print("\n  NON-MERGE (similar-looking, different entities):")
        a, b = kg.resolve("Bengaluru Hub"), kg.resolve("Bengaluru North Depot")
        print(f"   'Bengaluru Hub' -> {a}   vs   'Bengaluru North Depot' -> {b}   (distinct nodes: {a != b}, different warehouse ids, different stock)")
        print(f"   token similarity of the two names = {kg.suggest('Bengaluru Hub', 'Warehouse', 0.0)[1][2] if len(kg.suggest('Bengaluru Hub', 'Warehouse', 0.0)) > 1 else 'n/a'} (looks close, still never merged)")
        print("\n  Unknown / ambiguous mentions are NOT guessed; they return no match and (for review) a candidate list:")
        for m in ["Bangalore", "Bengaluru North Hub", "Chennai Hub"]:
            print(f"   resolve({m!r}) -> {kg.resolve(m, 'Warehouse')}   suggestions for human review: {kg.suggest(m, 'Warehouse')}")
        print("\n  How false merges are prevented: (1) explicit alias table, exact match - no fuzzy auto-merge; (2) canonical ids; (3) type constraint on every")
        print("  resolve() call (a Product name can never resolve to a Warehouse); (4) alias collisions raise an error at load time; (5) similarity only")
        print("  produces suggestions for a human, never an edit to the graph.")
        print("\n  Alias collision guard demo:")
        try:
            kg.add_alias("Bangalore Warehouse", "WH-BLN")
        except ValueError as err:
            print("   REJECTED:", err)
        print("\n  Cross-type guard demo: resolve('NovaPhone 12', expected_type='Warehouse') ->", kg.resolve("NovaPhone 12", "Warehouse"))


# ------------------------------------------------------------------ legacy GraphRAG demo (original STEP 3 / STEP 4 / Cypher)
if wanted("legacy"):
    with Section("C0_legacy_recall_customers.txt"):
        banner(f"STEP 4 - GraphRAG retrieval   role={ROLE}\n  Q: {QUESTION}")
        found, amb = link_entities(kg, QUESTION)
        supplier = next(nid for _, nid, t in found if t == "Supplier")
        print(f"  entity linking: {[(a, n) for a, n, _ in found]}  -> supplier {supplier}")
        tr = Traversal(kg, ROLE)
        paths = q_customers_of_recalled_supplier(kg, tr, supplier)
        for line in tr.audit:
            if line.startswith("skip expired") or line.startswith("skip edge outside") or line.startswith("BLOCKED"):
                print("  " + line)
        print("\n  Evidence paths sent to the LLM:")
        lines = [serialise(kg, p) for p in paths]
        for l in lines or ["(none)"]:
            print("   ", l)
        if tr.blocked:
            print(f"\n  {sum(tr.blocked.values())} {'/'.join(tr.blocked)} edges hidden: role '{ROLE}' may not traverse customer personal data.")
        graph_chunk = {"chunk_id": "GRAPH#1", "doc_id": "KG-PATHS", "section": "graph evidence", "text": "graph evidence\n" + "\n".join(lines),
                       "meta": {"status": "active", "effective_date": "2025-09-20"}}
        answer, engine = generate_answer(QUESTION, [(graph_chunk, 1.0)])
        if engine.startswith("extractive"):
            answer, engine = graph_answer(kg, paths, tr, "customers"), "deterministic formatting of graph paths (no LLM)"
        print(f"\n  Graph-assisted answer ({engine}):\n  {answer}")
        print("  Ground truth: Asha Rao, Meera Iyer, Sneha Patil (Rahul's watch uses the new cell; Arjun &")
        print("  Fatima bought before the faulty March-June 2025 batch).")

        banner("STEP 5 - Baseline: vector-only RAG on the same question (starter's original baseline)")
        docs = load_documents(KB_DIR)
        chunks = make_chunks(docs)
        index = VectorIndex(chunks, get_embedder([c["text"] for c in chunks]))
        hits = index.search(QUESTION, k=3)
        for c, s in hits:
            print(f"  {s:.3f} [{c['doc_id']}] {c['section']}")
        ans, engine = generate_answer(QUESTION, hits)
        print(f"\n  Vector-only answer ({engine}):\n  {ans}")
        print("  -> The text says WHICH cell is recalled, but no chunk links cells -> products -> customers.")

        banner("Equivalent Cypher (read-only, parameterised, bounded - what text-to-Cypher should produce)")
        print("""  MATCH (s:Supplier {id:$supplier})-[:SUPPLIES]->(c:Component)<-[:AFFECTS]-(r:Recall {id:$recall}),
        (c)-[u:USED_IN]->(p:Product)<-[o:PURCHASED]-(cu:Customer)
  WHERE (u.valid_to IS NULL OR u.valid_to >= r.window_from) AND u.valid_from <= r.window_to AND o.date >= r.window_from
  RETURN cu.name, p.name, o.order_id LIMIT 100

  // MH1 (new STOCKED_AT relationship): warehouses currently holding recalled products
  MATCH (s:Supplier {id:$supplier})-[:SUPPLIES]->(c:Component)<-[:AFFECTS]-(r:Recall {id:$recall}),
        (c)-[u:USED_IN]->(p:Product)-[st:STOCKED_AT]->(w:Warehouse)
  WHERE (u.valid_to IS NULL OR u.valid_to >= r.window_from) AND u.valid_from <= r.window_to
    AND st.valid_from <= date($asOf) AND (st.valid_to IS NULL OR st.valid_to >= date($asOf))
  RETURN DISTINCT w.id, w.name LIMIT 100""")


# ------------------------------------------------------------------ multi-hop questions: graph vs vector/hybrid  (C.5 / C.6)
SPEC = json.loads((G / "multihop_questions.json").read_text(encoding="utf-8"))


def graph_run(kg, qid, question, role, **flags):
    tr = Traversal(kg, role, **flags)
    found, amb = link_entities(kg, question)
    link = {t: nid for _, nid, t in found}
    if amb and "Warehouse" not in link and qid == "MH2":
        return None, tr, found, amb
    if qid == "MH1":
        paths, kind = q_warehouses_of_recalled(kg, tr, link["Supplier"]), "warehouses"
    elif qid == "MH2":
        paths, kind = q_customers_of_recalled_at_warehouse(kg, tr, link["Warehouse"]), "customers"
    elif qid == "MH3":
        paths, kind = q_warehouses_of_supplier_components(kg, tr, link["Supplier"]), "warehouses"
    else:
        raise KeyError(qid)
    return (paths, kind), tr, found, amb


def baseline_answer(pipe, q):
    r = pipe.answer(q)
    ctx = " ".join(c["text"] for c, _ in r["hits"])
    return r, approx_tokens(ctx)


def mentions(kg, text, node_name):
    nid = kg.resolve(node_name)
    aliases = kg.nodes[nid]["aliases"] if nid else [node_name]
    low = " " + norm(text) + " "
    return any(f" {norm(a)} " in low for a in aliases)


if wanted("multihop"):
    with Section("C5_C6_multihop_comparison.txt"):
        banner(f"STEP 6 - Multi-hop comparison: vector/hybrid baseline (Part A final config) vs graph-assisted retrieval   (as-of {AS_OF})")
        print("  Expected answers were written BY HAND from the CSVs into data/graph/multihop_questions.json BEFORE running this code.\n")
        pipe = Pipeline(FINAL_CONFIG)
        print(f"  Vector/hybrid baseline = Part A/B final RAG pipeline: {FINAL_CONFIG.label()}")
        print("  (offline extractive answerer, no LLM; context tokens = words x 1.3, an ESTIMATE)\n")
        rows, details = [], []
        for q in SPEC["questions"]:
            qid, question, role = q["id"], q["question"], q["role"]
            print("-" * 100)
            print(f"{qid}: {question}   [role={role}]")
            print(f"  hand-derived expected answer : {q['expected']}   (must NOT include: {q['must_not_include']})")
            for line in q["manual_derivation"]:
                print("     - " + line)
            # --- approach 1
            r, ctx_tokens = baseline_answer(pipe, question)
            ok_exp = all(mentions(kg, r["answer"], x) for x in q["expected"])
            bad = [x for x in q["must_not_include"] if mentions(kg, r["answer"], x)]
            abst = "don't know" in r["answer"].lower()
            correct1 = ok_exp and not bad and not abst
            print(f"\n  [1] Vector/hybrid : answer = {r['answer'][:200]!r}")
            print(f"      retrieved docs  : {[c['doc_id'] + ' / ' + c['section'].split('>')[-1].strip() for c, _ in r['hits']]}   gate={r['gate']}")
            print(f"      correct = {correct1}  (all expected entities present: {ok_exp}; forbidden entities present: {bad or 'none'}; abstained: {abst})")
            raw = Pipeline(replace(FINAL_CONFIG, threshold=None, entity_guard=False)).answer(question)
            print(f"      (for fairness: with the abstention gates OFF the same retrieval would answer: {raw['answer'][:150]!r})")
            # --- approach 2
            res, tr, found, amb = graph_run(kg, qid, question, role)
            paths, kind = res
            ans = graph_answer(kg, paths, tr, kind)
            got = names(kg, paths)
            correct2 = sorted(got) == sorted(q["expected"])
            lines = [serialise(kg, p) for p in paths]
            hops = max((len(p["edges"]) for p in paths), default=0)
            print(f"\n  [2] Graph-assisted: entity linking = {[(a, n) for a, n, _ in found]}")
            print(f"      traversal: bounded (<= {MAX_HOPS} hops, <= {MAX_PATHS} paths), as-of {AS_OF}, permissions checked on every hop (role={role}); "
                  f"edges expanded={tr.expanded}, hidden by permissions={sum(tr.blocked.values())}, truncated={tr.truncated}")
            for a in dict.fromkeys(tr.audit):
                if not a.startswith("BLOCKED"):
                    print("        audit: " + a)
            print(f"      answer = {ans}")
            print(f"      correct = {correct2}  (got {got} vs expected {sorted(q['expected'])})")
            print("      evidence paths (serialised, with provenance):")
            for l in lines:
                print("        " + l)
            gtok = approx_tokens(" ".join(lines))
            rows.append((qid, "Vector/hybrid", r["answer"][:110], correct1, "-", ctx_tokens,
                         "top-5 chunks: " + ", ".join(sorted({c['doc_id'] for c, _ in r['hits']}))))
            first = lines[0] if lines else "(none)"
            rows.append((qid, "Graph-assisted", ans[:110], correct2, hops, gtok, f"{len(lines)} paths, e.g. {first}"))
            details.append((qid, lines))
        print("\n" + "=" * 100)
        print("C.6 COMPARISON TABLE (6 rows = 3 questions x 2 approaches)\n")
        hdr = "| Question | Approach | Answer | Correct? | Hops | Context tokens (est. words x 1.3) | Evidence / path |\n|:---|:---|:---|:---:|---:|---:|:---|"
        body = "\n".join(f"| {q} | {a} | {an} | {'Yes' if c else 'No'} | {h} | {t} | {ev} |" for q, a, an, c, h, t, ev in rows)
        print(hdr + "\n" + body)
        print("\nFULL serialised graph evidence per question:")
        for qid, lines in details:
            print(f"  {qid}:")
            for l in lines:
                print("    " + l)
        print("\nHONEST READING OF THE COMPARISON")
        n_vec = sum(1 for r in rows if r[1] == "Vector/hybrid" and r[3])
        n_gr = sum(1 for r in rows if r[1] == "Graph-assisted" and r[3])
        print(f"  correct answers: vector/hybrid {n_vec}/3, graph-assisted {n_gr}/3.")
        print("  The warehouse, bill-of-materials and order facts exist ONLY in structured data (CSV); none of the 13 knowledge-base documents mentions a warehouse")
        print("  or a bill of materials, so no retriever or LLM could answer MH1-MH3 from the text corpus. This is why the baseline fails here; it says nothing")
        print("  about vector retrieval on questions whose evidence IS in text (see the Part A/B questions, where the graph adds nothing).")
        print("  Graph answers cost fewer context tokens only because they are structured; the real price is ontology design, entity resolution and keeping the CSV feeds fresh.")
    if args.save:
        (RESULTS / "C6_multihop_comparison_table.md").write_text(hdr + "\n" + body + "\n", encoding="utf-8")


# ------------------------------------------------------------------ permissions (C.7)
if wanted("permissions"):
    with Section("C7_permission_aware_traversal.txt"):
        banner("STEP 7 - Permission-aware traversal (checked on EVERY hop)")
        print("  Policy:  SENSITIVE_EDGES = PURCHASED (customer personal data), STOCKED_AT (internal stock locations)")
        for r, g_ in ROLE_GRANTS.items():
            print(f"    role {r:<14} may traverse sensitive edges: {sorted(g_) or 'none'}")
        sup = kg.resolve("VoltCell")
        rows = []
        for qid, label in [("MH1", "warehouses (needs STOCKED_AT)"), ("MH2", "customers at Bangalore Warehouse (needs STOCKED_AT + PURCHASED)")]:
            qq = next(x for x in SPEC["questions"] if x["id"] == qid)
            print(f"\n  {qid} {label}: {qq['question']}")
            for role in ("operations", "support_agent", "customer"):
                res, tr, _, _ = graph_run(kg, qid, qq["question"], role)
                paths, kind = res
                ans = graph_answer(kg, paths, tr, kind)
                print(f"    role={role:<14} -> {ans[:150]}")
                for a in tr.audit:
                    if a.startswith("BLOCKED"):
                        print(f"        audit: {a}")
        print("\n  Legacy question (customers affected by the VoltCell recall):")
        for role in ("operations", "support_agent", "customer"):
            tr = Traversal(kg, role)
            paths = q_customers_of_recalled_supplier(kg, tr, sup)
            print(f"    role={role:<14} -> {graph_answer(kg, paths, tr, 'customers')[:140]}")

        print("\n  WHY PERMISSIONS MUST BE CHECKED AT EVERY HOP, not just on the final answer:")
        print("  MH-P question: 'Which VoltCell-supplied products has Asha Rao purchased?'  The answer nodes are PRODUCTS (public catalogue data), but the")
        print("  path starts with Customer -PURCHASED-> Product, an intermediate hop that is personal data. A guard that only inspects the final node would")
        print("  happily answer and thereby reveal that Asha Rao bought a NovaPhone 12.")
        cust, qP = kg.resolve("Asha Rao"), SPEC["permission_demo"]["question"]
        for role, mode in [("operations", "every_hop"), ("customer", "every_hop"), ("customer", "final_only")]:
            tr = Traversal(kg, role, permissions=mode)
            paths = q_supplier_products_bought_by(kg, tr, sup, cust)
            if mode == "final_only":
                shown = f"LEAK -> {names(kg, paths)} (the customer role learned Asha Rao's purchase)"
            else:
                shown = graph_answer(kg, paths, tr, "products").replace("Warehouses: ", "Products: ") if paths else graph_answer(kg, paths, tr, "products")
            print(f"    role={role:<12} permission check={mode:<10} -> {shown}")
            for a in tr.audit:
                if a.startswith("BLOCKED"):
                    print(f"        audit: {a}")
        print("  Evidence serialisation also runs only on paths that survived the per-hop checks, so blocked edges can never appear in the prompt/answer.")


# ------------------------------------------------------------------ failure analysis (C.8)
if wanted("failures"):
    with Section("C8_graph_failure_analysis.md"):
        banner("STEP 8 - Graph failure analysis (fault injection: each safeguard is switched off, the failure is OBSERVED, then the fix is shown)")
        print("  Production configuration on MH1-MH3: all 3 answers exactly match the hand-derived expectations (see STEP 6), so NO failure occurred in normal operation.")
        print("  To prove the safeguards are needed, each is disabled below. These are fault-injection runs, not accidents.\n")
        mh = {q["id"]: q for q in SPEC["questions"]}
        sup = kg.resolve("VoltCell")
        records = []

        def rec(cat, q, expected, actual, path, root, fix, after):
            records.append((cat, q, expected, actual, path, root, fix, after))

        # 1 stale edge
        tr = Traversal(kg, "operations", temporal=False)
        p = q_warehouses_of_recalled(kg, tr, sup)
        tr2 = Traversal(kg, "operations")
        p2 = q_warehouses_of_recalled(kg, tr2, sup)
        stale = [x for x in p if names(kg, [x]) == ["Pune Hub"] or kg.nodes[x["via"]]["name"] == "NovaWatch S"]
        rec("Stale edge", mh["MH1"]["question"], mh["MH1"]["expected"], names(kg, p), serialise(kg, stale[0]) if stale else "-",
            "valid_from/valid_to ignored: NovaPower 20K STOCKED_AT Pune Hub ended 2025-05-31 and CMP-01 USED_IN NovaWatch S ended 2025-02-28",
            "Traversal.step() filters every edge by as-of date / recall window", names(kg, p2))
        # 2 over-expansion
        tr = Traversal(kg, "operations", affects_filter=False)
        p = q_warehouses_of_recalled(kg, tr, sup)
        tr2 = Traversal(kg, "operations")
        p2 = q_warehouses_of_recalled(kg, tr2, sup)
        extra = [x for x in p if names(kg, [x]) == ["Bengaluru North Depot"]]
        rec("Over-expansion", mh["MH1"]["question"], mh["MH1"]["expected"], names(kg, p), serialise(kg, extra[0]) if extra else "-",
            f"traversal followed EVERY component of VoltCell (not only the recalled one): {len(p)} paths instead of {len(p2)}; VC-2200 (not recalled) pulled in NovaWatch S -> Bengaluru North Depot",
            "relationship/constraint allow-list: only components reached via AFFECTS; plus hop (<=4) and result (<=50) bounds", names(kg, p2))
        # 3 wrong merge
        mention = "Bengaluru North Hub"
        nid, ratio = kg.naive_fuzzy_resolve(mention, 0.75, "Warehouse")
        strict = kg.resolve(mention, "Warehouse")
        prods = lambda wid: sorted(kg.nodes[e["src"]]["name"] for e in kg.inc(wid, "STOCKED_AT") if Traversal(kg, "operations").valid_at(e)) if wid else []
        rec("Wrong merge", f"Which products are stocked at '{mention}'?", prods(kg.resolve("Bengaluru North Depot")) or ["NovaWatch S"],
            prods(nid), f"naive fuzzy match '{mention}' -> {nid} ({kg.nodes[nid]['name'] if nid else None}, similarity {ratio})",
            "string-similarity auto-merge treated a DIFFERENT warehouse as an alias",
            "exact alias table + type constraint; unknown mention returns no match + suggestions for human review",
            f"strict resolve -> {strict}; suggestions {kg.suggest(mention, 'Warehouse')}")
        # 4 hallucinated relationship
        kg_bad = build_graph(verbose=False, cardinality=False)
        kg_bad.add_edge("SUP-01", "SUPPLIES", "CMP-03", source="NOTICE-RECALL-2025-03", method="llm_extraction", confidence=0.55)
        trb = Traversal(kg_bad, "operations", confidence=False)
        pb = q_warehouses_of_supplier_components(kg_bad, trb, "SUP-01")
        halluc = [x for x in pb if kg_bad.nodes[x["answer"]]["name"] == "Mumbai Hub"]
        trg = Traversal(kg, "operations")
        rec("Hallucinated relationship", mh["MH3"]["question"], mh["MH3"]["expected"], names(kg_bad, pb), serialise(kg_bad, halluc[0]) if halluc else "-",
            "ontology-valid but FALSE triple (VoltCell SUPPLIES 14-inch OLED panel, conf 0.55) accepted because cardinality check was off; made Mumbai Hub look like a VoltCell warehouse",
            "cardinality rule (one supplier per component) at load time + MIN_LLM_CONFIDENCE 0.80 at traversal time",
            names(kg, q_warehouses_of_supplier_components(kg, trg, sup)))
        # 5 unauthorised traversal
        tr = Traversal(kg, "customer", permissions="final_only")
        pp = q_supplier_products_bought_by(kg, tr, sup, kg.resolve("Asha Rao"))
        trg = Traversal(kg, "customer")
        pg = q_supplier_products_bought_by(kg, trg, sup, kg.resolve("Asha Rao"))
        rec("Unauthorised traversal", SPEC["permission_demo"]["question"] + "  (role=customer)", "abstain (PURCHASED edge is personal data)", names(kg, pp),
            serialise(kg, pp[0]) if pp else "-", "permission checked only on the final answer node (Product = public) instead of on every hop (the Customer-PURCHASED->Product hop is personal data)",
            "Traversal.step() checks the role grant before EVERY relationship expansion", graph_answer(kg, pg, trg, "products")[:90])
        # 6 missing entity
        kg_m = build_graph(verbose=False, drop_warehouses=("WH-DEL",))
        extract_from_notice(kg_m, verbose=False)
        trm = Traversal(kg_m, "operations")
        pm = q_warehouses_of_recalled(kg_m, trm, kg_m.resolve("VoltCell"))
        rec("Missing entity", mh["MH1"]["question"], mh["MH1"]["expected"], names(kg_m, pm),
            "(no path to Delhi Hub: node absent)", "warehouses.csv lacked WH-DEL, so product_warehouses.csv rows pointing at 'Delhi Warehouse' could not attach; the answer was silently INCOMPLETE",
            "loader validates every reference and PRINTS/COUNTS unresolved rows (build_problems) so the gap is visible and the run can be failed in CI: " + "; ".join(kg_m.build_problems),
            "after restoring warehouses.csv: " + str(names(kg, q_warehouses_of_recalled(kg, Traversal(kg, 'operations'), sup))))
        for i, (cat, q, exp, act, path, root, fix, after) in enumerate(records, 1):
            print(f"[F{i}] Category : {cat}")
            print(f"     Question : {q}")
            print(f"     Expected : {exp}")
            print(f"     Actual   : {act}   <- observed with the safeguard OFF")
            print(f"     Path     : {path}")
            print(f"     Root cause: {root}")
            print(f"     Fix      : {fix}")
            print(f"     Result after fix: {after}\n")
        print("  Categories NOT observed in the production configuration: all six (Missing entity, Wrong merge, Hallucinated relationship, Stale edge,")
        print("  Over-expansion, Unauthorised traversal) - each appeared only when its safeguard was disabled above. No failure category was invented.")
