"""Part 5 — Build a knowledge graph in three layers.

  (a) deterministic  free, exact, from crawl metadata (no LLM):
        Page -IN_SECTION-> Section        Page -NEXT-> Page        Page -LINKS_TO-> Page
        Page -MENTIONS-> Symbol           Symbol -MEMBER_OF-> Object (Chart.load -> Chart)
  (b) llm            ontology-constrained triple extraction, one call per page (strong model):
        only ENTITY_TYPES and RELATIONS below are accepted; every triple must carry an evidence
        quote that really occurs in the page (cheap anti-hallucination check)
  (c) derived        computed from (a)+(b): Entity -MENTIONED_IN-> Page, Page -RELATED-> Page
  (stretch) similar  Entity -SIMILAR_TO-> Entity of the same type that co-occur on the same pages

    python -m kb.graph_build --no-llm      # layer (a) only, instant
    python -m kb.graph_build               # all layers (~110 strong calls, cached)

Outputs: out/graph.json (node-link), out/graph.graphml (Gephi/yEd), out/triples.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

import networkx as nx

from . import config, llm
from .crawl import load_pages

ENTITY_TYPES = ["Feature", "Method", "Option", "Event", "Library", "Mode", "Component", "Value"]
RELATIONS = {
    "REQUIRES": "X needs Y to work (dependency, prerequisite, call order)",
    "CONFIGURED_BY": "X is controlled or enabled by option/method Y",
    "DEFAULT_IS": "the default value or behaviour of X is Y",
    "ALTERNATIVE_TO": "Y can be used instead of X",
    "REPLACED_BY": "X was removed or deprecated and Y replaces it",
    "INCOMPATIBLE_WITH": "X does not work together with Y, or is ignored while Y is active",
    "IGNORES": "X does not take Y into account",
    "PART_OF": "X is a sub-feature or component of Y",
}
TRIPLE_FILE = config.OUT / "triples.jsonl"

EXTRACT_SYSTEM = f"""You extract a knowledge graph from one page of the Graph Nexus JavaScript SDK docs.
Allowed entity types: {", ".join(ENTITY_TYPES)}.
Allowed relations (use ONLY these):
{chr(10).join(f"- {r}: {d}" for r, d in RELATIONS.items())}
Reply with a JSON array and nothing else. Each item:
{{"head": "...", "head_type": "...", "relation": "...", "tail": "...", "tail_type": "...",
  "evidence": "<verbatim quote from the page, at most 25 words>"}}
Rules: at most 12 triples, most important first. Use canonical names: API calls as written in the
docs without parentheses (chart.layout, GraphNexus.mode), options by name (selfLinks), features by
their page name (map mode, 3D view, PDF export). Skip anything not stated on the page."""


# -------------------------------------------------------------------- helpers
def canon(name: str) -> str:
    """Normalise an entity name to a node id: 'Chart.layout()' -> 'chart.layout'."""
    name = re.sub(r"[`'\"]", "", name).strip()
    name = re.sub(r"\(.*?\)$", "", name).strip()
    return re.sub(r"\s+", " ", name).lower()


def evidence_ok(evidence: str, page_text: str, min_overlap: float = 0.7) -> bool:
    """True if the quote really comes from the page: exact substring (whitespace/case-insensitive)
    or at least `min_overlap` of its words appear in the page."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    ev, page = norm(evidence), norm(page_text)
    if len(ev) < 8:
        return False
    if ev in page:
        return True
    words = re.findall(r"[a-z0-9.]+", ev)
    page_words = set(re.findall(r"[a-z0-9.]+", page))
    return bool(words) and sum(w in page_words for w in words) / len(words) >= min_overlap


# ------------------------------------------------------------------ (a) layer
def deterministic_layer(g: nx.MultiDiGraph, pages: list[dict]) -> None:
    """Add Page, Section, Symbol and Object nodes and the five deterministic edge types.

    Node ids: "page:<slug>", "section:<name>", "sym:<Chart.load>", "obj:<Chart>".
    Node attributes: type (Page/Section/Symbol/Object), label; pages also get title and section.
    Edge attributes: relation, layer="deterministic", source=<page slug or "api">.
    Only add NEXT / LINKS_TO edges to pages that exist in `pages`.
    """
    valid_slugs = {p["slug"] for p in pages if p.get("slug")}

    for p in pages:
        slug = p["slug"]
        title = p.get("title", slug)
        section = p.get("section", "")
        page_node = f"page:{slug}"

        if page_node not in g:
            g.add_node(page_node, type="Page", label=title, title=title, section=section)

        if section:
            sec_node = f"section:{section}"
            if sec_node not in g:
                g.add_node(sec_node, type="Section", label=section)
            g.add_edge(page_node, sec_node, relation="IN_SECTION", layer="deterministic", source=slug)

        nxt = p.get("next")
        if nxt and nxt in valid_slugs and nxt != slug:
            g.add_edge(page_node, f"page:{nxt}", relation="NEXT", layer="deterministic", source=slug)

        seen_links: set[str] = set()
        for target_slug in p.get("links") or []:
            if target_slug in valid_slugs and target_slug != slug and target_slug not in seen_links:
                seen_links.add(target_slug)
                g.add_edge(page_node, f"page:{target_slug}", relation="LINKS_TO", layer="deterministic", source=slug)

        raw_symbols = p.get("symbols") or p.get("api_symbols") or []
        seen_syms: set[str] = set()
        for sym in raw_symbols:
            sym_name = str(sym).strip()
            if not sym_name or sym_name in seen_syms:
                continue
            seen_syms.add(sym_name)
            sym_node = f"sym:{sym_name}"
            if sym_node not in g:
                g.add_node(sym_node, type="Symbol", label=sym_name)
            g.add_edge(page_node, sym_node, relation="MENTIONS", layer="deterministic", source=slug)

            if "." in sym_name:
                obj_name = sym_name.split(".", 1)[0].strip()
                if obj_name:
                    obj_node = f"obj:{obj_name}"
                    if obj_node not in g:
                        g.add_node(obj_node, type="Object", label=obj_name)
                    if not g.has_edge(sym_node, obj_node):
                        g.add_edge(sym_node, obj_node, relation="MEMBER_OF", layer="deterministic", source="api")


# ------------------------------------------------------------------ (b) layer
def _extract_json_array(text: str) -> list[dict]:
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text or "", re.I)
    s = (m.group(1) if m else (text or "")).strip()
    i, j = s.find("["), s.rfind("]")
    if i == -1 or j <= i:
        return []
    try:
        arr = json.loads(s[i : j + 1])
    except json.JSONDecodeError:
        return []
    return [x for x in arr if isinstance(x, dict)] if isinstance(arr, list) else []

def extract_triples(page: dict) -> list[dict]:
    """Call the strong model with EXTRACT_SYSTEM on one page and return only VALID triples:
    relation in RELATIONS, non-empty head/tail, evidence_ok(...) True. Unknown types become
    "Feature". Add "source": page slug to every triple."""
    slug = page["slug"]
    title = page.get("title", slug)
    md = (page.get("markdown") or "")[:8000]
    prompt = f"Title: {title}\nSlug: {slug}\n\nMarkdown:\n{md}"

    raw = llm.chat(prompt, system=EXTRACT_SYSTEM, tier="strong")
    items = _extract_json_array(raw if isinstance(raw, str) else str(raw))

    valid: list[dict] = []
    for item in items[:12]:
        head = str(item.get("head") or "").strip()
        tail = str(item.get("tail") or "").strip()
        rel = str(item.get("relation") or "").strip().upper()
        ev = str(item.get("evidence") or "").strip()

        if not head or not tail or rel not in RELATIONS:
            continue
        if not evidence_ok(ev, page.get("markdown", "")):
            continue

        h_type = str(item.get("head_type") or "").strip()
        t_type = str(item.get("tail_type") or "").strip()
        head_type = h_type if h_type in ENTITY_TYPES else "Feature"
        tail_type = t_type if t_type in ENTITY_TYPES else "Feature"

        valid.append({
            "head": head,
            "head_type": head_type,
            "relation": rel,
            "tail": tail,
            "tail_type": tail_type,
            "evidence": ev,
            "source": slug,
        })

    return valid

def llm_layer(g: nx.MultiDiGraph, pages: list[dict]) -> list[dict]:
    cached: dict[str, list] = {}
    if TRIPLE_FILE.exists():
        for line in TRIPLE_FILE.read_text().splitlines():
            row = json.loads(line)
            cached.setdefault(row["source"], []).append(row)
        done = set(json.loads((config.OUT / "triples_done.json").read_text())) \
            if (config.OUT / "triples_done.json").exists() else set(cached)
    else:
        done = set()
    todo = [p for p in pages if p["slug"] not in done]
    if todo:
        print(f"  extracting triples from {len(todo)} pages with {config.WORKERS} workers ...")
        with TRIPLE_FILE.open("a") as f:
            for page, triples in zip(todo, llm.imap(extract_triples, todo)):
                cached[page["slug"]] = triples
                done.add(page["slug"])
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        (config.OUT / "triples_done.json").write_text(json.dumps(sorted(done)))
    symbols = {canon(d["label"]): n for n, d in g.nodes(data=True) if d.get("type") == "Symbol"}
    triples = [t for p in pages for t in cached.get(p["slug"], [])]
    for t in triples:
        ids = []
        for name, typ in ((t["head"], t["head_type"]), (t["tail"], t["tail_type"])):
            key = canon(name)
            node = symbols.get(key) or f"ent:{key}"     # reuse the API symbol node when names match
            if node not in g:
                g.add_node(node, type=typ, label=name)
            ids.append(node)
        g.add_edge(ids[0], ids[1], relation=t["relation"], layer="llm", source=t["source"], evidence=t["evidence"])
    return triples


# ------------------------------------------------------------------ (c) layer
def derived_layer(g: nx.MultiDiGraph, min_shared: int = 2) -> None:
    """Add computed edges:
      * Entity -MENTIONED_IN-> Page for every llm-layer edge (both endpoints -> page:<source>),
        once per (entity, page) pair.
      * Page -RELATED-> Page (both directions) when two pages share >= min_shared Symbol/Entity
        neighbours; attribute weight = number shared.
    Use layer="derived".
    """
    mentioned_pairs: set[tuple[str, str]] = set()
    for u, v, d in list(g.edges(data=True)):
        if d.get("layer") == "llm":
            src_slug = d.get("source")
            if not src_slug:
                continue
            page_node = f"page:{slug}"
            g.add_node(page_node, type="Page", label=title, title=title, section=section)
            if page_node not in g:
                continue
            for ent in (u, v):
                if ent != page_node and (ent, page_node) not in mentioned_pairs:
                    mentioned_pairs.add((ent, page_node))
                    g.add_edge(ent, page_node, relation="MENTIONED_IN", layer="derived", source=src_slug)

    concept_types = {"Symbol", "Entity"} | set(ENTITY_TYPES)
    page_concepts: dict[str, set[str]] = defaultdict(set)
    for n, d in g.nodes(data=True):
        if d.get("type") not in concept_types:
            continue
        for _, v, ed in g.out_edges(n, data=True):
            if ed.get("relation") == "MENTIONED_IN" and str(v).startswith("page:"):
                page_concepts[v].add(n)
        for u, _, ed in g.in_edges(n, data=True):
            if ed.get("relation") == "MENTIONED_IN" and str(u).startswith("page:"):
                page_concepts[u].add(n)
            if ed.get("relation") == "MENTIONS" and str(u).startswith("page:"):
                page_concepts[u].add(n)

    page_nodes = sorted(n for n, d in g.nodes(data=True) if d.get("type") == "Page")
    for i, p_a in enumerate(page_nodes):
        set_a = page_concepts.get(p_a, set())
        if not set_a:
            continue
        for p_b in page_nodes[i + 1 :]:
            set_b = page_concepts.get(p_b, set())
            shared = len(set_a & set_b)
            if shared >= min_shared:
                g.add_edge(p_a, p_b, relation="RELATED", layer="derived", source="derived", weight=shared)
                g.add_edge(p_b, p_a, relation="RELATED", layer="derived", source="derived", weight=shared)


# --------------------------------------------------------- stretch: similar layer
def similar_layer(g: nx.MultiDiGraph, min_jaccard: float = 0.5, min_pages: int = 3) -> int:
    """Stretch goal (not graded by tests): Entity -SIMILAR_TO-> Entity, both directions.

    Two Symbol/Entity nodes of the SAME type are similar when they appear on overlapping sets of
    pages: Jaccard(pages(a), pages(b)) >= min_jaccard, and each appears on >= min_pages pages.
    pages(x) = sources of MENTIONS edges into x  ∪  targets of MENTIONED_IN edges out of x.
    Edge attributes: relation="SIMILAR_TO", layer="similar", weight=round(jaccard, 2), source="similar".
    Returns the number of similar pairs (each pair adds two edges).
    Only runs with `python -m kb.graph_build --similar`, so the default graph stays unchanged.
    """
    concept_types = {"Symbol", "Entity"} | set(ENTITY_TYPES)
    candidates: list[tuple[str, str]] = []
    page_sets: dict[str, set[str]] = {}

    for node, data in g.nodes(data=True):
        ntype = data.get("type")
        if ntype not in concept_types:
            continue

        pages_for_node: set[str] = set()
        # sources of MENTIONS edges into `node`
        for src, _, ed in g.in_edges(node, data=True):
            if ed.get("relation") == "MENTIONS":
                pages_for_node.add(src)
        # targets of MENTIONED_IN edges out of `node`
        for _, dst, ed in g.out_edges(node, data=True):
            if ed.get("relation") == "MENTIONED_IN":
                pages_for_node.add(dst)

        if len(pages_for_node) >= min_pages:
            candidates.append((node, ntype))
            page_sets[node] = pages_for_node

    candidates.sort(key=lambda item: item[0])
    similar_pairs = 0

    for i, (node_a, type_a) in enumerate(candidates):
        set_a = page_sets[node_a]
        for node_b, type_b in candidates[i + 1 :]:
            if type_a != type_b:
                continue
            set_b = page_sets[node_b]
            union = set_a | set_b
            if not union:
                continue
            jaccard = len(set_a & set_b) / len(union)
            if jaccard >= min_jaccard:
                weight = round(jaccard, 2)
                g.add_edge(node_a, node_b, relation="SIMILAR_TO", layer="similar", weight=weight, source="similar")
                g.add_edge(node_b, node_a, relation="SIMILAR_TO", layer="similar", weight=weight, source="similar")
                similar_pairs += 1

    return similar_pairs


# ------------------------------------------------------------------- build
def build(use_llm: bool = True, limit: int | None = None,
          similar: bool = False) -> tuple[nx.MultiDiGraph, dict]:
    pages = load_pages()[:limit] if limit else load_pages()
    g = nx.MultiDiGraph()
    llm.reset_usage()
    deterministic_layer(g, pages)
    if use_llm:
        llm_layer(g, pages)
    derived_layer(g)
    if similar:
        similar_layer(g)
    u = llm.reset_usage()
    save(g)
    stats = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
             "node_types": dict(Counter(d.get("type") for _, d in g.nodes(data=True)).most_common()),
             "relations": dict(Counter(d["relation"] for *_, d in g.edges(data=True)).most_common()),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if use_llm and not limit:
        from .compile_wiki import _save_index_cost
        if not u.calls:                     # every triple came from out/triples.jsonl: keep the cost that
            prev = _load_index_costs().get("graph", {})          # was paid when they were extracted
            stats.update({k: prev[k] for k in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd")
                          if k in prev})
        _save_index_cost("graph", stats)
    if limit:
        print(f"  WARNING: out/graph.json now holds only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.graph_build` without --limit before graph_rag or the benchmark.")
    return g, stats


def _load_index_costs() -> dict:
    path = config.OUT / "index_costs.json"
    return json.loads(path.read_text()) if path.exists() else {}


# node-link JSON names the edge endpoints "source"/"target" by default, which would overwrite the
# edge attribute source=<page slug> on save and drop it on load. Store the endpoints under other keys.
_ENDPOINTS = {"source": "from", "target": "to"}


def save(g: nx.MultiDiGraph) -> None:
    data = nx.node_link_data(g, edges="edges", **_ENDPOINTS)
    (config.OUT / "graph.json").write_text(json.dumps(data, ensure_ascii=False))
    flat = nx.MultiDiGraph()
    for n, d in g.nodes(data=True):
        flat.add_node(n, **{k: str(v) for k, v in d.items()})
    for u, v, d in g.edges(data=True):
        flat.add_edge(u, v, **{k: str(v_) for k, v_ in d.items()})
    nx.write_graphml(flat, config.OUT / "graph.graphml")


def load() -> nx.MultiDiGraph:
    path = config.OUT / "graph.json"
    if not path.exists():
        raise SystemExit("out/graph.json missing: run `python -m kb.graph_build` first")
    data = json.loads(path.read_text())
    if data["edges"] and "from" not in data["edges"][0]:
        raise SystemExit("out/graph.json uses the old format, which lost each edge's source page: rerun "
                         "`python -m kb.graph_build` (extracted triples are cached, so no new LLM calls)")
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges", **_ENDPOINTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="deterministic + derived layers only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--similar", action="store_true", help="stretch: add SIMILAR_TO edges")
    args = ap.parse_args()
    _, stats = build(use_llm=not args.no_llm, limit=args.limit, similar=args.similar)
    print(json.dumps(stats, indent=2))
