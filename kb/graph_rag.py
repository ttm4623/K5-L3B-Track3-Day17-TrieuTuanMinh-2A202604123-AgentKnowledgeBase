"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    q_norm = re.sub(r"\s+", " ", (question or "").lower()).strip()
    q_words = set(re.findall(r"[a-z0-9._-]+", q_norm))

    matched_entities: list[tuple[int, int, str]] = []
    for node_id, data in g.nodes(data=True):
        ntype = data.get("type")
        if ntype not in {"Symbol", "Entity"} and not str(node_id).startswith(("sym:", "ent:")):
            continue

        raw_label = data.get("label") or str(node_id).split(":", 1)[-1]
        c_label = canon(raw_label)
        if not c_label:
            continue

        parts = c_label.split()
        if len(parts) == 1 and len(c_label) < 4:
            continue

        pattern = r"(?<![a-z0-9_])" + re.escape(c_label) + r"(?![a-z0-9_])"
        if re.search(pattern, q_norm) or c_label in q_words:
            # Ưu tiên nhãn dài hơn / nhiều từ hơn (cụ thể hơn) trước
            matched_entities.append((-len(parts), -len(c_label), node_id))

    matched_entities.sort()

    ordered: list[str] = []
    seen: set[str] = set()

    for _, _, nid in matched_entities:
        if nid not in seen and nid in g:
            seen.add(nid)
            ordered.append(nid)

    if k_pages > 0:
        bm25_chunks = get_retriever().search(question, k_pages * 2)
        added_pages = 0
        for ch in bm25_chunks:
            slug = ch.get("slug")
            if not slug:
                continue
            page_node = f"page:{slug}"
            if page_node in g and page_node not in seen:
                seen.add(page_node)
                ordered.append(page_node)
                added_pages += 1
                if added_pages >= k_pages:
                    break

    return ordered


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    visited: set[str] = set()
    traversed_edges: list[tuple] = []
    seen_edge_keys: set[tuple] = set()
    queue: deque[tuple[str, int]] = deque()

    seed_set = set(start)
    for n in start:
        if n in g and n not in visited:
            visited.add(n)
            queue.append((n, 0))

    while queue:
        curr, depth = queue.popleft()
        if depth >= hops:
            continue

        is_hub = g.degree(curr) > HUB_DEGREE
        if is_hub and curr not in seed_set:
            continue

        candidate_edges = list(g.out_edges(curr, keys=True, data=True)) + list(
            g.in_edges(curr, keys=True, data=True)
        )
        for u, v, key, data in candidate_edges:
            if data.get("relation") in SKIP_RELATIONS:
                continue

            edge_id = (u, v, key)
            if edge_id not in seen_edge_keys:
                seen_edge_keys.add(edge_id)
                traversed_edges.append((u, v, data))

            nxt = v if u == curr else u
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, depth + 1))

    return visited, traversed_edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    q_tokens = set(tokenize(question))
    allowed_non_llm = {"RELATED", "LINKS_TO", "MENTIONS"}

    fact_candidates: list[tuple[float, int, tuple]] = []
    for idx, edge in enumerate(edges):
        if len(edge) == 4:
            u, v, _, d = edge
        else:
            u, v, d = edge
        layer = d.get("layer")
        rel = d.get("relation")
        if layer == "llm" or rel in allowed_non_llm:
            score = _edge_score(d, q_tokens, g, u, v)
            fact_candidates.append((-score, idx, (u, v, d)))

    fact_candidates.sort(key=lambda item: (item[0], item[1]))
    kept_edges = [item[2] for item in fact_candidates[:MAX_FACTS]]

    fact_lines: list[str] = []
    page_citation_counts: dict[str, int] = {}

    def bump_slug(slug: str | None) -> None:
        if slug:
            page_citation_counts[slug] = page_citation_counts.get(slug, 0) + 1

    for u, v, d in kept_edges:
        rel = d.get("relation", "")
        src = d.get("source") or ""
        h_lbl = _label(g, u)
        t_lbl = _label(g, v)

        if d.get("layer") == "llm":
            ev = str(d.get("evidence") or "").replace("\n", " ").strip()
            fact_lines.append(f'{h_lbl} -[{rel}]-> {t_lbl}   [{src}] "{ev}"')
        else:
            fact_lines.append(f"{h_lbl} -[{rel}]-> {t_lbl}   [{src}]")

        if src and not src.startswith("api"):
            bump_slug(src)
        for endpoint in (u, v):
            if str(endpoint).startswith("page:"):
                bump_slug(str(endpoint).split(":", 1)[1])

    reached_slugs: list[str] = []
    for n in sorted(nodes):
        if str(n).startswith("page:"):
            slug = str(n).split(":", 1)[1]
            if slug not in reached_slugs:
                reached_slugs.append(slug)

    ranked_slugs = sorted(
        reached_slugs,
        key=lambda s: (-page_citation_counts.get(s, 0), s),
    )[:MAX_PAGES]

    retriever = get_retriever()
    all_chunks = retriever.chunks
    passages: list[str] = []
    used_pages: list[str] = []

    for slug in ranked_slugs:
        page_chunks = [c for c in all_chunks if c.get("slug") == slug]
        if not page_chunks:
            continue
        best_chunk = max(
            page_chunks,
            key=lambda c: sum(retriever.bm25.tf[all_chunks.index(c)].get(qt, 0) for qt in q_tokens)
            if q_tokens
            else 0,
        )
        passages.append(f"[{slug}] {best_chunk['text']}")
        used_pages.append(slug)

    sections: list[str] = []
    if fact_lines:
        sections.append("Graph facts:\n" + "\n".join(fact_lines))
    if passages:
        sections.append("Page passages:\n" + "\n\n".join(passages))

    context = "\n\n".join(sections)
    return context, used_pages


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
