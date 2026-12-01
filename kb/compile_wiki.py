"""Part 4 — Enrichment + compiled wiki ("LLM wiki", Karpathy 2026).

RAG re-discovers knowledge at every question. A compiled wiki does the reading ONCE:

  1. enrich   - per page: summary, topic tags (closed vocabulary), atomic facts      (fast model)
  2. dedup    - detect near-duplicate pages (Timeline JS vs Timeline React) by shingles (no LLM)
  3. compile  - per topic: one article from the member pages' facts PLUS related facts from
                other pages, with a "Conflicts" section when sources disagree        (strong model)
  4. lint     - collect every conflict into data/wiki/_lint.md; write data/wiki/index.md

    python -m kb.compile_wiki              # build data/wiki/ (~110 fast + ~25 strong calls)
    python -m kb.compile_wiki --ask "Does PDF export need a third-party library?"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from functools import lru_cache

from . import config, llm
from .chunking import heading_chunks
from .crawl import load_pages
from .flat_rag import generate
from .retriever import BM25, Retriever, tokenize

# Closed topic vocabulary: a fixed list keeps tagging consistent across 110 pages.
TOPICS = {
    "getting-started": "installing and importing Nexus, chart basics, architecture, first chart",
    "frameworks": "using Nexus with React, Angular, Vue, plain JavaScript; component references",
    "build-typescript": "Webpack, Rollup, TypeScript declarations, UMD and ESM bundles",
    "versions-upgrading": "upgrading, release cadence, deprecation process, alpha and beta features",
    "dependencies-security": "third-party libraries, runtime dependencies, security, obfuscation",
    "data-loading": "loading and merging data, serialize, data format, Neo4j",
    "layouts": "chart.layout, organic/sequential/radial layouts, arrangements",
    "combos": "combos, opening and closing combos, arrangements inside combos",
    "styling-fonts": "node, link and combo styling, fonts, font icons, right-to-left text",
    "events-interaction": "events, handlers, user interaction",
    "rendering-performance": "WebGL and canvas rendering, performance, resizing",
    "map-mode": "map mode, Leaflet, geographic positions",
    "3d-view": "3D view, camera, perspective",
    "export": "chart.export, PDF, PNG, JPEG and SVG export, image formats, CORS",
    "graph-analysis": "graph engine, centrality measures, neighbours, self links",
    "aggregate-links": "link aggregation, aggregate links API",
    "time": "time bar, time zones, handling time",
    "timeline-component": "Nexus Timeline essentials, entities, markers, heatmap, scales, time series, data, events",
    "timeline-migration": "migrating to Timeline 2.0, removed and replaced APIs",
    "accessibility": "accessibility, keyboard, screen readers",
    "troubleshooting": "troubleshooting, coding and testing tips, asynchronous JavaScript",
    "examples": "example applications and demos",
}

NOTES_SYSTEM = """You index one documentation page of the Graph Nexus JavaScript SDK.
Reply with one JSON object and nothing else:
{"summary": "<one sentence, at most 30 words>",
 "topics": ["<1 to 3 topic ids from the list>"],
 "facts": ["<atomic fact>", ...]}
Facts: at most 10, each one self-contained sentence that names its subject (write "PDF export needs no
dependency", not "It needs none"). Keep exact API names, option names, defaults, version numbers,
limitations and requirements. Copy claims faithfully even if they look wrong."""

COMPILE_SYSTEM = """You maintain a compiled wiki about the Graph Nexus JavaScript SDK.
Write one markdown article for the given topic, using ONLY the facts provided. Every bullet ends with
its source slug(s) in square brackets, e.g. [graph-nexus-features-pdf-export].
Structure:
# <Topic title>
<2-3 sentence overview>
## Key facts
- ...
## How to
- <short procedural notes, if the facts support any>
## Conflicts and caveats
- Compare facts from DIFFERENT pages. If two sources disagree (e.g. one says "no dependency", another
  says a library is required), write "CONFLICT: <claim A> [slug-a] vs <claim B> [slug-b]".
- Write "None found." if nothing disagrees.
## Related topics
- <topic ids>"""

NOTES_FILE = config.OUT / "page_notes.json"


# ------------------------------------------------------------------- 1. enrich
def _extract_json_dict(text: str) -> dict | None:
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text or "", re.I)
    s = (m.group(1) if m else (text or "")).strip()
    i, j = s.find("{"), s.rfind("}")
    if i == -1 or j <= i:
        return None
    try:
        obj = json.loads(s[i : j + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None

def page_notes(page: dict) -> dict:
    """Summary, topics (filtered to TOPICS, default ['examples'] for example pages else
    ['getting-started']) and facts (list of str) for one page. Use the fast tier.
    Send the page as 'Title / slug / section / markdown (first ~6000 chars)' plus the topic list."""
    slug = page.get("slug", "")
    section = page.get("section", "")
    title = page.get("title", "")
    md_excerpt = (page.get("markdown") or "")[:6000]

    default_topics = (
        ["examples"]
        if ("example" in slug.lower() or "example" in section.lower())
        else ["getting-started"]
    )

    topic_lines = "\n".join(f"- {k}: {v}" for k, v in TOPICS.items())
    user_prompt = (
        f"Title: {title}\n"
        f"Slug: {slug}\n"
        f"Section: {section}\n"
        f"Allowed topics:\n{topic_lines}\n\n"
        f"Markdown:\n{md_excerpt}"
    )

    raw = llm.chat(user_prompt, system=NOTES_SYSTEM, tier="fast")
    parsed = _extract_json_dict(raw if isinstance(raw, str) else str(raw)) or {}

    summary = str(parsed.get("summary") or "").strip()
    if not summary:
        summary = f"Documentation page for {title or slug}."

    raw_topics = parsed.get("topics")
    valid_topics: list[str] = []
    if isinstance(raw_topics, list):
        for t in raw_topics:
            key = str(t).strip()
            if key in TOPICS and key not in valid_topics:
                valid_topics.append(key)
                if len(valid_topics) == 3:
                    break

    if not valid_topics:
        valid_topics = default_topics

    raw_facts = parsed.get("facts")
    facts: list[str] = []
    if isinstance(raw_facts, list):
        for f in raw_facts:
            fact_str = str(f).strip()
            if fact_str:
                facts.append(fact_str)
                if len(facts) == 10:
                    break

    return {
        "summary": summary,
        "topics": valid_topics,
        "facts": facts,
    }


def enrich(pages: list[dict]) -> dict[str, dict]:
    cached = json.loads(NOTES_FILE.read_text()) if NOTES_FILE.exists() else {}
    todo = [p for p in pages if p["slug"] not in cached]
    if todo:
        print(f"  enriching {len(todo)} pages with {config.WORKERS} workers ...")
        for page, notes in zip(todo, llm.pmap(page_notes, todo)):
            cached[page["slug"]] = notes
        NOTES_FILE.write_text(json.dumps(cached, indent=1, ensure_ascii=False))
    return {p["slug"]: cached[p["slug"]] for p in pages}


# -------------------------------------------------------------------- 2. dedup
def shingles(text: str, n: int = 5) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def find_near_duplicates(pages: list[dict], threshold: float = 0.5) -> dict[str, str]:
    """Map each duplicate slug -> its canonical slug.

    Two pages are near-duplicates when the Jaccard similarity of their 5-word shingles is
    >= threshold. The canonical page of a pair is the one whose slug sorts first
    (so timeline-js-* wins over timeline-react-*). Compare only pages from different sections
    to keep it fast. Never map a canonical page to something else.
    """
    page_shingles: dict[str, set[str]] = {
        p["slug"]: shingles(p.get("markdown", ""), n=5) for p in pages
    }
    ordered_pages = sorted(pages, key=lambda p: p["slug"])
    dup_map: dict[str, str] = {}

    for i, p_a in enumerate(ordered_pages):
        slug_a = p_a["slug"]
        sec_a = p_a.get("section", "")
        set_a = page_shingles[slug_a]
        if not set_a:
            continue

        for p_b in ordered_pages[i + 1 :]:
            slug_b = p_b["slug"]
            sec_b = p_b.get("section", "")
            if sec_a == sec_b:
                continue
            # Không ánh xạ một trang đã là canonical sang trang khác
            if slug_a in dup_map.values() or slug_b in dup_map:
                continue

            set_b = page_shingles[slug_b]
            if not set_b:
                continue

            union_len = len(set_a | set_b)
            if union_len == 0:
                continue
            jaccard = len(set_a & set_b) / union_len

            if jaccard >= threshold:
                canonical, duplicate = (slug_a, slug_b) if slug_a < slug_b else (slug_b, slug_a)
                if duplicate not in dup_map and duplicate != canonical:
                    dup_map[duplicate] = canonical

    return dup_map


# ------------------------------------------------------------------ 3. compile
def compile_topic(topic: str, member_facts: list[tuple[str, str]], related_facts: list[tuple[str, str]],
                  duplicates: list[tuple[str, str]]) -> str:
    """Return the markdown article for one topic (strong tier, COMPILE_SYSTEM).

    member_facts / related_facts: [(slug, fact)]. Related facts come from pages NOT tagged with this
    topic; they are what lets the compiler notice cross-page conflicts. duplicates: [(dup, canonical)].
    """
    by_source: dict[str, list[str]] = defaultdict(list)
    for slug, fact in member_facts:
        by_source[slug].append(fact)

    member_lines = []
    for slug, facts in by_source.items():
        joined_facts = "; ".join(facts)
        member_lines.append(f"[{slug}]: {joined_facts}")

    related_lines = [f"[{slug}]: {fact}" for slug, fact in related_facts]
    dup_lines = [f"{dup} -> {canon}" for dup, canon in duplicates]

    user_prompt = (
        f"Topic: {topic} ({TOPICS.get(topic, '')})\n\n"
        f"Primary facts from pages tagged with this topic:\n"
        + ("\n".join(member_lines) if member_lines else "(none)")
        + "\n\nRelated facts from other pages:\n"
        + ("\n".join(related_lines) if related_lines else "(none)")
        + "\n\nNear-duplicate pairs involving this topic:\n"
        + ("\n".join(dup_lines) if dup_lines else "(none)")
    )

    out = llm.chat(user_prompt, system=COMPILE_SYSTEM, tier="strong")
    return (out if isinstance(out, str) else str(out)).strip()


def build(limit: int | None = None) -> dict:
    pages = load_pages()[:limit] if limit else load_pages()
    llm.reset_usage()
    notes = enrich(pages)
    dup = find_near_duplicates(pages)
    print(f"  {len(dup)} near-duplicate pages (e.g. {next(iter(dup.items()), None)})")

    # all facts, searchable, for cross-topic lookups
    all_facts = [(slug, f) for slug, n in notes.items() if slug not in dup for f in n["facts"]]
    fact_index = BM25([tokenize(f) for _, f in all_facts])

    by_topic: dict[str, list[str]] = defaultdict(list)
    for slug, n in notes.items():
        for t in n["topics"]:
            by_topic[t].append(slug)

    jobs = []
    for topic, slugs in sorted(by_topic.items()):
        members = [(s, f) for s in slugs if s not in dup for f in notes[s]["facts"]]
        query = tokenize(TOPICS[topic] + " " + " ".join(f for _, f in members)[:1500])
        related = [all_facts[i] for i, _ in fact_index.top(query, 40) if all_facts[i][0] not in slugs][:15]
        dups = [(d, c) for d, c in dup.items() if d in slugs or c in slugs]
        jobs.append((topic, members, related, dups))
    print(f"  compiling {len(jobs)} topic articles ...")
    articles = llm.pmap(lambda job: compile_topic(*job), jobs)

    for old in config.WIKI_DIR.glob("*.md"):
        old.unlink()
    lint = []
    for (topic, *_), text in zip(jobs, articles):
        (config.WIKI_DIR / f"{topic}.md").write_text(text + "\n", encoding="utf-8")
        lint += [f"- **{topic}**: {line.lstrip('- ').strip()}" for line in text.splitlines()
                 if "CONFLICT" in line.upper() and line.lstrip().startswith("-")]
    index = ["# Graph Nexus wiki — index", "", "## Topics", ""]
    index += [f"- [{t}]({t}.md) — {TOPICS[t]} ({len(by_topic[t])} pages)" for t in sorted(by_topic)]
    index += ["", "## Pages", ""]
    index += [f"- {s}: {n['summary']} (topics: {', '.join(n['topics'])})"
              + (f" — duplicate of {dup[s]}" if s in dup else "") for s, n in sorted(notes.items())]
    (config.WIKI_DIR / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    (config.WIKI_DIR / "_lint.md").write_text("# Lint: conflicts found while compiling\n\n"
                                              + ("\n".join(lint) or "None found.") + "\n", encoding="utf-8")
    u = llm.reset_usage()
    stats = {"pages": len(pages), "topics": len(jobs), "duplicates": len(dup), "conflict_lines": len(lint),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if limit:
        print(f"  WARNING: data/wiki now covers only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.compile_wiki` without --limit before the benchmark.")
    else:
        _save_index_cost("wiki", stats)
    return stats


def _save_index_cost(name: str, stats: dict) -> None:
    path = config.OUT / "index_costs.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = stats
    path.write_text(json.dumps(data, indent=2))


# --------------------------------------------------------------------- 4. ask
@lru_cache(maxsize=1)
def _wiki_retriever() -> Retriever:
    pages = []
    for path in sorted(config.WIKI_DIR.glob("*.md")):
        if path.name.startswith("_") or path.name == "index.md":
            continue
        text = path.read_text(encoding="utf-8")
        title = (re.search(r"^# (.+)$", text, re.M) or [None, path.stem])[1]
        pages.append({"slug": f"wiki:{path.stem}", "title": title, "section": "wiki", "markdown": text})
    if not pages:
        raise SystemExit("data/wiki is empty: run `python -m kb.compile_wiki` first")
    return Retriever([c for p in pages for c in heading_chunks(p)], use_embeddings=False)


def answer(question: str, k: int = 6) -> dict:
    chunks = _wiki_retriever().search(question, k)
    context = "\n\n".join(f"[{c['slug']}] {c['text']}" for c in chunks)
    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in known]
    return {"answer": generate(question, context), "pages": list(dict.fromkeys(cited)),
            "wiki_pages": list(dict.fromkeys(c["slug"] for c in chunks)), "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N pages (smoke test)")
    ap.add_argument("--ask", help="answer a question from the compiled wiki")
    args = ap.parse_args()
    if args.ask:
        out = answer(args.ask)
        print(out["answer"], "\n\nwiki:", ", ".join(out["wiki_pages"]))
        sys.exit()
    print(json.dumps(build(args.limit), indent=2))
    print(f"Wrote {config.WIKI_DIR}/index.md, _lint.md and topic articles")
