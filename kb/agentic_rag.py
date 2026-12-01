"""Part 3 — Agentic retrieval with a *sufficient context* check.

Flat RAG retrieves once and hopes. Here a cheap controller model looks at the evidence
gathered so far and decides (Joren et al., "Sufficient Context", ICLR 2025):

    sufficient?  -> answer
    otherwise    -> one more action: search(new query) | open_page(slug) | follow_links(slug)

until the evidence is sufficient or the step budget runs out.

    python -m kb.agentic_rag "Can I use the 3D view together with map mode?"
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache

from . import llm
from .crawl import load_pages
from .flat_rag import format_chunks, generate
from .retriever import get_retriever

MAX_EVIDENCE_CHARS = 14000      # what the controller and the generator get to see
PAGE_CHARS = 5000               # open_page truncates long pages

JUDGE_SYSTEM = """You control retrieval for a question-answering agent over the Graph Nexus SDK docs.
Look at the question and the evidence collected so far. Evidence is SUFFICIENT only if a careful reader
could answer EVERY part of the question from it alone, without guessing.

Reply with one JSON object and nothing else:
{"sufficient": true|false,
 "missing": "<which part of the question is not yet supported; empty if sufficient>",
 "action": "answer" | "search" | "open_page" | "follow_links",
 "arg": "<search query, or a page slug from the evidence>"}

Actions:
- search: keyword search with a NEW query (name the API symbol or feature for the missing part).
- open_page: read the full page when a snippet is cut off or a section is clearly relevant.
- follow_links: list the pages a given page links to, when the answer is probably one hop away.
- answer: only when sufficient.
Tips: multi-part questions usually need one search per part. For "does X need / support Y" questions,
look for a second page that confirms or contradicts the first. Never repeat a previous action."""


@lru_cache(maxsize=1)
def _pages() -> dict[str, dict]:
    return {p["slug"]: p for p in load_pages()}


# --------------------------------------------------------------------------- tools
def tool_search(query: str, k: int = 4) -> list[dict]:
    return [{"id": c["id"], "slug": c["slug"], "text": c["text"]} for c in get_retriever().search(query, k)]


def tool_open_page(slug: str) -> list[dict]:
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    return [{"id": f"{page['slug']}#page", "slug": page["slug"],
             "text": f"{page['title']} (full page)\n\n{page['markdown'][:PAGE_CHARS]}"}]


def tool_follow_links(slug: str) -> list[dict]:
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    lines = [f"- {s}: {_pages()[s]['title']}" for s in page["links"] if s in _pages()]
    if page.get("next") in _pages():
        lines.append(f"- {page['next']}: {_pages()[page['next']]['title']} (next page)")
    return [{"id": f"{page['slug']}#links", "slug": page["slug"],
             "text": f"Pages linked from {page['slug']}:\n" + "\n".join(lines)}]


TOOLS = {"search": tool_search, "open_page": tool_open_page, "follow_links": tool_follow_links}


def _context(evidence: dict[str, dict]) -> str:
    text = format_chunks(list(evidence.values()))
    return text[-MAX_EVIDENCE_CHARS:] if len(text) > MAX_EVIDENCE_CHARS else text


# --------------------------------------------------------------------------- agent
_ALLOWED_ACTIONS = {"answer", "search", "open_page", "follow_links"}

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

def _parse_verdict(raw: str) -> dict:
    fallback = {"sufficient": False, "missing": "", "action": "answer", "arg": ""}
    obj = _extract_json_dict(raw if isinstance(raw, str) else str(raw))
    if not isinstance(obj, dict):
        return dict(fallback)

    action = str(obj.get("action") or "").strip()
    if action not in _ALLOWED_ACTIONS:
        return dict(fallback)

    sufficient = bool(obj.get("sufficient"))
    if sufficient:
        action = "answer"

    return {
        "sufficient": sufficient,
        "missing": str(obj.get("missing") or "").strip(),
        "action": action,
        "arg": str(obj.get("arg") or "").strip(),
    }

def judge(question: str, evidence: dict[str, dict], history: list[dict]) -> dict:
    """Ask the fast model for a sufficiency verdict + next action. Always returns a dict with
    keys sufficient (bool), missing (str), action (str), arg (str)."""
    prev_actions = [
        {
            "step": i + 1,
            "action": h.get("action"),
            "arg": h.get("arg"),
            "sufficient": h.get("sufficient"),
            "missing": h.get("missing", ""),
        }
        for i, h in enumerate(history)
    ]

    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Previous actions:\n{json.dumps(prev_actions, ensure_ascii=False)}\n\n"
        f"Evidence so far:\n{_context(evidence) or '(empty)'}"
    )

    try:
        raw = llm.chat(user_prompt, system=JUDGE_SYSTEM, tier="fast", max_tokens=400)
    except Exception:
        return {
            "sufficient": False,
            "missing": "Judge call failed; falling back to safe stop.",
            "action": "answer",
            "arg": "",
        }

    verdict = _parse_verdict(raw if isinstance(raw, str) else str(raw))
    if verdict["action"] == "search" and not verdict["arg"]:
        verdict["arg"] = question
    return verdict

def answer(question: str, max_steps: int = 4) -> dict:
    """Run the loop. Returns {answer, pages, steps, sufficient, trace, context_tokens}.

    1. Start with tool_search(question).
    2. Up to max_steps times: verdict = judge(...); append it to the trace; stop if it says answer;
       otherwise run TOOLS[action](arg) and add new items to the evidence (dedupe by id).
       If an action adds nothing new, stop (the agent is stuck).
    3. generate(question, context). Record whether the last verdict was sufficient: that is the
       signal for *selective generation* (you may abstain when it is False).
    """
    evidence: dict[str, dict] = {}
    trace: list[dict] = []
    seen_calls: set[tuple[str, str]] = set()

    def add_items(items: list[dict]) -> int:
        added = 0
        for item in items:
            cid = item.get("id")
            if cid and cid not in evidence:
                evidence[cid] = item
                added += 1
        return added

    add_items(tool_search(question))

    steps_taken = 0
    for _ in range(max_steps):
        verdict = judge(question, evidence, trace)
        trace.append(verdict)
        steps_taken += 1

        if verdict["action"] == "answer" or verdict["sufficient"]:
            verdict["added"] = 0 
            break

        action = verdict["action"]
        arg = verdict["arg"]
        call_key = (action, arg.strip().lower())

        # Tránh lặp lại đúng một hành động + tham số đã chạy
        if call_key in seen_calls or action not in TOOLS:
            break
        seen_calls.add(call_key)

        new_items = TOOLS[action](arg)
        added = add_items(new_items)
        verdict["added"] = added
        if added == 0:
            break

    sufficient = bool(trace[-1]["sufficient"]) if trace else False
    context = _context(evidence)

    gen_question = question
    if not sufficient:
        gen_question = (
            f"{question}\n\n"
            "(Note: The retrieved evidence may be incomplete. If the documentation does not "
            "clearly cover this, state 'The documentation does not cover this'.)"
        )

    out = generate(gen_question, context)
    if isinstance(out, dict):
        answer_text = out.get("answer", "")
        context_tokens = out.get("context_tokens", max(1, len(context) // 4))
    else:
        answer_text = str(out)
        context_tokens = max(1, len(context) // 4)

    pages: list[str] = []
    for item in evidence.values():
        slug = item.get("slug")
        if slug and slug not in pages:
            pages.append(slug)

    return {
        "answer": answer_text,
        "pages": pages,
        "steps": steps_taken,
        "sufficient": sufficient,
        "trace": trace,
        "context_tokens": context_tokens,
    }


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Can I use the 3D view together with map mode?"
    out = answer(q)
    for i, t in enumerate(out["trace"], 1):
        print(f"step {i}: sufficient={t['sufficient']} -> {t['action']}({t['arg']})  missing: {t['missing'][:80]}")
    print("\n" + out["answer"])
    print("\npages:", ", ".join(out["pages"]))
    print(json.dumps({k: out[k] for k in ("steps", "sufficient", "context_tokens")}))
