"""Part 2a — Chunking.

Two strategies so you can *measure* the difference in the benchmark:

  fixed    - sliding window of N characters (the naive baseline, provided)
  heading  - one chunk per markdown section, prefixed with a breadcrumb
             "Page title > H2 > H3" so a chunk still makes sense out of context (you write it)

Every chunk is a dict:
    {"id": "graph-nexus-features-pdf-export#3", "slug": ..., "title": ..., "section": ...,
     "breadcrumb": "PDF Export > Dependencies", "text": "PDF Export > Dependencies\n\nNone. ..."}
"""
from __future__ import annotations

import re

from .crawl import load_pages

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^```")


def fixed_chunks(page: dict, size: int = 1200, overlap: int = 200) -> list[dict]:
    """Naive baseline: cut the page body every `size` characters with `overlap`."""
    body = page["markdown"]
    out, start, i = [], 0, 0
    while start < len(body):
        text = body[start:start + size]
        out.append(_chunk(page, i, page["title"], text))
        i += 1
        start += size - overlap
    return out


def heading_chunks(page: dict, max_chars: int = 2000) -> list[dict]:
    """One chunk per section, text prefixed with its breadcrumb.

    Rules:
      * A heading line (`## Foo`) starts a new section. Lines inside ``` code fences are
        never headings (code comments often start with '#').
      * The breadcrumb is the page title followed by the *current* H2/H3/... path, e.g.
        "Combos > Arrangements > Lens". The H1 is the page title, do not repeat it.
      * Skip sections whose body (without the breadcrumb) is empty.
      * If a section is longer than `max_chars`, split it on blank lines into pieces of at
        most ~max_chars, each piece keeping the same breadcrumb.
      * Chunk text = breadcrumb + "\\n\\n" + body. Use _chunk() to build the dict.
    """
    title = page["title"]
    lines = page["markdown"].splitlines()
    out: list[dict] = []
    chunk_idx = 0

    in_fence = False
    # Lưu các heading cấp >= 2 dưới dạng [(level, heading_text), ...]
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []

    def make_breadcrumb() -> str:
        parts = [title] + [h_text for _, h_text in heading_stack]
        return " > ".join(p for p in parts if p)

    def split_body(body_text: str) -> list[str]:
        # Tách đoạn theo dòng trống, giữ nguyên cấu trúc đoạn văn / code block bên trong đoạn
        paragraphs = re.split(r"\n\s*\n", body_text.strip())
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        if not paragraphs:
            return []

        pieces: list[str] = []
        current_piece = ""
        for para in paragraphs:
            candidate = f"{current_piece}\n\n{para}" if current_piece else para
            if current_piece and len(candidate) > max_chars:
                pieces.append(current_piece)
                current_piece = para
            else:
                current_piece = candidate
        if current_piece:
            pieces.append(current_piece)
        return pieces

    def flush_section() -> None:
        nonlocal chunk_idx, current_lines
        raw_body = "\n".join(current_lines).strip()
        current_lines = []
        if not raw_body:
            return

        breadcrumb = make_breadcrumb()
        prefix = f"{breadcrumb}\n\n"
        effective_max = max(200, max_chars - len(prefix))

        bodies = [raw_body] if len(raw_body) <= effective_max else split_body(raw_body)
        for piece in bodies:
            if piece.strip():
                out.append(_chunk(page, chunk_idx, breadcrumb, f"{prefix}{piece}"))
                chunk_idx += 1

    for line in lines:
        if _FENCE.match(line.lstrip()):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        if not in_fence:
            m = _HEADING.match(line)
            if m:
                flush_section()
                level = len(m.group(1))
                heading_text = m.group(2).strip()
                if level == 1:
                    # H1 là page title, không lặp lại trong breadcrumb
                    heading_stack = []
                else:
                    # Loại bỏ các heading có level >= level hiện tại để cập nhật đúng phân cấp
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, heading_text))
                continue

        current_lines.append(line)

    flush_section()
    return out

def _chunk(page: dict, i: int, breadcrumb: str, text: str) -> dict:
    return {"id": f"{page['slug']}#{i}", "slug": page["slug"], "title": page["title"],
            "section": page.get("section", ""), "breadcrumb": breadcrumb, "text": text}


def build_chunks(strategy: str = "heading", pages: list[dict] | None = None) -> list[dict]:
    pages = pages if pages is not None else load_pages()
    fn = heading_chunks if strategy == "heading" else fixed_chunks
    return [c for p in pages for c in fn(p)]


if __name__ == "__main__":
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy)
        sizes = sorted(len(c["text"]) for c in chunks)
        print(f"{strategy:8s} {len(chunks):5d} chunks, median {sizes[len(sizes) // 2]} chars, max {sizes[-1]}")
    sample = [c for c in build_chunks("heading") if c["slug"].endswith("pdf-export")][:3]
    for c in sample:
        print("\n---", c["id"], "|", c["breadcrumb"], "\n", c["text"][:300])
