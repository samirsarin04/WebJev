"""Code checks on the answer the writer LLM produces, the same in every cell (PREMISE.md, condition 2).

- Citations: a sentence may only cite sources the writer was shown.
- Figures: a sentence may only use numbers that appear in the evidence of the sources it cites (or in the
  question and clarifications), so a small model can't convert units, add figures up, or blend numbers
  from different sources. The evidence is a source's summary (coarse loop) or its kept passages (tools loop).
"""
from __future__ import annotations

import re

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CITE_MARK = re.compile(r"\s*\[\d+\]")


def numbers(text: str) -> set[str]:
    """The numbers in `text` without thousands separators or trailing zeros, e.g. {"1431000", "14.7"}.
    Years (1800-2100) are left out: they are dates, not figures, and are often written differently."""
    found = set()
    for raw in _NUMBER.findall(text):
        n = raw.replace(",", "").rstrip(".")
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        if n.isdigit() and len(n) == 4 and 1800 <= int(n) <= 2100:
            continue
        found.add(n)
    return found


def evidence(source: dict) -> str:
    """The text a source contributes to the writer's view: its passages (tools loop) or summary (coarse)."""
    if source.get("passages") is not None:
        return " ".join(p["text"] for p in source["passages"])
    return source.get("summary", "")


def check_answer(sentences: list[dict], view: dict) -> tuple[list[dict], list[str]]:
    """Check a draft's sentences ({text, cites}) against the writer's `view`.

    Cites to sources not in the view are removed. A sentence is dropped if it uses a number that is not in
    the evidence of the sources it cites (of any source in the view when it cites none), the question or
    the clarifications. Returns (kept sentences, why each dropped one was dropped).
    """
    by_id = {s["id"]: evidence(s) for s in view.get("sources", [])}
    allowed = " ".join([view.get("question", "")] + [c.get("answer", "") for c in view.get("clarifications", [])])
    kept, dropped = [], []
    for s in sentences:
        text = _CITE_MARK.sub("", s["text"]).strip()
        if not text:
            continue
        cites = list(dict.fromkeys(c for c in s["cites"] if c in by_id))
        backing = " ".join(by_id[c] for c in cites) if cites else " ".join(by_id.values())
        unbacked = numbers(text) - numbers(backing + " " + allowed)
        if unbacked:
            where = "its cited sources" if cites else "any source"
            dropped.append(f"uses {', '.join(sorted(unbacked))}, not found in {where}: {text[:160]!r}")
            continue
        kept.append({"text": text, "cites": cites})
    return kept, dropped


def render(sentences: list[dict]) -> str:
    """Sentences as answer text, each followed by its citations: "The U.S. ... [1][2] Finland ... [3]"."""
    return " ".join(f"{s['text']} {''.join(f'[{c}]' for c in s['cites'])}".strip() for s in sentences)
