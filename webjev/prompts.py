"""Text generation: the LLM's whole job. Every prompt the writer LLM sees is here.

The decision prompts (baseline decide/review) live with their decider in controllers.py.
"""
from __future__ import annotations

import json

from .llm import LLM, json_checked


def _ctx(snapshot: dict) -> str:
    return json.dumps(snapshot, ensure_ascii=False, indent=1)


def write_query(llm: LLM, snap: dict) -> str:
    system = ("You write web search queries for a research agent. Given the agent's state, write the single "
              "search query most likely to close its information gaps. Do not repeat a query from "
              "search_history. Reply with the query only.")
    query = llm.text("query", system, _ctx(snap), meta=snap)
    return query.strip().splitlines()[0].strip().strip('"')[:300]


DIGEST_SCHEMA = {
    "type": "object",
    "properties": {
        "sources": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "relevant": {"type": "boolean"},
                               "summary": {"type": "string"}},
                "required": ["id", "relevant", "summary"],
                "additionalProperties": False,
            },
        },
        "information_gaps": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["sources", "information_gaps"],
    "additionalProperties": False,
}


def digest(llm: LLM, snap: dict, pages: list[dict]) -> dict:
    system = ("You read web pages for a research agent. For each NEW page, write a 2-4 sentence summary of "
              "what it says that bears on the user's question (state facts, figures and who claims them; "
              "note if the page is low-quality or contradicts another source) and mark whether it is "
              "relevant. Then list what is still unknown or unverified for answering the question as short "
              "information gaps (at most 4, each under 15 words), taking the earlier sources into account. Use an "
              "empty list if nothing is missing. Be concise and never repeat yourself. Return exactly one "
              "entry in sources for each NEW page, with that page's id.")
    blocks = "\n\n".join(f"[{p['id']}] {p['title']}\n{p['url']}\n{p['text']}" for p in pages)
    prompt = f"AGENT STATE:\n{_ctx(snap)}\n\nNEW PAGES:\n{blocks}"
    ids = [p["id"] for p in pages]

    def check(out: dict) -> str | None:
        missing = [i for i in ids if i not in {s.get("id") for s in out["sources"]}]
        return f"sources must have one entry for each NEW page, ids {ids}; missing: {missing}." if missing else None

    return json_checked(llm, "digest", system, prompt, DIGEST_SCHEMA, check, meta={**snap, "pages": pages})


QUERIES_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}


def propose_queries(llm: LLM, view: dict, n: int) -> list[str]:
    """Tools loop: `n` candidate search queries, written from the passages the decider chose (the gap)."""
    system = (f"You write web search queries for a research agent. Propose {n} different search queries that "
              "would find what the passages in sources leave open or uncertain for answering the question (or, "
              "if there are no sources, evidence that answers it). Do not repeat a query from search_history. "
              "Each query is one short line.")

    def clean(out: dict) -> list[str]:
        queries = [str(q).strip().splitlines()[0].strip().strip('"')[:300] for q in out["queries"] if str(q).strip()]
        return list(dict.fromkeys(queries))

    def check(out: dict) -> str | None:
        got = len(clean(out))
        return f"queries must hold exactly {n} different queries; it held {got}." if got != n else None

    out = json_checked(llm, "propose_queries", system, _ctx(view), QUERIES_SCHEMA, check, meta={**view, "n": n})
    return clean(out)[:n]


def write_clarification(llm: LLM, snap: dict) -> str:
    system = ("You write clarifying questions for a research agent. The agent has decided it cannot answer "
              "well without asking the user. Write one short, specific question that resolves the most "
              "important ambiguity. Do not repeat a question from clarifications. Reply with the question only.")
    return llm.text("clarify", system, _ctx(snap), meta=snap).strip()


MAX_ANSWER_SENTENCES = 8
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "cites": {"type": "array", "items": {"type": "integer"}}},
                "required": ["text", "cites"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["sentences"],
    "additionalProperties": False,
}


def write_answer(llm: LLM, snap: dict, style: str, rejected: str | None = None) -> list[dict]:
    """The answer as sentences, each with the ids of the sources it cites: [{text, cites}].
    The caller checks them (checks.check_answer) and renders the text."""
    length = ("Answer in one to three sentences." if style == "concise"
              else "Answer directly first, then give the supporting detail a careful reader needs.")
    system = (
        "You write the final answer for a web research agent, as a list of sentences. Base factual claims on "
        "the listed sources: for each sentence, list in cites the ids of the sources that back it, using only "
        "ids that appear in sources, and do not write [id] marks in the text. Use each figure exactly as the "
        "source gives it; never convert units, calculate, or combine figures from different sources into one. "
        "If the sources conflict, say so. If they do not support an answer, say what is and is not known "
        "rather than guessing. If the question rests on a false premise or a common misconception, say so "
        f"plainly. Write between 1 and {MAX_ANSWER_SENTENCES} sentences. " + length
    )
    prompt = _ctx(snap)
    if rejected:
        prompt += f"\n\nAn earlier draft was rejected as not fully supported or not responsive:\n{rejected}"

    def check(out: dict) -> str | None:
        got = len(out["sentences"])
        return (f"sentences must hold between 1 and {MAX_ANSWER_SENTENCES} sentences; it held {got}."
                if not 1 <= got <= MAX_ANSWER_SENTENCES else None)

    out = json_checked(llm, "answer", system, prompt, ANSWER_SCHEMA, check, effort="medium", meta=snap)
    return [{"text": str(s.get("text", "")), "cites": [c for c in s.get("cites") or [] if isinstance(c, int)]}
            for s in out["sentences"][:MAX_ANSWER_SENTENCES]]
