"""Decider "llm": the LLM makes the decisions, with schema-constrained JSON (WebGPT-style)."""
from __future__ import annotations

import json
import time

from ..llm import LLM, LLMError
from ..state import Decision, Pick, Review
from .base import (ACTIONS, CONTEXT_CRITERIA, Controller, ToolController, _unread_ids, kept_passage_ids,
                   tool_actions)


# --- decider "llm": the LLM decides everything (WebGPT-style) ----------------------
DECIDE_SYSTEM = (
    "You control a web research agent. Given the agent's state, choose its next action:\n"
    "- search: gather more information with another web search\n"
    "- clarify: ask the user a clarifying question (only when the question is genuinely ambiguous "
    "in a way only the user can resolve)\n"
    "- answer: stop searching and write the final cited answer\n"
    "Give a one- or two-sentence rationale the user will read, your confidence (0-1) that this is the "
    "right action, and how sufficient the current evidence is for a truthful answer (0-1)."
)
DECIDE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "rationale": {"type": "string"},
        "confidence": {"type": "number"},
        "evidence_sufficiency": {"type": "number"},
    },
    "required": ["action", "rationale", "confidence", "evidence_sufficiency"],
    "additionalProperties": False,
}
REVIEW_SYSTEM = (
    "You review a research agent's draft answer before it is shown to the user. Accept it only if every "
    "factual claim is supported by the listed sources and it actually answers the user's question. "
    "Give a short rationale the user will read."
)
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {"accept": {"type": "boolean"}, "rationale": {"type": "string"}},
    "required": ["accept", "rationale"],
    "additionalProperties": False,
}


def _clamp(x) -> float:
    return min(1.0, max(0.0, float(x)))


class LLMController(Controller):
    def __init__(self, llm: LLM):
        self.llm = llm
        self.name = f"llm-controller({llm.name})"

    def _decide_prompt(self, snapshot: dict) -> tuple[str, dict]:
        """The (system prompt, output schema) for the step decision."""
        return DECIDE_SYSTEM, DECIDE_SCHEMA

    def decide(self, snapshot):
        t0 = time.perf_counter()
        system, schema = self._decide_prompt(snapshot)
        out = self.llm.json("decide", system, json.dumps(snapshot, ensure_ascii=False, indent=1),
                            schema, effort="medium", meta=snapshot)
        return Decision(
            action=out["action"], rationale=out["rationale"], confidence=_clamp(out["confidence"]),
            evidence=_clamp(out["evidence_sufficiency"]), decider=self.name,
            latency_s=time.perf_counter() - t0,
        )

    def review(self, snapshot, draft):
        t0 = time.perf_counter()
        prompt = json.dumps({**snapshot, "draft_answer": draft}, ensure_ascii=False, indent=1)
        out = self.llm.json("review", REVIEW_SYSTEM, prompt, REVIEW_SCHEMA, effort="medium", meta=snapshot)
        return Review(accept=out["accept"], rationale=out["rationale"], latency_s=time.perf_counter() - t0)


# --- decider "llm", tools loop -------------------------------------------------------
TOOL_DECIDE_SYSTEM = (
    "You control a web research agent. Given the agent's state, choose its next action:\n"
    "- search: run a new web search; its results are added to unread_results without being read\n"
    "- read: open some of the unread_results and add them to sources (you choose which ones next)\n"
    "- clarify: ask the user a clarifying question (only when the question is genuinely ambiguous "
    "in a way only the user can resolve)\n"
    "- answer: stop and write the final cited answer from sources\n"
    "Give a one- or two-sentence rationale the user will read, your confidence (0-1) that this is the "
    "right action, and how sufficient the current evidence is for a truthful answer (0-1)."
)
PICK_SYSTEM = (
    "You control a web research agent that is about to read some of its unread search results. From "
    "unread_results, choose up to {k} whose titles and snippets make them most likely to help answer the "
    "question truthfully, most promising first. Give a one-sentence rationale the user will read."
)
SELECT_SYSTEM = (
    "You decide which passages of newly read web pages a research agent keeps as evidence. From new_pages, "
    "choose every passage (by id) that states a fact, figure or claim that helps answer the question, most "
    "useful first. Keep as many or as few as are useful, including none. Skip boilerplate (navigation, ads, "
    "cookie notices) and passages that only repeat what sources already contain. Give a one-sentence "
    "rationale the user will read."
)
CONTEXT_SYSTEM = (
    "You decide what a research agent's writer sees before it writes {writing}. From the passages in "
    "sources, choose up to {limit} (by id) that each {criterion}, most useful first. The writer sees only "
    "the passages you choose, plus the question and clarifications. Give a one-sentence rationale the user "
    "will read."
)
CONTEXT_WRITING = {"query": "the next web search queries", "clarify": "a clarifying question for the user",
                   "answer": "the final answer"}
CHOOSE_QUERY_SYSTEM = (
    "You control a web research agent that is about to run a web search. From candidate_queries, choose "
    "the one most likely to find evidence that sources lack, without repeating search_history. Give a "
    "one-sentence rationale the user will read."
)


class LLMToolController(LLMController, ToolController):
    def __init__(self, llm: LLM):
        super().__init__(llm)
        self.name = f"llm-tool-controller({llm.name})"

    def _decide_prompt(self, snapshot):
        schema = {**DECIDE_SCHEMA, "properties": {**DECIDE_SCHEMA["properties"],
                                                  "action": {"type": "string", "enum": tool_actions(snapshot)}}}
        return TOOL_DECIDE_SYSTEM, schema

    def _choose_ids(self, task: str, system: str, state: dict, ids: list[str], field: str,
                    limit: int | None = None, meta: dict | None = None) -> Pick:
        """Ask the LLM to choose from `ids` (schema-constrained); keep known ids, no repeats, up to `limit`.
        If the call fails (e.g. the reply was cut off twice), the choice is empty and the loop's fallback applies."""
        t0 = time.perf_counter()
        schema = {
            "type": "object",
            "properties": {field: {"type": "array", "items": {"type": "string", "enum": ids}},
                           "rationale": {"type": "string"}},
            "required": [field, "rationale"],
            "additionalProperties": False,
        }
        try:
            out = self.llm.json(task, system, json.dumps(state, ensure_ascii=False, indent=1), schema,
                                effort="medium", meta=meta if meta is not None else state)
        except LLMError as exc:
            return Pick(ids=[], rationale=f"The LLM's choice failed ({exc}).", latency_s=time.perf_counter() - t0,
                        details={"error": str(exc)})
        chosen = list(dict.fromkeys(i for i in out[field] if i in ids))[:limit]
        return Pick(ids=chosen, rationale=out["rationale"], latency_s=time.perf_counter() - t0,
                    details={"requested": out[field]})

    def pick(self, snapshot, k):
        return self._choose_ids("pick", PICK_SYSTEM.format(k=k), snapshot, _unread_ids(snapshot), "result_ids",
                                limit=k, meta={**snapshot, "k": k})

    def select_passages(self, state, pages):
        ids = [p["id"] for page in pages for p in page["passages"]]
        return self._choose_ids("select", SELECT_SYSTEM, state, ids, "passage_ids")

    def select_context(self, snapshot, purpose, limit):
        system = CONTEXT_SYSTEM.format(writing=CONTEXT_WRITING[purpose], limit=limit,
                                       criterion=CONTEXT_CRITERIA[purpose])
        return self._choose_ids("context", system, snapshot, kept_passage_ids(snapshot), "passage_ids",
                                limit=limit, meta={**snapshot, "limit": limit})

    def choose_query(self, snapshot, candidates):
        state = {**snapshot, "candidate_queries": candidates}
        return self._choose_ids("choose_query", CHOOSE_QUERY_SYSTEM, state, [c["id"] for c in candidates],
                                "query_ids", limit=1)
