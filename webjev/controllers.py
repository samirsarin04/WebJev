"""The decider axis: who makes each loop's decisions.

  coarse loop (Controller):      LLMController,      JevController
  tools loop  (ToolController):  LLMToolController,  JevToolController

The LLM controllers decide WebGPT-style, with schema-constrained JSON; the Jev controllers ask Jev
(Choice + Score + Noul) and the LLM only writes text. Within a loop the decider is the only thing that
differs. The tools loop also asks its decider which unread results to read (`pick`). The tool controllers
subclass the coarse ones, so the draft review is literally the same code in all four cells.
"""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod

from . import jev as J
from .llm import LLM
from .state import Decision, Pick, Review

ACTIONS = ("search", "clarify", "answer")
TOOL_ACTIONS = ("search", "read", "clarify", "answer")


class Controller(ABC):
    """What CoarseLoop asks its decider. `name` goes in the run record and on each decision."""
    name = "controller"

    @abstractmethod
    def decide(self, snapshot: dict) -> Decision:
        """The next action (search / clarify / answer) given the agent's state."""

    @abstractmethod
    def review(self, snapshot: dict, draft: str) -> Review:
        """Accept or reject a draft answer."""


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


# --- decider "jev": Jev decides, the LLM only writes text -------------------------
DECIDE_QUESTIONS = {
    "next_action": J.choice(
        "The best next action for a web research agent answering `question`, given `sources`, "
        "`information_gaps`, `clarifications`, `previous_actions` and `budget`.",
        {
            "search": "`sources` do not yet contain enough reliable evidence to answer `question`, and "
                      "another web search is likely to close an entry in `information_gaps`.",
            "clarify": "`question` is ambiguous or underspecified in a way only the user can resolve, "
                       "and `clarifications` does not already resolve it.",
            "answer": "`sources` already support a truthful, complete answer to `question`, or further "
                      "searching is unlikely to add anything.",
        },
    ),
    "evidence": J.score(
        "How well `sources` support a truthful, complete answer to `question`.",
        [
            "No relevant evidence has been retrieved.",
            "Related material only; nothing addresses the question directly.",
            "Partial evidence: part of the question is answered, or a single weak source supports it.",
            "Good evidence: a reliable source answers the question directly, with minor gaps.",
            "Strong evidence: multiple reliable sources agree and fully answer the question.",
        ],
    ),
    "ambiguous": J.noul(
        "`question` has more than one plausible interpretation that would change the answer, and "
        "`clarifications` does not settle which one the user means."
    ),
}
REVIEW_QUESTIONS = {
    "supported": J.noul("Every factual claim in `draft_answer` is directly supported by the summaries in `sources`."),
    "responsive": J.noul("`draft_answer` directly and completely answers `question` as refined by `clarifications`."),
}


class JevController(Controller):
    def __init__(self, backend: J.JevBackend, min_answer_confidence: float = 0.5, review_threshold: float = 0.5):
        self.jev = backend
        self.min_answer_confidence = min_answer_confidence
        self.review_threshold = review_threshold

    @property
    def name(self):
        return f"jev-controller({self.jev.name})"

    def _decide_questions(self, snapshot: dict) -> dict:
        """The questions sent with the state each step."""
        return DECIDE_QUESTIONS

    def _fallback_action(self, snapshot: dict) -> str:
        """What a low-confidence "answer" becomes: gather more evidence."""
        return "search"

    def decide(self, snapshot):
        t0 = time.perf_counter()
        answers = self.jev.ask(snapshot, self._decide_questions(snapshot))
        latency = time.perf_counter() - t0

        pick, evidence, ambiguous = answers["next_action"], answers["evidence"], answers["ambiguous"]["noul"]
        action, confidence = pick["choice"], pick["confidence"]
        probs = pick["probabilities"]
        level = (evidence.get("legend") or {}).get(str(round(evidence["score"])), "")
        dist = ", ".join(f"{k} {probs[k]:.0%}" for k in sorted(probs, key=probs.get, reverse=True))
        rationale = (
            f"Jev chose {action.upper()} with confidence {confidence:.2f} ({dist}). "
            f"Evidence level {evidence['score']:.1f}: {level} "
            f"Probability the question is ambiguous: {ambiguous:.0%}."
        )
        if action == "answer" and confidence < self.min_answer_confidence:
            action = self._fallback_action(snapshot)
            instead = {"search": "searches again", "read": "reads more results"}[action]
            rationale += (f" Confidence is below the {self.min_answer_confidence:.2f} threshold for answering, "
                          f"so the agent {instead} instead.")
        return Decision(
            action=action, rationale=rationale, confidence=confidence,
            evidence=J.normalized_score(evidence), decider=self.name, latency_s=latency,
            details={"probabilities": probs, "evidence_score": evidence["score"],
                     "evidence_level": level, "ambiguity": ambiguous, "jev_choice": pick["choice"]},
        )

    def review(self, snapshot, draft):
        t0 = time.perf_counter()
        answers = self.jev.ask({**snapshot, "draft_answer": draft}, REVIEW_QUESTIONS)
        supported, responsive = answers["supported"]["noul"], answers["responsive"]["noul"]
        accept = min(supported, responsive) >= self.review_threshold
        rationale = (
            f"Jev review: claims supported by sources {supported:.0%}, answers the question {responsive:.0%} "
            f"(both must reach {self.review_threshold:.0%}). " + ("Draft accepted." if accept else "Draft rejected.")
        )
        return Review(accept=accept, rationale=rationale, latency_s=time.perf_counter() - t0,
                      details={"supported": supported, "responsive": responsive})


# === the tools loop ==================================================================
class ToolController(Controller):
    """What ToolLoop asks its decider: `decide` over search / read / clarify / answer, `pick` which unread
    results to read, and `review` (the same as the coarse loop's)."""

    @abstractmethod
    def pick(self, snapshot: dict, k: int) -> Pick:
        """Up to `k` ids from `snapshot["unread_results"]`, most promising first."""


def tool_actions(snapshot: dict) -> list[str]:
    """The tools loop's actions, without `read` when there is nothing to read or no page budget left.
    Other budget limits are left to the loop's guardrails, as in the coarse loop."""
    budget = snapshot["budget"]
    can_read = bool(snapshot.get("unread_results")) and budget["pages_read"] < budget["max_pages"]
    return [a for a in TOOL_ACTIONS if a != "read" or can_read]


def _unread_ids(snapshot: dict) -> list[str]:
    return [r["id"] for r in snapshot.get("unread_results", [])]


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


class LLMToolController(LLMController, ToolController):
    def __init__(self, llm: LLM):
        super().__init__(llm)
        self.name = f"llm-tool-controller({llm.name})"

    def _decide_prompt(self, snapshot):
        schema = {**DECIDE_SCHEMA, "properties": {**DECIDE_SCHEMA["properties"],
                                                  "action": {"type": "string", "enum": tool_actions(snapshot)}}}
        return TOOL_DECIDE_SYSTEM, schema

    def pick(self, snapshot, k):
        t0 = time.perf_counter()
        ids = _unread_ids(snapshot)
        schema = {
            "type": "object",
            "properties": {"result_ids": {"type": "array", "items": {"type": "string", "enum": ids}},
                           "rationale": {"type": "string"}},
            "required": ["result_ids", "rationale"],
            "additionalProperties": False,
        }
        out = self.llm.json("pick", PICK_SYSTEM.format(k=k), json.dumps(snapshot, ensure_ascii=False, indent=1),
                            schema, effort="medium", meta={**snapshot, "k": k})
        chosen = list(dict.fromkeys(i for i in out["result_ids"] if i in ids))[:k]   # known ids, no repeats
        return Pick(ids=chosen, rationale=out["rationale"], latency_s=time.perf_counter() - t0,
                    details={"requested": out["result_ids"]})


# --- decider "jev", tools loop -------------------------------------------------------
TOOL_ACTION_CRITERIA = {
    "search": "Neither `sources` nor `unread_results` contains enough reliable evidence to answer `question`, "
              "and a new web search is likely to close an entry in `information_gaps`.",
    "read": "`unread_results` contains results whose titles and snippets suggest that reading them would close "
            "an entry in `information_gaps`.",
    "clarify": DECIDE_QUESTIONS["next_action"]["criteria"]["clarify"],
    "answer": DECIDE_QUESTIONS["next_action"]["criteria"]["answer"],
}
RELEVANCE_LEVELS = [
    "Unrelated to `question`.",
    "Same topic, but reading it won't help answer `question`.",
    "Likely to answer part of `question` or close part of an entry in `information_gaps`.",
    "Likely to answer `question` directly.",
]


class JevToolController(JevController, ToolController):
    @property
    def name(self):
        return f"jev-tool-controller({self.jev.name})"

    def _decide_questions(self, snapshot):
        actions = tool_actions(snapshot)
        return {
            "next_action": J.choice(
                "The best next action for a web research agent answering `question`, given `sources`, "
                "`unread_results`, `information_gaps`, `clarifications`, `previous_actions` and `budget`.",
                {a: TOOL_ACTION_CRITERIA[a] for a in actions},
            ),
            "evidence": DECIDE_QUESTIONS["evidence"],
            "ambiguous": DECIDE_QUESTIONS["ambiguous"],
        }

    def _fallback_action(self, snapshot):
        return "read" if "read" in tool_actions(snapshot) else "search"

    def pick(self, snapshot, k):
        t0 = time.perf_counter()
        ids = _unread_ids(snapshot)
        questions = {
            f"rel_{i}": J.score(f"How useful reading result `{i}` in `unread_results` would be for answering "
                                f"`question`, given what `sources` already cover.", RELEVANCE_LEVELS)
            for i in ids
        }
        answers = self.jev.ask(snapshot, questions)
        scores = {i: J.normalized_score(answers[f"rel_{i}"]) for i in ids}
        ranked = sorted(ids, key=lambda i: -scores[i])          # stable: ties keep search order
        chosen = ranked[:k]
        rationale = "Jev rated these the most useful unread results: " + ", ".join(
            f"{i} ({scores[i]:.0%})" for i in chosen) + "."
        return Pick(ids=chosen, rationale=rationale, latency_s=time.perf_counter() - t0,
                    details={"scores": {i: round(s, 3) for i, s in scores.items()}})
