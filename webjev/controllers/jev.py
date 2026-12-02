"""Decider "jev": Jev makes the decisions (Choice + Score + Noul); the LLM only writes text."""
from __future__ import annotations

import time

from .. import jev as J
from ..state import Decision, Pick, Review
from .base import CONTEXT_CRITERIA, Controller, ToolController, _unread_ids, kept_passage_ids, tool_actions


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
    review_questions = REVIEW_QUESTIONS   # the tools loop's review asks about passages instead of summaries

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
        answers = self.jev.ask({**snapshot, "draft_answer": draft}, self.review_questions)
        supported, responsive = answers["supported"]["noul"], answers["responsive"]["noul"]
        accept = min(supported, responsive) >= self.review_threshold
        rationale = (
            f"Jev review: claims supported by sources {supported:.0%}, answers the question {responsive:.0%} "
            f"(both must reach {self.review_threshold:.0%}). " + ("Draft accepted." if accept else "Draft rejected.")
        )
        return Review(accept=accept, rationale=rationale, latency_s=time.perf_counter() - t0,
                      details={"supported": supported, "responsive": responsive})


# --- decider "jev", tools loop -------------------------------------------------------
TOOL_ACTION_CRITERIA = {
    "search": "Neither `sources` nor `unread_results` contains enough reliable evidence to answer `question`, "
              "and a new web search is likely to find what is missing.",
    "read": "`unread_results` contains results whose titles and snippets suggest that reading them would add "
            "evidence `sources` is missing.",
    "clarify": DECIDE_QUESTIONS["next_action"]["criteria"]["clarify"],
    "answer": DECIDE_QUESTIONS["next_action"]["criteria"]["answer"],
}
RELEVANCE_LEVELS = [
    "Unrelated to `question`.",
    "Same topic, but reading it won't help answer `question`.",
    "Likely to answer part of `question` that `sources` do not already cover.",
    "Likely to answer `question` directly.",
]
PASSAGE_LEVELS = [
    "Unrelated to `question`, or boilerplate (navigation, ads, cookie notices).",
    "On the topic, but does not help answer `question`, or only repeats what `sources` already contain.",
    "Partly answers `question`: states a relevant fact, figure or claim.",
    "Directly answers `question`.",
]
USEFUL_LEVEL = 2   # PASSAGE_LEVELS index from which a passage is worth keeping
CONTEXT_LEVELS = ["Does not fit.", "Barely fits.", "Partly fits.", "Clearly fits."]
TOOL_REVIEW_QUESTIONS = {
    "supported": J.noul("Every factual claim in `draft_answer` is directly supported by the passages in `sources`."),
    "responsive": REVIEW_QUESTIONS["responsive"],
}


def _percentages(ids: list[str], scores: dict[str, float]) -> str:
    return ", ".join(f"{i} ({scores[i]:.0%})" for i in ids)


class JevToolController(JevController, ToolController):
    review_questions = TOOL_REVIEW_QUESTIONS

    def __init__(self, backend: J.JevBackend, min_answer_confidence: float = 0.5, review_threshold: float = 0.5,
                 passage_threshold: float = 0.5):
        super().__init__(backend, min_answer_confidence, review_threshold)
        self.passage_threshold = passage_threshold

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

    def _score_items(self, state: dict, instructions: dict[str, str], prefix: str, levels: list[str],
                     value=J.normalized_score) -> dict[str, float]:
        """One Jev request with a Score per item ({id: instruction}); returns `value(answer)` per id."""
        qid = {i: prefix + i.replace(".", "_") for i in instructions}
        answers = self.jev.ask(state, {qid[i]: J.score(text, levels) for i, text in instructions.items()})
        return {i: value(answers[qid[i]]) for i in instructions}

    def pick(self, snapshot, k):
        t0 = time.perf_counter()
        ids = _unread_ids(snapshot)
        scores = self._score_items(snapshot, {
            i: f"How useful reading result `{i}` in `unread_results` would be for answering `question`, given "
               f"what `sources` already cover." for i in ids}, "rel_", RELEVANCE_LEVELS)
        chosen = sorted(ids, key=lambda i: -scores[i])[:k]          # stable: ties keep search order
        return Pick(ids=chosen, rationale=f"Jev rated these the most useful unread results: "
                                          f"{_percentages(chosen, scores)}.",
                    latency_s=time.perf_counter() - t0, details={"scores": {i: round(s, 3) for i, s in scores.items()}})

    def select_passages(self, state, pages):
        t0 = time.perf_counter()
        ids = [p["id"] for page in pages for p in page["passages"]]
        useful = self._score_items(state, {
            i: f"How useful passage `{i}` in `new_pages` is for answering `question`, given what `sources` "
               f"already contain." for i in ids}, "passage_", PASSAGE_LEVELS,
            value=lambda a: J.p_at_least(a, USEFUL_LEVEL))
        chosen = sorted((i for i in ids if useful[i] >= self.passage_threshold), key=lambda i: -useful[i])
        rationale = (f"Jev kept {len(chosen)} of {len(ids)} passages (each needs at least a "
                     f"{self.passage_threshold:.0%} chance of partly answering the question"
                     + (f": {_percentages(chosen, useful)}" if chosen else "") + ").")
        return Pick(ids=chosen, rationale=rationale, latency_s=time.perf_counter() - t0,
                    details={"useful": {i: round(p, 3) for i, p in useful.items()}})

    def select_context(self, snapshot, purpose, limit):
        t0 = time.perf_counter()
        ids = kept_passage_ids(snapshot)
        criterion = CONTEXT_CRITERIA[purpose]
        fit = self._score_items(snapshot, {
            i: f"How well passage `{i}` in `sources` fits this need: it {criterion}." for i in ids},
            "context_", CONTEXT_LEVELS)
        chosen = sorted(ids, key=lambda i: -fit[i])[:limit]          # stable: ties keep source order
        return Pick(ids=chosen, rationale=f"Jev chose the passages that best fit the {purpose} writer's need "
                                          f"({criterion}): {_percentages(chosen, fit)}.",
                    latency_s=time.perf_counter() - t0, details={"fit": {i: round(f, 3) for i, f in fit.items()}})

    def choose_query(self, snapshot, candidates):
        t0 = time.perf_counter()
        question = J.choice(
            "The best next web search for answering `question`, given `sources` and `search_history`.",
            {c["id"]: f"Searching `{c['query']}` is most likely to find evidence `sources` lack and does not "
                      f"repeat `search_history`." for c in candidates},
        )
        answer = self.jev.ask(snapshot, {"query": question})["query"]
        probs = answer["probabilities"]
        return Pick(ids=[answer["choice"]], rationale=f"Jev chose {answer['choice']} with confidence "
                                                      f"{answer['confidence']:.2f} ({_percentages(sorted(probs, key=probs.get, reverse=True), probs)}).",
                    latency_s=time.perf_counter() - t0, details={"probabilities": probs})
