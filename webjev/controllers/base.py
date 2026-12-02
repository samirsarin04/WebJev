"""The controller interfaces: what each loop asks its decider, and helpers both deciders share."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..state import Decision, Pick, Review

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


# === the tools loop ==================================================================
class ToolController(Controller):
    """What ToolLoop asks its decider: `decide` over search / read / clarify / answer and `review`, plus every
    decision inside those actions. Ids are result ids ("R3"), passage ids ("3.2": source 3, passage 2) and
    candidate query ids ("Q1")."""

    @abstractmethod
    def pick(self, snapshot: dict, k: int) -> Pick:
        """Up to `k` ids from `snapshot["unread_results"]`, most promising first."""

    @abstractmethod
    def select_passages(self, state: dict, pages: list[dict]) -> Pick:
        """Which passages of newly read pages to keep: any number, including none or all.
        `state` has `question`, `clarifications`, `sources` (what is already kept) and `new_pages`."""

    @abstractmethod
    def select_context(self, snapshot: dict, purpose: str, limit: int) -> Pick:
        """Up to `limit` kept passages for one writer to see, most useful first. `purpose` is a key of
        CONTEXT_CRITERIA: "query", "clarify" or "answer"."""

    @abstractmethod
    def choose_query(self, snapshot: dict, candidates: list[dict]) -> Pick:
        """One candidate query ({id, query}) to run, judged against the agent's state."""


def tool_actions(snapshot: dict) -> list[str]:
    """The tools loop's actions, without `read` when there is nothing to read or no page budget left.
    Other budget limits are left to the loop's guardrails, as in the coarse loop."""
    budget = snapshot["budget"]
    can_read = bool(snapshot.get("unread_results")) and budget["pages_read"] < budget["max_pages"]
    return [a for a in TOOL_ACTIONS if a != "read" or can_read]


def _unread_ids(snapshot: dict) -> list[str]:
    return [r["id"] for r in snapshot.get("unread_results", [])]


def kept_passage_ids(snapshot: dict) -> list[str]:
    """Every passage the agent has kept, in source order."""
    return [p["id"] for s in snapshot["sources"] for p in (s.get("passages") or [])]


# What each writer's context should contain (both deciders judge passages by the same criterion).
CONTEXT_CRITERIA = {
    "query": "is relevant to `question` but leaves something open or uncertain that a web search could resolve",
    "clarify": "shows how `question` could be read in more than one way, or what the user would need to specify",
    "answer": "helps answer `question`",
}
