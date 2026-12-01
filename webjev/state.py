"""Run state. What the decision layer sees each step is `RunState.snapshot()` in the coarse loop and
`RunState.tool_snapshot()` (the same plus the unread search results) in the tools loop."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Source:
    id: int
    title: str
    url: str
    summary: str = ""
    relevant: bool = True
    fetched: bool = False   # True if the page was opened; False if only the search snippet was used


@dataclass
class Decision:
    action: str                       # search | clarify | answer, plus read in the tools loop
    rationale: str                    # human-readable "why", shown in the UI
    confidence: float                 # confidence in the chosen action, 0-1
    evidence: float | None = None     # how well the sources support an answer, 0-1
    details: dict = field(default_factory=dict)
    decider: str = ""
    latency_s: float = 0.0


@dataclass
class Review:
    accept: bool
    rationale: str
    details: dict = field(default_factory=dict)
    latency_s: float = 0.0


@dataclass
class Pick:
    """The tools loop's choice of which unread results to read."""
    ids: list[str]                    # result ids ("R3"), most promising first
    rationale: str                    # human-readable "why", shown in the UI
    details: dict = field(default_factory=dict)
    latency_s: float = 0.0


@dataclass
class RunState:
    question: str
    clarifications: list[dict] = field(default_factory=list)   # {question, answer}
    searches: list[dict] = field(default_factory=list)         # coarse: {query, new_sources}; tools: {query, new_results}
    sources: list[Source] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)          # {step, action, confidence}
    gaps: list[str] = field(default_factory=list)
    confidence: float | None = None
    results: list[dict] = field(default_factory=list)          # tools loop: unread results {id, title, url, snippet}
    results_seen: int = 0                                      # tools loop: results ever added (for R# ids)

    def add_results(self, results: list[dict]) -> list[dict]:
        """Keep search results whose URL isn't a source or already unread; give each an id (R1, R2, ...)."""
        known = {s.url for s in self.sources} | {r["url"] for r in self.results}
        added = []
        for r in results:
            if r["url"] in known:
                continue
            known.add(r["url"])
            self.results_seen += 1
            added.append({"id": f"R{self.results_seen}", "title": r["title"], "url": r["url"],
                          "snippet": r["snippet"]})
        self.results.extend(added)
        return added

    def tool_snapshot(self, cfg) -> dict:
        """The coarse snapshot plus the unread results and the page budget (tools loop only)."""
        snap = self.snapshot(cfg)
        out = {}
        for key, value in snap.items():
            out[key] = value
            if key == "sources":
                out["unread_results"] = [dict(r) for r in self.results]
        out["budget"] = {**snap["budget"], "pages_read": len(self.sources), "max_pages": cfg.page_budget()}
        return out

    def snapshot(self, cfg) -> dict:
        return {
            "question": self.question,
            "clarifications": self.clarifications,
            "search_history": self.searches,
            "sources": [
                {"id": s.id, "title": s.title, "url": s.url, "relevant": s.relevant, "summary": s.summary}
                for s in self.sources
            ],
            "previous_actions": self.actions,
            "information_gaps": self.gaps,
            "confidence": self.confidence,
            "budget": {
                "searches_used": len(self.searches),
                "max_searches": cfg.max_searches,
                "clarifications_used": len(self.clarifications),
                "max_clarifications": cfg.max_clarifications,
            },
        }
