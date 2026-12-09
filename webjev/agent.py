"""The research agents. A system is chosen by two parameters, one per experimental axis:

  decider  "llm" | "jev"       who makes the control decisions (controllers.py)
  loop     "coarse" | "tools"  which actions exist: search / clarify / answer (each search reads the top
                               results), or search / read / clarify / answer (the decider picks what to read)

            coarse loop                 tools loop
  llm       WebGPT-style baseline       LLM with tools (the control for Option 2)
  jev       Option 1                    Option 2

A loop is an `Agent` subclass in LOOPS; the controller for each (loop, decider) pair is in CONTROLLERS.
Within a loop the decider is the only thing that differs. Separately, `Parts` is what an agent runs on:
one LLM, one Search and (for the Jev decider) one Jev backend, each real or mock, built by `build_parts`.
The LLM writes all text (prompts.py); with the Jev decider it makes no control-flow decisions.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import Config
from .controllers import (Controller, JevController, JevToolController, LLMController, LLMToolController,
                          ToolController, kept_passage_ids)
from .jev import Jev, JevBackend, MockJev
from .llm import LLM, AnthropicLLM, LLMError, MockLLM, OllamaLLM, OpenAILLM
from . import checks, tools
from .prompts import write_answer
from .search import Search, make_search
from .state import Pick, RunState


# --- what an agent runs on ---------------------------------------------------------
@dataclass
class Parts:
    llm: LLM
    search: Search
    jev: JevBackend | None = None


def make_llm(cfg: Config) -> LLM:
    if cfg.offline:
        return MockLLM()
    provider, model = cfg.resolved_llm()
    if provider == "ollama":
        return OllamaLLM(model)
    return OpenAILLM(model) if provider == "openai" else AnthropicLLM(model)


def make_jev(cfg: Config) -> JevBackend:
    """The real Jev API, or the mock when offline. Raises JevError if TYPESAFE_API_KEY is not set."""
    return MockJev() if cfg.offline else Jev(cfg.jev_url, cfg.jev_model)


def build_parts(cfg: Config, needs_jev: bool) -> Parts:
    llm, search = make_llm(cfg), make_search(cfg)
    return Parts(llm, search, make_jev(cfg) if needs_jev else None)


def describe_backends(cfg: Config) -> dict:
    """What would be used right now (for the UI banner and eval header)."""
    info = {"llm": "mock-llm" if cfg.offline else cfg.resolved_llm()[1]}
    try:
        info["search"] = make_search(cfg).name
    except Exception as exc:
        info["search"] = f"unavailable ({exc})"
    if cfg.offline:
        info["jev"] = "mock-jev"
    else:
        info["jev"] = f"Jev API ({cfg.jev_model})"
        if not os.environ.get("TYPESAFE_API_KEY"):
            info["jev"] += ", TYPESAFE_API_KEY not set: the Jev decider will fail"
    return info


# --- which system runs -------------------------------------------------------------
class Agent(ABC):
    """One loop (a value of the loop axis), run with a given decider.

    `run` is shared by every loop: setup, metrics, error handling, logging. `_loop` is what differs.
    """
    loop: str

    def __init__(self, cfg: Config | None = None, decider: str = "jev"):
        if (self.loop, decider) not in CONTROLLERS:
            raise ValueError(f"no controller for loop {self.loop!r} with decider {decider!r}")
        self.cfg = cfg or Config.from_env()
        self.decider = decider

    def run(self, question: str, ask_user: Callable[[str], str] | None = None,
            on_event: Callable[[dict], None] | None = None, save: bool = True) -> dict:
        """Run one question. `ask_user(question) -> answer` enables clarification requests."""
        cfg = self.cfg
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        st = RunState(question=question)
        events: list[dict] = []
        t0 = time.perf_counter()
        m = dict(searches=0, pages_visited=0, search_answer_cycles=0, clarification_requests=0,
                 answer_attempts=0, steps=0, decision_time_s=0.0, user_wait_s=0.0)

        def emit(type_: str, **data):
            event = {"type": type_, "t": round(time.perf_counter() - t0, 2), **data}
            events.append(event)
            if on_event:
                on_event(event)

        parts, controller, final, error = None, None, None, None
        try:
            parts = build_parts(cfg, needs_jev=self.decider == "jev")
            if cfg.censor_ngram:
                parts.search.censor(question, cfg.censor_ngram)
            controller = CONTROLLERS[(self.loop, self.decider)](parts, cfg)
            final = self._loop(parts, controller, st, m, emit, ask_user)
        except Exception as exc:  # surface any backend failure in the trace instead of losing the run
            error = f"{type(exc).__name__}: {exc}"
            emit("error", message=error)

        wall = time.perf_counter() - t0
        m["time_to_answer_s"] = round(wall, 2)                     # wall clock, includes waiting on the user
        m["agent_time_s"] = round(wall - m["user_wait_s"], 2)      # excludes waiting on the user
        m["decision_time_s"] = round(m["decision_time_s"], 3)
        m["user_wait_s"] = round(m["user_wait_s"], 2)
        if parts:
            m.update(llm_calls=parts.llm.calls, llm_input_tokens=parts.llm.input_tokens,
                     llm_output_tokens=parts.llm.output_tokens, jev_calls=parts.jev.calls if parts.jev else 0)
        record = {
            "id": run_id, "question": question, "decider": self.decider, "loop": self.loop,
            "backends": {"controller": controller.name if controller else None, "llm": parts.llm.name,
                         "search": parts.search.name} if parts else {},
            "answer": final, "error": error, "metrics": m,
            "sources": [vars(s) for s in st.sources], "clarifications": st.clarifications,
            "events": events, "config": cfg.public(),
        }
        if final is not None:
            emit("final", answer=final, sources=record["sources"], metrics=m, backends=record["backends"])
        if save:
            save_run(record, cfg)
        return record

    @abstractmethod
    def _loop(self, parts: Parts, controller: Controller, st: RunState, m: dict,
              emit: Callable[..., None], ask_user: Callable[[str], str] | None) -> str | None:
        """Research `st.question`, updating `st` and the metrics `m`, and return the final answer."""


class CoarseLoop(Agent):
    """loop="coarse": search / clarify / answer. Each search reads the top new results (tools.search)."""
    loop = "coarse"

    def _loop(self, parts, controller, st, m, emit, ask_user):
        cfg = self.cfg
        final, draft = None, None
        searches_since_draft, rejected = 0, False
        for step in range(1, cfg.max_steps + 1):
            m["steps"] = step
            snap = st.snapshot(cfg)
            decision = controller.decide(snap)
            m["decision_time_s"] += decision.latency_s
            action, override = _guard(decision.action, st, cfg, step, ask_user is not None,
                                      need_new_evidence=rejected and searches_since_draft == 0)
            st.confidence = decision.evidence
            st.actions.append({"step": step, "action": action, "confidence": round(decision.confidence, 3)})
            emit("decision", step=step, action=action, chosen=decision.action, override=override,
                 why=decision.rationale, confidence=round(decision.confidence, 3),
                 evidence=None if decision.evidence is None else round(decision.evidence, 3),
                 details=decision.details, decider=decision.decider, latency_s=round(decision.latency_s, 3))

            if action == "search":
                found = tools.search(parts.llm, parts.search, st, cfg, snap)
                m["searches"] += 1
                m["pages_visited"] += found.pages_read
                searches_since_draft += 1
                emit("search", step=step, query=found.query, results=found.n_results, gaps=st.gaps,
                     sources=found.new_sources, unsummarized=found.unsummarized)

            elif action == "clarify":
                _clarify_step(parts, snap, st, m, emit, ask_user, step)

            else:
                draft, accepted = _draft_step(parts, controller, cfg, snap, st, m, emit, step, draft, rejected,
                                              gathered_since_draft=searches_since_draft > 0,
                                              can_gather=len(st.searches) < cfg.max_searches)
                searches_since_draft = 0
                if not accepted:
                    rejected = True
                    continue
                final = draft
                break
        if final is None:
            final = draft or _write_answer(parts, cfg, st.snapshot(cfg))[0]
        return final


class ToolLoop(Agent):
    """loop="tools": search / read / clarify / answer. A search only lists results (R1, R2, ...); the decider
    then chooses when to read and which unread results to open.

    The decider makes every decision inside the actions too (PREMISE.md): which results to read, which
    passages of a page to keep, which kept passages each writer sees, and which candidate query to run.
    The decider sees `st.tool_snapshot()` (with the unread results and page budget); each writer sees only
    `st.writer_view()` of the passages the decider chose for it. Budgets match the coarse loop's: the same
    searches, pages (`cfg.page_budget()`), clarifications, drafts and steps.
    """
    loop = "tools"

    def _loop(self, parts, controller: ToolController, st, m, emit, ask_user):
        cfg = self.cfg
        m["reads"] = 0
        final, draft = None, None
        gathered_since_draft, rejected = 0, False
        for step in range(1, cfg.max_steps + 1):
            m["steps"] = step
            snap, wsnap = st.tool_snapshot(cfg), st.snapshot(cfg)   # decider's view, writer's view
            decision = controller.decide(snap)
            m["decision_time_s"] += decision.latency_s
            action, override = _guard_tools(decision.action, st, cfg, step, ask_user is not None,
                                            need_new_evidence=rejected and gathered_since_draft == 0)
            st.confidence = decision.evidence
            st.actions.append({"step": step, "action": action, "confidence": round(decision.confidence, 3)})
            emit("decision", step=step, action=action, chosen=decision.action, override=override,
                 why=decision.rationale, confidence=round(decision.confidence, 3),
                 evidence=None if decision.evidence is None else round(decision.evidence, 3),
                 details=decision.details, decider=decision.decider, latency_s=round(decision.latency_s, 3))

            if action == "search":
                view, context = self._writer_context(controller, st, m, "query")
                q = tools.run_chosen_query(parts.llm, controller.choose_query, parts.search, st, cfg, view, wsnap)
                m["decision_time_s"] += q.choice.latency_s
                new = st.add_results(q.new_results)
                st.searches.append({"query": q.query, "new_results": [r["id"] for r in new]})
                m["searches"] += 1
                gathered_since_draft += 1
                if not new:
                    st.gaps.append(f"The search '{q.query}' returned no new results.")
                emit("search", step=step, query=q.query, results=len(q.results), gaps=st.gaps, sources=[],
                     new_results=new, candidates=q.candidates, query_why=q.choice.rationale,
                     context=context.ids, context_why=context.rationale)

            elif action == "read":
                k = min(cfg.pages_per_search, cfg.page_budget() - len(st.sources))
                pick = controller.pick(snap, k)
                m["decision_time_s"] += pick.latency_s
                unread = {r["id"]: r for r in st.results}
                ids, pick_override = [i for i in pick.ids if i in unread][:k], None
                if not ids:
                    ids = [r["id"] for r in st.results[:k]]
                    pick_override = "The decider picked no unread result, so the agent reads the first ones."
                st.results = [r for r in st.results if r["id"] not in ids]
                read = tools.read_passages(controller.select_passages, parts.search, st, cfg, wsnap,
                                           [unread[i] for i in ids])
                m["reads"] += 1
                m["pages_visited"] += read.pages_read
                m["decision_time_s"] += read.selection.latency_s
                gathered_since_draft += 1
                emit("read", step=step, picked=ids, why=pick.rationale, override=pick_override,
                     details=pick.details, latency_s=round(pick.latency_s, 3),
                     sources=[vars(s) for s in read.sources], gaps=st.gaps, kept=read.selection.ids,
                     kept_why=read.selection.rationale, kept_details=read.selection.details)

            elif action == "clarify":
                view, context = self._writer_context(controller, st, m, "clarify")
                _clarify_step(parts, view, st, m, emit, ask_user, step, context=context)

            else:
                view, context = self._writer_context(controller, st, m, "answer")
                can_gather = len(st.searches) < cfg.max_searches or _can_read(st, cfg)
                draft, accepted = _draft_step(parts, controller, cfg, wsnap, st, m, emit, step, draft, rejected,
                                              gathered_since_draft=gathered_since_draft > 0, can_gather=can_gather,
                                              view=view, context=context)
                gathered_since_draft = 0
                if not accepted:
                    rejected = True
                    continue
                final = draft
                break
        if final is None:
            final = draft or _write_answer(parts, cfg, self._writer_context(controller, st, m, "answer")[0])[0]
        return final

    def _writer_context(self, controller: ToolController, st: RunState, m: dict, purpose: str) -> tuple[dict, Pick]:
        """The decider picks which kept passages a writer sees ("query", "clarify" or "answer").
        Returns the writer's view and the decider's choice. With no passages kept yet there is nothing to choose."""
        snap = st.snapshot(self.cfg)
        if not kept_passage_ids(snap):
            return st.writer_view([], with_history=purpose == "query"), Pick(
                ids=[], rationale="No passages are kept yet, so the writer sees only the question and clarifications.")
        context = controller.select_context(snap, purpose, self.cfg.writer_passages)
        m["decision_time_s"] += context.latency_s
        return st.writer_view(context.ids, with_history=purpose == "query"), context


# --- the two axes ------------------------------------------------------------------
DECIDERS = ("llm", "jev")
LOOPS: dict[str, type[Agent]] = {"coarse": CoarseLoop, "tools": ToolLoop}
CONTROLLERS: dict[tuple[str, str], Callable[[Parts, Config], Controller]] = {
    ("coarse", "llm"): lambda parts, cfg: LLMController(parts.llm),
    ("coarse", "jev"): lambda parts, cfg: JevController(parts.jev, cfg.min_answer_confidence,
                                                        cfg.review_threshold),
    ("tools", "llm"): lambda parts, cfg: LLMToolController(parts.llm),
    ("tools", "jev"): lambda parts, cfg: JevToolController(parts.jev, cfg.min_answer_confidence,
                                                           cfg.review_threshold, cfg.passage_threshold),
}


def run(question: str, decider: str = "jev", loop: str = "coarse", cfg: Config | None = None,
        ask_user: Callable[[str], str] | None = None,
        on_event: Callable[[dict], None] | None = None, save: bool = True) -> dict:
    """Run one question with the given decider and loop."""
    if decider not in DECIDERS:
        raise ValueError(f"decider must be one of {DECIDERS}")
    if loop not in LOOPS:
        raise ValueError(f"loop must be one of {tuple(LOOPS)}")
    return LOOPS[loop](cfg, decider).run(question, ask_user=ask_user, on_event=on_event, save=save)


# --- shared by the agents ----------------------------------------------------------
def _clarify_step(parts: Parts, snap: dict, st: RunState, m: dict, emit: Callable[..., None],
                  ask_user: Callable[[str], str], step: int, context: Pick | None = None) -> None:
    """The clarify action: write a question from `snap`, ask the user, record the reply. The tools loop
    passes the writer view the decider chose (`context` records that choice); the coarse loop the full state."""
    def asked(question: str):
        m["clarification_requests"] += 1
        emit("clarify_request", step=step, question=question,
             **({"context": context.ids, "context_why": context.rationale} if context else {}))

    got = tools.clarify(parts.llm, snap, ask_user, on_question=asked)
    m["user_wait_s"] += got.waited_s
    st.clarifications.append({"question": got.question, "answer": got.reply})
    emit("clarify_answer", step=step, answer=got.reply)


NO_SUPPORT = "The sources found don't support a confident answer to this question."


def _write_answer(parts: Parts, cfg: Config, view: dict, rejected: str | None = None) -> tuple[str, list[str]]:
    """Write the answer from `view` as cited sentences, drop those that fail the code checks
    (checks.check_answer), and render the rest. Returns (answer text, why each sentence was dropped).
    The same in every cell."""
    try:
        sentences = write_answer(parts.llm, view, cfg.answer_style, rejected=rejected)
    except LLMError as exc:   # e.g. cut off twice: report it as the draft instead of ending the run
        return NO_SUPPORT, [f"the writer failed: {exc}"]
    if not sentences:
        return NO_SUPPORT, ["the writer returned no sentences, even when asked again"]
    kept, dropped = checks.check_answer(sentences, view)
    return checks.render(kept) or NO_SUPPORT, dropped


def _draft_step(parts: Parts, controller: Controller, cfg: Config, snap: dict, st: RunState, m: dict,
                emit: Callable[..., None], step: int, prev_draft: str | None, rejected: bool,
                gathered_since_draft: bool, can_gather: bool, view: dict | None = None,
                context: Pick | None = None) -> tuple[str, bool]:
    """The answer action: write a draft (`_write_answer`: cited sentences, code-checked) and, if it can still
    be improved, review it.

    The coarse loop writes from `snap` and reviews against the full state. The tools loop passes `view`,
    the passages the decider chose (`context` records that choice): the draft is written from it and
    reviewed against it, so a sentence is never rejected for evidence the writer was not given.

    Returns (draft, accepted). A draft is reviewed only while another attempt is allowed and the loop can
    still gather evidence (`can_gather`); otherwise it is final. A rejected draft adds a gap.
    """
    draft, dropped = _write_answer(parts, cfg, view if view is not None else snap,
                                   rejected=prev_draft if rejected else None)
    m["answer_attempts"] += 1
    if gathered_since_draft:
        m["search_answer_cycles"] += 1
    emit("draft", step=step, attempt=m["answer_attempts"], answer=draft, dropped=dropped,
         **({"context": context.ids, "context_why": context.rationale} if context else {}))
    can_retry = m["answer_attempts"] < cfg.max_answer_attempts and step < cfg.max_steps and can_gather
    if not can_retry:
        return draft, True
    review = controller.review(view if view is not None else st.snapshot(cfg), draft)
    m["decision_time_s"] += review.latency_s
    emit("review", step=step, accept=review.accept, why=review.rationale,
         details=review.details, latency_s=round(review.latency_s, 3))
    if not review.accept:
        st.gaps.append("A draft answer was rejected as not fully supported by the sources "
                       "or not responsive to the question.")
    return draft, review.accept


def _guard(action: str, st: RunState, cfg: Config, step: int, can_ask: bool, need_new_evidence: bool):
    """Budget guardrails, applied identically for every decider. Returns (action, reason-if-overridden)."""
    can_search = len(st.searches) < cfg.max_searches
    if step >= cfg.max_steps and action != "answer":
        return "answer", "Step budget exhausted, so the agent answers with what it has."
    if action == "search" and not can_search:
        return "answer", "Search budget exhausted, so the agent answers with what it has."
    if action == "clarify" and (not can_ask or len(st.clarifications) >= cfg.max_clarifications):
        why = "No user is available to ask" if not can_ask else "Clarification budget exhausted"
        return ("search", f"{why}, so the agent searches instead.") if can_search else \
               ("answer", f"{why} and no searches remain, so the agent answers.")
    if action == "answer" and can_search and step < cfg.max_steps:
        if cfg.require_search and not st.searches:
            return "search", "Answers must cite sources, so the agent searches at least once first."
        if need_new_evidence:
            return "search", "The last draft was rejected, so the agent gathers new evidence before redrafting."
    return action, None


def _can_read(st: RunState, cfg: Config) -> bool:
    return bool(st.results) and len(st.sources) < cfg.page_budget()


def _guard_tools(action: str, st: RunState, cfg: Config, step: int, can_ask: bool, need_new_evidence: bool):
    """The tools loop's guardrails: `_guard`'s rules, with reading counted as gathering evidence.

    Returns (action, reason-if-overridden). Where the coarse loop would fall back to searching, this loop
    reads waiting results first if it can, then searches.
    """
    can_search, can_read = len(st.searches) < cfg.max_searches, _can_read(st, cfg)
    gather = "read" if can_read else "search" if can_search else None
    verb = {"read": "reads waiting results", "search": "searches"}
    if step >= cfg.max_steps and action != "answer":
        return "answer", "Step budget exhausted, so the agent answers with what it has."
    if action == "read" and not can_read:
        why = "There are no unread results" if not st.results else "The page budget is used up"
        return ("search", f"{why}, so the agent searches instead.") if can_search else \
               ("answer", f"{why} and no searches remain, so the agent answers.")
    if action == "search" and not can_search:
        return ("read", "Search budget exhausted, so the agent reads waiting results instead.") if can_read else \
               ("answer", "Search budget exhausted, so the agent answers with what it has.")
    if action == "clarify" and (not can_ask or len(st.clarifications) >= cfg.max_clarifications):
        why = "No user is available to ask" if not can_ask else "Clarification budget exhausted"
        return (gather, f"{why}, so the agent {verb[gather]} instead.") if gather else \
               ("answer", f"{why} and nothing is left to gather, so the agent answers.")
    if action == "answer" and gather and step < cfg.max_steps:
        if cfg.require_search and not st.sources:
            return gather, f"Answers must cite sources, so the agent {verb[gather]} first."
        if need_new_evidence:
            return gather, "The last draft was rejected, so the agent gathers new evidence before redrafting."
    return action, None


def save_run(record: dict, cfg: Config) -> None:
    """Full trace to runs/<id>.json; one metrics line per run to runs/metrics.jsonl."""
    out = Path(cfg.runs_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{record['id']}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    line = {"id": record["id"], "decider": record["decider"], "loop": record["loop"],
            "question": record["question"], "error": record["error"], **record["backends"], **record["metrics"]}
    with open(out / "metrics.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, ensure_ascii=False) + "\n")
