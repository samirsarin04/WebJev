"""The agents' actions. Each tool does the work and returns what happened; the loop that calls it keeps
the metrics and emits the events.

Coarse loop (the original design: the LLM does the work inside each action):
  search         - run_query, then read_pages on the top new results
  run_query      - the LLM writes a query and it is searched
  read_pages     - open given results, add them as sources, and have the LLM digest them

Tools loop (the decider makes the decisions inside each action; see PREMISE.md):
  run_chosen_query - the LLM proposes queries from the passages the decider chose (the gap), the decider
                     picks one, and it is searched
  read_passages    - open the results the decider picked, split them into passages, and keep the passages
                     the decider selects

Both loops:
  clarify        - the LLM writes a clarifying question and the user is asked

Answering needs no tool of its own: the loop calls `prompts.write_answer` and runs the review itself,
because accepting or rejecting a draft is a decision, not an action.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from .config import Config
from .llm import LLM, LLMError
from .prompts import digest, propose_queries, write_clarification, write_query
from .search import Search
from .state import Pick, RunState, Source


# --- building blocks -----------------------------------------------------------------
@dataclass
class QueryOutcome:
    query: str
    results: list[dict]      # everything the search returned: [{title, url, snippet}]
    new_results: list[dict]  # those whose URL isn't already a source, in result order


def run_query(llm: LLM, searcher: Search, st: RunState, cfg: Config, snap: dict) -> QueryOutcome:
    """The LLM writes a query from the agent's state, and it is searched. Does not change `st`."""
    query = write_query(llm, snap)
    results = searcher.search(query, cfg.results_per_search)
    known = {s.url for s in st.sources}
    return QueryOutcome(query=query, results=results, new_results=[r for r in results if r["url"] not in known])


@dataclass
class ReadOutcome:
    pages_read: int          # pages opened and read (a source used from its snippet alone isn't counted)
    sources: list[Source]    # the sources added, with summaries filled in by the digest
    unsummarized: list[int] = field(default_factory=list)   # sources the digest skipped (their snippet is used)


def read_pages(llm: LLM, searcher: Search, st: RunState, cfg: Config, snap: dict,
               results: list[dict]) -> ReadOutcome:
    """Open each result, add it to `st.sources`, and have the LLM digest them.

    A page that can't be read falls back to its search snippet. The digest replaces `st.gaps` with what
    is still unknown. The caller picks `results` and should pass only URLs that aren't sources yet.
    """
    pages, added, pages_read = [], [], 0
    for r in results:
        text = searcher.fetch(r["url"], cfg.max_page_chars)
        if text:
            pages_read += 1
        src = Source(id=len(st.sources) + 1, title=r["title"], url=r["url"], fetched=bool(text))
        st.sources.append(src)
        added.append(src)
        pages.append({"id": src.id, "title": src.title, "url": src.url, "text": text or r["snippet"]})
    if pages:
        try:
            out = digest(llm, snap, pages)
        except LLMError:
            # Keep the run going: use each page's search snippet as its summary and keep the old gaps.
            snippets = {r["url"]: r["snippet"] for r in results}
            for src in added:
                src.summary, src.relevant = snippets.get(src.url, ""), True
            return ReadOutcome(pages_read=pages_read, sources=added)
        by_id = {s.id: s for s in st.sources}
        for item in out["sources"]:
            if item["id"] in by_id:
                by_id[item["id"]].summary = item["summary"]
                by_id[item["id"]].relevant = item["relevant"]
        st.gaps = out["information_gaps"]
        # A page the digest skipped (even after being re-asked) gets its snippet, as when the digest fails.
        summarized = {item["id"] for item in out["sources"]}
        snippets = {r["url"]: r["snippet"] for r in results}
        unsummarized = [src.id for src in added if src.id not in summarized]
        for src in added:
            if src.id not in summarized:
                src.summary, src.relevant = snippets.get(src.url, ""), True
        return ReadOutcome(pages_read=pages_read, sources=added, unsummarized=unsummarized)
    return ReadOutcome(pages_read=pages_read, sources=added)


# --- CoarseLoop's search step --------------------------------------------------------
@dataclass
class SearchOutcome:
    query: str
    n_results: int           # results the search returned
    pages_read: int          # new pages opened and read (a source used from its snippet alone isn't counted)
    new_sources: list[dict]  # the sources this search added, after the digest filled in their summaries
    unsummarized: list[int] = field(default_factory=list)   # sources the digest skipped (their snippet is used)


def search(llm: LLM, searcher: Search, st: RunState, cfg: Config, snap: dict) -> SearchOutcome:
    """Search, then read the top `cfg.pages_per_search` new results.

    Adds the new sources, the search and the updated information gaps to `st`.
    """
    q = run_query(llm, searcher, st, cfg, snap)
    to_read = q.new_results[:cfg.pages_per_search]
    # Record the search before reading: the digest prompt shows this search in `search_history`, because
    # `snap` shares RunState's lists. read_pages adds one source per result, so the new ids are known now.
    first_id = len(st.sources) + 1
    st.searches.append({"query": q.query, "new_sources": list(range(first_id, first_id + len(to_read)))})
    read = read_pages(llm, searcher, st, cfg, snap, to_read)
    if not read.sources:
        st.gaps.append(f"The search '{q.query}' returned no new sources.")
    return SearchOutcome(query=q.query, n_results=len(q.results), pages_read=read.pages_read,
                         new_sources=[vars(s) for s in read.sources], unsummarized=read.unsummarized)


@dataclass
class ClarifyOutcome:
    question: str
    reply: str
    waited_s: float          # time spent waiting on the user


def clarify(llm: LLM, snap: dict, ask_user: Callable[[str], str],
            on_question: Callable[[str], None]) -> ClarifyOutcome:
    """Write a clarifying question and put it to the user.

    `on_question` runs after the question is written and before waiting for the reply, so the UI can
    show the question (the server's `ask_user` blocks until the user answers it).
    """
    question = write_clarification(llm, snap)
    on_question(question)
    started = time.perf_counter()
    reply = (ask_user(question) or "").strip() or "(no response)"
    return ClarifyOutcome(question=question, reply=reply, waited_s=time.perf_counter() - started)


# === the tools loop ==================================================================
# The decider's passage choice: select(state, pages) -> Pick of passage ids ("3.2": source 3, passage 2).
PassageSelector = Callable[[dict, list[dict]], Pick]
# The decider's query choice: choose(state, candidates) -> Pick of one candidate id ("Q2").
QueryChooser = Callable[[dict, list[dict]], Pick]


@dataclass
class ChosenQuery(QueryOutcome):
    candidates: list[dict]   # the LLM's proposals after code dropped repeats: [{id, query}]
    choice: Pick             # the decider's choice among them


def run_chosen_query(llm: LLM, choose: QueryChooser, searcher: Search, st: RunState, cfg: Config, view: dict,
                     snap: dict) -> ChosenQuery:
    """The LLM proposes `cfg.query_candidates` queries from `view` (the passages the decider chose), code
    drops repeats of earlier searches, the decider picks one judged against the full state `snap`, and it
    is searched. Does not change `st`."""
    done = {_normalize(s["query"]) for s in st.searches}
    candidates = []
    for q in propose_queries(llm, view, cfg.query_candidates):
        if _normalize(q) not in done:
            done.add(_normalize(q))
            candidates.append({"id": f"Q{len(candidates) + 1}", "query": q})
    if not candidates:
        query = st.question[:300]
        choice = Pick(ids=[], rationale="Every proposed query repeated an earlier search, so the agent searches "
                                        "the question itself.")
    else:
        choice = choose(snap, candidates)
        by_id = {c["id"]: c["query"] for c in candidates}
        chosen = [i for i in choice.ids if i in by_id]
        if not chosen:
            chosen = ["Q1"]
            choice = Pick(ids=chosen, rationale=choice.rationale + " The decider chose no candidate, so the "
                                                                   "agent runs the first.",
                          details=choice.details, latency_s=choice.latency_s)
        query = by_id[chosen[0]]
    results = searcher.search(query, cfg.results_per_search)
    known = {s.url for s in st.sources}
    return ChosenQuery(query=query, results=results, new_results=[r for r in results if r["url"] not in known],
                       candidates=candidates, choice=choice)


def _normalize(query: str) -> str:
    return " ".join(query.lower().split())


@dataclass
class PassageOutcome:
    pages_read: int          # pages opened and read (a source used from its snippet alone isn't counted)
    sources: list[Source]    # the sources added, with the passages the decider kept
    selection: Pick          # the decider's passage choice


def read_passages(select: PassageSelector, searcher: Search, st: RunState, cfg: Config, snap: dict,
                  results: list[dict]) -> PassageOutcome:
    """Open each result, add it to `st.sources`, split its text into passages, and keep every passage the
    decider selects (any number, including none or all). No LLM reads the pages.

    A page that can't be read falls back to its search snippet. The caller should pass only URLs that
    aren't sources yet.
    """
    pages, added, pages_read = [], [], 0
    for r in results:
        text = searcher.fetch(r["url"], cfg.max_page_chars)
        if text:
            pages_read += 1
        src = Source(id=len(st.sources) + 1, title=r["title"], url=r["url"], fetched=bool(text), passages=[])
        st.sources.append(src)
        added.append(src)
        chunks = chunk_text(text or r["snippet"], cfg.passage_chars)
        pages.append({"id": src.id, "title": src.title, "url": src.url,
                      "passages": [{"id": f"{src.id}.{i + 1}", "text": c} for i, c in enumerate(chunks)]})
    if not any(page["passages"] for page in pages):   # nothing to choose from (e.g. unreadable, no snippet)
        for src in added:
            src.relevant = False
        return PassageOutcome(pages_read=pages_read, sources=added,
                              selection=Pick(ids=[], rationale="No page text to choose passages from."))
    # What the decider sees: the question, the sources it already has (from before this read) and the new pages.
    state = {"question": snap["question"], "clarifications": snap["clarifications"],
             "sources": snap["sources"], "new_pages": pages}
    selection = select(state, pages)
    chosen = set(selection.ids)
    for src, page in zip(added, pages):
        src.passages = [p for p in page["passages"] if p["id"] in chosen]   # page order
        src.relevant = bool(src.passages)
    return PassageOutcome(pages_read=pages_read, sources=added, selection=selection)


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def chunk_text(text: str, target: int) -> list[str]:
    """Split page text into passages of about `target` characters that end on sentence boundaries.
    A sentence longer than `target` (a table, a list with no periods) is cut at word boundaries."""
    sentences = []
    for sent in _SENTENCE_END.split(text.strip()):
        while len(sent) > target:
            cut = sent.rfind(" ", 0, target)
            cut = cut if cut > 0 else target
            sentences.append(sent[:cut])
            sent = sent[cut:].lstrip()
        if sent:
            sentences.append(sent)
    chunks, current = [], ""
    for sent in sentences:
        if current and len(current) + 1 + len(sent) > target:
            chunks.append(current)
            current = sent
        else:
            current = f"{current} {sent}".strip()
    if current:
        chunks.append(current)
    return chunks
