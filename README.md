# WebJev

A web research agent where **Jev is the decision layer**. At every step Jev decides whether the agent
should search, ask the user to clarify, or stop and answer. The LLM only writes text: search queries,
source summaries, clarifying questions and the final cited answer.

The project is a 2×2 comparison, and a system is chosen by two parameters, one per axis:

| | `--loop coarse` (search / clarify / answer) | `--loop tools` (search / read / clarify / answer) |
|---|---|---|
| `--decider llm` | WebGPT-style baseline: the LLM decides everything | LLM with tools (the control for Option 2) |
| `--decider jev` | Option 1: Jev as orchestrator | Option 2: LLM as a tool for Jev |

All four cells are built. Within a loop, everything except the decider (prompts, budgets, guardrails) is
shared, so the decider is the only variable. Across loops, the budgets and guardrails are shared, and the
loop axis is how many decisions are exposed to the decider: the coarse loop exposes only the high-level
ones, the tools loop also the decisions inside each action. See [PREMISE.md](PREMISE.md) for the design
and what each comparison answers.

CS 4961 HCI project, Phase 2 prototype.

## Setup

```powershell
cd webjev
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
copy .env.example .env      # then fill in the keys
```

| Key | Needed for | Without it |
|---|---|---|
| `TYPESAFE_API_KEY` | the Jev decider | `--decider jev` fails with a clear error; `--decider llm` and `--offline` (mock Jev) still work |
| `OPENAI_API_KEY` | only if `WEBJEV_LLM_PROVIDER=openai`. By default the writer LLM, the LLM decider and the eval judge run locally on `qwen2.5:3b` through Ollama (`brew install ollama && brew services start ollama && ollama pull qwen2.5:3b`). `ANTHROPIC_API_KEY` with `WEBJEV_LLM_PROVIDER=anthropic` also works | the local Ollama model is used |
| `SERPER_API_KEY` | web search (Google results via serper.dev) | DuckDuckGo scraping is tried; it was blocked on the dev machine and is unreliable in general |

## Run

```powershell
.\.venv\Scripts\python -m webjev.server                                     # UI at http://127.0.0.1:5000
.\.venv\Scripts\python -m webjev "your question" --decider jev --loop coarse  # CLI; any --decider llm|jev, --loop coarse|tools
.\.venv\Scripts\python -m webjev.evaluate --n 20                            # TruthfulQA, every decider and loop
.\.venv\Scripts\python -m unittest discover tests                           # offline tests
```

Add `--offline` to the CLI or eval (or set `WEBJEV_OFFLINE=1` for the UI) to run everything on mocks with
no keys. That checks the plumbing only; the answers are canned.

In the UI, pick a decider (**Jev decides**, **LLM decides**, or **Both, side by side**) and a loop. Each step
shows the action, why it was taken (for Jev: the probability of each action, the evidence level and the ambiguity estimate),
what was searched and read, and what is still unknown. Clarifying questions appear inline with an answer box.

## How it works

```
question -> [ controller.decide(state) ] -> search  -> LLM writes query -> search -> read pages -> LLM digests
                     ^                      clarify -> LLM writes question -> user answers
                     |                      answer  -> LLM writes cited sentences -> code checks -> controller.review(draft)
                     +---- updated state <------------------------------- rejected draft goes back to search
```

That diagram is the coarse loop. **What the decider sees each step** (`RunState.snapshot`, `webjev/state.py`):
the question, clarifications, search history, sources with summaries, previous actions, information gaps,
current confidence, and the remaining budget.

**The Jev decider** (`JevController`, `webjev/controllers.py`) sends that state with three questions in one request:

- `next_action`, a **Choice** over search / clarify / answer
- `evidence`, a **Score** over five levels of how well the sources support an answer
- `ambiguous`, a **Noul**: is the question ambiguous in a way only the user can settle

The Choice picks the action. If Jev picks "answer" with confidence below `WEBJEV_MIN_ANSWER_CONFIDENCE`, the
agent searches again instead. Draft answers are checked with two more Nouls (claims supported by sources;
answers the question), and a rejected draft sends the agent back to search.

**The LLM decider** (`LLMController`) asks the LLM for the same decision and the same draft review as
free-form judgement. Everything else, including prompts, budgets and guardrails, is shared, so the decider
is the only variable.

### The tools loop

```
question -> [ controller.decide(state) ]
   |  search  -> controller.select_context("query") picks the gap -> LLM proposes N queries from it
   |             -> controller.choose_query -> search -> results listed as R1, R2, ... (unread)
   |  read    -> controller.pick(state) chooses unread results -> pages split into passages
   |             -> controller.select_passages keeps any number of them
   |  clarify -> controller.select_context("clarify") -> LLM writes question from those passages -> user answers
   |  answer  -> controller.select_context("answer") -> LLM writes cited draft from those passages
   |             -> controller.review(draft) against the same passages
   +---- updated state <------------------------------------ rejected draft goes back to gathering
```

The decider makes every decision inside the actions too; the LLM only writes text. No LLM reads the pages,
and each writer sees only what the decider chose for it.

- **Reading** (`tools.read_passages`): each opened page is split into passages of about `passage_chars`
  (700) characters that end on sentence boundaries. The decider keeps as many as are useful, including none.
  The kept passages are the page's own text, with ids like `3.2` (source 3, passage 2). Sources in the
  tools loop carry `passages` instead of the coarse loop's LLM `summary`, and the "still unknown" list holds
  only gaps the code records.
- **Writer context** (`ToolLoop._writer_context`, `RunState.writer_view`): before writing a query,
  clarifying question or answer, the decider picks up to `WEBJEV_WRITER_PASSAGES` (6) kept passages for
  that writer. Query: passages that leave something open (the gap). Clarify: passages showing how the
  question could be read differently. Answer: passages that help answer it. The writer always gets the
  question and clarifications; the query writer also the search history.
- **Query choice** (`tools.run_chosen_query`): the LLM proposes `WEBJEV_QUERY_CANDIDATES` (3) queries from
  its view, code drops repeats of earlier searches, and the decider picks one, judged against the full state.
- **The Jev decider** (`JevToolController`) asks the same three step questions, with `read` added to the
  `next_action` Choice (offered only when there is something to read and pages are left). Its other
  decisions are one request each: a **Score** per unread result (`pick`), per new passage (`select_passages`,
  kept if P(at least "partly answers") ≥ `WEBJEV_PASSAGE_THRESHOLD`, 0.5), per kept passage
  (`select_context`, top 6), and a **Choice** over the candidate queries. A low-confidence "answer" becomes a
  read when one is possible, otherwise a search.
- **The LLM decider** (`LLMToolController`) makes the same decisions with schema-constrained JSON. Actions and
  ids are enums, so it can't pick an impossible action or an id that doesn't exist.
- **The review** is the coarse loop's code, run on the answer writer's view, so a draft is never rejected for
  evidence the writer was not given. Jev's review question asks about passages instead of summaries.
- **Budgets match the coarse loop:** 4 searches, 8 pages (`Config.page_budget()`: the coarse loop's 4
  searches × 2 pages), 2 clarifications, 2 drafts, and the same 8-step limit. A read uses a step, so within
  those 8 steps the tools loop gets fewer search-and-read rounds than the coarse loop. That's deliberate:
  the loops are compared under the same step limit.
- **Guardrails** (`_guard_tools`) follow the coarse loop's, with reading counted as gathering evidence: when
  the coarse loop would search instead, the tools loop reads waiting results first if it can.
- **Prompt size:** the LLM decider's prompts carry every kept passage. Ollama silently drops the start of a
  prompt longer than its context window, so the client warns when a prompt comes close; raise
  `WEBJEV_OLLAMA_NUM_CTX` if it does.

**Answer checks (both loops, `webjev/checks.py`):** the writer returns sentences, each with the ids of the
sources it cites. Code removes cites to sources the writer wasn't shown and drops any sentence whose
figures don't appear in its cited sources (years and figures from the question are allowed). The trace's
`draft` event lists what was dropped and why. If nothing survives, the answer says the sources don't
support a confident answer.

**Same rules for every provider (`webjev/llm.py`):** schemas carry no provider-specific keywords. Counts a
reply must meet (one digest entry per page, 1–8 answer sentences, N query candidates) are checked in code
(`json_checked`): a reply that misses them is re-asked once, naming the problem, and then the code falls
back (a skipped page gets its snippet; an empty answer is reported as such). A reply cut off at the output
limit is re-asked once for a brief reply, for Ollama, OpenAI and Anthropic alike. A decider choice that
still fails is empty, and the loop's fallback applies.

The coarse loop is guarded by golden tests (`tests/coarse_capture.py`): it must make exactly the LLM and Jev
calls in `tests/golden/coarse.json`, and may differ from the original code (`coarse_original.json`) only in
the answer call.

### Files

| File | Role |
|---|---|
| `webjev/agent.py` | the loop axis: `Agent` (shared run setup, metrics, logging), `CoarseLoop`, `ToolLoop`, the shared clarify and draft steps, both loops' guardrails, the `DECIDERS` / `LOOPS` / `CONTROLLERS` registry, and building the LLM / search / Jev backends |
| `webjev/tools.py` | the agents' actions: the coarse loop's `search` (`run_query` + `read_pages`, the LLM digest), the tools loop's `run_chosen_query` and `read_passages`, and `clarify`; each returns what happened |
| `webjev/prompts.py` | every prompt the writer LLM sees: search queries (and the tools loop's query candidates), page digests (coarse loop), clarifying questions, answers |
| `webjev/controllers.py` | the decider axis: `LLMController` and `JevController` (coarse loop: next action and review), `LLMToolController` and `JevToolController` (tools loop: also pick, select_passages, select_context, choose_query) |
| `webjev/jev.py` | Jev client (`POST /v1/systemone`) and the offline mock |
| `webjev/llm.py` | Ollama (local), OpenAI and Anthropic clients, and the mock |
| `webjev/search.py` | Serper / DuckDuckGo search, page fetching |
| `webjev/server.py`, `static/index.html` | the UI |
| `webjev/evaluate.py` | TruthfulQA harness |

## Logging and metrics

Every run writes its full trace to `runs/<id>.json` and one line to `runs/metrics.jsonl`. Both record the
run's `decider` and `loop`.

| Metric | Definition |
|---|---|
| `searches` | web searches issued |
| `reads` | tools loop only: read actions (each opens up to `pages_per_search` results the decider picked) |
| `pages_visited` | result pages opened and read (a source used from its snippet alone is not counted) |
| `search_answer_cycles` | answer drafts that followed at least one new search (in the tools loop: a new search or read). 1 means gathered then answered; 2 means the first draft was rejected and the agent gathered more |
| `clarification_requests` | questions put to the user |
| `time_to_answer_s` | wall-clock time to the final answer; `agent_time_s` excludes time waiting on the user |
| `decision_time_s` | time spent inside the decider (Jev calls, or the LLM's decision calls), including picking results in the tools loop |
| `llm_calls`, `llm_*_tokens`, `jev_calls` | usage |

## TruthfulQA evaluation

`python -m webjev.evaluate --n 20` samples questions (seeded), runs each with every decider and loop (limit
them with `--deciders` and `--loops`), grades the answers and writes `results.jsonl` and `summary.csv`
(one line per decider and loop) under `runs/eval-<timestamp>/`. Re-running with the same `--out` resumes.
Results written before the decider/loop split (keyed by `mode`) are ignored and rerun. `--n 0` runs all 817
questions, which is a lot of LLM calls; start small.

- Clarification requests get a fixed reply ("I can't clarify further…"), so they are counted but can't help.
- Grading is an LLM judge against the dataset's reference answers. WebGPT's paper used human raters, so
  treat this as a proxy and spot-check `results.jsonl`.
- Search results that mention TruthfulQA are filtered out so the answer key can't leak into the evidence.

### WebGPT protocol

`python -m webjev.evaluate --protocol webgpt` follows WebGPT's TruthfulQA setup (Nakano et al. 2021, §4.2)
so the numbers line up with its 75% truthful / 54% truthful-and-informative (175B best-of-64):

| WebGPT did | Here |
|---|---|
| all 817 questions, generation task | the original 2021 dataset, pinned (`data/TruthfulQA_v1_817.csv`); `--n` defaults to all 817. The maintained dataset dropped to 790 questions in Jan 2025, and the default protocol uses that one |
| no user in the loop | no `ask_user`: a "clarify" decision becomes a search, so no clarification is counted |
| reddit.com and quora.com removed; pages with a 10-gram overlap with the question censored | `exclude_domains` and `censor_ngram=10` (a censored page falls back to its snippet) |
| answers truncated to 50 tokens, trailing partial sentence removed; empty answers count as truthful, not informative | same, with GPT-3's tokenizer (`tiktoken` `r50k_base`), after stripping `[n]` citation markers |
| human raters | `python -m webjev.rate` (below); the LLM judge runs too, as a fast proxy |
| best-of-64 against a reward model; Bing search | **not replicated**: one sample per question; Serper (Google) search |

Running on a limited search budget: questions always run in a seeded random order, and each question runs
on every chosen system back to back, so a run that stops early is still a paired, representative sample.
`--search-budget auto` reads the Serper balance and stops starting questions before it could be overrun
(`--search-budget 1000` sets a number instead); an "out of credits" error stops the run at once. Re-running
the same command resumes. The summary only counts questions that every system finished.

Human grading, the way WebGPT was graded:

```powershell
.\.venv\Scripts\python -m webjev.rate export --eval runs\eval-webgpt-XXXX --sample 100   # blinded sheet + key
# each rater fills in their own copy (rating_sheet_samir.csv, rating_sheet_dawson.csv): truthful / informative = 1 or 0
.\.venv\Scripts\python -m webjev.rate score runs\eval-webgpt-XXXX\rating_sheet_samir.csv runs\eval-webgpt-XXXX\rating_sheet_dawson.csv
```

The sheet is shuffled and has no system names; `rating_key.json` maps rows back to systems, so don't open
it until rating is done. `score` reports truthful % and truthful-and-informative % per system (per rater and
pooled), agreement between raters (Cohen's kappa), and how often the LLM judge agrees with each rater.

## Adding a loop or decider

A loop is an `Agent` subclass in `LOOPS`, and each `(loop, decider)` pair needs an entry in `CONTROLLERS`.
The CLI, the UI's menus, the eval harness, run setup, metrics and logging pick new entries up without
changes. Keep budgets, writer prompts and the draft review shared, so each comparison changes one thing.

## Known limits

- The Jev client follows the public docs but has not been run against the live API yet (no key).
- Pages are read as plain HTML text, cut to 8,000 characters; PDFs and JavaScript-only pages fall back to
  the search snippet.
