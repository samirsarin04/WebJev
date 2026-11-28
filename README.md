# WebJev

A web research agent where **Jev is the decision layer**. At every step Jev decides whether the agent
should search, ask the user to clarify, or stop and answer. The LLM only writes text: search queries,
source summaries, clarifying questions and the final cited answer.

The project is a 2×2 comparison, and a system is chosen by two parameters, one per axis:

| | `--loop coarse` (search / clarify / answer) | `--loop tools` (search / read / ask / answer) |
|---|---|---|
| `--decider llm` | WebGPT-style baseline: the LLM decides everything | LLM with tools (the control for Option 2) |
| `--decider jev` | Option 1: Jev as orchestrator | Option 2: LLM as a tool for Jev |

Only the coarse loop is built so far; `--loop tools` is reserved for Option 2. Within a loop, everything
except the decider (prompts, budgets, guardrails) is shared, so the decider is the only variable.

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
.\.venv\Scripts\python -m webjev "your question" --decider jev --loop coarse  # CLI; --decider llm for the baseline
.\.venv\Scripts\python -m webjev.evaluate --n 20                            # TruthfulQA, every decider and loop
.\.venv\Scripts\python -m unittest discover tests                           # offline tests
```

Add `--offline` to the CLI or eval (or set `WEBJEV_OFFLINE=1` for the UI) to run everything on mocks with
no keys. That checks the plumbing only; the answers are canned.

In the UI, pick a decider (**Jev decides**, **LLM decides**, or **Both, side by side**) and a loop. Each step
shows the action, why
it was taken (for Jev: the probability of each action, the evidence level and the ambiguity estimate),
what was searched and read, and what is still unknown. Clarifying questions appear inline with an answer box.

## How it works

```
question -> [ controller.decide(state) ] -> search  -> LLM writes query -> search -> read pages -> LLM digests
                     ^                      clarify -> LLM writes question -> user answers
                     |                      answer  -> LLM writes cited draft -> controller.review(draft)
                     +---- updated state <------------------------------- rejected draft goes back to search
```

**What the decider sees each step** (`RunState.snapshot`, `webjev/state.py`): the question, clarifications,
search history, sources with summaries, previous actions, information gaps, current confidence, and the
remaining budget.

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

### Files

| File | Role |
|---|---|
| `webjev/agent.py` | the loop axis: `Agent` (shared run setup, metrics, logging), `CoarseLoop`, the `DECIDERS` / `LOOPS` / `CONTROLLERS` registry, guardrails, and building the LLM / search / Jev backends |
| `webjev/tools.py` | the agents' actions: `run_query` and `read_pages` (building blocks), the coarse loop's `search`, and `clarify`; each returns what happened |
| `webjev/prompts.py` | every prompt the writer LLM sees: search queries, page digests, clarifying questions, answers |
| `webjev/controllers.py` | the decider axis: `LLMController` and `JevController` for the coarse loop |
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
| `pages_visited` | result pages opened and read (a source used from its snippet alone is not counted) |
| `search_answer_cycles` | answer drafts that followed at least one new search. 1 means searched then answered; 2 means the first draft was rejected and the agent searched again |
| `clarification_requests` | questions put to the user |
| `time_to_answer_s` | wall-clock time to the final answer; `agent_time_s` excludes time waiting on the user |
| `decision_time_s` | time spent inside the decider (Jev calls, or the LLM's decision calls) |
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

## Switching to "LLM as a tool for Jev"

Option 2 is the `tools` value of the loop axis. It needs different actions, so it is a new `Agent` subclass,
`ToolLoop`, with its own `_loop`: separate search and read actions (built from `tools.run_query` and
`tools.read_pages`), with the decider choosing which results to open. The tool loop asks its decider
different questions from the coarse loop, so it gets its own controller interface, with an LLM and a Jev
implementation (for Jev: a Choice over the actions and a Score to rank which results to open). To add it:

1. add `"tools": ToolLoop` to `LOOPS`;
2. add `("tools", "llm")` and `("tools", "jev")` to `CONTROLLERS`.

The CLI, the UI, the eval harness, run setup, metrics and logging then pick it up without changes. Keep the
tool loop's budgets, prompts and draft review the same as the coarse loop's, so each comparison in the 2×2
changes only one thing.

## Known limits

- The Jev client follows the public docs but has not been run against the live API yet (no key).
- Pages are read as plain HTML text, cut to 8,000 characters; PDFs and JavaScript-only pages fall back to
  the search snippet.
