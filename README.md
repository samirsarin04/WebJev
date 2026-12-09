# WebJev

## About

WebJev is a web research agent built to test one claim: **Jev makes better decisions for a web research
agent than an LLM does**, and this holds most when Jev is given the agent's deep decisions, not only its
high-level ones. Jev only decides; it never writes text. In every system the same LLM writes the search
queries, clarifying questions and answers, so the decider is the only thing that changes.

The project is a 2×2 comparison:

| | coarse loop (shallow decisions) | tools loop (deep decisions) |
|---|---|---|
| **LLM decider** | WebGPT-style baseline | LLM with tools |
| **Jev decider** | Option 1: Jev orchestrates | Option 2: Jev orchestrates and runs the tools |

- **Coarse loop:** the decider picks only the next action (search / clarify / answer) and accepts or
  rejects the draft answer. Everything inside an action, such as summarizing pages, is LLM work.
- **Tools loop:** the decider also makes the decisions inside each action: which results to open, which
  passages to keep, which passages each writer sees, and which candidate query to run.

Comparing the columns shows whether Jev is the better decider at each depth. The headline result is the
difference of differences: how much of Option 2's gain over Option 1 comes from Jev making the deep
decisions rather than from the architecture itself. Budgets, guardrails and answer checks are shared by all
four systems. See [PREMISE.md](PREMISE.md) for the full design.

CS 4961 HCI project, Phase 2 prototype.

## Setup

Create a virtual environment and install the dependencies:

```bash
cd WebJev
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # then fill in the keys
```

On Windows, use `.venv\Scripts\pip` and `copy` instead.

By default the LLM runs locally through Ollama:

```bash
brew install ollama && brew services start ollama && ollama pull qwen2.5:3b
```

### Environment variables

Set these in `.env`. Empty values are ignored.

| Variable | Purpose | Without it |
|---|---|---|
| `TYPESAFE_API_KEY` | the Jev decider | `--decider jev` fails; `--decider llm` and `--offline` still work |
| `SERPER_API_KEY` | web search (Google results via serper.dev) | falls back to DuckDuckGo scraping, which is often blocked |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | an API model instead of Ollama | the local Ollama model is used |
| `WEBJEV_LLM_PROVIDER` | `ollama`, `openai`, `anthropic` or `auto` (OpenAI key, else Anthropic key, else Ollama) | `auto` |
| `WEBJEV_LLM_MODEL` | the writer LLM's model; leave empty for the provider's default | `qwen2.5:3b` / `gpt-5.6-sol` / `claude-opus-5-5` |
| `TYPESAFE_DEFAULT_MODEL` | Jev model version; pin one (e.g. `jev-1.13.0`) once thresholds are tuned | `jev-latest` |
| `WEBJEV_OFFLINE` | `1` runs everything on mocks, with no keys | off |

Optional tuning (defaults in [webjev/config.py](webjev/config.py)):

| Variable | Default | Meaning |
|---|---|---|
| `WEBJEV_MAX_STEPS` | 8 | step limit per run, shared by both loops |
| `WEBJEV_MAX_SEARCHES` | 4 | searches per run |
| `WEBJEV_MAX_CLARIFICATIONS` | 2 | questions put to the user per run |
| `WEBJEV_PAGES_PER_SEARCH` | 2 | pages opened per search (coarse) or per read (tools) |
| `WEBJEV_MIN_ANSWER_CONFIDENCE` | 0.5 | a Jev "answer" below this confidence becomes another search |
| `WEBJEV_REVIEW_THRESHOLD` | 0.5 | Jev accepts a draft at or above this |
| `WEBJEV_PASSAGE_THRESHOLD` | 0.5 | tools loop: Jev keeps a passage at or above this |
| `WEBJEV_QUERY_CANDIDATES` | 3 | tools loop: candidate queries the LLM proposes |
| `WEBJEV_WRITER_PASSAGES` | 6 | tools loop: most passages shown to each writer |
| `WEBJEV_OLLAMA_URL` | `http://localhost:11434` | where Ollama runs |
| `WEBJEV_OLLAMA_NUM_CTX` | 8192 | Ollama context window; raise it if the client warns about prompt length |

## Starting

Every system is picked with two options, one per axis of the 2×2:

| | `--loop coarse` | `--loop tools` |
|---|---|---|
| `--decider llm` | WebGPT-style baseline | LLM with tools |
| `--decider jev` | Option 1 | Option 2 |

The defaults are `--decider jev --loop coarse`. Add `--offline` to any command (or set `WEBJEV_OFFLINE=1`
for the UI) to run on mocks with no keys. That only checks the plumbing; the answers are canned.

**Web UI**, at http://127.0.0.1:5000:

```bash
.venv/bin/python -m webjev.server
```

Pick a decider (**Jev decides**, **LLM decides**, or **Both, side by side**) and a loop. Each step shows the
action, why it was taken, what was searched and read, and what is still unknown. Clarifying questions
appear inline with an answer box.

**CLI**, one question:

```bash
.venv/bin/python -m webjev "your question" --decider jev --loop tools
```

**TruthfulQA evaluation**, every decider and loop on a seeded sample:

```bash
.venv/bin/python -m webjev.evaluate --n 20
```

| Option | Meaning |
|---|---|
| `--n N` | questions to sample; `0` runs all of them (a lot of LLM calls, so start small) |
| `--deciders llm jev`, `--loops coarse tools` | limit which systems run |
| `--protocol webgpt` | follow WebGPT's TruthfulQA setup (all 817 original questions, no clarifying, reddit/quora removed, 50-token answers) |
| `--search-budget auto` | stop before the Serper balance runs out; a number sets the limit instead |
| `--out DIR` | output directory; re-running with the same one resumes |
| `--workers N` | questions run at once |
| `--no-judge` | skip LLM grading and collect agent metrics only |
| `--seed N` | sample seed (default 0) |

Results go to `runs/eval-<timestamp>/` (`results.jsonl` and `summary.csv`). Every run also writes its full
trace to `runs/<id>.json` and one line of metrics to `runs/metrics.jsonl`.

**Human rating**, the way WebGPT was graded:

```bash
.venv/bin/python -m webjev.rate export --eval runs/eval-webgpt-XXXX --sample 100   # blinded sheet + key
.venv/bin/python -m webjev.rate score runs/eval-webgpt-XXXX/rating_sheet_*.csv      # after each rater fills in a copy
```

Don't open `rating_key.json` until rating is done; it maps the shuffled rows back to systems.
