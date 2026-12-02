# Project premise

**Claim:** Jev makes better decisions for a web research agent than an LLM does. This holds most when Jev is
given the agent's deep decisions, not only its high-level ones.

Jev only decides; it never writes text. In every system the same LLM writes the search queries,
clarifying questions and answers. Within a loop, both deciders share the same writer prompts and views.

## The 2×2

|                   | coarse loop (shallow decisions)   | tools loop (deep decisions)        |
|-------------------|-----------------------------------|------------------------------------|
| **LLM decider**   | WebGPT-style baseline             | LLM with tools                     |
| **Jev decider**   | Option 1: Jev orchestrates        | Option 2: Jev orchestrates and runs the tools |

- **Decider axis:** who makes every decision the loop exposes, Jev or the LLM. Nothing else changes.
- **Loop axis:** how many decisions the loop exposes to the decider.
  - *Coarse:* only the next action (search / clarify / answer) and the draft review. Everything inside an
    action is LLM work. A search writes a query, opens the top results, and the LLM summarizes them,
    flags their relevance and lists what is still unknown.
  - *Tools:* the decisions inside those actions are exposed too: when to read, which results to open,
    which passages of a page to keep, which passages each writer sees (query, clarify, answer), and which
    candidate query to run. New deep decisions belong here, never in the coarse loop.

Anything not exposed as a decision is done by the LLM.

## Tools each loop gives the agent

The decider chooses which tool runs next. **Bold** marks the decisions inside a tool that the decider
makes; everything else is LLM work or plain code.

| Tool | Coarse loop | Tools loop |
|---|---|---|
| search | LLM writes a query → search → the top new results are opened → LLM summarizes each page, flags its relevance and lists what is still unknown | **decider picks which kept passages the writer sees: the gap** → LLM proposes several candidate queries to close it → **decider picks one** → search → results are listed as unread (R1, R2, …), not opened |
| read | (not a separate tool: part of search) | **decider picks which unread results to open** → pages are split into passages → **decider picks the passages to keep** |
| clarify | LLM writes a question → the user answers | **decider picks which kept passages the writer sees** → LLM writes a question from only those → the user answers |
| answer | LLM writes a cited draft → **decider accepts or rejects it** | **decider picks which kept passages the writer sees** → LLM writes a cited draft from only those → **decider accepts or rejects it, judged against those same passages** |

**What each writer sees:**

- **Coarse loop:** every LLM call (query, summaries, clarifying question, answer) gets the agent's full
  state.
- **Tools loop, every writer (query, clarifying question, answer):** the question, the clarifications,
  and only the passages the decider picked for that writer. This is how the decider drives what the
  writer says. The question and clarifications are always included; the query writer also always gets
  the search history, so it never repeats a search. Before any passage has been kept, there is nothing
  to choose, and the writer sees just those fixed parts.
- **What the decider picks for each writer:**
  - *Query:* passages that are relevant but leave something open or uncertain. They are the gap, and the
    writer proposes queries to close it.
  - *Clarify:* passages that show how the question could be read more than one way.
  - *Answer:* passages that help answer the question.
- **Query choice:** after the writer proposes candidates from its view, the decider picks one, judged
  against the full state (what is already known, which queries have been run). With the LLM decider, the
  LLM makes the same two choices.
- **Tools loop, answer review:** the review checks the draft against the same passages the writer got, so
  a sentence is never rejected for evidence the writer was not given.

## What each comparison answers

| Comparison | Question |
|---|---|
| Columns (Jev vs LLM in one loop) | Is Jev the better decider at this depth? Each LLM cell is the control for the Jev cell beside it. |
| Jev row (Option 1 vs Option 2) | Does giving Jev the deep decisions help? This mixes the architecture with how much Jev decides. |
| LLM row | How much does the deep architecture help by itself? Here the LLM decides everything in both loops. |
| Jev row change − LLM row change | **Headline:** how much of Option 2's gain over Option 1 comes from Jev making the deep decisions, not from the architecture. |

The Jev row alone cannot support the claim. The LLM row is what separates the effect of Jev from the
effect of the architecture.

## Conditions for a clean comparison

1. The coarse loop keeps its original decision structure: the LLM reads and summarizes pages inside the
   search action, and the decider makes only the high-level decisions.
2. Budgets, guardrails, the answer format and the answer's code checks are shared by all four cells. Every
   answer is written as sentences that cite their sources; code drops cites to sources the writer wasn't
   shown, and any sentence with a figure its cited sources don't contain. Writer prompts, writer views and
   the draft review are shared by the two deciders within each loop; across loops they differ by design.
   The figure check compares against the coarse loop's LLM summaries but the tools loop's page text, so
   it protects the tools loop more: an interaction with the architecture, not a confound.
3. A tools-loop read costs a step, so under the same step limit that loop gets fewer search-and-read
   rounds. Report this as part of the architecture effect.
4. The headline is a difference of differences, so it is noisier than any single comparison. Size the
   evaluation for it.
