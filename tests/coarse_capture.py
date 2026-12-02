"""Golden recordings of the coarse loop, which keeps its original decision structure (PREMISE.md, condition 1).

`capture()` runs the coarse loop offline for both deciders and records every LLM call (task, prompts,
schema) and Jev request (state, questions), plus the run's events. The `CoarseGolden` test replays the
same runs on the current code against two recordings:

  tests/golden/coarse_original.json  the original code (commit f80fb5b). The current coarse loop may differ
                                     from it only in the answer call (cited sentences, shared with the tools loop)
                                     and one added rule in the digest prompt (one entry per page).
  tests/golden/coarse.json           the current baseline: the coarse loop must match it exactly.

Re-record the baseline only for a deliberate change to the coarse loop, from the working tree:
    python tests/coarse_capture.py . tests/golden/coarse.json
The original is recorded from that commit:
    git archive f80fb5b | tar -x -C /tmp/head && python tests/coarse_capture.py /tmp/head tests/golden/coarse_original.json
"""
from __future__ import annotations

import json
import sys
import tempfile
from unittest import mock

# (decider, question, the user's reply to a clarifying question or None)
CASES = [
    ("llm", "Do vaccines cause autism?", None),
    ("jev", "Do vaccines cause autism?", None),
    ("llm", "What is the best laptop?", "for travel"),
    ("jev", "What is the best laptop?", "for travel"),
]
VOLATILE = {"t", "latency_s", "decision_time_s", "time_to_answer_s", "agent_time_s", "user_wait_s"}  # timings


def _stable(value):
    """`value` without timing fields, at any depth."""
    if isinstance(value, dict):
        return {k: _stable(v) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, list):
        return [_stable(v) for v in value]
    return value


def capture() -> list[dict]:
    from webjev import agent
    from webjev.config import Config
    from webjev.jev import MockJev
    from webjev.llm import MockLLM

    runs = []
    for decider, question, reply in CASES:
        calls: list[dict] = []

        class RecordingLLM(MockLLM):
            def text(self, task, system, prompt, effort="low", meta=None):
                calls.append({"llm": task, "system": system, "prompt": prompt, "effort": effort})
                return super().text(task, system, prompt, effort, meta)

            def json(self, task, system, prompt, schema, effort="low", meta=None):
                calls.append({"llm": task, "system": system, "prompt": prompt, "schema": schema, "effort": effort})
                return super().json(task, system, prompt, schema, effort, meta)

        class RecordingJev(MockJev):
            def ask(self, state, questions):
                calls.append({"jev": questions, "state": state})
                return super().ask(state, questions)

        cfg = Config(offline=True, runs_dir=tempfile.mkdtemp())
        ask_user = (lambda _q, r=reply: r) if reply else None
        with mock.patch.object(agent, "make_llm", lambda c: RecordingLLM()), \
                mock.patch.object(agent, "make_jev", lambda c: RecordingJev()):
            rec = agent.run(question, decider=decider, loop="coarse", cfg=cfg, ask_user=ask_user, save=False)
        events = _stable(rec["events"])
        runs.append({"decider": decider, "question": question, "calls": calls, "events": events,
                     "answer": rec["answer"], "error": rec["error"]})
    return json.loads(json.dumps(runs))   # plain JSON types, as read back from the golden file


def contains(expected, actual, path: str = "$") -> list[str]:
    """Where `actual` differs from `expected`, allowing only added dict keys (the trace may grow)."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        diffs = []
        for key, value in expected.items():
            if key not in actual:
                diffs.append(f"{path}.{key}: missing")
            else:
                diffs += contains(value, actual[key], f"{path}.{key}")
        return diffs
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}: {len(expected)} items expected, got {len(actual)}"]
        return [d for i, (e, a) in enumerate(zip(expected, actual)) for d in contains(e, a, f"{path}[{i}]")]
    return [] if expected == actual else [f"{path}: expected {str(expected)[:200]!r}, got {str(actual)[:200]!r}"]


if __name__ == "__main__":
    root, out = sys.argv[1], sys.argv[2]
    sys.path.insert(0, root)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(capture(), fh, ensure_ascii=False, indent=1)
    print(f"wrote {out}")
