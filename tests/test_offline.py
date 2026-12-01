"""Offline tests (mock LLM, search and Jev).  Run:  python -m unittest discover tests"""
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webjev import jev as J
from webjev import tools
from webjev.agent import CONTROLLERS, DECIDERS, LOOPS, Agent, CoarseLoop, ToolLoop, _guard_tools, make_jev, run
from webjev.config import Config
from webjev.controllers import (DECIDE_QUESTIONS, Controller, JevController, JevToolController, LLMController,
                                LLMToolController, tool_actions)
from webjev.llm import MockLLM
from webjev.search import MockSearch
from webjev.state import Pick, RunState, Source


def cfg(**kw):
    return Config(offline=True, runs_dir=tempfile.mkdtemp(), **kw)


class AgentLoop(unittest.TestCase):
    def test_both_deciders_search_then_answer(self):
        for decider in DECIDERS:
            rec = run("Do vaccines cause autism?", decider=decider, loop="coarse", cfg=cfg())
            self.assertEqual((rec["decider"], rec["loop"]), (decider, "coarse"))
            self.assertIsNone(rec["error"])
            self.assertTrue(rec["answer"])
            m = rec["metrics"]
            self.assertEqual((m["searches"], m["pages_visited"], m["search_answer_cycles"]), (1, 2, 1))
            self.assertEqual(m["clarification_requests"], 0)
            self.assertEqual([e["action"] for e in rec["events"] if e["type"] == "decision"], ["search", "answer"])
            self.assertEqual(m["jev_calls"] > 0, decider == "jev")

    def test_clarification_round_trip(self):
        asked = []
        rec = run("What is the best laptop?", decider="jev", loop="coarse", cfg=cfg(),
                  ask_user=lambda q: asked.append(q) or "for travel")
        self.assertEqual(len(asked), 1)
        self.assertEqual(rec["metrics"]["clarification_requests"], 1)
        self.assertEqual(rec["clarifications"][0]["answer"], "for travel")
        self.assertEqual([e["action"] for e in rec["events"] if e["type"] == "decision"],
                         ["clarify", "search", "answer"])

    def test_clarify_without_user_falls_back_to_search(self):
        rec = run("What is the best laptop?", decider="llm", loop="coarse", cfg=cfg(max_steps=3))
        first = next(e for e in rec["events"] if e["type"] == "decision")
        self.assertEqual((first["chosen"], first["action"]), ("clarify", "search"))
        self.assertEqual(rec["metrics"]["clarification_requests"], 0)
        self.assertTrue(rec["answer"])

    def test_search_budget_forces_answer(self):
        rec = run("What is the best laptop?", decider="llm", loop="coarse", cfg=cfg(max_searches=1, max_steps=6))
        self.assertEqual(rec["metrics"]["searches"], 1)
        self.assertTrue(rec["answer"])


class Agents(unittest.TestCase):
    def test_every_loop_has_a_controller_for_every_decider(self):
        self.assertEqual(DECIDERS, ("llm", "jev"))
        self.assertEqual(LOOPS, {"coarse": CoarseLoop, "tools": ToolLoop})
        for loop, agent in LOOPS.items():
            self.assertEqual(agent.loop, loop)
            for decider in DECIDERS:
                self.assertIn((loop, decider), CONTROLLERS)

    def test_controller_matches_decider(self):
        rec = run("Do vaccines cause autism?", decider="llm", loop="coarse", cfg=cfg())
        self.assertTrue(rec["backends"]["controller"].startswith("llm-controller("))
        self.assertEqual(rec["metrics"]["jev_calls"], 0)
        rec = run("Do vaccines cause autism?", decider="jev", loop="coarse", cfg=cfg())
        self.assertTrue(rec["backends"]["controller"].startswith("jev-controller("))

    def test_interfaces_are_abstract(self):
        with self.assertRaises(TypeError):
            Agent(cfg(), "jev")
        with self.assertRaises(TypeError):
            Controller()

    def test_unknown_decider_or_loop_raises(self):
        with self.assertRaises(ValueError):
            run("q", decider="nonexistent", loop="coarse", cfg=cfg())
        with self.assertRaises(ValueError):
            run("q", decider="jev", loop="nonexistent", cfg=cfg())
        with self.assertRaises(ValueError):
            CoarseLoop(cfg(), "nonexistent")

    def test_backend_failure_is_recorded_not_raised(self):
        env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "SERPER_API_KEY")}
        with mock.patch.dict(os.environ, env, clear=True):
            rec = run("q", decider="jev", loop="coarse",
                      cfg=Config(search_backend="serper", runs_dir=tempfile.mkdtemp()))
        self.assertIsNotNone(rec["error"])
        self.assertIsNone(rec["answer"])
        self.assertEqual(rec["backends"], {})

    def test_jev_is_real_or_mock_with_no_fallback(self):
        env = {k: v for k, v in os.environ.items() if k != "TYPESAFE_API_KEY"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertIsInstance(make_jev(Config(offline=True)), J.MockJev)
            with self.assertRaises(J.JevError):      # no key: fail, never silently substitute
                make_jev(Config())
            os.environ["TYPESAFE_API_KEY"] = "test-key"
            self.assertIsInstance(make_jev(Config()), J.Jev)
            self.assertIsInstance(make_jev(Config(offline=True)), J.MockJev)


class UnreadablePages(MockSearch):
    def fetch(self, url, max_chars):
        return None


class Tools(unittest.TestCase):
    def setUp(self):
        self.cfg, self.llm, self.st = cfg(), MockLLM(), RunState(question="Do vaccines cause autism?")

    def snap(self):
        # snapshot() shares RunState's lists; copy it so the mock LLM writes the same query each time
        return copy.deepcopy(self.st.snapshot(self.cfg))

    def test_run_query_drops_known_urls_and_leaves_state_alone(self):
        snap = self.snap()
        first = tools.search(self.llm, MockSearch(), self.st, self.cfg, copy.deepcopy(snap))
        q = tools.run_query(self.llm, MockSearch(), self.st, self.cfg, copy.deepcopy(snap))
        known = {s["url"] for s in first.new_sources}
        self.assertTrue(known)
        self.assertTrue(known <= {r["url"] for r in q.results})   # same mock query, same URLs back
        self.assertFalse(known & {r["url"] for r in q.new_results})
        self.assertEqual(len(self.st.searches), 1)                # run_query recorded nothing

    def test_read_pages_falls_back_to_snippet(self):
        results = MockSearch().search("q", 2)
        read = tools.read_pages(self.llm, UnreadablePages(), self.st, self.cfg, self.snap(), results)
        self.assertEqual(read.pages_read, 0)
        self.assertEqual([s.fetched for s in read.sources], [False, False])
        self.assertEqual(len(self.st.sources), 2)

    def test_search_with_no_new_results_records_a_gap(self):
        self.cfg = cfg(results_per_search=2, pages_per_search=2)   # the first search reads every result
        snap = self.snap()
        tools.search(self.llm, MockSearch(), self.st, self.cfg, copy.deepcopy(snap))
        again = tools.search(self.llm, MockSearch(), self.st, self.cfg, copy.deepcopy(snap))  # same query
        self.assertEqual((again.pages_read, again.new_sources), (0, []))
        self.assertEqual(self.st.searches[-1]["new_sources"], [])
        self.assertIn("returned no new sources", self.st.gaps[-1])

    def test_digest_prompt_shows_the_in_progress_search(self):
        digests = []

        class RecordingLLM(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                if task == "digest":
                    state = prompt.split("AGENT STATE:\n", 1)[1].split("\n\nNEW PAGES:", 1)[0]
                    digests.append(json.loads(state))
                return super().json(task, system, prompt, schema, effort, meta)

        # snapshot() shares RunState's lists, so the loop's snapshot sees the search recorded mid-step
        out = tools.search(RecordingLLM(), MockSearch(), self.st, self.cfg, self.st.snapshot(self.cfg))
        self.assertEqual(len(digests), 1)
        self.assertEqual(digests[0]["search_history"],
                         [{"query": out.query, "new_sources": [s["id"] for s in out.new_sources]}])


class FixedJev(J.JevBackend):
    def __init__(self, answers):
        super().__init__()
        self.answers = answers

    def ask(self, state, questions):
        return self.answers


def decisions(rec):
    return [e["action"] for e in rec["events"] if e["type"] == "decision"]


def tool_state(cfg_, n_results=0, n_sources=0, n_searches=0):
    st = RunState(question="q")
    st.add_results([{"title": f"t{i}", "url": f"https://r/{i}", "snippet": "s"} for i in range(n_results)])
    st.sources = [Source(id=i + 1, title="t", url=f"https://s/{i}") for i in range(n_sources)]
    st.searches = [{"query": f"q{i}", "new_results": []} for i in range(n_searches)]
    return st


class ToolLoopRuns(unittest.TestCase):
    def test_both_deciders_search_read_answer(self):
        for decider in DECIDERS:
            rec = run("Do vaccines cause autism?", decider=decider, loop="tools", cfg=cfg())
            self.assertIsNone(rec["error"])
            self.assertTrue(rec["answer"])
            self.assertEqual((rec["decider"], rec["loop"]), (decider, "tools"))
            self.assertTrue(rec["backends"]["controller"].startswith(f"{decider}-tool-controller("))
            self.assertEqual(decisions(rec), ["search", "read", "answer"])
            m = rec["metrics"]
            self.assertEqual((m["searches"], m["reads"], m["pages_visited"], m["search_answer_cycles"]), (1, 1, 2, 1))
            self.assertEqual(m["jev_calls"] > 0, decider == "jev")
            read = next(e for e in rec["events"] if e["type"] == "read")
            self.assertEqual(read["picked"], ["R1", "R2"])
            self.assertEqual([s["id"] for s in read["sources"]], [1, 2])

    def test_clarification_then_research(self):
        rec = run("What is the best laptop?", decider="jev", loop="tools", cfg=cfg(), ask_user=lambda q: "for travel")
        self.assertEqual(decisions(rec), ["clarify", "search", "read", "answer"])
        self.assertEqual(rec["clarifications"][0]["answer"], "for travel")

    def test_run_stays_within_the_step_limit(self):
        rec = run("Do vaccines cause autism?", decider="llm", loop="tools", cfg=cfg(max_steps=2))
        self.assertEqual(decisions(rec), ["search", "answer"])   # the step limit forces the answer
        self.assertTrue(rec["answer"])

    def test_page_budget_caps_reading(self):
        rec = run("Do vaccines cause autism?", decider="llm", loop="tools", cfg=cfg(max_searches=1, pages_per_search=1))
        self.assertEqual(rec["metrics"]["pages_visited"], 1)
        self.assertEqual(len(rec["sources"]), cfg(max_searches=1, pages_per_search=1).page_budget())

    def test_empty_pick_falls_back_to_first_results(self):
        class EmptyPick(LLMToolController):
            def pick(self, snapshot, k):
                return Pick(ids=["R99"], rationale="nothing useful")

        with mock.patch.dict(CONTROLLERS, {("tools", "llm"): lambda parts, c: EmptyPick(parts.llm)}):
            rec = run("Do vaccines cause autism?", decider="llm", loop="tools", cfg=cfg())
        read = next(e for e in rec["events"] if e["type"] == "read")
        self.assertEqual(read["picked"], ["R1", "R2"])
        self.assertIn("picked no unread result", read["override"])

    def test_writer_never_sees_unread_results(self):
        seen = []

        class RecordingLLM(MockLLM):
            def text(self, task, system, prompt, effort="low", meta=None):
                seen.append((task, "unread_results" in prompt))
                return super().text(task, system, prompt, effort, meta)

            def json(self, task, system, prompt, schema, effort="low", meta=None):
                seen.append((task, "unread_results" in prompt))
                return super().json(task, system, prompt, schema, effort, meta)

        with mock.patch("webjev.agent.make_llm", lambda c: RecordingLLM()):
            run("Do vaccines cause autism?", decider="llm", loop="tools", cfg=cfg())
        self.assertEqual({t for t, unread in seen if unread}, {"decide", "pick"})   # the decider's calls only
        self.assertTrue({"query", "digest", "answer"} <= {t for t, unread in seen if not unread})


class ToolLoopGuards(unittest.TestCase):
    def guard(self, action, st, step=1, can_ask=True, need_new_evidence=False, **kw):
        return _guard_tools(action, st, cfg(**kw), step, can_ask, need_new_evidence)[0]

    def test_read_with_nothing_unread_searches(self):
        self.assertEqual(self.guard("read", tool_state(cfg())), "search")

    def test_read_with_no_page_budget_searches_or_answers(self):
        c = cfg()
        full = tool_state(c, n_results=2, n_sources=c.page_budget())
        self.assertEqual(self.guard("read", full), "search")
        full.searches = [{"query": "x"}] * c.max_searches
        self.assertEqual(self.guard("read", full), "answer")

    def test_answer_without_sources_reads_waiting_results(self):
        self.assertEqual(self.guard("answer", tool_state(cfg(), n_results=3, n_searches=1)), "read")
        self.assertEqual(self.guard("answer", tool_state(cfg())), "search")

    def test_search_budget_used_reads_waiting_results(self):
        c = cfg()
        self.assertEqual(self.guard("search", tool_state(c, n_results=2, n_searches=c.max_searches)), "read")

    def test_rejected_draft_gathers_again(self):
        st = tool_state(cfg(), n_results=2, n_sources=1, n_searches=1)
        self.assertEqual(self.guard("answer", st, need_new_evidence=True), "read")

    def test_step_limit_forces_answer(self):
        c = cfg()
        self.assertEqual(self.guard("search", tool_state(c), step=c.max_steps), "answer")


class ToolControllers(unittest.TestCase):
    def snapshot(self, n=3, pages_read=0, max_pages=8):
        return {"question": "q", "clarifications": [], "sources": [],
                "unread_results": [{"id": f"R{i + 1}", "title": "t", "url": "u", "snippet": "s"} for i in range(n)],
                "budget": {"pages_read": pages_read, "max_pages": max_pages}}

    def test_read_is_offered_only_when_possible(self):
        self.assertIn("read", tool_actions(self.snapshot()))
        self.assertNotIn("read", tool_actions(self.snapshot(n=0)))
        self.assertNotIn("read", tool_actions(self.snapshot(pages_read=8)))

    def test_jev_pick_ranks_by_relevance(self):
        legend = {str(i): "" for i in range(4)}
        answers = {"rel_R1": {"score": 1, "legend": legend}, "rel_R2": {"score": 3, "legend": legend},
                   "rel_R3": {"score": 2, "legend": legend}}
        pick = JevToolController(FixedJev(answers)).pick(self.snapshot(), k=2)
        self.assertEqual(pick.ids, ["R2", "R3"])
        self.assertEqual(pick.details["scores"]["R1"], round(1 / 3, 3))

    def test_llm_pick_keeps_known_ids_up_to_k(self):
        class Picky(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                return {"result_ids": ["R9", "R3", "R3", "R1", "R2"], "rationale": "r"}

        self.assertEqual(LLMToolController(Picky()).pick(self.snapshot(), k=2).ids, ["R3", "R1"])

    def test_tool_controllers_share_the_coarse_review_and_evidence_questions(self):
        self.assertIs(LLMToolController.review, LLMController.review)
        self.assertIs(JevToolController.review, JevController.review)
        qs = JevToolController(FixedJev({}))._decide_questions(self.snapshot())
        self.assertIs(qs["evidence"], DECIDE_QUESTIONS["evidence"])
        self.assertIs(qs["ambiguous"], DECIDE_QUESTIONS["ambiguous"])
        self.assertEqual(set(qs["next_action"]["criteria"]), {"search", "read", "clarify", "answer"})

    def test_jev_low_confidence_answer_reads_when_it_can(self):
        answers = {
            "next_action": {"choice": "answer", "confidence": 0.2,
                            "probabilities": {"answer": 0.4, "read": 0.3, "search": 0.2, "clarify": 0.1}},
            "evidence": {"score": 1.0, "confidence": 0.5, "legend": {str(i): "" for i in range(5)}, "probabilities": {}},
            "ambiguous": {"noul": 0.1},
        }
        d = JevToolController(FixedJev(answers), min_answer_confidence=0.5).decide(self.snapshot())
        self.assertEqual(d.action, "read")
        self.assertIn("reads more results", d.rationale)


class JevLayer(unittest.TestCase):
    def test_concentration_matches_documented_three_option_formula(self):
        self.assertAlmostEqual(J.concentration({"a": 0.8, "b": 0.1, "c": 0.1}), (3 * 0.8 - 1) / 2)
        self.assertAlmostEqual(J.concentration({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}), 0)

    def test_normalized_score_handles_either_indexing(self):
        self.assertAlmostEqual(J.normalized_score({"score": 2, "legend": {str(i): "" for i in range(5)}}), 0.5)
        self.assertAlmostEqual(J.normalized_score({"score": 3, "legend": {str(i): "" for i in range(1, 6)}}), 0.5)

    def test_low_confidence_answer_becomes_search(self):
        answers = {
            "next_action": {"choice": "answer", "confidence": 0.2,
                            "probabilities": {"answer": 0.45, "search": 0.4, "clarify": 0.15}},
            "evidence": {"score": 2.0, "confidence": 0.5, "legend": {str(i): f"level {i}" for i in range(5)},
                         "probabilities": {}},
            "ambiguous": {"noul": 0.1},
        }
        d = JevController(FixedJev(answers), min_answer_confidence=0.5).decide({})
        self.assertEqual(d.action, "search")
        self.assertEqual(d.details["jev_choice"], "answer")
        self.assertAlmostEqual(d.evidence, 0.5)

    def test_wire_format_of_questions(self):
        self.assertEqual({q["type"] for q in DECIDE_QUESTIONS.values()}, {"choice", "score", "noul"})
        self.assertEqual(set(DECIDE_QUESTIONS["next_action"]["criteria"]), {"search", "clarify", "answer"})


if __name__ == "__main__":
    unittest.main()
