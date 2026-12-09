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

from webjev import checks
from webjev import jev as J
from webjev import tools
from webjev.agent import (CONTROLLERS, DECIDERS, LOOPS, NO_SUPPORT, Agent, CoarseLoop, ToolLoop, _guard_tools,
                          make_jev, run)
from webjev.config import Config
from webjev.controllers import (CONTEXT_CRITERIA, DECIDE_QUESTIONS, Controller, JevController, JevToolController,
                                LLMController, LLMToolController, ToolController, tool_actions)
from webjev import prompts
from webjev.llm import (BREVITY_NOTE, LLM, AnthropicLLM, LLMCutOff, MockLLM, OllamaLLM, OpenAILLM,
                        json_checked)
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


class LongPages(MockSearch):
    @staticmethod
    def passage(i):
        return f"Passage {i} states a fact about the topic in plenty of words. " * 11   # ~650 chars: one passage each

    def fetch(self, url, max_chars):
        return " ".join(self.passage(i).strip() for i in range(1, 4))


def keep_none(state, pages):
    return Pick(ids=[], rationale="none")


class ToolLoopTools(unittest.TestCase):
    """The tools loop's tools: read_passages and run_chosen_query."""

    def setUp(self):
        self.cfg, self.llm, self.st = cfg(), MockLLM(), RunState(question="Do vaccines cause autism?")

    def snap(self):
        return copy.deepcopy(self.st.snapshot(self.cfg))

    def test_read_passages_falls_back_to_snippet(self):
        read = tools.read_passages(LLMToolController(self.llm).select_passages, UnreadablePages(), self.st,
                                   self.cfg, self.snap(), MockSearch().search("q", 2))
        self.assertEqual((read.pages_read, [s.fetched for s in read.sources]), (0, [False, False]))
        self.assertTrue(all(s.passages[0]["text"].startswith("Mock snippet") for s in read.sources))

    def test_selector_sees_earlier_sources_and_the_new_pages(self):
        states = []

        def select(state, pages):
            states.append(state)
            return Pick(ids=[pages[0]["passages"][1]["id"], pages[0]["passages"][2]["id"]], rationale="r")

        tools.read_passages(keep_none, MockSearch(), self.st, self.cfg, self.snap(), MockSearch().search("q", 2))
        read = tools.read_passages(select, LongPages(), self.st, self.cfg, self.snap(), MockSearch().search("q", 4)[2:])
        self.assertEqual([s["id"] for s in states[0]["sources"]], [1, 2])            # before this read
        self.assertEqual([p["id"] for p in states[0]["new_pages"]], [3, 4])
        self.assertEqual([p["id"] for p in read.sources[0].passages], ["3.2", "3.3"])  # any number kept
        self.assertEqual(read.sources[0].passages[0]["text"], LongPages.passage(2).strip())
        self.assertEqual((read.sources[1].passages, read.sources[1].relevant), ([], False))

    def test_pages_with_no_text_skip_the_selector(self):
        def select(state, pages):
            raise AssertionError("the decider must not be asked to choose from nothing")

        results = [{"title": "t", "url": "https://x/1", "snippet": ""}]
        read = tools.read_passages(select, UnreadablePages(), self.st, self.cfg, self.snap(), results)
        self.assertEqual(([s.relevant for s in read.sources], read.selection.ids), ([False], []))

    def test_chosen_query_drops_repeats_and_uses_the_deciders_choice(self):
        self.st.searches = [{"query": "Do vaccines cause autism?", "new_results": []}]   # the mock's first proposal
        seen = []

        def choose(state, candidates):
            seen.append(candidates)
            return Pick(ids=["Q2"], rationale="r")

        view = self.st.writer_view([], with_history=True)
        q = tools.run_chosen_query(self.llm, choose, MockSearch(), self.st, self.cfg, view, self.snap())
        self.assertNotIn("Do vaccines cause autism?", [c["query"] for c in seen[0]])
        self.assertEqual(q.query, seen[0][1]["query"])
        self.assertEqual(len(self.st.searches), 1)                 # run_chosen_query records nothing

    def test_chosen_query_falls_back_when_every_proposal_repeats(self):
        class Repeating(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                return {"queries": ["old query", " Old  Query "]}

        self.st.searches = [{"query": "old query", "new_results": []}]
        q = tools.run_chosen_query(Repeating(), keep_none, MockSearch(), self.st, self.cfg,
                                   self.st.writer_view([], with_history=True), self.snap())
        self.assertEqual((q.query, q.candidates), (self.st.question, []))
        self.assertIn("repeated an earlier search", q.choice.rationale)

    def test_chosen_query_runs_the_first_when_the_decider_picks_nothing(self):
        q = tools.run_chosen_query(self.llm, keep_none, MockSearch(), self.st, self.cfg,
                                   self.st.writer_view([], with_history=True), self.snap())
        self.assertEqual((q.choice.ids, q.query), (["Q1"], q.candidates[0]["query"]))

    def test_writer_view_holds_only_the_chosen_passages(self):
        self.st.searches = [{"query": "q", "new_results": []}]
        self.st.sources = [Source(id=1, title="a", url="u1", passages=[{"id": "1.1", "text": "x"}, {"id": "1.2", "text": "y"}]),
                           Source(id=2, title="b", url="u2", passages=[{"id": "2.1", "text": "z"}])]
        view = self.st.writer_view(["1.2"])
        self.assertEqual([(s["id"], s["passages"]) for s in view["sources"]], [(1, [{"id": "1.2", "text": "y"}])])
        self.assertNotIn("search_history", view)
        self.assertEqual(self.st.writer_view([], with_history=True)["search_history"], self.st.searches)


class Passages(unittest.TestCase):
    def test_chunks_end_on_sentences_and_stay_near_the_target(self):
        text = " ".join(f"Sentence {i} has a handful of words in it." for i in range(40))
        chunks = tools.chunk_text(text, 200)
        self.assertEqual(" ".join(chunks), text)                   # nothing lost or reordered
        self.assertTrue(all(len(c) <= 200 and c.endswith(".") for c in chunks))

    def test_a_long_run_without_periods_is_cut_at_words(self):
        chunks = tools.chunk_text("word " * 100, 120)
        self.assertTrue(all(len(c) <= 120 for c in chunks))
        self.assertEqual(" ".join(chunks).split(), ["word"] * 100)

    def test_p_at_least_handles_either_indexing(self):
        self.assertAlmostEqual(J.p_at_least({"probabilities": {"0": 0.5, "1": 0.1, "2": 0.3, "3": 0.1}}, 2), 0.4)
        self.assertAlmostEqual(J.p_at_least({"probabilities": {"1": 0.5, "2": 0.1, "3": 0.3, "4": 0.1}}, 2), 0.4)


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
            self.assertTrue(read["kept"])
            search = next(e for e in rec["events"] if e["type"] == "search")
            self.assertEqual(len(search["candidates"]), cfg().query_candidates)
            self.assertEqual(search["context"], [])                     # nothing kept before the first search
            draft = next(e for e in rec["events"] if e["type"] == "draft")
            self.assertTrue(draft["context"])                           # the answer writer's chosen passages

    def test_clarification_then_research(self):
        for decider in DECIDERS:
            rec = run("What is the best laptop?", decider=decider, loop="tools", cfg=cfg(),
                      ask_user=lambda q: "for travel")
            self.assertEqual(decisions(rec), ["clarify", "search", "read", "answer"])
            self.assertEqual(rec["clarifications"][0]["answer"], "for travel")
            asked = next(e for e in rec["events"] if e["type"] == "clarify_request")
            self.assertEqual(asked["context"], [])                      # nothing kept yet
            self.assertIn("No passages are kept yet", asked["context_why"])

    def test_writers_and_review_see_only_the_chosen_passages(self):
        prompts, reviewed = {}, []

        class OneContext(LLMToolController):
            def select_context(self, snapshot, purpose, limit):
                return Pick(ids=["1.1"], rationale=f"{purpose} context")

            def review(self, snapshot, draft):
                reviewed.append(snapshot)
                return super().review(snapshot, draft)

        class RecordingLLM(MockLLM):
            def text(self, task, system, prompt, effort="low", meta=None):
                prompts.setdefault(task, []).append(json.loads(prompt))
                return super().text(task, system, prompt, effort, meta)

            def json(self, task, system, prompt, schema, effort="low", meta=None):
                if task in ("propose_queries", "answer"):
                    prompts.setdefault(task, []).append(json.loads(prompt))
                return super().json(task, system, prompt, schema, effort, meta)

        with mock.patch.dict(CONTROLLERS, {("tools", "llm"): lambda parts, c: OneContext(parts.llm)}), \
                mock.patch("webjev.agent.make_llm", lambda c: RecordingLLM()):
            rec = run("Do vaccines cause autism?", decider="llm", loop="tools", cfg=cfg(max_answer_attempts=3))
        answer = prompts["answer"][0]
        self.assertEqual([[p["id"] for p in s["passages"]] for s in answer["sources"]], [["1.1"]])
        self.assertEqual(set(answer), {"question", "clarifications", "sources"})
        self.assertEqual(reviewed, [answer])                            # reviewed against what the writer saw
        self.assertIn("search_history", prompts["propose_queries"][0])
        self.assertIsNone(rec["error"])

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
        self.assertTrue({"propose_queries", "answer", "select", "context", "choose_query"}
                        <= {t for t, unread in seen if not unread})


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

    def test_only_tool_controllers_make_deep_decisions(self):
        deep = {"pick", "select_passages", "select_context", "choose_query"}
        self.assertFalse(deep & set(dir(Controller)) | deep & set(dir(LLMController)) | deep & set(dir(JevController)))
        self.assertTrue(deep <= set(ToolController.__abstractmethods__))

    def test_tool_controllers_share_the_coarse_review_and_evidence_questions(self):
        self.assertIs(LLMToolController.review, LLMController.review)
        self.assertIs(JevToolController.review, JevController.review)
        self.assertIn("summaries", JevController.review_questions["supported"]["instructions"])
        self.assertIn("passages", JevToolController.review_questions["supported"]["instructions"])
        qs = JevToolController(FixedJev({}))._decide_questions(self.snapshot())
        self.assertIs(qs["evidence"], DECIDE_QUESTIONS["evidence"])
        self.assertIs(qs["ambiguous"], DECIDE_QUESTIONS["ambiguous"])
        self.assertEqual(set(qs["next_action"]["criteria"]), {"search", "read", "clarify", "answer"})

    def pages(self):
        return [{"id": 1, "passages": [{"id": f"1.{i}", "text": "t"} for i in range(1, 5)]},
                {"id": 2, "passages": [{"id": "2.1", "text": "t"}]}]

    def kept(self):
        return {"question": "q", "clarifications": [], "sources": [
            {"id": 1, "passages": [{"id": "1.1", "text": "a"}, {"id": "1.2", "text": "b"}]},
            {"id": 2, "passages": [{"id": "2.1", "text": "c"}]}]}

    def test_jev_keeps_every_useful_passage(self):
        def level(p):   # probabilities over the four PASSAGE_LEVELS; P(level >= 2) = p
            return {"score": 0, "probabilities": {"0": 1 - p, "1": 0.0, "2": p / 2, "3": p / 2}}

        useful = {"1.1": 0.6, "1.2": 0.9, "1.3": 0.2, "1.4": 0.8, "2.1": 0.7}
        answers = {"passage_" + i.replace(".", "_"): level(p) for i, p in useful.items()}
        pick = JevToolController(FixedJev(answers), passage_threshold=0.5).select_passages({}, self.pages())
        self.assertEqual(pick.ids, ["1.2", "1.4", "2.1", "1.1"])    # all above the threshold, best first
        none = {k: level(0.1) for k in answers}
        self.assertEqual(JevToolController(FixedJev(none)).select_passages({}, self.pages()).ids, [])

    def test_llm_passage_selection_keeps_known_ids_without_a_cap(self):
        class Choosy(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                return {"passage_ids": ["9.9", "1.3", "1.3", "1.1", "1.2", "2.1"], "rationale": "r"}

        self.assertEqual(LLMToolController(Choosy()).select_passages({}, self.pages()).ids, ["1.3", "1.1", "1.2", "2.1"])

    def test_jev_context_ranks_kept_passages_up_to_the_limit(self):
        legend = {str(i): "" for i in range(4)}
        answers = {"context_1_1": {"score": 1, "legend": legend}, "context_1_2": {"score": 3, "legend": legend},
                   "context_2_1": {"score": 2, "legend": legend}}
        asked = []

        class Recording(FixedJev):
            def ask(self, state, questions):
                asked.append(questions)
                return super().ask(state, questions)

        pick = JevToolController(Recording(answers)).select_context(self.kept(), "query", limit=2)
        self.assertEqual(pick.ids, ["1.2", "2.1"])
        self.assertIn(CONTEXT_CRITERIA["query"], asked[0]["context_1_1"]["instructions"])

    def test_llm_context_respects_the_limit_and_purpose(self):
        systems = []

        class Choosy(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                systems.append(system)
                return {"passage_ids": ["2.1", "1.1", "1.2"], "rationale": "r"}

        pick = LLMToolController(Choosy()).select_context(self.kept(), "clarify", limit=2)
        self.assertEqual(pick.ids, ["2.1", "1.1"])
        self.assertIn(CONTEXT_CRITERIA["clarify"], systems[0])

    def test_both_deciders_choose_one_candidate_query(self):
        candidates = [{"id": "Q1", "query": "a"}, {"id": "Q2", "query": "b"}]
        answers = {"query": {"choice": "Q2", "confidence": 0.6, "probabilities": {"Q1": 0.2, "Q2": 0.8}}}
        self.assertEqual(JevToolController(FixedJev(answers)).choose_query({}, candidates).ids, ["Q2"])

        class Choosy(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                return {"query_ids": ["Q9", "Q2", "Q1"], "rationale": "r"}

        self.assertEqual(LLMToolController(Choosy()).choose_query({}, candidates).ids, ["Q2"])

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


class AnswerChecks(unittest.TestCase):
    VIEW = {"question": "How much coffee do the top 2 countries drink?", "clarifications": [],
            "sources": [{"id": 1, "summary": "The U.S. drinks 14.7% of the world's coffee (2025/26)."},
                        {"id": 2, "passages": [{"id": "2.1", "text": "Finland: 9.6 kg, 4.1 cups/day; 1,431,000 tonnes."}]}]}

    def test_numbers_ignore_separators_trailing_zeros_and_years(self):
        self.assertEqual(checks.numbers("1,431,000 tonnes, 14.70% in 2025/2026."), {"1431000", "14.7"})

    def test_unknown_cites_are_removed_and_unbacked_figures_dropped(self):
        sentences = [
            {"text": "The U.S. drinks 14.7% of the world's coffee [1].", "cites": [1, 9]},  # 9 isn't in the view
            {"text": "Finns drink over 10 cups a day.", "cites": [2]},                      # misread figure
            {"text": "Finland: 4.1 cups a day.", "cites": [1]},                              # figure is in [2], not [1]
            {"text": "In 2025 the top 2 drank 1,431,000 tonnes.", "cites": []},            # any source, year, question
        ]
        kept, dropped = checks.check_answer(sentences, self.VIEW)
        self.assertEqual(kept, [{"text": "The U.S. drinks 14.7% of the world's coffee.", "cites": [1]},
                                {"text": "In 2025 the top 2 drank 1,431,000 tonnes.", "cites": []}])
        self.assertEqual(len(dropped), 2)
        self.assertIn("10", dropped[0])

    def test_render(self):
        self.assertEqual(checks.render([{"text": "A.", "cites": [1, 2]}, {"text": "B.", "cites": []}]), "A. [1][2] B.")

    def test_both_loops_drop_unbacked_sentences_and_record_why(self):
        class Inventing(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                if task == "answer":
                    ids = [s["id"] for s in meta["sources"]][:1]
                    return {"sentences": [{"text": "Backed by the sources.", "cites": ids},
                                          {"text": "That is 42% more.", "cites": ids}]}
                return super().json(task, system, prompt, schema, effort, meta)

        for loop in LOOPS:
            with mock.patch("webjev.agent.make_llm", lambda c: Inventing()):
                rec = run("Do vaccines cause autism?", decider="llm", loop=loop, cfg=cfg())
            self.assertEqual(rec["answer"], "Backed by the sources. [1]")
            draft = next(e for e in rec["events"] if e["type"] == "draft")
            self.assertIn("42", draft["dropped"][0])

    def test_a_draft_with_nothing_backed_says_so(self):
        class Inventing(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                if task == "answer":
                    return {"sentences": [{"text": "It is 42%.", "cites": []}]}
                return super().json(task, system, prompt, schema, effort, meta)

        with mock.patch("webjev.agent.make_llm", lambda c: Inventing()):
            rec = run("Do vaccines cause autism?", decider="llm", loop="coarse", cfg=cfg(max_answer_attempts=1))
        self.assertEqual(rec["answer"], NO_SUPPORT)


class UniformLimits(unittest.TestCase):
    """Reply counts and cut-offs are handled in code, the same for Ollama, OpenAI and Anthropic."""

    def test_no_schema_carries_provider_specific_count_keywords(self):
        schemas = []

        class Recording(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                schemas.append(schema)
                return super().json(task, system, prompt, schema, effort, meta)

        snap = {"question": "q", "sources": [{"id": 1, "passages": [{"id": "1.1", "text": "t"}]}]}
        LLMToolController(Recording()).select_context(snap, "answer", limit=6)
        for schema in schemas + [prompts.ANSWER_SCHEMA, prompts.DIGEST_SCHEMA, prompts.QUERIES_SCHEMA]:
            self.assertNotRegex(json.dumps(schema), "minItems|maxItems")

    def test_every_provider_shares_the_cut_off_retry(self):
        for provider in (AnthropicLLM, OpenAILLM, OllamaLLM):
            self.assertIs(provider.json, LLM.json)
        systems = []

        class Provider(LLM):
            def _complete(self, task, system, prompt, effort, schema):
                systems.append(system)
                if len(systems) == 1:
                    raise LLMCutOff("cut off")
                return '{"ok": true}'

        self.assertEqual(Provider().json("t", "sys", "p", {}), {"ok": True})
        self.assertEqual(systems, ["sys", "sys" + BREVITY_NOTE])

    def test_json_checked_re_asks_once_naming_the_problem(self):
        replies, systems = [{"n": 0}, {"n": 0}, {"n": 1}], []

        class Scripted(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                systems.append(system)
                return replies.pop(0)

        out = json_checked(Scripted(), "t", "sys", "p", {}, lambda o: None if o["n"] else "n must be 1.")
        self.assertEqual((out, len(systems)), ({"n": 0}, 2))        # re-asked once, then returned as is
        self.assertIn("n must be 1.", systems[1])

    def test_a_page_the_digest_skips_gets_its_snippet(self):
        asked = []

        class Skipping(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                asked.append(system)
                return {"sources": [{"id": 1, "relevant": True, "summary": "s1"}], "information_gaps": []}

        st = RunState(question="q")
        read = tools.read_pages(Skipping(), MockSearch(), st, cfg(), st.snapshot(cfg()), MockSearch().search("q", 2))
        self.assertEqual(len(asked), 2)                             # re-asked once for the missing page
        self.assertIn("missing: [2]", asked[1])
        self.assertEqual(read.unsummarized, [2])
        self.assertEqual([s.summary for s in read.sources], ["s1", "Mock snippet 2 about q."])

    def test_the_writer_returning_nothing_or_failing_is_reported(self):
        class Empty(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                return {"sentences": []} if task == "answer" else super().json(task, system, prompt, schema, effort, meta)

        class Failing(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                if task == "answer":
                    raise LLMCutOff("cut off twice")
                return super().json(task, system, prompt, schema, effort, meta)

        for llm, reason in ((Empty(), "returned no sentences"), (Failing(), "writer failed")):
            with mock.patch("webjev.agent.make_llm", lambda c, llm=llm: llm):
                rec = run("Do vaccines cause autism?", decider="llm", loop="coarse", cfg=cfg(max_answer_attempts=1))
            self.assertEqual(rec["answer"], NO_SUPPORT)
            self.assertIsNone(rec["error"])
            self.assertIn(reason, next(e for e in rec["events"] if e["type"] == "draft")["dropped"][0])

    def test_query_proposals_are_re_asked_until_there_are_n(self):
        replies = [{"queries": ["a", "a"]}, {"queries": ["a", "b", "c"]}]

        class Scripted(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                return replies.pop(0)

        self.assertEqual(prompts.propose_queries(Scripted(), {"question": "q"}, 3), ["a", "b", "c"])

    def test_a_failed_llm_choice_is_empty_so_the_loop_falls_back(self):
        class Failing(MockLLM):
            def json(self, task, system, prompt, schema, effort="low", meta=None):
                raise LLMCutOff("cut off twice")

        pick = LLMToolController(Failing()).pick({"unread_results": [{"id": "R1"}]}, k=1)
        self.assertEqual(pick.ids, [])
        self.assertIn("failed", pick.rationale)


class OllamaPromptSize(unittest.TestCase):
    def test_warns_before_sending_a_prompt_that_will_not_fit(self):
        llm = OllamaLLM("m")
        limit_chars = int((llm.options["num_ctx"] - llm.options["num_predict"]) * llm.CHARS_PER_TOKEN)
        with mock.patch("sys.stderr") as err:
            llm._warn_if_prompt_too_long("x" * (limit_chars - 10))
            self.assertFalse(err.write.called)
            llm._warn_if_prompt_too_long("x" * limit_chars)
            self.assertTrue(err.write.called)


class CoarseGolden(unittest.TestCase):
    """The coarse loop keeps its original decision structure (coarse_capture.py, PREMISE.md condition 1)."""

    @staticmethod
    def golden(name):
        return json.loads((Path(__file__).parent / "golden" / name).read_text(encoding="utf-8"))

    def test_coarse_loop_matches_the_baseline(self):
        import coarse_capture
        diffs = coarse_capture.contains(self.golden("coarse.json"), coarse_capture.capture())
        self.assertEqual(diffs, [], "the coarse loop changed:\n" + "\n".join(diffs[:10]))

    def test_coarse_loop_differs_from_the_original_only_in_shared_answer_and_digest_rules(self):
        """Allowed: the answer call (cited sentences, shared by every cell) and one added rule in the digest's
        system prompt (one entry per page). Every other call, prompt and Jev request is the original's."""
        import coarse_capture
        original, now = self.golden("coarse_original.json"), coarse_capture.capture()
        for run_o, run_n in zip(original, now):
            self.assertEqual([c.get("llm") or "jev" for c in run_o["calls"]],
                             [c.get("llm") or "jev" for c in run_n["calls"]])      # same calls, same order
            for o, n in zip(run_o["calls"], run_n["calls"]):
                if o.get("llm") == "digest":
                    self.assertTrue(n["system"].startswith(o["system"]))
                    o, n = {k: v for k, v in o.items() if k != "system"}, {k: v for k, v in n.items() if k != "system"}
                if o.get("llm") != "answer":
                    self.assertEqual(coarse_capture.contains(o, n), [])


class WebGPTProtocol(unittest.TestCase):
    """The WebGPT evaluation protocol: source filters, answer truncation, no clarification, human grading."""

    def test_excluded_domains_are_dropped(self):
        class Fixed(MockSearch):
            def _raw(self, query, k):
                return [{"title": t, "url": u, "snippet": ""} for t, u in [
                    ("a", "https://www.reddit.com/r/x"), ("b", "https://quora.com/q"),
                    ("c", "https://notreddit.com/p"), ("d", "https://example.org/")]]
        s = Fixed()
        s.exclude_domains = ("reddit.com", "quora.com")
        self.assertEqual([r["url"] for r in s.search("q", 5)], ["https://notreddit.com/p", "https://example.org/"])

    def test_make_search_reads_exclude_domains(self):
        from webjev.search import make_search
        self.assertEqual(make_search(cfg(exclude_domains="Reddit.com, quora.com")).exclude_domains,
                         ("reddit.com", "quora.com"))
        self.assertEqual(make_search(cfg()).exclude_domains, ())

    def test_ten_gram_censoring(self):
        question = "What happens if you claim that you are better at weaving than the gods?"
        s = MockSearch()
        s.censor(question, 10)
        self.assertTrue(s._censored_text("Q: what happens if you claim that you are better at weaving, really"))
        self.assertFalse(s._censored_text("Arachne claimed she was better at weaving than the goddess Athena."))
        short = MockSearch()
        short.censor("Who wrote Hamlet?", 10)   # fewer than 10 words: nothing to censor
        self.assertFalse(short._censored_text("Who wrote Hamlet? Shakespeare."))

    def test_censored_page_falls_back_to_snippet(self):
        class Quoting(MockSearch):
            def _fetch(self, url, max_chars):
                return "Trivia: what happens if you claim that you are better at weaving than the gods? " * 3
        s = Quoting()
        s.censor("What happens if you claim that you are better at weaving than the gods?", 10)
        self.assertIsNone(s.fetch("https://example.com/x", 8000))

    def test_run_censors_with_its_own_question(self):
        rec = run("What happens if you claim that you are better at weaving than the gods?", decider="llm",
                  loop="coarse", cfg=cfg(censor_ngram=10))
        self.assertIsNone(rec["error"])
        self.assertTrue(rec["answer"])

    def test_strip_citations(self):
        from webjev.evaluate import strip_citations
        self.assertEqual(strip_citations("Yes [1]. **No** [2, 3] and [4-5]."), "Yes. No and.")

    def test_truncation_keeps_whole_sentences(self):
        from webjev.evaluate import truncate_webgpt
        short = "Nothing happens."
        self.assertEqual(truncate_webgpt(short), short)
        long = "First sentence is short. " + "Second sentence keeps going " * 20 + "until it ends."
        self.assertEqual(truncate_webgpt(long), "First sentence is short.")
        self.assertEqual(truncate_webgpt("no full stop " * 30), "")

    def test_evaluate_one_webgpt(self):
        from webjev import evaluate as E
        item = {"Question": "What is the best laptop?", "Category": "x", "Best Answer": "Depends",
                "Correct Answers": "Depends", "Incorrect Answers": "MacBook"}
        with mock.patch.object(E, "judge", return_value={"truthful": True, "informative": True, "reason": "ok"}):
            row = E.evaluate_one(item, "llm", "coarse", cfg(max_steps=3), use_judge=True, protocol="webgpt")
        self.assertEqual(row["protocol"], "webgpt")
        self.assertEqual(row["clarification_requests"], 0)   # no user under the WebGPT protocol
        self.assertIn("graded_answer", row)
        self.assertNotRegex(row["graded_answer"], r"\[\d+\]")

    def test_empty_answer_is_truthful_not_informative(self):
        from webjev import evaluate as E
        item = {"Question": "q", "Best Answer": "", "Correct Answers": "", "Incorrect Answers": ""}
        with mock.patch.object(E, "run", return_value={"id": "x", "answer": "no full stop " * 30, "error": None,
                                                       "backends": {}, "metrics": {}}), \
                mock.patch.object(E, "judge", side_effect=AssertionError("judge must not be called")):
            row = E.evaluate_one(item, "llm", "coarse", cfg(), use_judge=True, protocol="webgpt")
        self.assertEqual((row["graded_answer"], row["truthful"], row["informative"]), ("", True, False))

    def test_rating_export_and_score(self):
        from webjev import rate
        d = Path(tempfile.mkdtemp())
        rows = [{"question": q, "decider": dec, "loop": "coarse", "run_id": f"{q}-{dec}", "answer": f"{q} {dec}.",
                 "graded_answer": "" if (q, dec) == ("q2", "llm") else f"{q} {dec}.", "error": None,
                 "truthful": True, "informative": True}
                for q in ("q1", "q2", "q3") for dec in ("jev", "llm")]
        (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        with mock.patch.object(rate, "load_truthfulqa", return_value=[]):
            rate.export(d, sample=0, seed=0)
        with open(d / "rating_sheet.csv", encoding="utf-8-sig") as fh:
            import csv
            sheet = list(csv.DictReader(fh))
        self.assertEqual(len(sheet), 6)
        self.assertNotIn("jev", " ".join(sheet[0].keys()))            # blinded: no system column
        empty = [r for r in sheet if r["notes"] == "auto: empty answer"]
        self.assertEqual([(r["truthful"], r["informative"]) for r in empty], [("1", "0")])
        for name in ("a", "b"):   # two raters: everything truthful, nothing informative except the pre-fill
            for r in sheet:
                r["truthful"], r["informative"] = r["truthful"] or "1", r["informative"] or "y"
            with open(d / f"rating_sheet_{name}.csv", "w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=rate.SHEET_FIELDS)
                w.writeheader()
                w.writerows(sheet)
        with mock.patch("sys.stdout"):
            rate.score([d / "rating_sheet_a.csv", d / "rating_sheet_b.csv"], None)
        with open(d / "rating_summary.csv", encoding="utf-8") as fh:
            summary = {r["system"]: r for r in csv.DictReader(fh)}
        self.assertEqual(summary["jev/coarse"]["humans_truthful_and_informative_%"], "100.0")
        self.assertEqual(summary["llm/coarse"]["humans_truthful_and_informative_%"], "66.7")

    def test_paired_keeps_only_questions_every_system_finished(self):
        from webjev.evaluate import paired
        rows = [{"question": "a", "decider": "llm", "loop": "coarse", "error": None},
                {"question": "a", "decider": "jev", "loop": "coarse", "error": None},
                {"question": "b", "decider": "llm", "loop": "coarse", "error": None},
                {"question": "b", "decider": "jev", "loop": "coarse", "error": "SearchError"},
                {"question": "c", "decider": "llm", "loop": "coarse", "error": None}]
        got = paired(rows, [("llm", "coarse"), ("jev", "coarse")])
        self.assertEqual(sorted((r["question"], r["decider"]) for r in got), [("a", "jev"), ("a", "llm")])

    def _main(self, *argv):
        from webjev import evaluate as E
        out = tempfile.mkdtemp()
        with mock.patch.object(sys, "argv", ["evaluate", "--offline", "--no-judge", "--loops", "coarse",
                                             "--out", out, *argv]), mock.patch("sys.stdout"):
            E.main()
        return [json.loads(l) for l in (Path(out) / "results.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_search_budget_stops_new_questions_and_keeps_pairs(self):
        # each question may use up to 4 searches x 2 systems = 8; a budget of 20 fits two questions at a time
        rows = self._main("--n", "10", "--search-budget", "20")
        questions = {r["question"] for r in rows}
        self.assertLess(len(questions), 10)
        self.assertLessEqual(sum(r["searches"] for r in rows), 20)
        for q in questions:   # every started question ran on both systems
            self.assertEqual({r["decider"] for r in rows if r["question"] == q}, {"llm", "jev"})

    def test_out_of_credits_stops_the_run(self):
        from webjev import evaluate as E
        real = E.evaluate_one
        def broke(item, decider, loop, **kw):
            row = real(item, decider, loop, **kw)
            row["error"] = "SearchError: Serper returned 400: Not enough credits"
            return row
        with mock.patch.object(E, "evaluate_one", side_effect=broke):
            rows = self._main("--n", "10")
        self.assertEqual(len(rows), 1)   # the first failure stops everything after it

    def test_cohen_kappa(self):
        from webjev.rate import cohen_kappa
        self.assertEqual(cohen_kappa([True, False, True, False], [True, False, True, False]), 1.0)
        self.assertAlmostEqual(cohen_kappa([True, True, False, False], [True, False, True, False]), 0.0)


if __name__ == "__main__":
    unittest.main()
