"""Command line:  python -m webjev "your question" --decider jev|llm --loop coarse|tools [--offline]"""
from __future__ import annotations

import argparse

from .agent import DECIDERS, LOOPS, run
from .config import Config


def show(event: dict) -> None:
    kind = event["type"]
    if kind == "decision":
        print(f"\n[step {event['step']}] {event['action'].upper()}  (confidence {event['confidence']:.2f}, "
              f"{event['latency_s']}s, {event['decider']})")
        print(f"  why: {event['why']}")
        if event["override"]:
            print(f"  overridden: {event['override']}")
    elif kind == "search":
        _show_context(event)
        for cand in event.get("candidates", []):      # tools loop: the LLM's proposals, then the decider's choice
            print(f"    {cand['id']}: {cand['query']}")
        if event.get("query_why"):
            print(f"  chose: {event['query_why']}")
        print(f"  query: {event['query']}")
        for src in event["sources"]:
            print(f"    [{src['id']}] {src['title']} - {src['url']}")
        for res in event.get("new_results", []):      # tools loop: results listed, not read yet
            print(f"    {res['id']}: {res['title']} - {res['url']}")
        for gap in event["gaps"]:
            print(f"    gap: {gap}")
    elif kind == "read":
        print(f"  read {', '.join(event['picked'])}: {event['why']}")
        if event["override"]:
            print(f"  overridden: {event['override']}")
        for src in event["sources"]:
            print(f"    [{src['id']}] {src['title']} - {src['url']}")
        if event.get("kept_why"):
            print(f"  kept: {event['kept_why']}")
        for gap in event["gaps"]:
            print(f"    gap: {gap}")
    elif kind in ("clarify_request", "draft"):
        _show_context(event)
        for reason in event.get("dropped", []):
            print(f"  dropped: {reason}")
    elif kind == "review":
        print(f"  review: {event['why']}")
    elif kind == "error":
        print(f"\nERROR: {event['message']}")
    elif kind == "final":
        print(f"\n=== Answer ===\n{event['answer']}\n")
        for src in event["sources"]:
            print(f"[{src['id']}] {src['url']}")
        print("\n=== Metrics ===")
        for key, value in event["metrics"].items():
            print(f"  {key}: {value}")


def _show_context(event: dict) -> None:
    """Tools loop: which kept passages the decider showed the writer."""
    if "context" in event:
        print(f"  writer saw {', '.join(event['context']) or 'no passages'}: {event['context_why']}")


def ask_user(question: str) -> str:
    print(f"\n  The agent asks: {question}")
    return input("  Your answer: ")


def main():
    ap = argparse.ArgumentParser(prog="webjev", description="WebJev research agent")
    ap.add_argument("question")
    ap.add_argument("--decider", choices=DECIDERS, default="jev", help="who makes the control decisions")
    ap.add_argument("--loop", choices=tuple(LOOPS), default="coarse", help="which actions the agent has")
    ap.add_argument("--offline", action="store_true", help="mock LLM, search and Jev (no keys needed)")
    args = ap.parse_args()
    cfg = Config.from_env(offline=True if args.offline else None)
    record = run(args.question, decider=args.decider, loop=args.loop, cfg=cfg, ask_user=ask_user, on_event=show)
    print(f"\nTrace saved to {cfg.runs_dir}\\{record['id']}.json")


if __name__ == "__main__":
    main()
