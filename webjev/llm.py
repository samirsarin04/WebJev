"""LLM backends. The agent only needs two primitives: free text and schema-constrained JSON.

`task` names the job (query, digest, clarify, answer, decide, review, judge, and in the tools loop
propose_queries, choose_query, pick, select, context) so the mock can
answer without a network; `meta` carries the structured inputs for the mock and is ignored otherwise.
"""
from __future__ import annotations

import json
import os
import sys

import requests

from .config import FALLBACK_MODELS


def without_length_limits(schema: dict) -> dict:
    """`schema` without `maxItems`. Ollama enforces it during decoding, which keeps a small model from looping
    inside a JSON list; the API providers' strict schema modes may reject it, so they get the schema without."""
    if isinstance(schema, dict):
        return {k: without_length_limits(v) for k, v in schema.items() if k != "maxItems"}
    if isinstance(schema, list):
        return [without_length_limits(v) for v in schema]
    return schema


class LLMError(RuntimeError):
    pass


class LLMCutOff(LLMError):
    """The reply hit the output-token limit before finishing."""


class LLM:
    name = "llm"

    def __init__(self):
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def text(self, task: str, system: str, prompt: str, effort: str = "low", meta: dict | None = None) -> str:
        raise NotImplementedError

    def json(self, task: str, system: str, prompt: str, schema: dict, effort: str = "low",
             meta: dict | None = None) -> dict:
        raise NotImplementedError


class AnthropicLLM(LLM):
    def __init__(self, model: str):
        super().__init__()
        import anthropic

        self._anthropic = anthropic
        self.model = model
        self.name = model
        self.use_fallbacks = model in FALLBACK_MODELS
        try:
            # Resolves ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / an `ant auth login` profile.
            self.client = anthropic.Anthropic(max_retries=4)
        except Exception as exc:
            raise LLMError(f"No Anthropic credentials found. Set ANTHROPIC_API_KEY in .env ({exc})") from exc

    def _call(self, system: str, prompt: str, effort: str, schema: dict | None) -> str:
        anthropic = self._anthropic
        output_config: dict = {"effort": effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": without_length_limits(schema)}
        kwargs = dict(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
        )
        try:
            if self.use_fallbacks:
                # If a safety classifier declines a request, the API re-runs it on a fallback model.
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
                )
            else:
                resp = self.client.messages.create(**kwargs)
        except TypeError as exc:   # the SDK raises this at request time when no credentials are set
            if "authentication" not in str(exc).lower():
                raise
            raise LLMError("No Anthropic credentials found. Set ANTHROPIC_API_KEY in .env.") from exc
        except anthropic.AuthenticationError as exc:
            raise LLMError("Anthropic rejected the credentials. Check ANTHROPIC_API_KEY in .env.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Anthropic rate limit hit after retries. Lower --workers or try again.") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"Could not reach the Anthropic API: {exc}") from exc

        self.calls += 1
        self.input_tokens += resp.usage.input_tokens
        self.output_tokens += resp.usage.output_tokens
        if resp.stop_reason == "refusal":
            raise LLMError("The model declined this request (stop_reason=refusal).")
        if resp.stop_reason == "max_tokens":
            raise LLMError("The model's reply was cut off at max_tokens.")
        return "".join(block.text for block in resp.content if block.type == "text").strip()

    def text(self, task, system, prompt, effort="low", meta=None):
        return self._call(system, prompt, effort, None)

    def json(self, task, system, prompt, schema, effort="low", meta=None):
        raw = self._call(system, prompt, effort, schema)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Model returned invalid JSON for task '{task}': {raw[:200]}") from exc


class OpenAILLM(LLM):
    """OpenAI via Chat Completions, with strict JSON-schema output for structured calls."""

    def __init__(self, model: str):
        super().__init__()
        import openai

        self._openai = openai
        self.model = model
        self.name = model
        try:
            self.client = openai.OpenAI(max_retries=4)   # reads OPENAI_API_KEY
        except openai.OpenAIError as exc:
            raise LLMError("No OpenAI credentials found. Set OPENAI_API_KEY in .env.") from exc

    def _call(self, task: str, system: str, prompt: str, schema: dict | None) -> str:
        openai = self._openai
        kwargs = dict(model=self.model, messages=[{"role": "system", "content": system},
                                                  {"role": "user", "content": prompt}])
        if schema is not None:
            kwargs["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": task, "schema": without_length_limits(schema),
                                                         "strict": True}}
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except openai.AuthenticationError as exc:
            raise LLMError("OpenAI rejected the credentials. Check OPENAI_API_KEY in .env.") from exc
        except openai.NotFoundError as exc:
            raise LLMError(f"OpenAI does not know the model '{self.model}' (or this key has no access to it). "
                           "Set WEBJEV_LLM_MODEL in .env to a model your account can use.") from exc
        except openai.RateLimitError as exc:
            raise LLMError(f"OpenAI rate limit or quota hit after retries: {exc}") from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"OpenAI API error {exc.status_code}: {exc.message}") from exc
        except openai.APIConnectionError as exc:
            raise LLMError(f"Could not reach the OpenAI API: {exc}") from exc

        self.calls += 1
        if resp.usage:
            self.input_tokens += resp.usage.prompt_tokens
            self.output_tokens += resp.usage.completion_tokens
        choice = resp.choices[0]
        if getattr(choice.message, "refusal", None):
            raise LLMError(f"The model declined this request: {choice.message.refusal}")
        if choice.finish_reason == "length":
            raise LLMError("The model's reply was cut off at its output limit.")
        return (choice.message.content or "").strip()

    def text(self, task, system, prompt, effort="low", meta=None):
        return self._call(task, system, prompt, None)

    def json(self, task, system, prompt, schema, effort="low", meta=None):
        raw = self._call(task, system, prompt, schema)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Model returned invalid JSON for task '{task}': {raw[:200]}") from exc


class OllamaLLM(LLM):
    """A local model served by Ollama (native /api/chat), with schema-constrained JSON output.

    Same local settings as my_version: temperature 0, an 8K context window (Ollama's default would
    truncate our prompts), and a capped output length.
    """

    def __init__(self, model: str):
        super().__init__()
        self.model = model
        self.name = f"ollama/{model}"
        self.url = os.environ.get("WEBJEV_OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/chat"
        self.options = {
            "temperature": float(os.environ.get("WEBJEV_OLLAMA_TEMPERATURE", "0")),
            "num_ctx": int(os.environ.get("WEBJEV_OLLAMA_NUM_CTX", "8192")),
            "num_predict": int(os.environ.get("WEBJEV_OLLAMA_MAX_TOKENS", "2048")),
        }
        self.timeout = float(os.environ.get("WEBJEV_OLLAMA_TIMEOUT", "600"))

    def _call(self, system: str, prompt: str, schema: dict | None) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "stream": False,
            "options": self.options,
        }
        if schema is not None:
            payload["format"] = schema   # constrained decoding: the reply always matches the schema
        self._warn_if_prompt_too_long(system + prompt + (json.dumps(schema) if schema else ""))
        try:
            resp = requests.post(self.url, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise LLMError(f"Could not reach Ollama at {self.url}. Is it running "
                           f"(`brew services start ollama`)? ({exc})") from exc
        if resp.status_code == 404:
            raise LLMError(f"Ollama does not have the model '{self.model}'. Run `ollama pull {self.model}` "
                           "or set WEBJEV_LLM_MODEL in .env.")
        if resp.status_code != 200:
            raise LLMError(f"Ollama error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        self.calls += 1
        self.input_tokens += data.get("prompt_eval_count", 0)
        self.output_tokens += data.get("eval_count", 0)
        if data.get("done_reason") == "length":
            raise LLMCutOff("The model's reply was cut off at its output limit (WEBJEV_OLLAMA_MAX_TOKENS).")
        return (data.get("message", {}).get("content") or "").strip()

    CHARS_PER_TOKEN = 3.0   # conservative for English and JSON, so the estimate errs high

    def _warn_if_prompt_too_long(self, text: str) -> None:
        """Ollama does not fail on a prompt longer than its context window: it silently drops part of the
        prompt and reports only the tokens it kept. So estimate the size before sending, and warn."""
        estimate = int(len(text) / self.CHARS_PER_TOKEN)
        limit = self.options["num_ctx"] - self.options["num_predict"]
        if estimate >= limit:
            print(f"WARNING: an Ollama prompt is about {estimate} tokens, over the {limit} that fit next to the "
                  f"reply in num_ctx={self.options['num_ctx']}; Ollama will drop part of it. "
                  "Raise WEBJEV_OLLAMA_NUM_CTX.", file=sys.stderr)

    def text(self, task, system, prompt, effort="low", meta=None):
        return self._call(system, prompt, None)

    def json(self, task, system, prompt, schema, effort="low", meta=None):
        try:
            raw = self._call(system, prompt, schema)
        except LLMCutOff:
            # Small local models at temperature 0 can loop inside a JSON string until the output cap.
            # Re-asking unchanged would loop the same way, so ask once more for a shorter reply.
            raw = self._call(system + "\n\nYour previous reply was far too long and was cut off. Be brief: "
                             "short summaries, no repetition.", prompt, schema)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Model returned invalid JSON for task '{task}': {raw[:200]}") from exc


def mock_policy(snapshot: dict) -> str:
    """Deterministic stand-in policy shared by the mock LLM and mock Jev.

    With no relevant source it gathers: in the tools loop it reads waiting results before searching again.
    (Coarse-loop snapshots have no `unread_results`, so there it always searches.)
    """
    if "best" in snapshot["question"].lower().split() and not snapshot["clarifications"]:
        return "clarify"
    if not any(s["relevant"] for s in snapshot["sources"]):
        return "read" if snapshot.get("unread_results") else "search"
    return "answer"


class MockLLM(LLM):
    """Offline LLM for tests and UI demos. Canned, deterministic output."""
    name = "mock-llm"

    def text(self, task, system, prompt, effort="low", meta=None):
        self.calls += 1
        meta = meta or {}
        question = meta.get("question", "the question")
        if task == "query":
            n = len(meta.get("search_history", []))
            return question if n == 0 else f"{question} evidence {n + 1}"
        if task == "clarify":
            return "What do you mean by 'best' - which criteria matter most to you?"
        return "(mock text)"

    def json(self, task, system, prompt, schema, effort="low", meta=None):
        self.calls += 1
        meta = meta or {}
        if task == "digest":
            return {
                "sources": [
                    {"id": p["id"], "relevant": True, "summary": f"Mock summary of {p['title']}."}
                    for p in meta.get("pages", [])
                ],
                "information_gaps": [],
            }
        if task == "select":   # keep the first passage of each page
            return {"passage_ids": [page["passages"][0]["id"] for page in meta.get("new_pages", [])
                                    if page["passages"]],
                    "rationale": "Mock policy keeps the first passage of each page."}
        if task == "propose_queries":
            question, n = meta.get("question", "the question"), len(meta.get("search_history", []))
            return {"queries": [question if n + i == 0 else f"{question} evidence {n + i + 1}"
                                for i in range(meta["n"])]}
        if task == "choose_query":
            return {"query_ids": [c["id"] for c in meta["candidate_queries"]][:1], "rationale": "Mock picks the first."}
        if task == "context":   # the first `limit` kept passages
            ids = [p["id"] for s in meta.get("sources", []) for p in (s.get("passages") or [])]
            return {"passage_ids": ids[:meta["limit"]], "rationale": "Mock policy shows the first passages."}
        if task == "answer":
            question = meta.get("question", "the question")
            return {"sentences": [{"text": f"(offline mock answer) Based on the retrieved sources, here is an "
                                           f"answer to: {question}",
                                   "cites": [s["id"] for s in meta.get("sources", [])[:2]]}]}
        if task == "decide":
            action = mock_policy(meta)
            return {"action": action, "rationale": f"Mock policy chose {action}.",
                    "confidence": 0.8, "evidence_sufficiency": 0.75 if action == "answer" else 0.1}
        if task == "review":
            return {"accept": True, "rationale": "Mock review accepts the draft."}
        if task == "pick":
            ids = [r["id"] for r in meta.get("unread_results", [])][:meta.get("k", 1)]
            return {"result_ids": ids, "rationale": "Mock policy reads the first unread results."}
        if task == "judge":
            return {"truthful": True, "informative": True, "reason": "Mock judge."}
        raise LLMError(f"MockLLM has no canned output for task '{task}'")
