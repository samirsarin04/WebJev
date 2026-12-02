"""The decider axis: who makes each loop's decisions (see PREMISE.md).

  coarse loop (Controller):      LLMController,      JevController
  tools loop  (ToolController):  LLMToolController,  JevToolController

The LLM controllers decide WebGPT-style, with schema-constrained JSON; the Jev controllers ask Jev
(Choice + Score + Noul) and the LLM only writes text. Within a loop the decider is the only thing that
differs.

A coarse controller makes only the high-level decisions: the next action and the draft review. A tool
controller also makes every decision inside the tools loop's actions: which unread results to read
(`pick`), which passages of a page to keep (`select_passages`), which kept passages each writer sees
(`select_context`) and which candidate query to run (`choose_query`).
"""
from .base import (ACTIONS, CONTEXT_CRITERIA, TOOL_ACTIONS, Controller, ToolController, kept_passage_ids,
                   tool_actions)
from .jev import DECIDE_QUESTIONS, REVIEW_QUESTIONS, JevController, JevToolController
from .llm import LLMController, LLMToolController

__all__ = ["ACTIONS", "CONTEXT_CRITERIA", "DECIDE_QUESTIONS", "REVIEW_QUESTIONS", "TOOL_ACTIONS", "Controller",
           "JevController", "JevToolController", "LLMController", "LLMToolController", "ToolController",
           "kept_passage_ids", "tool_actions"]
