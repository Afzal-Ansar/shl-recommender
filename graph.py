"""LangGraph controller. Builds the StateGraph and compiles it once.

State keys: messages, extract, candidates, reply, recommendations, end_of_conversation.
No checkpointer — statelessness is a hard requirement.
"""
from __future__ import annotations
from functools import lru_cache
from typing import TypedDict, Any

from langgraph.graph import StateGraph, END

import nodes


class State(TypedDict, total=False):
    messages: list[dict]
    extract: Any
    candidates: list
    reply: str
    recommendations: list
    end_of_conversation: bool


@lru_cache(maxsize=1)
def build_graph():
    g = StateGraph(State)
    g.add_node("extractor", nodes.extract_node)
    g.add_node("clarify", nodes.clarify_node)
    g.add_node("refuse", nodes.refuse_node)
    g.add_node("recommend", nodes.recommend_node)
    g.add_node("validate", nodes.validate_node)

    g.set_entry_point("extractor")
    g.add_conditional_edges("extractor", nodes.route,
                            {"refuse": "refuse", "clarify": "clarify", "recommend": "recommend"})
    g.add_edge("clarify", "validate")
    g.add_edge("refuse", "validate")
    g.add_edge("recommend", "validate")
    g.add_edge("validate", END)
    return g.compile()
