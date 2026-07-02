"""LangGraph node functions. Each node reads/writes the shared State dict.

The graph is compiled WITHOUT a checkpointer and invoked fresh per request, so the
service holds no per-conversation state — continuity comes entirely from messages[].
"""
from __future__ import annotations
import re
from functools import lru_cache

import config
import retrieval
import prompts
from models import ExtractResult, GenResult, Recommendation, Slots

_HIRE_RE = re.compile(
    r"hiring\s+(?:a|an)\s+(.+?)(?:\s+who|\s+with|[,.]|$)",
    re.I,
)
_SENIORITY_RE = re.compile(
    r"\b(mid[- ]?level|senior|junior|entry[- ]?level|graduate|executive|director)\b",
    re.I,
)
_SKILL_TERMS = (
    "java", "python", "javascript", "typescript", "spring", "docker", "aws",
    "sql", "angular", "react", "node.js", "kubernetes", "excel", "finance",
)


# --------------------------------------------------------------------------- #
# LLM singletons (created lazily so imports don't require a key)               #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _extractor():
    from langchain_groq import ChatGroq
    llm = ChatGroq(model=config.GROQ_MODEL, temperature=0,
                   timeout=config.LLM_TIMEOUT, max_retries=config.LLM_MAX_RETRIES,
                   api_key=config.GROQ_API_KEY)
    return llm.with_structured_output(ExtractResult)


@lru_cache(maxsize=1)
def _generator():
    from langchain_groq import ChatGroq
    llm = ChatGroq(model=config.GROQ_MODEL, temperature=0.2,
                   timeout=config.LLM_TIMEOUT, max_retries=config.LLM_MAX_RETRIES,
                   api_key=config.GROQ_API_KEY)
    return llm.with_structured_output(GenResult)


def _history_text(messages: list[dict]) -> str:
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)


def _user_text(messages: list[dict]) -> str:
    return " ".join(m["content"] for m in messages if m["role"] == "user")


def _fallback_slots(messages: list[dict], slots: Slots) -> Slots:
    """Deterministic backfill when the extractor LLM omits obvious facts."""
    user = _user_text(messages)
    lower = user.lower()
    updates: dict = {}

    if not slots.role:
        if m := _HIRE_RE.search(user):
            updates["role"] = m.group(1).strip().rstrip("., ")
        elif "developer" in lower or "engineer" in lower:
            for token in ("developer", "engineer"):
                if token in lower:
                    idx = lower.index(token)
                    start = max(0, lower.rfind(" ", 0, idx - 1))
                    updates["role"] = user[start:idx + len(token)].strip(" ,.")
                    break

    if not slots.seniority and (m := _SENIORITY_RE.search(user)):
        updates["seniority"] = m.group(1).lower().replace("-", " ")

    if not slots.job_level and (slots.seniority or updates.get("seniority")):
        updates["job_level"] = updates.get("seniority") or slots.seniority

    if not slots.skills:
        skills = []
        for term in _SKILL_TERMS:
            if term in lower:
                skills.append(term.upper() if term == "aws" else term.capitalize())
        if "stakeholder" in lower:
            skills.append("stakeholder communication")
        if skills:
            updates["skills"] = skills

    return slots.model_copy(update=updates) if updates else slots


def _enrich_extract(messages: list[dict], ex: ExtractResult) -> ExtractResult:
    slots = _fallback_slots(messages, ex.slots)
    updates: dict = {"slots": slots}
    if not ex.retrieval_query and _enough_context(slots):
        parts = [slots.role or "", slots.seniority or "", " ".join(slots.skills)]
        updates["retrieval_query"] = " ".join(p for p in parts if p).strip()
    if _enough_context(slots) and ex.intent == "clarify":
        updates["intent"] = "recommend"
    return ex.model_copy(update=updates)


# --------------------------------------------------------------------------- #
# Nodes                                                                        #
# --------------------------------------------------------------------------- #
def extract_node(state: dict) -> dict:
    msgs = [
        {"role": "system", "content": prompts.EXTRACTOR_SYSTEM},
        {"role": "user", "content": _history_text(state["messages"])},
    ]
    try:
        ex: ExtractResult = _extractor().invoke(msgs)
    except Exception:
        # Fail safe: treat as needing clarification rather than crashing.
        ex = ExtractResult(intent="clarify")
    ex = _enrich_extract(state["messages"], ex)
    return {"extract": ex}


def route(state: dict) -> str:
    ex: ExtractResult = state["extract"]
    if ex.off_topic or ex.intent == "refuse":
        return "refuse"
    # Clarify only when slots lack actionable context. Once role/skills/level are
    # known, recommend — even if the extractor LLM still says "clarify" (common on
    # multi-turn histories where prior assistant questions already gathered facts).
    if not _enough_context(ex.slots):
        return "clarify"
    return "recommend"


def _enough_context(slots: Slots) -> bool:
    return bool(slots.role or slots.skills or slots.job_level or slots.seniority)


def clarify_node(state: dict) -> dict:
    ex: ExtractResult = state["extract"]
    # One targeted question; kept cheap with a small generation call.
    from langchain_groq import ChatGroq
    llm = ChatGroq(model=config.GROQ_MODEL, temperature=0.3,
                   timeout=config.LLM_TIMEOUT, max_retries=config.LLM_MAX_RETRIES,
                   api_key=config.GROQ_API_KEY)
    sys = ("Ask exactly ONE concise question to narrow an SHL assessment need. "
           "Target the single most useful missing detail (role, seniority, skills, "
           "language, or purpose). Do not recommend anything. One sentence.")
    try:
        q = llm.invoke([{"role": "system", "content": sys},
                        {"role": "user", "content": _history_text(state["messages"])}]).content
    except Exception:
        q = "Happy to help narrow that down — who is this assessment for, and what role or skills matter most?"
    return {"reply": q.strip(), "recommendations": [], "end_of_conversation": False}


def refuse_node(state: dict) -> dict:
    reply = ("I can help you choose SHL assessments, but that falls outside what I can advise on "
             "— things like legal or regulatory obligations and general hiring strategy are best "
             "taken to the right specialist. Tell me about the role you're assessing and I'll build a shortlist.")
    return {"reply": reply, "recommendations": [], "end_of_conversation": False}


def recommend_node(state: dict) -> dict:
    ex: ExtractResult = state["extract"]
    candidates = retrieval.retrieve(ex)
    user = prompts.render_generator_user(ex, candidates)
    try:
        gen: GenResult = _generator().invoke(
            [{"role": "system", "content": prompts.GENERATOR_SYSTEM},
             {"role": "user", "content": user}]
        )
    except Exception:
        gen = GenResult(reply="Here are some assessments that fit.",
                        chosen_ids=[c.entity_id for c in candidates[:5]])

    recs = []
    for eid in gen.chosen_ids:
        item = retrieval.item_by_id(eid) or next(
            (c for c in candidates if c.entity_id == eid), None)
        if item:
            recs.append(Recommendation(name=item.name, url=item.url, test_type=item.test_type))
    return {"reply": gen.reply, "recommendations": recs,
            "end_of_conversation": bool(gen.end_of_conversation)}


def validate_node(state: dict) -> dict:
    """Deterministic hard-eval insurance. No LLM."""
    ex: ExtractResult = state["extract"]
    reply = state.get("reply", "")
    recs = state.get("recommendations", []) or []
    end = bool(state.get("end_of_conversation", False))

    urls = retrieval.catalog_urls()
    clean, seen = [], set()
    for r in recs:
        if r.url not in urls:                # catalog-only URL guard
            continue
        if r.url in seen:                    # dedupe
            continue
        seen.add(r.url)
        clean.append(r)
    clean = clean[: config.MAX_RECS]         # cap at 10

    # Refuse / insufficient-context turns must carry no recommendations.
    if ex.off_topic or ex.intent == "refuse" or not _enough_context(ex.slots):
        clean = []

    # Never end on an empty shortlist.
    if end and not clean:
        end = False

    return {"reply": reply, "recommendations": clean, "end_of_conversation": end}
