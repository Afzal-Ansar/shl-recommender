"""All Pydantic models: the catalog item, the API contract, and the LLM structured outputs."""
from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Catalog                                                                      #
# --------------------------------------------------------------------------- #
class CatalogItem(BaseModel):
    entity_id: str
    name: str
    url: str
    test_type: str                 # comma-joined codes, e.g. "K,S"
    keys: list[str] = []           # canonical category names, deduped + ordered
    description: str = ""
    job_levels: list[str] = []
    languages: list[str] = []
    duration_text: str = ""        # raw display string
    duration_bucket: str = "unknown"   # short | medium | long | unknown
    remote: str = ""
    adaptive: str = ""
    is_report: bool = False


# --------------------------------------------------------------------------- #
# API contract  (schema is non-negotiable — do not add/rename fields)          #
# --------------------------------------------------------------------------- #
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False


# --------------------------------------------------------------------------- #
# Internal — extractor structured output                                       #
# --------------------------------------------------------------------------- #
class Slots(BaseModel):
    role: Optional[str] = None
    seniority: Optional[str] = None
    skills: list[str] = Field(default_factory=list)
    language: Optional[str] = None
    test_type_prefs: list[str] = Field(default_factory=list)   # e.g. ["P","A"]
    job_level: Optional[str] = None
    time_constraint: Optional[str] = None   # "short" if user wants quick tests, else None


class ExtractResult(BaseModel):
    slots: Slots = Field(default_factory=Slots)
    intent: Literal["clarify", "recommend", "refine", "compare", "refuse", "confirm_end"] = "clarify"
    adds: list[str] = Field(default_factory=list)
    drops: list[str] = Field(default_factory=list)
    prior_shortlist: list[str] = Field(default_factory=list)   # names already shown
    retrieval_query: str = ""
    off_topic: bool = False


# --------------------------------------------------------------------------- #
# Internal — generator structured output                                       #
# --------------------------------------------------------------------------- #
class GenResult(BaseModel):
    reply: str = ""
    chosen_ids: list[str] = Field(default_factory=list)   # entity_ids, 0..10
    end_of_conversation: bool = False
