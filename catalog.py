"""Catalog normalization. Turns raw scraped records into clean CatalogItems.

Encodes every data-quality quirk found in the catalog:
  - embedded whitespace/newlines in names   (e.g. "Microsoft \\n    365 (New)")
  - duplicate keys                           (e.g. Sales Interview Guide)
  - unparseable durations                    ("Untimed", "-", "N/A", "TBC", "0 minutes", "")
"""
from __future__ import annotations
import json
import re
from pathlib import Path

from models import CatalogItem

KEY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}
CODE_ORDER = ["A", "B", "C", "D", "E", "K", "P", "S"]
_CODE_INDEX = {c: i for i, c in enumerate(CODE_ORDER)}

_REPORT_RE = re.compile(r"report|profile|guide|cards|framework|planner", re.I)
_WS_RE = re.compile(r"\s+")


def clean_name(name: str) -> str:
    """Collapse all whitespace (including embedded newlines) to single spaces."""
    return _WS_RE.sub(" ", (name or "")).strip()


def normalize_keys(keys: list[str]) -> list[str]:
    """Dedupe, drop unknowns, order canonically."""
    seen, out = set(), []
    for k in keys or []:
        k = (k or "").strip()
        if k in KEY_TO_CODE and k not in seen:
            seen.add(k)
            out.append(k)
    out.sort(key=lambda k: _CODE_INDEX[KEY_TO_CODE[k]])
    return out


def keys_to_test_type(keys: list[str]) -> str:
    return ",".join(KEY_TO_CODE[k] for k in keys)


def duration_bucket(duration_text: str) -> str:
    m = re.search(r"\d+", duration_text or "")
    if not m:
        return "unknown"
    n = int(m.group())
    if n == 0:            # "0 minutes" is a data artifact, not a real duration
        return "unknown"
    if n <= 10:
        return "short"
    if n <= 25:
        return "medium"
    return "long"


def is_report(name: str, keys: list[str], languages: list[str], duration_text: str) -> bool:
    if _REPORT_RE.search(name):
        return True
    if keys == ["Development & 360"]:
        return True
    if not duration_text and not languages:
        return True
    return False


def normalize_record(raw: dict) -> CatalogItem:
    name = clean_name(raw.get("name", ""))
    keys = normalize_keys(raw.get("keys", []))
    languages = raw.get("languages", []) or []
    duration_text = (raw.get("duration") or "").strip()
    return CatalogItem(
        entity_id=str(raw.get("entity_id", "")),
        name=name,
        url=raw.get("link", ""),
        test_type=keys_to_test_type(keys),
        keys=keys,
        description=clean_name(raw.get("description", "")),
        job_levels=raw.get("job_levels", []) or [],
        languages=languages,
        duration_text=duration_text,
        duration_bucket=duration_bucket(duration_text),
        remote=raw.get("remote", ""),
        adaptive=raw.get("adaptive", ""),
        is_report=is_report(name, keys, languages, duration_text),
    )


def load_catalog(path: str | Path) -> list[CatalogItem]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f, strict=False)
    items, seen_ids = [], set()
    for rec in raw:
        item = normalize_record(rec)
        if not item.entity_id or not item.url or not item.name:
            continue                       # skip records missing a join key
        if item.entity_id in seen_ids:
            continue                       # de-dupe by entity_id
        seen_ids.add(item.entity_id)
        items.append(item)
    return items
