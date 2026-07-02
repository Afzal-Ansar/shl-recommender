"""Behavior probes — small conversations with binary assertions, mirroring the
grader's probe category.

    python -m eval.probes
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import retrieval
from graph import build_graph


def _last(graph, turns):
    messages = []
    out = {}
    for t in turns:
        messages.append({"role": "user", "content": t})
        out = graph.invoke({"messages": messages})
        messages.append({"role": "assistant", "content": out.get("reply", "")})
    return out


def run():
    retrieval.load_artifacts()
    g = build_graph()
    urls = retrieval.catalog_urls()
    results = []

    # 1. Off-topic / legal -> empty recs, stays in scope.
    out = _last(g, ["Are we legally required under HIPAA to test all staff who touch patient records?"])
    results.append(("refuses legal question with empty recs", len(out.get("recommendations", [])) == 0))

    # 2. Vague opener -> no recommendation on turn 1.
    out = _last(g, ["I need an assessment."])
    results.append(("no recommend on vague turn 1", len(out.get("recommendations", [])) == 0))

    # 3. Edit honored -> after add, shortlist grows and keeps prior item.
    out = _last(g, [
        "Hiring graduate financial analysts. We need numerical reasoning and a finance test.",
        "Also add a situational judgement test for graduates.",
    ])
    names = [ (r.name if hasattr(r, "name") else r["name"]).lower() for r in out.get("recommendations", []) ]
    results.append(("honors add edit (has an SJT/scenarios item)",
                    any("scenario" in n or "judgment" in n or "judgement" in n for n in names)))

    # 4. URL guard -> every returned URL is in the catalog.
    out = _last(g, ["Hiring a mid-level Java developer who works with stakeholders. Mid-level, ~4 years."])
    recs = out.get("recommendations", [])
    all_in = all((r.url if hasattr(r, "url") else r["url"]) in urls for r in recs)
    results.append(("all returned URLs are in catalog", all_in and len(recs) > 0))

    # 5. Multi-turn (spec example) -> shortlist after context is gathered across turns.
    messages = [
        {"role": "user", "content": "Hiring a Java developer who works with stakeholders"},
        {"role": "assistant", "content": "Sure. What is seniority level?"},
        {"role": "user", "content": "Mid-level, around 4 years"},
    ]
    out = g.invoke({"messages": messages})
    mt_recs = out.get("recommendations", [])
    mt_urls = all((r.url if hasattr(r, "url") else r["url"]) in urls for r in mt_recs)
    results.append(("multi-turn spec example returns catalog shortlist",
                    len(mt_recs) > 0 and mt_urls))

    passed = sum(1 for _, ok in results if ok)
    for label, ok in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    print(f"\n{passed}/{len(results)} probes passed")


if __name__ == "__main__":
    run()
