"""Replay harness. Drives the compiled graph through scripted conversation turns
(mirroring the public traces) and computes Recall@10 on the final shortlist.

The real grader uses an LLM to simulate the user; for local iteration we script the
user turns from the traces. Add more scenarios below as you transcribe them.

    python -m eval.replay
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import retrieval
from graph import build_graph

# Each scenario: ordered user turns + the expected final shortlist (by product name).
SCENARIOS = [
    {
        "name": "C1 senior leadership selection",
        "user_turns": [
            "We need a solution for senior leadership.",
            "The pool consists of CXOs, director-level positions; people with more than 15 years of experience.",
            "Selection — comparing candidates against a leadership benchmark.",
            "Perfect, that's what we need.",
        ],
        "expected": [
            "Occupational Personality Questionnaire OPQ32r",
            "OPQ Universal Competency Report 2.0",
            "OPQ Leadership Report",
        ],
    },
    {
        "name": "C9 senior backend engineer (JD + refine)",
        "user_turns": [
            'Here\'s the JD: "Senior Full-Stack Engineer — 5+ years across Core Java, Spring, '
            'REST API design, Angular, SQL, AWS, and Docker. Owns microservice delivery."',
            "Backend-leaning. Day-one priorities are Core Java and Spring; SQL is constant. Angular is occasional.",
            "Senior IC. They lead design on their own services but don't manage other engineers.",
            "Add AWS and Docker. Drop REST.",
            "Keep Verify G+. Locking it in.",
        ],
        "expected": [
            "Core Java (Advanced Level) (New)", "Spring (New)", "SQL (New)",
            "Amazon Web Services (AWS) Development (New)", "Docker (New)",
            "SHL Verify Interactive G+", "Occupational Personality Questionnaire OPQ32r",
        ],
    },
]


def recall_at_k(returned_names, expected_names, k=10):
    got = {n.strip().lower() for n in returned_names[:k]}
    exp = {n.strip().lower() for n in expected_names}
    if not exp:
        return 1.0
    return len(got & exp) / len(exp)


def run():
    retrieval.load_artifacts()
    graph = build_graph()
    total = 0.0
    for sc in SCENARIOS:
        messages = []
        final_recs = []
        for turn in sc["user_turns"]:
            messages.append({"role": "user", "content": turn})
            out = graph.invoke({"messages": messages})
            reply = out.get("reply", "")
            messages.append({"role": "assistant", "content": reply})
            if out.get("recommendations"):
                final_recs = out["recommendations"]
        names = [r.name if hasattr(r, "name") else r["name"] for r in final_recs]
        r = recall_at_k(names, sc["expected"])
        total += r
        print(f"{sc['name']:<44} Recall@10 = {r:.2f}  ({len(names)} recs)")
    print(f"\nMean Recall@10 over {len(SCENARIOS)} scenarios = {total / len(SCENARIOS):.3f}")


if __name__ == "__main__":
    run()
