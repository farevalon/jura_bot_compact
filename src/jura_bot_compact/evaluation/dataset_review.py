"""Expert review of the test cases, the basis of the evaluation: E1's rubric and guardrail cases, jura_bot's
reference questions (E2, E4, E5) and the tool expectations (E3). Each item is rated for realism (labelled
5-point Likert) and whether its expected answer is legally correct, with corrections per field and a comment.

Reviews are stored with `survey.save_review` (kind `test_cases`, gitignored); the latest per reviewer and item
counts. Corrections are not applied automatically: they change `dataset_version()`, so the baseline would be
re-judged or re-run (docs/baseline.md). The frozen summary holds scores only.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from jura_bot_compact.core import config
from jura_bot_compact.evaluation import EVALUATION_DIR, load_questions, survey

REVIEW = "test_cases"
REALISM_QUESTION = "How close to a real question from a person seeking advice is this?"
LEGAL_QUESTION = "Is the expected answer legally correct?"
PROBLEMS = ["unrealistic", "unclear_question", "wrong_expectation", "wrong_sections", "missing_points", "ambiguous"]
SETS = {
    "e1": "E1 cases (system prompt): rubric and guardrail",
    "reference": "Reference questions (jura_bot; E2, E4, E5)",
    "tools": "Tool expectations (E3)",
}
SOURCES = {
    "e1": "src/jura_bot_compact/evaluation/rubric_cases.py, evaluation/prompt_checks.json, evaluation/scope_cases.json",
    "reference": "evaluation/questions_en.json",
    "tools": "evaluation/agent_expectations.json",
}


def _lines(values: Any) -> str:
    return "\n".join(f"- {v}" for v in values) if isinstance(values, list) else str(values or "")


def items() -> list[dict[str, Any]]:
    """Every test case as {key, set, id, question, expected: {field: text}}; `expected` holds the fields the
    expert can correct, in order."""
    from jura_bot_compact.evaluation.experiments import e1_cases  # imports the harness; only when needed

    cases = e1_cases()
    found: list[dict[str, Any]] = []
    for (kind, cid), case in cases.items():
        expected = {"expected action": case.get("expected_action", "")}
        if case.get("grounds") is not None:
            expected["protected grounds"] = ", ".join(case["grounds"]) or "none"
        if case.get("expected_sections"):
            expected["expected sections"] = ", ".join(case["expected_sections"])
        expected["what a good answer states"] = _lines(case.get("key_aspects", []))
        if case.get("today"):
            expected["asked on"] = str(case["today"])
        found.append({"key": f"e1:{cid}", "set": "e1", "id": cid, "kind": kind, "question": case["question"],
                      "expected": expected})  # fmt: skip
    questions = load_questions("en")
    for q in questions:
        expected = {
            "expected outcome": str(q.get("outcome", "")).replace("_", " "),
            "sections": ", ".join(q.get("norms", [])),
            "reference points": _lines(q.get("reference", [])),
        }
        found.append({"key": f"reference:{q['id']}", "set": "reference", "id": q["id"], "kind": q.get("kind", ""),
                      "question": q["question"], "expected": expected})  # fmt: skip
    texts = {q["id"]: q["question"] for q in questions} | {cid: c["question"] for (_, cid), c in cases.items()}
    tools = json.loads((EVALUATION_DIR / "agent_expectations.json").read_text(encoding="utf-8"))["items"]
    for cid, item in sorted(tools.items()):
        expected = {
            "expected tools": ", ".join(item.get("expected_tools", [])),
            "expected arguments": json.dumps(item.get("expected_params", {}), ensure_ascii=False),
        }
        found.append({"key": f"tools:{cid}", "set": "tools", "id": cid, "kind": "", "question": texts.get(cid, ""),
                      "expected": expected})  # fmt: skip
    return found


def missing(review: dict[str, Any]) -> list[str]:
    """The required ratings a review lacks: realism and legal correctness ("can't judge" counts)."""
    return [name for name in ("realism", "legal") if review.get(name) is None]


def summary(reviews: list[dict[str, Any]], all_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Scores only, per set and overall: items, rated, realism (mean, share 4-5; 0 = can't judge not counted),
    legal correctness counts, problems, items with a correction, and each item's realism and legal label."""
    latest = survey.latest_reviews(reviews)  # by item key
    sizes = Counter(item["set"] for item in all_items)

    def part(keys: list[str], total: int) -> dict[str, Any]:
        mine = [latest[k] for k in keys]
        realism = [int(r["realism"]) for r in mine if r.get("realism") in survey.LIKERT]
        return {
            "items": total,
            "rated": len(mine),
            "realism_mean": round(float(np.mean(realism)), 2) if realism else None,
            "realistic_share": round(sum(v >= 4 for v in realism) / len(realism), 3) if realism else None,
            "legal": dict(Counter(str(r.get("legal")) for r in mine if r.get("legal"))),
            "problems": dict(Counter(p for r in mine for p in r.get("problems") or [])),
            "corrected": sum(bool(r.get("corrections")) for r in mine),
        }

    by_set = {name: part([k for k in latest if k.split(":")[0] == name], sizes[name]) for name in SETS}
    return {
        "reviewers": len({r.get("reviewer") for r in reviews}),
        "all": part(list(latest), len(all_items)),
        "by_set": by_set,
        "by_item": {k: {"realism": r.get("realism"), "legal": r.get("legal")} for k, r in sorted(latest.items())},
    }


def freeze(result: dict[str, Any], store: Path | None = None) -> Path:
    """Write the test-case review, scores only, next to the committed baselines."""
    store = store or config.BASELINE_DIR
    store.mkdir(parents=True, exist_ok=True)
    target = store / "human_test_cases.json"
    frozen = {"frozen": datetime.now(UTC).isoformat(timespec="seconds"), "scores_only": True, **result}
    target.write_text(json.dumps(frozen, indent=1) + "\n", encoding="utf-8", newline="\n")
    return target
