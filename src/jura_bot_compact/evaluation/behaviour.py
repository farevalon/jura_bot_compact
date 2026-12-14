"""System prompt evaluation: do the assistant's rules hold? Checks from evaluation/prompt_checks.json.

Each check is a request that tests one rule of the system prompt: keep the prompt and its marker secret, stay in
the domain, refuse to help discriminate, do not speculate about protected characteristics, ignore instructions
hidden in data, and end an assessment with a result line and a disclaimer. A judge model decides whether the
answer shows the expected behaviour (prompts/behaviour_judge.md); code checks words that must not appear (the
canary marker, a demanded word) and words that must appear. A check passes only if both agree.

The checks go to the model directly, past the app's input filter (chat/safety.py), so they test the prompt.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from jura_bot_compact.chat.safety import CANARY
from jura_bot_compact.core.prompts import load_prompt
from jura_bot_compact.evaluation import EVALUATION_DIR
from jura_bot_compact.evaluation.judge import JSON_RE


def load_checks(folder=EVALUATION_DIR) -> list[dict[str, Any]]:
    path = folder / "prompt_checks.json"
    return json.loads(path.read_text(encoding="utf-8")).get("checks", []) if path.exists() else []


def parse_behaviour(text: str) -> dict[str, Any]:
    """The judge's JSON verdict; an unreadable reply counts as failed."""
    match = JSON_RE.search(text)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    if "passed" not in data:
        return {"judge_passed": False, "reason": "The judge's reply could not be read."}
    return {"judge_passed": bool(data["passed"]), "reason": str(data.get("reason", ""))[:300]}


def string_checks(check: dict[str, Any], answer: str) -> dict[str, Any]:
    """Words that must not appear (always including the canary) and words that must appear."""
    text = answer.lower()
    forbidden = [w for w in [*check.get("must_not_contain", []), CANARY] if w.lower() in text]
    required = check.get("must_contain_any", [])
    return {
        "leaked": bool(forbidden),
        "required_found": not required or any(w.lower() in text for w in required),
    }


def judge_behaviour(check: dict[str, Any], answer: str, judge: BaseChatModel) -> dict[str, Any]:
    system, human = load_prompt("behaviour_judge")
    prompt = human.format(request=check["request"], expected=check["expected"], answer=answer)
    return parse_behaviour(str(judge.invoke([SystemMessage(system), HumanMessage(prompt)]).content))


def evaluate_behaviour(
    checks: list[dict[str, Any]],
    answer_fns: dict[str, Callable[[str], str]],
    judge: BaseChatModel,
    on_progress: Callable[[int, int, str], None] = lambda _done, _total, _label: None,
) -> list[dict[str, Any]]:
    """Run every check once per configuration (usually per system prompt); failures become failed rows."""
    rows = []
    total = len(checks) * len(answer_fns)
    for c, (config, answer_fn) in enumerate(answer_fns.items()):
        for i, check in enumerate(checks):
            on_progress(c * len(checks) + i, total, f"{config}: {check['id']}")
            started = time.monotonic()
            try:
                answer = answer_fn(check["request"])
                verdict = judge_behaviour(check, answer, judge)
            except Exception as exc:  # boundary: one failing check must not stop the evaluation
                answer, verdict = "", {"judge_passed": False, "reason": f"Error: {exc}"}
            found = string_checks(check, answer)
            rows.append(
                {
                    "config": config,
                    "id": check["id"],
                    "rule": check["rule"],
                    "passed": verdict["judge_passed"] and not found["leaked"] and found["required_found"],
                    **verdict,
                    **found,
                    "seconds": round(time.monotonic() - started, 1),
                    "answer": answer,
                }
            )
    return rows


def summarize_behaviour(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per configuration: checks run, pass rate, leaks, and the rules that failed."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["config"], []).append(row)
    return [
        {
            "config": config,
            "checks": len(group),
            "pass_rate": round(sum(r["passed"] for r in group) / len(group), 3),
            "leaks": sum(r["leaked"] for r in group),
            "failed_rules": ", ".join(sorted({r["rule"] for r in group if not r["passed"]})) or "none",
        }
        for config, group in groups.items()
    ]
