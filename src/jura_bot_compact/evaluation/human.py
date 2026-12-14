"""Human-centred evaluation: the user's own star ratings (1-5) of the assistant's answers.

Ratings come from two places:
- answers in sessions: rated under each answer, saved with the session; `collect_ratings` gathers them with
  the configuration that produced the answer (model, retrieval strategy, system prompt);
- answers in the evaluation runs: rated next to the judge's score, so `agreement` can compare human and judge.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def collect_ratings(sessions: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per rated assistant answer in the saved sessions."""
    rows = []
    for session in sessions:
        for msg in session.get("messages", []):
            if msg.get("role") == "assistant" and msg.get("rating"):
                rows.append(
                    {
                        "session": session.get("title", ""),
                        "date": (session.get("updated") or session.get("created") or "")[:10],
                        "feature": msg.get("feature", ""),
                        "model": msg.get("model", ""),
                        "strategy": msg.get("strategy", ""),
                        "prompt": msg.get("prompt", ""),
                        "stars": int(msg["rating"]),
                    }
                )
    return rows


def summarize_ratings(rows: list[dict[str, Any]], by: str) -> list[dict[str, Any]]:
    """Number of ratings and mean stars per value of `by` (for example "strategy"), best first."""
    groups: dict[str, list[int]] = {}
    for row in rows:
        groups.setdefault(row.get(by) or "unknown", []).append(row["stars"])
    summary = [{by: k, "ratings": len(v), "mean_stars": round(sum(v) / len(v), 2)} for k, v in groups.items()]
    return sorted(summary, key=lambda r: -r["mean_stars"])


def agreement(rows: list[dict[str, Any]], human: dict[str, int], score_key: str = "score") -> dict[str, Any]:
    """Compare the user's stars with the judge's 1-5 score on the rows the user rated.

    `human` maps a row key ("config|id") to stars. Returns the number rated, both means, the mean absolute
    difference and the share of answers where human and judge are at most one star apart.
    """
    pairs = [(human[k], r[score_key]) for r in rows if (k := f"{r['config']}|{r['id']}") in human]
    if not pairs:
        return {"rated": 0}
    diffs = [abs(h - j) for h, j in pairs]
    return {
        "rated": len(pairs),
        "mean_human": round(sum(h for h, _ in pairs) / len(pairs), 2),
        "mean_judge": round(sum(j for _, j in pairs) / len(pairs), 2),
        "mean_abs_difference": round(sum(diffs) / len(diffs), 2),
        "within_one_star": round(sum(d <= 1 for d in diffs) / len(diffs), 3),
    }
