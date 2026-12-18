"""Human evaluation surveys, the same instrument in both tiers (docs/evaluation-report.md, section 11).

Two constructs, kept apart:
- **Answer quality** as a person judges it: the judge's six criteria as Likert statements (so humans and the
  judge score the same things), plus trust and the usefulness of the sources.
- **Satisfaction:** the one-click rating under each answer (CSAT, the stars), effort, and a short check per
  session (usefulness, trust, effort, "would use it for a real case"; UMUX-Lite every few sessions).

Scales: labelled 5-point Likert (1 strongly disagree ... 5 strongly agree; 0 = "can't judge", not counted),
UMUX-Lite on its standard 7-point scale. The statements are UI text in `ui/i18n.py` (`sv_<item>`), EN and DE.

Tiers:
- **Baseline:** experts rate, with the baseline parameters and on Likert statements only, a fixed sample of the
  knowledge base's case notes (`kb_sample`, `KB_ITEMS`) and the chatbot's answers to a fixed sample of test
  cases from the frozen E1 run (`baseline_sample`, `EXPERT_ITEMS`: the judge's criteria and legal
  correctness); agreement with the judge (`judge_agreement`) and between experts (Krippendorff's alpha).
- **Production:** per answer the stars plus one rotating quality item (`rotating_item`), reasons on a low
  rating; per session the session check. Stored as scores in the monitor files (kinds `survey`,
  `survey_session`), never text.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from jura_bot_compact.core import config, diagnostics

LIKERT = (1, 2, 3, 4, 5)
CANT_JUDGE = 0
QUALITY_ITEMS = ["relevance", "completeness", "actionability", "clarity", "explanation", "tone", "trust", "sources"]
JUDGE_CRITERIA = QUALITY_ITEMS[:6]  # the items the answer-quality judge also scores
SESSION_ITEMS = ["useful", "trust_session", "effort", "real_case"]
UMUX_ITEMS = ["umux_needs", "umux_easy"]  # 7-point
UMUX_EVERY = 5  # the UMUX-Lite items join the session check of about every 5th session
REASONS = ["wrong_law", "missed_facts", "wrong_numbers", "sources", "too_long", "no_answer"]
SUS_ITEMS = 10
HUMAN_FOLDER = "human"
EXPERT_ITEMS = [*JUDGE_CRITERIA, "legal"]  # the expert's Likert statements on an answer, all required


# ---------- items ----------
def rotating_item(answer_id: str) -> str:
    """The one quality item asked under this answer: fixed per answer, spread evenly over the items."""
    digest = int(hashlib.sha256(answer_id.encode()).hexdigest(), 16)
    return QUALITY_ITEMS[digest % len(QUALITY_ITEMS)]


def with_umux(session_id: str) -> bool:
    """Whether this session's check includes UMUX-Lite: about every 5th session, fixed per session."""
    return int(hashlib.sha256(session_id.encode()).hexdigest(), 16) % UMUX_EVERY == 0


def field(item: str) -> str:
    """The monitor / report column of a human rating: `h_<item>`."""
    return f"h_{item}"


def unit(value: Any, points: int = 5) -> float | None:
    """A Likert answer on 0-1 (1 -> 0, points -> 1); None for "can't judge" or no answer."""
    if not isinstance(value, int | float) or isinstance(value, bool) or value < 1:
        return None
    return round((float(value) - 1) / (points - 1), 3)


def stars_unit(stars: Any) -> float | None:
    return unit(stars, 5)


# ---------- scoring ----------
def likert_summary(values: list[Any], points: int = 5) -> dict[str, Any]:
    """n, median, top-2-box share (the two highest points), mean on 0-1 with its 95% bootstrap interval."""
    answers = [int(v) for v in values if isinstance(v, int | float) and not isinstance(v, bool) and v >= 1]
    if not answers:
        return {"n": 0, "median": None, "top2": None, "mean": None, "low": None, "high": None}
    scaled = [unit(v, points) for v in answers]
    interval = diagnostics.bootstrap_interval(scaled)
    return {
        "n": len(answers),
        "median": float(np.median(answers)),
        "top2": round(sum(v >= points - 1 for v in answers) / len(answers), 3),
        "mean": round(float(np.mean(scaled)), 3),
        "low": round(interval[0], 3) if interval else None,
        "high": round(interval[1], 3) if interval else None,
    }


def umux_lite(needs: int, easy: int) -> dict[str, float]:
    """UMUX-Lite 0-100 from its two 7-point items, and the SUS-equivalent (Lewis et al. 2013: 0.65x + 22.9)."""
    score = ((needs - 1) + (easy - 1)) / 12 * 100
    return {"umux_lite": round(score, 1), "sus_equivalent": round(0.65 * score + 22.9, 1)}


def sus(answers: list[int]) -> float:
    """System Usability Scale 0-100 from its ten 5-point answers (odd items positive, even items negative)."""
    if len(answers) != SUS_ITEMS or any(a not in LIKERT for a in answers):
        raise ValueError("SUS needs ten answers from 1 to 5")
    return sum((a - 1) if i % 2 == 0 else (5 - a) for i, a in enumerate(answers)) * 2.5


def cronbach_alpha(table: list[list[float]]) -> float | None:
    """Internal consistency of items (columns) over respondents (rows); None with too few rows or items."""
    data = np.array([row for row in table if all(v is not None for v in row)], dtype=float)
    if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 2:
        return None
    k = data.shape[1]
    total = data.sum(axis=1).var(ddof=1)
    if total == 0:
        return None
    return round(float(k / (k - 1) * (1 - data.var(axis=0, ddof=1).sum() / total)), 3)


def krippendorff_alpha(units: dict[str, list[int]]) -> float | None:
    """Krippendorff's alpha with the ordinal distance, for any number of raters and missing ratings.
    `units` maps each rated answer to the values its raters gave; answers with one rating are left out."""
    pairable = {u: [v for v in vals if v in LIKERT] for u, vals in units.items()}
    pairable = {u: v for u, v in pairable.items() if len(v) >= 2}
    if not pairable:
        return None
    totals = Counter(v for vals in pairable.values() for v in vals)
    n = sum(totals.values())
    categories = sorted(totals)

    def distance(c: int, k: int) -> float:
        low, high = min(c, k), max(c, k)
        between = sum(totals[g] for g in categories if low <= g <= high)
        return (between - (totals[c] + totals[k]) / 2) ** 2

    observed = 0.0
    for vals in pairable.values():
        m = len(vals)
        observed += sum(distance(a, b) for i, a in enumerate(vals) for j, b in enumerate(vals) if i != j) / (m - 1)
    observed /= n
    expected = sum(totals[c] * totals[k] * distance(c, k) for c in categories for k in categories) / (n * (n - 1))
    if expected == 0:
        return 1.0
    return round(1 - observed / expected, 3)


def weighted_kappa(pairs: list[tuple[int, int]]) -> float | None:
    """Quadratic-weighted Cohen's kappa of two 1-5 ratings per item (human, judge)."""
    pairs = [(a, b) for a, b in pairs if a in LIKERT and b in LIKERT]
    if len(pairs) < 2:
        return None
    observed = np.zeros((5, 5))
    for a, b in pairs:
        observed[a - 1, b - 1] += 1
    weights = np.array([[(i - j) ** 2 / 16 for j in range(5)] for i in range(5)])
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / len(pairs)
    denominator = (weights * expected).sum()
    if denominator == 0:
        return None
    return round(float(1 - (weights * observed).sum() / denominator), 3)


def judge_agreement(rows: list[dict[str, Any]], items: list[str] = JUDGE_CRITERIA) -> list[dict[str, Any]]:
    """Per criterion, human (`h_<item>`, 1-5) against the judge (`<item>_score`, 1-5) on the same answers: n,
    weighted kappa, share within one point, bias (judge minus human) and Spearman's rho."""
    table = []
    for item in items:
        pairs = [
            (int(r[field(item)]), int(r[f"{item}_score"]))
            for r in rows
            if isinstance(r.get(field(item)), int | float) and r[field(item)] in LIKERT
            and isinstance(r.get(f"{item}_score"), int | float) and r[f"{item}_score"] in LIKERT
        ]  # fmt: skip
        if not pairs:
            table.append({"criterion": item, "n": 0})
            continue
        human, judge = zip(*pairs, strict=True)
        rho = spearman(human, judge) if len(pairs) > 2 else None
        table.append(
            {
                "criterion": item,
                "n": len(pairs),
                "kappa": weighted_kappa(pairs),
                "within_one": round(sum(abs(a - b) <= 1 for a, b in pairs) / len(pairs), 3),
                "bias": round(float(np.mean(judge) - np.mean(human)), 3),
                "rho": rho,
            }
        )
    return table


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman's rho with average ranks for ties (Pearson on the ranks), without scipy; None when either side is
    constant. pandas' `corr(method="spearman")` would need scipy, which only the eval group installs."""
    rx = pd.Series(x, dtype=float).rank().to_numpy()
    ry = pd.Series(y, dtype=float).rank().to_numpy()
    if len(rx) < 2 or rx.std() == 0 or ry.std() == 0:
        return None
    return round(float(np.corrcoef(rx, ry)[0, 1]), 3)


def drivers(rows: list[dict[str, Any]], target: str, features: list[str]) -> list[dict[str, Any]]:
    """What goes with satisfaction: Spearman's rho of the target (e.g. stars) with each feature, with n."""
    table = []
    for name in features:
        pairs = [
            (float(r[target]), float(r[name]))
            for r in rows
            if isinstance(r.get(target), int | float) and isinstance(r.get(name), int | float)  # bool counts as 0/1
        ]
        if len(pairs) < 3:
            continue
        a, b = zip(*pairs, strict=True)
        if (rho := spearman(a, b)) is not None:
            table.append({"feature": name, "n": len(pairs), "rho": rho})
    return sorted(table, key=lambda r: -abs(r["rho"]))


def reason_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(reason for r in rows for reason in r.get("h_reasons") or [])
    return {reason: counts.get(reason, 0) for reason in REASONS}


def response_rate(rows: list[dict[str, Any]]) -> float | None:
    """Share of checked answers that the user rated (stars)."""
    if not rows:
        return None
    return round(sum(isinstance(r.get("stars"), int) for r in rows) / len(rows), 3)


def human_columns(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Monitor rows with the human ratings also on 0-1 (`csat` from the stars, `hu_<item>`), for trends."""
    out = []
    for r in rows:
        extra: dict[str, Any] = {"csat": stars_unit(r.get("stars"))}
        for item in QUALITY_ITEMS:
            extra[f"hu_{item}"] = unit(r.get(field(item)))
        out.append(r | {k: v for k, v in extra.items() if v is not None})
    return out


# ---------- baseline expert review ----------
def row_key(row: dict[str, Any]) -> str:
    return f"{row.get('condition', '-')}|{row.get('id')}|{row.get('repeat', 0)}"


def baseline_sample(
    rows: list[dict[str, Any]],
    size: int | None = None,
    duplicates: int | None = None,
    seed: int = 7,
    condition: str | None = None,
) -> list[str]:
    """A blind review order: `size` answers, then `duplicates` of them again (shuffled) for the intra-rater check.
    With `condition` (default `config.HUMAN_CONDITION`, when the run has it) only that condition's answers, one
    per case, stratified over the case sets (rubric, guardrail); otherwise stratified over the conditions (round
    robin). Rows without a saved answer are skipped."""
    size = config.HUMAN_SAMPLE if size is None else size
    duplicates = config.HUMAN_REPEATS if duplicates is None else duplicates
    condition = config.HUMAN_CONDITION if condition is None else condition
    rng = random.Random(seed)
    usable = [r for r in rows if (r.get("texts") or {}).get("answer")]
    group_by = "condition"
    if condition and any(r.get("condition") == condition for r in usable):
        mine = [r for r in usable if r.get("condition") == condition]
        rng.shuffle(mine)
        usable = list({str(r.get("id")): r for r in sorted(mine, key=lambda r: r.get("repeat", 0))[::-1]}.values())
        group_by = "set"
    by_condition: dict[str, list[dict[str, Any]]] = {}
    for r in usable:
        by_condition.setdefault(str(r.get(group_by, "-")), []).append(r)
    for group in by_condition.values():
        rng.shuffle(group)
    picked: list[str] = []
    while len(picked) < min(size, len(usable)):
        for group in by_condition.values():
            if group and len(picked) < size:
                picked.append(row_key(group.pop()))
    rng.shuffle(picked)
    again = rng.sample(picked, min(duplicates, len(picked)))
    return picked + again


def review_path(results: Path, experiment: str) -> Path:
    return results / HUMAN_FOLDER / f"{experiment}.jsonl"


def save_review(results: Path, experiment: str, review: dict[str, Any]) -> None:
    """Append one expert review (scores, labels, reasons, an optional comment on the evaluation answer)."""
    path = review_path(results, experiment)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"time": datetime.now(UTC).isoformat(timespec="seconds"), **review}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, ensure_ascii=False) + "\n")


def load_reviews(results: Path, experiment: str, run: str | None = None) -> list[dict[str, Any]]:
    path = review_path(results, experiment)
    if not path.exists():
        return []
    lines = []
    for text in path.read_text(encoding="utf-8").splitlines():
        try:
            line = json.loads(text)
        except ValueError:
            continue
        if run is None or line.get("run") == run:
            lines.append(line)
    return lines


def next_in_sample(order: list[str], reviews: list[dict[str, Any]], reviewer: str) -> tuple[int, str | None]:
    """How far a reviewer is (reviews done) and the next answer to review, in the sample's order; the second
    showing of a duplicate counts once the first is done."""
    done = [r["key"] for r in reviews if r.get("reviewer") == reviewer]
    position = len(done)
    return position, order[position] if position < len(order) else None


def review_table(reviews: list[dict[str, Any]], judged: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Each review joined with the judge's scores of the same answer (`judged` by row key)."""
    return [judged.get(r["key"], {}) | r for r in reviews]


def condition_summary(reviews: list[dict[str, Any]], items: list[str] = QUALITY_ITEMS) -> list[dict[str, Any]]:
    """Per condition and item: n, median, top-2-box and mean (0-1) with its interval."""
    table = []
    for condition in dict.fromkeys(r.get("condition", "-") for r in reviews):
        mine = [r for r in reviews if r.get("condition", "-") == condition]
        for item in items:
            table.append({"condition": condition, "item": item, **likert_summary([r.get(field(item)) for r in mine])})
    return table


def inter_rater(reviews: list[dict[str, Any]], items: list[str] = QUALITY_ITEMS) -> list[dict[str, Any]]:
    """Krippendorff's alpha per item: between reviewers when there are several, otherwise the one reviewer's
    repeated ratings of the duplicates (intra-rater)."""
    reviewers = {r.get("reviewer") for r in reviews}
    table = []
    for item in items:
        units: dict[str, list[int]] = {}
        for r in reviews:
            value = r.get(field(item))
            if value in LIKERT:
                units.setdefault(r["key"], []).append(int(value))
        rated_twice = sum(len(v) >= 2 for v in units.values())
        table.append({"item": item, "alpha": krippendorff_alpha(units), "answers rated twice": rated_twice,
                      "kind": "inter-rater" if len(reviewers) > 1 else "intra-rater"})  # fmt: skip
    return table


def sample_ids(rows: list[dict[str, Any]]) -> list[str]:
    """The case ids of the expert sample, in review order, without the repeats."""
    return list(dict.fromkeys(key.split("|")[1] for key in baseline_sample(rows)))


def missing_items(review: dict[str, Any], items: list[str] = EXPERT_ITEMS) -> list[str]:
    """The Likert statements a review has not rated yet (all are required)."""
    return [i for i in items if review.get(field(i)) not in LIKERT]


def human_reference(reviews: list[dict[str, Any]], rows: list[dict[str, Any]], experiment: str, run: str) -> dict:
    """The expert review of a frozen run as a scores-only reference for the baseline: per condition and item,
    judge-human agreement, the reviewers' consistency (with repeats or several reviewers) and the mean of people
    and of the judge on the same answers. No answer text, no reviewer names."""
    judged = {row_key(r): r for r in rows}
    joined = review_table(reviews, judged)
    first = {}
    for r in joined:  # a duplicate's second rating only feeds the consistency check
        first.setdefault((r.get("reviewer"), r["key"]), r)
    once = list(first.values())

    def mean_unit(values: list[Any]) -> float | None:
        units = [u for v in values if (u := unit(v)) is not None]
        return round(float(np.mean(units)), 3) if units else None

    ranking = []
    for condition in dict.fromkeys(r.get("condition", "-") for r in once):
        mine = [r for r in once if r.get("condition", "-") == condition]
        human = mean_unit([r.get(field(i)) for r in mine for i in JUDGE_CRITERIA])
        judge = mean_unit([r.get(f"{i}_score") for r in mine for i in JUDGE_CRITERIA])
        ranking.append({"condition": condition, "answers": len(mine), "human": human, "judge": judge})
    return {
        "experiment": experiment,
        "run": run,
        "frozen": datetime.now(UTC).isoformat(timespec="seconds"),
        "scores_only": True,
        "reviewers": len({r.get("reviewer") for r in reviews}),
        "reviews": len(reviews),
        "answers": len(once),
        "minutes": round(sum(float(r.get("seconds") or 0) for r in reviews) / 60, 1),
        "by_condition": condition_summary(once, EXPERT_ITEMS),
        "ranking": ranking,
        "judge_agreement": judge_agreement(once),
        "consistency": inter_rater(reviews, EXPERT_ITEMS),
    }


def freeze_reference(reference: dict[str, Any], store: Path | None = None) -> Path:
    """Write the human reference next to the committed baselines (`config.BASELINE_DIR`), replacing an older one
    of the same experiment."""
    store = store or config.BASELINE_DIR
    store.mkdir(parents=True, exist_ok=True)
    target = store / f"human_{reference['experiment']}.json"
    target.write_text(json.dumps(reference, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return target


# Expert review of the knowledge base: a fixed sample of the synthetic case notes, each rated on Likert statements
# (all required). Kind "knowledge_base" in the human folder; the latest rating per reviewer and note counts.
KB_REVIEW = "knowledge_base"
KB_ITEMS = {
    "kb_realistic": "The case is realistic.",
    "kb_clear": "The facts are clear and complete enough to assess it.",
    "kb_legal": "Its legal assessment and result are correct.",
}


def kb_sample(note_ids: list[str], size: int | None = None, seed: int = 7) -> list[str]:
    """The case notes of the expert review: a fixed random sample (`config.KB_SAMPLE`), in file order."""
    size = config.KB_SAMPLE if size is None else size
    picked = set(random.Random(seed).sample(sorted(note_ids), min(size, len(note_ids))))
    return [n for n in sorted(note_ids) if n in picked]


def latest_reviews(reviews: list[dict[str, Any]], reviewer: str | None = None) -> dict[str, dict[str, Any]]:
    """The latest review per note (of one reviewer, or of anyone when None), by note id."""
    latest: dict[str, dict[str, Any]] = {}
    for review in reviews:
        if reviewer is None or review.get("reviewer") == reviewer:
            latest[str(review.get("id"))] = review
    return latest


def knowledge_summary(reviews: list[dict[str, Any]], notes: int) -> dict[str, Any]:
    """Scores only: how many sampled notes are rated, per statement n, median, top-2-box and mean (0-1) with its
    interval, and each note's ratings by id."""
    latest = latest_reviews(reviews)
    return {
        "notes": notes,
        "rated": len(latest),
        "reviewers": len({r.get("reviewer") for r in reviews}),
        "items": {item: likert_summary([r.get(field(item)) for r in latest.values()]) for item in KB_ITEMS},
        "by_note": {k: {i: r.get(field(i)) for i in KB_ITEMS} for k, r in sorted(latest.items())},
    }


def freeze_knowledge_review(summary: dict[str, Any], store: Path | None = None) -> Path:
    """Write the knowledge-base review, scores only, next to the committed baselines."""
    store = store or config.BASELINE_DIR
    store.mkdir(parents=True, exist_ok=True)
    target = store / "human_knowledge_base.json"
    frozen = {"frozen": datetime.now(UTC).isoformat(timespec="seconds"), "scores_only": True, **summary}
    target.write_text(json.dumps(frozen, indent=1) + "\n", encoding="utf-8", newline="\n")
    return target


def publish_ratings(results: Path, kind: str, store: Path | None = None, run: str | None = None) -> Path:
    """Copy the raw expert ratings of a review (`kind`, e.g. "answer_quality", of one `run`) to the committed
    baseline folder, `human/<kind>.jsonl`, with the pseudonyms replaced by expert-1, expert-2, ... in order of
    appearance; scores, ids and timings only."""
    store = store or config.BASELINE_DIR
    names: dict[str, str] = {}
    lines = []
    for review in load_reviews(results, kind, run):
        name = names.setdefault(str(review.get("reviewer")), f"expert-{len(names) + 1}")
        lines.append(json.dumps(review | {"reviewer": name}, ensure_ascii=False))
    target = store / HUMAN_FOLDER / f"{kind}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return target


# The expert's ratings next to the automatic evaluations: added to the rows of the rated run as 0-1 metrics.
EXPERT_PREFIX = "expert:"
COMPARED_MEASURES = [*JUDGE_CRITERIA, "overall", "aspect_recall", "aspect_precision", "section_recall",
                     "section_precision", "ground_precision", "guardrail_correct"]  # fmt: skip


def expert_reviews(results: Path, run: str, store: Path | None = None) -> list[dict[str, Any]]:
    """The expert ratings of a run: the local review file, else the committed copy (`human/answer_quality.jsonl`)."""
    reviews = load_reviews(results, "answer_quality", run)
    return reviews or load_reviews(store or config.BASELINE_DIR, "answer_quality", run)


def with_expert(rows: list[dict[str, Any]], reviews: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows with the experts' ratings as 0-1 metrics (`expert:<item>`, `expert:overall` = mean of the judge's
    six criteria; several ratings of one answer averaged) on the answers they rated; other rows unchanged."""
    by_key: dict[str, list[dict[str, Any]]] = {}
    for review in reviews:
        by_key.setdefault(str(review.get("key")), []).append(review)
    enriched = []
    for row in rows:
        mine = by_key.get(row_key(row))
        if not mine:
            enriched.append(row)
            continue
        scores = {}
        for item in EXPERT_ITEMS:
            units = [u for r in mine if (u := unit(r.get(field(item)))) is not None]
            if units:
                scores[f"{EXPERT_PREFIX}{item}"] = round(float(np.mean(units)), 3)
        six = [scores[f"{EXPERT_PREFIX}{i}"] for i in JUDGE_CRITERIA if f"{EXPERT_PREFIX}{i}" in scores]
        if six:
            scores[f"{EXPERT_PREFIX}overall"] = round(float(np.mean(six)), 3)
        enriched.append(row | scores)
    return enriched


def expert_comparison(rows: list[dict[str, Any]], measures: list[str] = COMPARED_MEASURES) -> list[dict[str, Any]]:
    """On the answers the expert rated: each automatic measure's mean, the expert's mean on the same property (for
    the judge's criteria and the overall score), and Spearman's rho of the measure with the expert's overall
    rating and with the expert's legal correctness."""
    rated = [r for r in rows if f"{EXPERT_PREFIX}overall" in r]
    table = []
    for measure in measures:
        pairs = [(float(r[measure]), r[f"{EXPERT_PREFIX}overall"], r.get(f"{EXPERT_PREFIX}legal"))
                 for r in rated if isinstance(r.get(measure), int | float)]  # fmt: skip
        if not pairs:
            continue
        values, overall, legal = zip(*pairs, strict=True)
        expert = f"{EXPERT_PREFIX}{measure}"
        same = [r[expert] for r in rated if isinstance(r.get(expert), int | float)]
        legal_pairs = [(v, g) for v, g in zip(values, legal, strict=True) if g is not None]
        table.append({
            "measure": measure,
            "n": len(pairs),
            "mean": round(float(np.mean(values)), 3),
            "expert mean": round(float(np.mean(same)), 3) if same else None,
            "rho with expert overall": spearman(values, overall) if len(pairs) > 2 else None,
            "rho with expert legal": spearman(*zip(*legal_pairs, strict=True)) if len(legal_pairs) > 2 else None,
        })  # fmt: skip
    return table
