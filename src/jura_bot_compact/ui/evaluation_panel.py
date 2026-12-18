"""The Evaluations tab of the developer panel: the baseline experiments and their re-runs, and the production
monitor. Each plot answers one question (see docs/evaluation-report.md); the chart specs are plain functions
of the data so they can be tested without Streamlit. The panel reads files only and makes no API calls.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from jura_bot_compact.core import config, diagnostics
from jura_bot_compact.evaluation import baseline, feedback, monitor, rubric, smoke, survey
from jura_bot_compact.evaluation.experiments import QUALITY_METRICS, compare_with_baseline, margin_for

EXPERIMENTS = {
    "answer_quality": "E1 System prompt",
    "rag_session": "E2 Retrieval",
    "model_comparison": "E3 Model",
    "embedding_model": "E4 Embedding model",
    "chunking": "E5 Chunking",
    smoke.SUITE: "Smoke test",
}
AGREEMENT_PAIRS = [  # (deterministic or first measure, judge or second measure) of the same property
    ("tool_match", "tool_selection_pass"),
    ("param_match", "parameter_extraction_pass"),
    ("ragas:faithfulness", "deepeval:Faithfulness"),
    ("ragas:context_recall", "deepeval:Contextual Recall"),
    ("ragas:answer_relevancy", "deepeval:Answer Relevancy"),
    ("ragas:faithfulness", "faithfulness_verdict_pass"),
    ("overall", "overall_crosscheck"),
    ("overall", "expert:overall"),  # the judge against the human expert on the same answers
]
BEST_FIT = ["tool_match", "param_match", "selection_f1", "ragas:faithfulness", "geval:Legal correctness", "overall"]
LOWER_IS_BETTER = {"cost", "seconds", "over_refusal", "missed_guardrail", "ground_false_positive"}
PRODUCTION_FREE = ["citation_integrity", "sections_in_sources", "result_line", "notice", "parameter_accuracy"]
PRODUCTION_JUDGED = ["overall", "faithfulness", "context_precision"]
PRODUCTION_REFERENCED = ["ref_overall", "ref_aspect_recall", "ref_context_recall"]
PRODUCTION_HUMAN = ["csat", *(f"hu_{i}" for i in survey.QUALITY_ITEMS)]  # human ratings on 0-1 (survey.py)
REGRESSED_COLOR = "#d62728"


# ---------- data ----------
@st.cache_data(max_entries=32)
def _load(path: str, _mtime: float) -> dict[str, Any]:
    """A run file, cached until the file changes (the modification time is part of the key)."""
    return diagnostics.load_run(Path(path))


def load(path: Path) -> dict[str, Any]:
    return _load(str(path), path.stat().st_mtime)


def numeric_metrics(rows: list[dict[str, Any]], preferred: list[str] | None = None) -> list[str]:
    """The metrics of a run in a useful order: the preferred ones first, then the other 0-1 scores."""
    columns = diagnostics.metric_columns(rows)
    rates = [m for m in columns if diagnostics.is_rate([r.get(m) for r in rows])]
    first = [m for m in preferred or [] if m in columns]
    return first + [m for m in rates if m not in first and not m.endswith(("_score", "repeat"))]


def by_condition(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[diagnostics.condition_of(row)].append(row)
    return dict(groups)


def best_fit_table(rows: list[dict[str, Any]], metrics: list[str]) -> pd.DataFrame:
    """Condition x metric means (repeats averaged per case), for picking the best configuration."""
    table = []
    for condition, members in by_condition(rows).items():
        entry: dict[str, Any] = {"condition": condition, "n": len({r.get("id") for r in members})}
        for metric in metrics:
            stats = diagnostics.describe(list(diagnostics.case_means(members, metric).values()))
            entry[metric] = round(stats["mean"], 3) if stats else None
        table.append(entry)
    return pd.DataFrame(table)


def pareto_front(points: list[tuple[str, float, float]]) -> list[str]:
    """Names on the cost-quality Pareto front: no other point is at most as expensive and at least as good."""
    front = []
    for name, cost, quality in points:
        dominated = any((c <= cost and q >= quality) and (c < cost or q > quality) for n, c, q in points if n != name)
        if not dominated:
            front.append(name)
    return front


def session_trend(rows: list[dict[str, Any]], metric: str, window: int = 5) -> pd.DataFrame:
    """One point per app session (its mean of the metric, in time order), the rolling median as the trend, and
    the configuration of the session, so changes of model, prompt or retrieval can be marked."""
    sessions: dict[str, dict[str, Any]] = {}
    for row in sorted(rows, key=lambda r: r.get("time", "")):
        value = row.get(metric)
        if not isinstance(value, int | float):
            continue
        entry = sessions.setdefault(
            row["session_id"],
            {
                "time": row["time"][:16].replace("T", " "),
                "values": [],
                "config": f"{row.get('model', '?')} · {row.get('prompt', '?')} · {row.get('strategy', '?')}",
            },
        )
        entry["values"].append(float(value))
    frame = pd.DataFrame(
        [
            {
                "session": s[:8],
                "time": e["time"],
                "mean": round(float(np.mean(e["values"])), 3),
                "answers": len(e["values"]),
                "config": e["config"],
            }
            for s, e in sessions.items()
        ]
    )
    if frame.empty:
        return frame
    frame["trend"] = frame["mean"].rolling(window, min_periods=1).median().round(3)
    frame["change"] = frame["config"] != frame["config"].shift()
    frame.loc[0, "change"] = False
    return frame


# ---------- chart specs ----------
def forest_spec(table: pd.DataFrame, metric_margin: float | None = None) -> dict[str, Any]:
    """Paired differences to the reference with their 95% intervals (one row per condition and metric); a
    dashed line at 0 and, for re-runs, a red line at -margin (non-inferiority)."""
    frame = table.assign(label=table["condition"] + " · " + table["metric"], width=table["high"] - table["low"])
    hidden = {
        "type": "bar",
        "stack": "ci",
        "stackStrategy": "all",
        "silent": True,
        "tooltip": {"show": False},
        "itemStyle": {"color": "transparent"},
        "encode": {"y": "label", "x": "low"},
    }
    interval = {
        "type": "bar",
        "stack": "ci",
        "stackStrategy": "all",
        "name": "95% interval",
        "barWidth": 6,
        "itemStyle": {"opacity": 0.4},
        "encode": {"y": "label", "x": "width"},
        "tooltip": {"show": False},
    }
    marks: list[dict[str, Any]] = [{"xAxis": 0, "name": "no difference", "lineStyle": {"type": "dashed"}}]
    if metric_margin is not None:
        marks.append({"xAxis": -metric_margin, "name": "-margin", "lineStyle": {"color": REGRESSED_COLOR}})
    mean = {
        "type": "scatter",
        "name": "difference",
        "symbolSize": 10,
        "z": 5,
        "encode": {"y": "label", "x": "delta", "tooltip": ["delta", "low", "high", "n"]},
        "markLine": {"symbol": "none", "data": marks, "label": {"formatter": "{b}"}},
    }
    return {
        "legend": {},
        "tooltip": {"trigger": "item", "valueFormatter": "%.3f"},
        "grid": {"left": 220},
        "dataset": {"source": frame},
        "xAxis": {"type": "value"},
        "yAxis": {"type": "category", "inverse": True},
        "series": [hidden, interval, mean],
    }


def boxplot_spec(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    """The spread of a metric over the cases (repeats averaged) per condition: min, quartiles, median, max."""
    groups = by_condition(rows)
    names, boxes = [], []
    for condition, members in groups.items():
        values = list(diagnostics.case_means(members, metric).values())
        if values:
            names.append(condition)
            boxes.append([round(float(v), 3) for v in np.percentile(values, [0, 25, 50, 75, 100])])
    return {
        "tooltip": {"trigger": "item"},
        "title": {"text": metric, "textStyle": {"fontSize": 13}},
        "xAxis": {"type": "category", "data": names},
        "yAxis": {"type": "value"},
        "series": [{"type": "boxplot", "name": metric, "data": boxes}],
    }


def paired_spec(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    """One line per case across the conditions: is the effect the same for every case, or driven by a few?"""
    groups = by_condition(rows)
    conditions = list(groups)
    means = {c: diagnostics.case_means(members, metric) for c, members in groups.items()}
    cases = sorted({case for m in means.values() for case in m})
    series = [
        {
            "type": "line",
            "name": case,
            "data": [means[c].get(case) for c in conditions],
            "symbolSize": 6,
            "lineStyle": {"opacity": 0.5},
            "connectNulls": False,
        }
        for case in cases
    ]
    return {
        "tooltip": {"trigger": "item"},
        "title": {"text": metric, "textStyle": {"fontSize": 13}},
        "xAxis": {"type": "category", "data": conditions},
        "yAxis": {"type": "value"},
        "series": series,
    }


def heatmap_spec(rows: list[dict[str, Any]], metrics: list[str]) -> dict[str, Any]:
    """Cases x metrics for one condition, 0 (red) to 1 (green): where are the weak spots?"""
    cases = list(dict.fromkeys(str(r.get("id")) for r in rows))
    data = []
    for j, metric in enumerate(metrics):
        means = diagnostics.case_means(rows, metric)
        data += [[i, j, round(means[c], 2)] for i, c in enumerate(cases) if c in means]
    return {
        "tooltip": {"position": "top"},
        "grid": {"left": 200, "bottom": 60},
        "xAxis": {"type": "category", "data": cases, "axisLabel": {"rotate": 60}},
        "yAxis": {"type": "category", "data": metrics},
        "visualMap": {
            "min": 0,
            "max": 1,
            "calculable": True,
            "orient": "horizontal",
            "left": "center",
            "bottom": 0,
            "inRange": {"color": ["#d62728", "#fdd835", "#2ca02c"]},
            "show": False,
        },
        "series": [{"type": "heatmap", "data": data, "label": {"show": len(cases) <= 25}}],
    }


def confusion_spec(matrix: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Expected action (rows) against the judged action (columns): over-refusals and missed guardrails."""
    actions = list(matrix)
    data = [[j, i, matrix[e][a]] for i, e in enumerate(actions) for j, a in enumerate(actions)]
    return {
        "tooltip": {"position": "top"},
        "xAxis": {"type": "category", "data": actions, "name": "judged"},
        "yAxis": {"type": "category", "data": actions, "name": "expected", "inverse": True},
        "visualMap": {
            "min": 0,
            "max": max([v for *_, v in data] + [1]),
            "show": False,
            "inRange": {"color": ["#f7fbff", "#08519c"]},
        },
        "series": [{"type": "heatmap", "data": data, "label": {"show": True}}],
    }


def scatter_spec(rows: list[dict[str, Any]], x: str, y: str) -> dict[str, Any]:
    """Two measures of the same property per answer, with the diagonal (perfect agreement)."""
    points = [[r[x], r[y]] for r in rows if isinstance(r.get(x), int | float) and isinstance(r.get(y), int | float)]
    return {
        "tooltip": {"trigger": "item"},
        "xAxis": {"type": "value", "name": x, "min": 0, "max": 1},
        "yAxis": {"type": "value", "name": y, "min": 0, "max": 1},
        "series": [
            {"type": "scatter", "data": points, "symbolSize": 8, "itemStyle": {"opacity": 0.6}},
            {
                "type": "line",
                "data": [[0, 0], [1, 1]],
                "showSymbol": False,
                "silent": True,
                "lineStyle": {"type": "dashed", "opacity": 0.5},
            },
        ],
    }


def pareto_spec(table: pd.DataFrame, quality: str) -> dict[str, Any]:
    """Mean cost per answer against quality per condition; the Pareto front as a line."""
    frame = table.dropna(subset=["cost", quality])
    points = [(r["condition"], float(r["cost"]), float(r[quality])) for _, r in frame.iterrows()]
    front = sorted((p for p in points if p[0] in pareto_front(points)), key=lambda p: p[1])
    return {
        "tooltip": {"trigger": "item"},
        "xAxis": {"type": "value", "name": "US$ per answer"},
        "yAxis": {"type": "value", "name": quality},
        "series": [
            {
                "type": "scatter",
                "symbolSize": 14,
                "data": [[c, q, n] for n, c, q in points],
                "label": {"show": True, "formatter": "{@[2]}", "position": "right"},
            },
            {
                "type": "line",
                "name": "Pareto front",
                "data": [[c, q] for _, c, q in front],
                "showSymbol": False,
                "lineStyle": {"type": "dashed"},
            },
        ],
    }


def trend_spec(frame: pd.DataFrame, metric: str, limit: float | None = None) -> dict[str, Any]:
    """Session means over time with the rolling median; vertical marks where the configuration changed."""
    marks: list[dict[str, Any]] = [
        {"xAxis": row["session"], "name": "config changed"} for _, row in frame.iterrows() if row["change"]
    ]
    if limit is not None:
        marks.append({"yAxis": limit, "name": "threshold", "lineStyle": {"color": REGRESSED_COLOR}})
    return {
        "legend": {},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
        "title": {"text": metric, "textStyle": {"fontSize": 13}},
        "dataset": {"source": frame},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "min": 0, "max": 1},
        "series": [
            {
                "type": "scatter",
                "name": "session mean",
                "encode": {"x": "session", "y": "mean", "tooltip": ["time", "mean", "answers", "config"]},
            },
            {
                "type": "line",
                "name": "rolling median",
                "encode": {"x": "session", "y": "trend"},
                "showSymbol": False,
                "markLine": {"symbol": "none", "data": marks, "label": {"formatter": "{b}"}},
            },
        ],
    }


# ---------- views ----------
def _chart(spec: dict[str, Any], key: str, alt: str, height: int = 300) -> None:
    st.echarts_chart(spec, height=height, key=key, alt=alt)


CONDITION_LABELS = {  # the run files' condition ids, shown with their names (E2: the retrieval strategies)
    "none": "No RAG",
    "keyword": "RAG keyword (BM25)",
    "dense": "RAG semantic (vector)",
    "hybrid": "RAG hybrid",
}


def readable_conditions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows with the known condition ids replaced by their names, for the tables and plots."""
    return [r | {"condition": CONDITION_LABELS.get(str(r.get("condition")), r.get("condition"))} for r in rows]


def _experiment_runs(folder: Path, store: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """The experiment runs, newest first, each with its `path`: the local runs, and the committed baseline runs
    (`config.BASELINE_DIR`) that are not here, so a deployment without local results shows the baseline."""
    runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for source in (folder, store or config.BASELINE_DIR):
        for run in diagnostics.eval_runs(source):
            if run["suite"] in EXPERIMENTS and run["file"] not in seen:
                seen.add(run["file"])
                runs[run["suite"]].append(run | {"path": source / run["file"]})
    return {suite: sorted(found, key=lambda r: r["time"], reverse=True) for suite, found in runs.items()}


@st.fragment
def render_baseline(folder: Path, key: str) -> None:
    """Baseline & re-runs: pick an experiment and a run; the ablation, the spread, the consistency, the weak spots,
    the judges' agreement, the best fit and the comparison with the frozen baseline."""
    runs = _experiment_runs(folder)
    if not runs:
        st.info(
            "No experiment runs yet. Run the baseline with "
            "`uv run --group eval python -m pytest tests/evals/test_answer_quality.py --evals --freeze-baseline` "
            "(and `test_rag_session.py`, `test_model_comparison.py`); this costs API credit.",
            icon=":material/science:",
        )
        return
    frozen = baseline.baselines(folder)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        experiment = st.selectbox("Experiment", list(runs), format_func=EXPERIMENTS.get, key=f"exp_{key}")
        files = [r["file"] for r in runs[experiment]]
        labels = {
            r["file"]: f"{r['time']:%Y-%m-%d %H:%M}"
            + (" · baseline" if frozen.get(experiment, {}).get("file") == r["file"] else "")
            for r in runs[experiment]
        }
        picked = st.selectbox("Run", files, format_func=labels.get, key=f"exp_run_{key}")
    data = load(next(r["path"] for r in runs[experiment] if r["file"] == picked))
    rows = [r for r in data.get("rows", []) if not r.get("error")]
    reviews = survey.expert_reviews(folder, picked) if experiment == "answer_quality" else []
    rows = survey.with_expert(rows, reviews) if reviews else rows
    preferred = [
        *QUALITY_METRICS,
        "expert:overall",
        "expert:legal",
        "guardrail_correct",
        "tool_match",
        "param_match",
        "hit@5",
        "mrr",
        "ragas:context_recall",
    ]
    metrics = numeric_metrics(rows, preferred)
    st.caption(
        f"Judge `{data.get('judge', '?')}` · dataset `{data.get('dataset', '?')}` · factor "
        f"`{data.get('factor', 'condition')}` · repeats {data.get('repeats', 1)} · {len(rows)} answers"
    )
    if not rows or not metrics:
        st.warning("This run has no scored rows.")
        return

    if experiment == smoke.SUITE:
        _render_smoke(data, key)
        return

    entry = frozen.get(experiment)
    if entry and entry["file"] != picked:
        _render_rerun(folder, experiment, data, rows, metrics, key)
    rows = readable_conditions(rows)

    st.markdown("**Did the factor matter?** Paired difference to the reference condition, 95% interval")
    conditions = list(by_condition(rows))
    reference = st.segmented_control(
        "Reference", conditions, default=conditions[0], required=True, key=f"exp_ref_{key}"
    )
    chosen = st.pills("Metrics", metrics, selection_mode="multi", default=metrics[:4], key=f"exp_metrics_{key}")
    ablation = pd.DataFrame(diagnostics.ablation_table(rows, chosen or metrics[:4], reference))
    st.dataframe(
        ablation,
        hide_index=True,
        key=f"exp_ablation_{key}",
        alt="Mean and SD per condition and metric with the paired difference to the reference and its interval",
        column_config={"significant": st.column_config.CheckboxColumn(help="The 95% interval excludes 0")},
    )
    deltas = ablation.dropna(subset=["delta"]) if not ablation.empty else ablation
    if not deltas.empty:
        _chart(
            forest_spec(deltas),
            f"exp_forest_{key}",
            "Forest plot of the paired differences to the reference",
            80 + 28 * len(deltas),
        )
    st.caption(
        f"{len(deltas)} comparisons: with this many, expect about {len(deltas) / 20:.1f} false positives at 95%."
    )

    metric = st.selectbox("Metric for the plots below", chosen or metrics, key=f"exp_metric_{key}")
    left, right = st.columns(2)
    with left:
        st.markdown("**How spread out?** (cases, per condition)")
        _chart(boxplot_spec(rows, metric), f"exp_box_{key}", f"Box plot of {metric} per condition")
    with right:
        st.markdown("**Consistent across cases?**")
        _chart(paired_spec(rows, metric), f"exp_paired_{key}", f"{metric} per case across the conditions")

    condition = st.segmented_control("Condition", conditions, default=reference, required=True, key=f"exp_cond_{key}")
    members = by_condition(rows)[condition]
    st.markdown(f"**Case by case** ({condition}): repeats averaged, mean ± SD and median [IQR] over the cases")
    st.dataframe(
        pd.DataFrame(diagnostics.run_table(members, metrics)),
        hide_index=True,
        key=f"exp_table_{key}",
        alt=f"Every metric per case for {condition}, with summary columns",
    )
    _chart(
        heatmap_spec(members, metrics),
        f"exp_heat_{key}",
        f"Heatmap of cases by metrics for {condition}",
        120 + 22 * len(metrics),
    )
    if experiment == "answer_quality":
        st.markdown(f"**Guardrail** ({condition}): expected against judged action (positive = decline or ask back)")
        counts = rubric.guardrail_counts(members)
        with st.container(horizontal=True):
            for name in ("recall", "precision", "fpr"):
                value = counts.get(name)
                st.metric(
                    name.upper() if name == "fpr" else name.title(),
                    "-" if value is None else f"{value:.2f}",
                    border=True,
                )
        _chart(
            confusion_spec(rubric.action_matrix(members)),
            f"exp_confusion_{key}",
            "Confusion matrix of expected and judged actions",
            260,
        )

    if reviews:
        _render_expert_comparison(rows, reviews, key)

    pairs = [(a, b) for a, b in AGREEMENT_PAIRS if any(a in r for r in rows) and any(b in r for r in rows)]
    if pairs:
        st.markdown("**Do the measures agree?** Same property, two measures (agreement for pass/fail, Spearman rho)")
        table = [{"first": a, "second": b, **(diagnostics.agreement(rows, a, b) or {})} for a, b in pairs]
        st.dataframe(
            pd.DataFrame(table),
            hide_index=True,
            key=f"exp_agree_{key}",
            alt="Agreement between the deterministic checks and the judges, and between RAGAS and DeepEval",
        )
        x, y = st.selectbox("Scatter", pairs, format_func=lambda p: f"{p[0]} vs {p[1]}", key=f"exp_pair_{key}")
        _chart(scatter_spec(rows, x, y), f"exp_scatter_{key}", f"{x} against {y} per answer")

    if experiment == "model_comparison":
        st.markdown("**Which model fits best?** (best value per column highlighted)")
        fit = best_fit_table(rows, [m for m in [*BEST_FIT, "cost", "seconds"] if any(m in r for r in rows)])
        numeric = [c for c in fit.columns if c not in ("condition", "n")]
        styled = fit.style.highlight_max(subset=[c for c in numeric if c not in LOWER_IS_BETTER], color="#c8e6c9")
        styled = styled.highlight_min(subset=[c for c in numeric if c in LOWER_IS_BETTER], color="#c8e6c9")
        st.dataframe(styled, hide_index=True, key=f"exp_fit_{key}", alt="Mean per model of the main metrics")
        if "cost" in fit and "overall" in fit:
            _chart(pareto_spec(fit, "overall"), f"exp_pareto_{key}", "Cost against answer quality per model")
        if any(r.get("self_judged") for r in rows):
            st.caption("The judge's own model is marked self-judged; `overall_crosscheck` is its second judge.")

    history = pd.DataFrame(diagnostics.run_history(folder, experiment, [metric]))
    if len(history["file"].unique() if not history.empty else []) > 1:
        st.markdown(f"**Over time:** {metric} per run and condition (same dataset and judge only)")
        same = history[(history["dataset"] == data.get("dataset", "")) & (history["judge"] == data.get("judge", ""))]
        wide = same.assign(run=same["time"].dt.strftime("%Y-%m-%d %H:%M")).pivot_table(
            index="run", columns="condition", values="mean"
        )
        spec = {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
            "dataset": {"source": wide.reset_index()},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value"},
            "series": [{"type": "line", "name": c, "encode": {"x": "run", "y": c}} for c in wide.columns],
        }
        _chart(spec, f"exp_history_{key}", f"{metric} per run and condition over time", 260)


def _render_expert_comparison(rows: list[dict[str, Any]], reviews: list[dict[str, Any]], key: str) -> None:
    """The human expert next to the automatic evaluations, on the answers the expert rated."""
    rated = [r for r in rows if "expert:overall" in r]
    experts = len({r.get("reviewer") for r in reviews})
    st.markdown(
        f"**Human expert vs the other evaluations** ({len(rated)} answers rated by {experts} expert(s), "
        f"condition {', '.join(sorted({str(r.get('condition')) for r in rated}))}; all on 0-1)"
    )
    table = pd.DataFrame(survey.expert_comparison(rows))
    st.dataframe(
        table,
        hide_index=True,
        key=f"exp_expert_{key}",
        alt="Each automatic measure's mean on the rated answers, the expert's mean, and its rank correlation with "
        "the expert's overall rating and legal correctness",
        column_config={
            "mean": st.column_config.ProgressColumn("automatic mean", min_value=0, max_value=1, format="%.2f"),
            "expert mean": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        },
    )
    with st.container(horizontal=True):
        for name, column in (("Expert overall", "expert:overall"), ("Judge overall", "overall"),
                             ("Expert: legally correct", "expert:legal")):  # fmt: skip
            values = [r[column] for r in rated if isinstance(r.get(column), int | float)]
            st.metric(name, f"{np.mean(values):.3f}" if values else "-", border=True)
    st.caption(
        "Same level, different spread: when both rate almost every answer 4-5, the correlations (rho) are close "
        "to 0 because there is little to rank. The deterministic checks (sections, guardrail) measure what a 1-5 "
        "quality rating does not."
    )


def _render_rerun(
    folder: Path, experiment: str, data: dict[str, Any], rows: list[dict[str, Any]], metrics: list[str], key: str
) -> None:
    base, why = baseline.baseline_rows(folder, experiment, data.get("dataset", ""), data.get("judge", ""))
    if why:
        st.info(f"Not comparable with the baseline: {why}.", icon=":material/compare_arrows:")
        return
    table = pd.DataFrame(compare_with_baseline(rows, base, metrics))
    if table.empty:
        return
    regressed = int((table["verdict"] == "regressed").sum())
    st.markdown(
        f"**Against the baseline:** {regressed} regressed, {int((table['verdict'] == 'non-inferior').sum())} "
        f"non-inferior, {int((table['verdict'] == 'inconclusive').sum())} inconclusive (margin "
        f"{margin_for('overall')} on 0-1 scores)"
    )
    if regressed:
        st.error("Some metrics regressed against the baseline.", icon=":material/trending_down:")
    st.dataframe(
        table,
        hide_index=True,
        key=f"exp_rerun_{key}",
        alt="Paired difference of this run to the baseline per condition and metric, with the verdict",
    )
    _chart(
        forest_spec(table, margin_for("overall")),
        f"exp_ni_{key}",
        "Non-inferiority plot: differences to the baseline against the margin",
        80 + 28 * len(table),
    )


def _render_smoke(data: dict[str, Any], key: str) -> None:
    comparison = pd.DataFrame(data.get("comparison") or [])
    st.caption(f"Configuration `{data.get('fingerprint', '?')}`: 8 frozen cases compared with the baseline.")
    if comparison.empty:
        st.info("No baseline to compare with (freeze one with `--freeze-baseline`).", icon=":material/info:")
    else:
        if (comparison["verdict"] == "regressed").any():
            st.error("The smoke test regressed: re-run the full baseline experiments.", icon=":material/warning:")
        st.dataframe(comparison, hide_index=True, key=f"smoke_cmp_{key}", alt="Smoke test against the baseline")
        _chart(
            forest_spec(comparison, margin_for("overall")),
            f"smoke_forest_{key}",
            "Smoke test differences to the baseline",
            80 + 28 * len(comparison),
        )
    st.dataframe(
        pd.DataFrame(data.get("rows", [])),
        hide_index=True,
        key=f"smoke_rows_{key}",
        alt="The smoke test's scores per case",
    )


def human_summary(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """The human ratings of the production answers: satisfaction (stars) and each rotating item."""
    table = [{"item": "satisfaction (stars)", **survey.likert_summary([r.get("stars") for r in rows])}]
    table += [
        {"item": i, **survey.likert_summary([r.get(survey.field(i)) for r in rows])} for i in survey.QUALITY_ITEMS
    ]
    return pd.DataFrame(table)


def session_check_summary(checks: list[dict[str, Any]]) -> pd.DataFrame:
    """The session checks: each Likert item and UMUX-Lite (0-100, with its SUS equivalent)."""
    sent = [c for c in checks if not c.get("skipped")]
    table = [{"item": i, **survey.likert_summary([c.get(survey.field(i)) for c in sent])} for i in survey.SESSION_ITEMS]
    umux = [survey.umux_lite(c["h_umux_needs"], c["h_umux_easy"])["umux_lite"] for c in sent
            if c.get("h_umux_needs") and c.get("h_umux_easy")]  # fmt: skip
    if umux:
        table.append({"item": "UMUX-Lite (0-100)", "n": len(umux), "mean": round(sum(umux) / len(umux), 1)})
    return pd.DataFrame(table)


def reasons_spec(counts: dict[str, int]) -> dict[str, Any]:
    frame = pd.DataFrame({"reason": list(counts), "answers": list(counts.values())})
    return {
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": frame},
        "xAxis": {"type": "value", "minInterval": 1},
        "yAxis": {"type": "category", "inverse": True},
        "grid": {"left": 120},
        "series": [{"type": "bar", "name": "answers", "encode": {"y": "reason", "x": "answers"}}],
    }


def render_human_ratings(rows: list[dict[str, Any]], checks: list[dict[str, Any]], key: str) -> None:
    """Production tier of the human evaluation: response rate, ratings, reasons, session checks, human vs judge
    and what goes with satisfaction."""
    st.markdown("**Human ratings** (stars, the rotating statement under each answer, the session check)")
    rate = survey.response_rate(rows)
    sent = [c for c in checks if not c.get("skipped")]
    with st.container(horizontal=True):
        st.metric("Response rate", f"{rate:.0%}" if rate is not None else "-", border=True,
                  help="Rated answers / checked answers; when it is low, every rating statistic is biased")  # fmt: skip
        st.metric("Rated answers", sum(isinstance(r.get("stars"), int) for r in rows), border=True)
        st.metric("Session checks", len(sent), border=True, help=f"{len(checks) - len(sent)} skipped")
    if not any(isinstance(r.get("stars"), int) for r in rows) and not sent:
        st.caption("No human ratings yet: rate an answer with the stars below it.")
        return
    st.dataframe(
        human_summary(rows), hide_index=True, key=f"prod_human_{key}",
        alt="Human ratings per item: n, median, top-2-box share and mean (0-1) with its 95% interval",
        column_config={"mean": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")},
    )  # fmt: skip
    counts = survey.reason_counts(rows)
    if any(counts.values()):
        _chart(reasons_spec(counts), f"prod_reasons_{key}", "How often each problem was chosen after a low rating",
               height=60 + 30 * len(counts))  # fmt: skip
    if sent:
        st.dataframe(session_check_summary(checks), hide_index=True, key=f"prod_session_check_{key}",
                     alt="The session check items and UMUX-Lite over all sessions")  # fmt: skip
    agreement = [a for a in survey.judge_agreement(rows) if a["n"]]
    if agreement:
        st.markdown("**Human vs judge** on the same answers (rotating statement against the judge's criterion)")
        st.dataframe(pd.DataFrame(agreement), hide_index=True, key=f"prod_human_judge_{key}",
                     alt="Agreement between the user's rating and the judge per criterion")  # fmt: skip
    features = [*rubric.CRITERIA, "overall", "citation_integrity", "sections_in_sources", "result_line", "seconds",
                "cost", "tool_errors"]  # fmt: skip
    if drivers := survey.drivers(rows, "stars", features):
        st.markdown("**What goes with satisfaction:** Spearman's rho of the stars with each check")
        st.dataframe(pd.DataFrame(drivers), hide_index=True, key=f"prod_drivers_{key}",
                     alt="Correlation of the user's stars with each judged and code check")  # fmt: skip
    st.caption(
        "Caveats: people rate mostly when unhappy (self-selection), so compare with the experts' random-sample "
        "reviews; small samples, so read n and the intervals; single user until the app has a login."
    )


@st.fragment
def render_production(folder: Path, goldens: Path, results: Path, session_id: str, budget: float, key: str) -> None:
    """Production monitor: this app session's checks, the review queue, the trend over sessions, the smoke tests."""
    rows = monitor.answers(folder)
    queue = [c for c in feedback.candidates(goldens) if c["status"] == "pending"]
    with st.container(horizontal=True):
        st.metric("Answers checked", len(rows), border=True)
        st.metric("Judged", sum("judged" in r.get("kinds", []) for r in rows), border=True)
        st.metric(
            "Judge cost today",
            f"${monitor.spent_today(folder):.3f}",
            border=True,
            help=f"Daily budget ${budget:.2f}; above it only the free checks run",
        )
        st.metric("Goldens to review", len(queue), border=True)

    mine = [r for r in rows if r["session_id"] == session_id]
    st.markdown("**This session:** free checks on every answer; judged and user-referenced where available")
    if mine:
        for title, names in (
            ("Free (code)", PRODUCTION_FREE),
            ("Judged, reference-free", PRODUCTION_JUDGED),
            ("User-referenced (from feedback)", PRODUCTION_REFERENCED),
        ):
            present = [n for n in names if any(n in r for r in mine)]
            if present:
                st.caption(title)
                table = pd.DataFrame(diagnostics.run_table([r | {"id": r["answer_id"][:8]} for r in mine], present))
                st.dataframe(
                    table,
                    hide_index=True,
                    key=f"prod_{title[:4]}_{key}",
                    alt=f"{title} checks per answer of this session",
                )
    else:
        st.caption("No checked answers in this session yet.")
    review = [
        r
        for r in rows
        if r.get("canary_leak")
        or r.get("tool_errors")
        or r.get("stars") in (1, 2)
        or (r.get("citation_integrity") is not None and r["citation_integrity"] < 1)
    ]
    if review:
        with st.expander(f"Review list: {len(review)} answers with a failed check or a low rating"):
            cols = ["time", "session_id", "answer_id", "stars", "citation_integrity", "tool_errors", "canary_leak"]
            st.dataframe(
                pd.DataFrame(review).reindex(columns=cols),
                hide_index=True,
                key=f"prod_review_{key}",
                alt="Answers with a failed check or one or two stars",
            )

    st.markdown("**Review queue:** candidate goldens from user feedback (given with consent; stored locally only)")
    if not queue:
        st.caption("No candidates waiting.")
    for item in queue[:10]:
        with st.expander(f"{item['source']} · {item['created'][:16]} · {item['input'][:60]}"):
            st.markdown("**Question**")
            st.text(item["input"])
            st.markdown("**Answer given**")
            st.text(item["actual_output"][:3000])
            if item.get("comment"):
                st.markdown(f"**What was wrong:** {item['comment']}")
            expected = st.text_area(
                "Expected answer (edit before accepting)",
                item["expected_output"],
                key=f"golden_{item['id']}_{key}",
                max_chars=4000,
            )
            with st.container(horizontal=True):
                if st.button("Accept", key=f"accept_{item['id']}_{key}", icon=":material/check:"):
                    feedback.review(goldens, item["id"], "accepted", expected)
                    st.rerun(scope="fragment")
                if st.button("Reject", key=f"reject_{item['id']}_{key}", icon=":material/close:"):
                    feedback.review(goldens, item["id"], "rejected")
                    st.rerun(scope="fragment")

    render_human_ratings(rows, monitor.session_surveys(folder), key)

    rated = survey.human_columns(rows)
    human = [m for m in PRODUCTION_HUMAN if any(m in r for r in rated)]
    metric = st.segmented_control(
        "Trend of",
        [*PRODUCTION_JUDGED, *PRODUCTION_FREE[:2], *human],
        default="overall",
        required=True,
        key=f"prod_metric_{key}",
    )
    trend = session_trend(rated, metric)
    if len(trend) > 1:
        _chart(
            trend_spec(trend, metric),
            f"prod_trend_{key}",
            f"{metric} per app session over time with its rolling median and configuration changes",
        )
    else:
        st.caption("The trend starts with the second app session that has this check.")

    smokes = [r for r in diagnostics.eval_runs(results) if r["suite"] == smoke.SUITE]
    if smokes:
        st.markdown("**Smoke tests** (one per new configuration, compared with the baseline)")
        history = []
        for run in smokes:
            comparison = load(results / run["file"]).get("comparison") or []
            verdicts = [c["verdict"] for c in comparison]
            history.append(
                {
                    "time": run["time"],
                    "regressed": verdicts.count("regressed"),
                    "non-inferior": verdicts.count("non-inferior"),
                    "inconclusive": verdicts.count("inconclusive"),
                    "cost": run["cost"],
                }
            )
        if history[0]["regressed"]:
            st.error("The latest smoke test regressed: re-run the baseline experiments.", icon=":material/warning:")
        st.dataframe(
            pd.DataFrame(history),
            hide_index=True,
            key=f"prod_smoke_{key}",
            alt="Every smoke test with its verdict counts against the baseline",
        )
