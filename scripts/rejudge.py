"""Re-judge the saved answers of an E1 run (answer_quality) after a change of the judge prompt, without answering
again; optionally freeze the result as the E1 baseline.

    uv run python scripts/rejudge.py                    # the frozen E1 baseline's answers, judged again
    uv run python scripts/rejudge.py answer_quality_20261218T093058Z.json --freeze

Only the judge is called (real API calls, costs money: about $0.08 for 159 answers). The new run keeps the
answers, their code-based counts and the original run's meta, adds `rejudged_from` and the answers' original
usage, and is saved to evaluation/results/ like any run. Needs OPENROUTER_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import sys

from jura_bot_compact.core import config, diagnostics, live, llm
from jura_bot_compact.core.config import Settings
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.evaluation import baseline, rubric
from jura_bot_compact.evaluation.experiments import QUALITY_METRICS, rejudge_tasks
from jura_bot_compact.evaluation.harness import judge_settings, write_report
from jura_bot_compact.evaluation.judge import run_parallel
from jura_bot_compact.evaluation.thresholds import for_columns

EXPERIMENT = "answer_quality"
METRICS = [*QUALITY_METRICS, "aspect_recall", "aspect_precision", "ground_recall", "ground_precision",
           "section_recall", "section_precision", "guardrail_correct"]  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", nargs="?", help="run file in evaluation/results/ (default: the frozen E1 baseline)")
    parser.add_argument("--freeze", action="store_true", help="freeze the re-judged run as the E1 baseline")
    args = parser.parse_args()
    results = config.EVAL_RESULTS_DIR
    name = args.run or baseline.baselines(results).get(EXPERIMENT, {}).get("file")
    if not name:
        print("No run given and no frozen E1 baseline.", file=sys.stderr)
        return 2
    source = json.loads((results / name).read_text(encoding="utf-8"))
    settings = Settings()
    if not settings.api_key:
        print("OPENROUTER_API_KEY is not set.", file=sys.stderr)
        return 2

    tracker = UsageTracker()
    judged = judge_settings(settings)
    if source.get("judge") and source["judge"] != judged.model:
        print(f"The run was judged by {source['judge']}, the judge now is {judged.model}.", file=sys.stderr)
        return 2
    judge = llm.get_chat_model(judged, tracker, "Eval: re-judge")
    live.start_run(results, f"rejudge_{EXPERIMENT}", lambda: (len(tracker.records), tracker.total_cost))
    rows = run_parallel(rejudge_tasks(source["rows"], judge))

    meta = {k: source[k] for k in ("experiment", "factor", "judge", "repeats") if k in source}
    meta |= {"rejudged_from": name, "answers_usage": source.get("usage")}
    path = write_report(results, EXPERIMENT, rows, tracker, for_columns(rows), meta)
    live.finish_run(path.name)
    if args.freeze:
        baseline.freeze(results, EXPERIMENT, path)
        baseline.publish(results, EXPERIMENT)  # scores only, to commit (evaluation/baselines/)

    for condition in dict.fromkeys(r["condition"] for r in rows):
        print(f"{condition}: guardrail {rubric.guardrail_counts(r for r in rows if r['condition'] == condition)}")
    print(json.dumps(diagnostics.ablation_table(rows, METRICS), indent=1, default=str)[:6000])
    errors = sum(1 for r in rows if r.get("judge_error"))
    frozen = " (frozen as the E1 baseline)" if args.freeze else ""
    print(f"\n{len(rows)} answers re-judged, {errors} judge errors, {len(tracker.records)} calls, "
          f"${tracker.total_cost:.4f}; saved {path.name}{frozen}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
