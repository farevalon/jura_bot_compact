"""The expert evaluation as one Excel workbook with two tabs, the same as *Developer → Evaluations → Expert:
knowledge base* and *Expert: chatbot*, with the baseline parameters and Likert statements only (all required):

- **Knowledge base:** a fixed sample of the 100 synthetic case notes (`config.KB_SAMPLE`), one row each with its
  text and a column per statement (`survey.KB_ITEMS`).
- **Chatbot:** the chatbot's answers to a fixed sample of test cases from the frozen E1 run in the baseline
  configuration (`config.HUMAN_SAMPLE`, `HUMAN_CONDITION`: the `system` prompt, Claude Haiku 5.5, hybrid
  retrieval), one row each with question and answer and a column per statement (`survey.EXPERT_ITEMS`).

`import` reads a filled workbook into the app's review files (`evaluation/results/human/knowledge_base.jsonl`,
`answer_quality.jsonl`), so the app shows and freezes the results.

    uv run python scripts/expert_workbooks.py export [--out .temp/expert-review/expert_review.xlsx]
    uv run python scripts/expert_workbooks.py import FILE
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet

from jura_bot_compact.core import config
from jura_bot_compact.evaluation import survey
from jura_bot_compact.ui.human_review import SCALE, STATEMENTS, frozen_rows, read_questions
from jura_bot_compact.ui.knowledge_review import read_case_notes

OUT = config.ROOT / ".temp" / "expert-review" / "expert_review.xlsx"
KB_TAB, CHAT_TAB = "Knowledge base", "Chatbot"
OPTIONS = [f"{v} - {label}" for v, label in SCALE.items()]
GIVEN, TODO = PatternFill("solid", fgColor="EEEEEE"), PatternFill("solid", fgColor="FFF2CC")
WRAP = Alignment(wrap_text=True, vertical="top")
HEADER_ROW = 4  # rows 1-3: what to do and the reviewer's pseudonym (B2)


def _sheet(ws: Worksheet, intro: str, given: list[tuple[str, int]], statements: dict[str, str],
           rows: list[list[Any]]) -> None:  # fmt: skip
    """Rows 1-3 the instructions and the pseudonym; then a table: the given columns (grey), one Likert column per
    statement (yellow, a drop-down of 1-5)."""
    ws["A1"] = intro
    ws["A1"].font = Font(bold=True)
    ws["A2"], ws["B2"] = "Reviewer (pseudonym):", ""
    ws["A2"].font = Font(bold=True)
    ws["B2"].fill = TODO
    header = [name for name, _ in given] + list(statements.values())
    for col, name in enumerate(header, 1):
        cell = ws.cell(HEADER_ROW, col, name)
        cell.font, cell.alignment = Font(bold=True), WRAP
        cell.fill = GIVEN if col <= len(given) else TODO
        ws.column_dimensions[cell.column_letter].width = given[col - 1][1] if col <= len(given) else 18
    for r, values in enumerate(rows, HEADER_ROW + 1):
        for col, value in enumerate(values, 1):
            cell = ws.cell(r, col, value)
            cell.fill, cell.alignment = GIVEN, WRAP
        for col in range(len(given) + 1, len(header) + 1):
            ws.cell(r, col).fill = TODO
    first, last = ws.cell(HEADER_ROW + 1, len(given) + 1), ws.cell(HEADER_ROW + len(rows), len(header))
    check = DataValidation(type="list", formula1='"' + ",".join(OPTIONS) + '"', allow_blank=False)
    check.add(f"{first.coordinate}:{last.coordinate}")
    ws.add_data_validation(check)
    ws.freeze_panes = ws.cell(HEADER_ROW + 1, len(given) + 1)


def export(out: Path, results: Path | None = None) -> Path:
    """Write the two-tab workbook from the knowledge base and the frozen E1 run."""
    run, rows = frozen_rows(results or config.EVAL_RESULTS_DIR)
    if not rows:
        raise SystemExit("No frozen E1 run with answers in evaluation/results/: the chatbot tab needs one.")
    notes, questions = read_case_notes(), read_questions()
    book = Workbook()
    kb = book.active
    kb.title = KB_TAB
    sample = survey.kb_sample(list(notes))
    _sheet(kb, f"Knowledge base: rate {len(sample)} of the {len(notes)} synthetic case notes on each statement "
               "(1 strongly disagree ... 5 strongly agree). Every yellow cell is required.",
           [("Case note", 11), ("Text", 90)], survey.KB_ITEMS, [[n, notes[n]] for n in sample])  # fmt: skip
    chat = book.create_sheet(CHAT_TAB)
    by_key = {survey.row_key(r): r for r in rows}
    order = survey.baseline_sample(rows)
    _sheet(chat, f"Chatbot: rate its answers to {len(order)} test cases (baseline: {config.HUMAN_CONDITION} prompt, "
                 "Claude Haiku 5.5, hybrid retrieval) on each statement (1 strongly disagree ... 5 strongly agree). "
                 "Every yellow cell is required.",
           [("Answer id", 16), ("Question", 45), ("Answer", 90)], STATEMENTS,
           [[k, questions.get(str(by_key[k]["id"]), ""), (by_key[k].get("texts") or {}).get("answer", "")]
            for k in order])  # fmt: skip
    chat["A3"], chat["B3"] = "Run:", run
    out.parent.mkdir(parents=True, exist_ok=True)
    book.save(out)
    return out


def _likert(value: Any) -> int | None:
    match = re.match(r"\s*([1-5])", str(value if value is not None else ""))
    return int(match.group(1)) if match else None


def _table(ws: Worksheet) -> list[dict[str, Any]]:
    rows = list(ws.iter_rows(min_row=HEADER_ROW, values_only=True))
    header = [str(h or "") for h in rows[0]]
    return [dict(zip(header, values, strict=False)) for values in rows[1:] if values and values[0]]


def read_workbook(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(knowledge-base reviews, chatbot reviews) of a filled workbook; rows not fully rated are skipped."""
    book = load_workbook(path, data_only=True)
    kb, chat = book[KB_TAB], book[CHAT_TAB]
    notes, answers = [], []
    reviewer = str(kb["B2"].value or "").strip() or "expert"
    for row in _table(kb):
        review = {"reviewer": reviewer, "id": str(row["Case note"]), "seconds": 0, "source": "excel"}
        review |= {survey.field(i): _likert(row.get(s)) for i, s in survey.KB_ITEMS.items()}
        if not survey.missing_items(review, list(survey.KB_ITEMS)):
            notes.append(review)
    reviewer = str(chat["B2"].value or "").strip() or reviewer
    run = str(chat["B3"].value or "")
    for position, row in enumerate(_table(chat)):
        condition, cid, repeat = str(row["Answer id"]).split("|")
        review = {"reviewer": reviewer, "run": run, "experiment": "answer_quality", "key": str(row["Answer id"]),
                  "condition": condition, "id": cid, "repeat": int(repeat), "position": position, "seconds": 0,
                  "source": "excel"}  # fmt: skip
        review |= {survey.field(i): _likert(row.get(s)) for i, s in STATEMENTS.items()}
        if not survey.missing_items(review):
            answers.append(review)
    return notes, answers


def import_workbook(path: Path, results: Path | None = None) -> tuple[int, int]:
    """Append the workbook's ratings to the app's review files; returns (case notes, answers) imported."""
    results = results or config.EVAL_RESULTS_DIR
    notes, answers = read_workbook(path)
    for review in notes:
        survey.save_review(results, survey.KB_REVIEW, review)
    for review in answers:
        survey.save_review(results, "answer_quality", review)
    return len(notes), len(answers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    out = commands.add_parser("export", help="write the workbook")
    out.add_argument("--out", type=Path, default=OUT)
    back = commands.add_parser("import", help="read a filled workbook into the app's review files")
    back.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        print(f"wrote {export(args.out)}")
    else:
        notes, answers = import_workbook(args.file)
        print(f"imported {notes} case notes and {answers} answers into evaluation/results/human/")


if __name__ == "__main__":
    main()
