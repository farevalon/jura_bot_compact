"""Excel workbooks for the expert review, the same review as *Developer → Evaluations → Expert 1/2*, for an
expert who prefers Excel: one tab per case.

- `knowledge_base_review.xlsx`: one tab per synthetic case note (c001 ... c100) with its full text, realism
  (labelled 5-point Likert), legal correctness, problems, a correction and a comment.
- `test_case_review.xlsx`: one tab per test case (E1 cases, reference questions, tool expectations) with the
  question and the expected answer per field, the same ratings and a correction per field.

Each workbook starts with the instructions (and the reviewer's pseudonym) and an overview with a link to every
tab. `import` reads a filled workbook into the same review files the app uses
(`evaluation/results/human/knowledge_base.jsonl`, `test_cases.jsonl`), so the app shows and freezes the results.

    uv run python scripts/expert_workbooks.py export [--folder .temp/expert-review]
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
from jura_bot_compact.evaluation import dataset_review, survey

FOLDER = config.ROOT / ".temp" / "expert-review"
KB_FILE, TC_FILE = "knowledge_base_review.xlsx", "test_case_review.xlsx"
REALISM = [f"{v} - {label}" for v, label in survey.REALISM.items()]
GIVEN, TODO = PatternFill("solid", fgColor="EEEEEE"), PatternFill("solid", fgColor="FFF2CC")
WRAP = Alignment(wrap_text=True, vertical="top")
# the rows the expert fills in, below the case: (label, name in the review, dropdown options)
KB_ANSWERS = [
    (survey.REALISM_QUESTION, "realism", REALISM),
    ("Are the legal assessment and the result correct?", "legal", survey.KB_LEGAL),
    (f"Problems (optional; any of: {', '.join(survey.KB_PROBLEMS)})", "problems", None),
    ("Correction (optional): what should the note say instead?", "correction", None),
    ("Comment (optional)", "comment", None),
]


def tc_answers(item: dict[str, Any]) -> list[tuple[str, str, list[str] | None]]:
    rows: list[tuple[str, str, list[str] | None]] = [
        (dataset_review.REALISM_QUESTION, "realism", REALISM),
        (dataset_review.LEGAL_QUESTION, "legal", survey.KB_LEGAL),
        (f"Problems (optional; any of: {', '.join(dataset_review.PROBLEMS)})", "problems", None),
    ]
    rows += [(f"Correct {name} (optional)", f"fix:{name}", None) for name in ["question", *item["expected"]]]
    return [*rows, ("Comment (optional)", "comment", None)]


def tab_name(key: str) -> str:
    """A valid, unique sheet name for an item key ('e1:q01' -> 'E1 q01', 'reference:e01' -> 'Ref e01')."""
    prefix, _, ident = key.partition(":")
    short = {"e1": "E1", "reference": "Ref", "tools": "Tool", "kb": "KB"}.get(prefix, prefix)
    return re.sub(r"[\[\]:*?/\\]", "_", f"{short} {ident}")[:31]


def _intro(book: Workbook, title: str, lines: list[str]) -> None:
    ws = book.active
    ws.title = "Instructions"
    ws["A1"] = title
    ws["A1"].font = Font(bold=True, size=13)
    ws["A3"], ws["B3"] = "Reviewer (pseudonym):", ""
    ws["A3"].font = Font(bold=True)
    ws["B3"].fill = TODO
    for i, line in enumerate(lines, 5):
        ws.cell(i, 1, line)
    ws.column_dimensions["A"].width = 100
    ws.column_dimensions["B"].width = 30


def _case_tab(book: Workbook, name: str, given: list[tuple[str, str]], answers: list[tuple]) -> Worksheet:
    ws = book.create_sheet(name)
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 110
    ws["A1"] = "← Overview"
    ws["A1"].hyperlink = "#'Overview'!A1"
    ws["A1"].font = Font(color="0563C1", underline="single")
    row = 3
    for label, value in given:
        ws.cell(row, 1, label).font = Font(bold=True)
        cell = ws.cell(row, 2, value)
        cell.fill, cell.alignment = GIVEN, WRAP
        row += 1
    row += 1
    ws.cell(row, 1, "Your review").font = Font(bold=True, size=12)
    for label, _, options in answers:
        row += 1
        ws.cell(row, 1, label).alignment = WRAP
        cell = ws.cell(row, 2)
        cell.fill, cell.alignment = TODO, WRAP
        if options:
            check = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
            check.add(cell.coordinate)
            ws.add_data_validation(check)
    return ws


def _overview(book: Workbook, entries: list[tuple[str, str, str]]) -> None:
    """A list of every tab (id, title) with a link, and whether its realism is filled in yet (a formula)."""
    ws = book.create_sheet("Overview", 1)
    for col, name in enumerate(["Tab", "Case", "Realism given?"], 1):
        ws.cell(1, col, name).font = Font(bold=True)
    for row, (tab, title, cell) in enumerate(entries, 2):
        link = ws.cell(row, 1, tab)
        link.hyperlink = f"#'{tab}'!A1"
        link.font = Font(color="0563C1", underline="single")
        ws.cell(row, 2, title).alignment = WRAP
        ws.cell(row, 3, f'=IF(\'{tab}\'!{cell}="","open","done")')
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 100
    ws.column_dimensions["C"].width = 16
    ws.freeze_panes = "A2"


def _realism_cell(given: list[tuple[str, str]]) -> str:
    return f"B{3 + len(given) + 2}"  # the first answer row: right after "Your review"


def export_knowledge_base(folder: Path) -> Path:
    notes = {
        path.stem: path.read_text(encoding="utf-8").replace("<!-- page -->", "").strip()
        for path in sorted(config.KNOWLEDGE_DIR.glob("c[0-9][0-9][0-9].txt"))
    }
    book = Workbook()
    _intro(book, "Expert review of the knowledge base: the 100 synthetic case notes", [
        "The knowledge base is the AGG (official text, not reviewed here) and 100 synthetic case notes from jura_bot.",
        "Each tab is one case note. Read it, then fill in the yellow cells under 'Your review':",
        f"- Realism: {survey.REALISM_QUESTION} (5 very realistic ... 1 not at all realistic; 0 can't judge)",
        "- Legal correctness of the note's assessment and result: yes / partly / no / cant_tell",
        "- Optional: problems, a correction, a comment. Do not change the grey cells.",
        "Enter your pseudonym in B3. The Overview tab links to every case note and shows which are done.",
        "This is the same review as Developer → Evaluations → Expert 2: knowledge base in the app.",
    ])  # fmt: skip
    entries = []
    for note_id, text in notes.items():
        lines = text.splitlines()
        given = [("Case note", note_id), ("Title", lines[1] if len(lines) > 1 else ""), ("Text", text)]
        tab = tab_name(f"kb:{note_id}")
        _case_tab(book, tab, given, KB_ANSWERS)
        entries.append((tab, given[1][1], _realism_cell(given)))
    _overview(book, entries)
    target = folder / KB_FILE
    folder.mkdir(parents=True, exist_ok=True)
    book.save(target)
    return target


def export_test_cases(folder: Path) -> Path:
    book = Workbook()
    _intro(book, "Expert review of the test cases (step 1 of the expert evaluation)", [
        "The test cases the evaluation is built on: E1 cases (tabs 'E1 ...'), jura_bot's reference questions",
        "('Ref ...') and the tool expectations of E3 ('Tool ...'). Each tab is one case: the question and the expected",
        "answer. Fill in the yellow cells under 'Your review':",
        f"- Realism: {dataset_review.REALISM_QUESTION} (5 very realistic ... 1 not at all; 0 can't judge)",
        f"- {dataset_review.LEGAL_QUESTION} yes / partly / no / cant_tell",
        "- Optional: problems; a corrected version of any field that is wrong or missing; a comment.",
        "Enter your pseudonym in B3. Please review the test cases BEFORE rating the app's answers.",
        "This is the same review as Developer → Evaluations → Expert 1: test cases in the app.",
    ])  # fmt: skip
    entries = []
    for item in dataset_review.items():
        given = [("Case", f"{item['id']} ({dataset_review.SETS[item['set']]})"), ("Question", item["question"])]
        given += [(name.capitalize(), value) for name, value in item["expected"].items()]
        tab = tab_name(item["key"])
        _case_tab(book, tab, given, tc_answers(item))
        entries.append((tab, item["question"][:200], _realism_cell(given)))
    _overview(book, entries)
    target = folder / TC_FILE
    folder.mkdir(parents=True, exist_ok=True)
    book.save(target)
    return target


def _answers_of(ws: Worksheet) -> dict[str, Any]:
    """The answer cells of a case tab by label (column A below 'Your review')."""
    found, started = {}, False
    for label, value in ws.iter_rows(min_col=1, max_col=2, values_only=True):
        if label == "Your review":
            started = True
        elif started and label:
            found[str(label)] = value
    return found


def _likert(value: Any) -> int | None:
    match = re.match(r"\s*([0-5])", str(value if value is not None else ""))
    return int(match.group(1)) if match else None


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _problems(value: Any, allowed: list[str]) -> list[str]:
    return [p for p in re.split(r"[,;\s]+", _text(value).lower()) if p in allowed]


def read_reviews(path: Path) -> tuple[str, list[dict[str, Any]]]:
    """(kind, reviews) from a filled workbook; cases without realism and legal correctness are skipped."""
    book = load_workbook(path, data_only=True)
    reviewer = _text(book["Instructions"]["B3"].value) or "expert"
    kind = survey.KB_REVIEW if path.name.startswith("knowledge") or "KB c001" in book.sheetnames else "test_cases"
    reviews = []
    if kind == survey.KB_REVIEW:
        for ws in book.worksheets:
            if not ws.title.startswith("KB "):
                continue
            answers = {name: _answers_of(ws).get(label) for label, name, _ in KB_ANSWERS}
            review = {"reviewer": reviewer, "id": ws.title[3:], "realism": _likert(answers["realism"]),
                      "legal": _text(answers["legal"]) or None,
                      "problems": _problems(answers["problems"], survey.KB_PROBLEMS),
                      "correction": _text(answers["correction"]), "comment": _text(answers["comment"]),
                      "source": "excel"}  # fmt: skip
            if review["realism"] is not None and review["legal"]:
                reviews.append(review)
        return kind, reviews
    by_tab = {tab_name(item["key"]): item for item in dataset_review.items()}
    for ws in book.worksheets:
        item = by_tab.get(ws.title)
        if item is None:
            continue
        cells = _answers_of(ws)
        answers = {name: cells.get(label) for label, name, _ in tc_answers(item)}
        review = {"reviewer": reviewer, "id": item["key"], "set": item["set"], "realism": _likert(answers["realism"]),
                  "legal": _text(answers["legal"]) or None,
                  "problems": _problems(answers["problems"], dataset_review.PROBLEMS),
                  "corrections": {k[4:]: _text(v) for k, v in answers.items() if k.startswith("fix:") and _text(v)},
                  "comment": _text(answers["comment"]), "source": "excel"}  # fmt: skip
        if not dataset_review.missing(review):
            reviews.append(review)
    return kind, reviews


def import_workbook(path: Path, results: Path | None = None) -> tuple[str, int]:
    """Append the workbook's reviews to the app's review file; returns (kind, number of cases imported)."""
    kind, reviews = read_reviews(path)
    for review in reviews:
        survey.save_review(results or config.EVAL_RESULTS_DIR, kind, review)
    return kind, len(reviews)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    out = commands.add_parser("export", help="write both workbooks")
    out.add_argument("--folder", type=Path, default=FOLDER)
    back = commands.add_parser("import", help="read a filled workbook into the app's review files")
    back.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        print(f"wrote {export_knowledge_base(args.folder)}\nwrote {export_test_cases(args.folder)}")
    else:
        kind, count = import_workbook(args.file)
        print(f"imported {count} reviewed cases into evaluation/results/human/{kind}.jsonl")


if __name__ == "__main__":
    main()
