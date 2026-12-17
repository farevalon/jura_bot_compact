"""The interface pieces: translations, the example pool, the report, the light/dark switch, and the new views."""

import io
import random
import string
import zipfile

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from jura_bot_compact.ui import examples, report
from jura_bot_compact.ui.i18n import LANGUAGES, TEXTS, t
from jura_bot_compact.ui.themes import appearance_css
from tests.test_app import APP_TIMEOUT, MAIN, fakes, isolated, submit_case  # noqa: F401  (the fixture isolates the folders)


def fields(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


def test_every_text_exists_in_both_languages_with_the_same_placeholders():
    assert set(TEXTS) == set(LANGUAGES)
    assert set(TEXTS["en"]) == set(TEXTS["de"])
    for key in TEXTS["en"]:
        assert fields(TEXTS["en"][key]) == fields(TEXTS["de"][key]), key
    assert t("done", "de", seconds=3) == "Fertig in 3 s"
    assert t("done", "xx", seconds=3) == "Done in 3 s"  # an unknown language falls back to English


def test_the_pool_has_fifteen_bilingual_examples_and_three_are_picked():
    assert len(examples.POOL) == 15
    for example in examples.POOL:
        assert set(example.label) == set(example.text) == set(LANGUAGES)
        assert all(len(text) <= 600 for text in example.text.values())
    picks = examples.pick(rng=random.Random(1))
    assert len(picks) == len(set(picks)) == examples.SHOWN
    assert examples.pick(rng=random.Random(1)) == picks  # random, but reproducible with a seed


SESSION = {
    "query": "I am 52 and was rejected.",
    "file_name": "letter.pdf",
    "cases": [{"case": "C-001", "question": "Age limit", "date": "2025-01-02", "similarity": 0.87,
               "assessment": "Won."}],
    "laws": [{"law": "§ 7 AGG", "title": "Benachteiligungsverbot", "citation": "Beschäftigte dürfen...",
              "similarity": 0.5}],
    "messages": [
        {"role": "user", "content": "I am 52 and was rejected."},
        {"role": "assistant", "content": "An **indication** [1].", "model": "anthropic/claude-haiku-5.5",
         "sources": [{"number": 1, "source": "agg.txt", "page": 8}], "followups": ["Old question?"]},
        {"role": "user", "content": "Until when?", "attachment": {"name": "contract.txt", "text": "..."}},
        {"role": "assistant", "content": "Two months [1].", "model": "anthropic/claude-haiku-5.5",
         "followups": ["What evidence?", "Where to get help?"]},
    ],
}  # fmt: skip


def test_the_report_has_every_part_in_three_formats():
    markdown = report.to_markdown(SESSION, "en")
    expected = (
        "# Jura Bot report", "## Your case", "letter.pdf", "**C-001**: Age limit, 2025-01-02 (similarity 87 %)",
        "**§ 7 AGG** Benachteiligungsverbot", "## Assessment", "An **indication** [1].", "[1] agg.txt, p. 8",
        "### Until when?", "contract.txt", "Two months [1].", "- What evidence?", "not legal advice",
    )  # fmt: skip
    for part in expected:
        assert part in markdown, part
    assert "Old question?" not in markdown  # only the latest suggestions
    assert "## Bewertung" in report.to_markdown(SESSION, "de")
    pdf = report.render(SESSION, "en", "pdf")
    assert isinstance(pdf, bytes) and pdf.startswith(b"%PDF")
    docx = report.render(SESSION, "en", "docx")
    with zipfile.ZipFile(io.BytesIO(docx)) as archive:
        document = archive.read("word/document.xml").decode("utf-8")
    assert "Benachteiligungsverbot" in document and "indication" in document
    assert report.cases_text([], "de") == "Keine."


def test_dark_mode_inverts_only_when_streamlit_shows_the_other_appearance():
    assert "invert(1)" in appearance_css(dark=True, streamlit_dark=False)
    assert "invert(1)" in appearance_css(dark=False, streamlit_dark=True)
    assert appearance_css(dark=True, streamlit_dark=True) == appearance_css(dark=False, streamlit_dark=False) == ""


def test_german_interface_and_answers(monkeypatch):
    fakes(monkeypatch, [AIMessage("Variante")])
    at = AppTest.from_file(MAIN, default_timeout=APP_TIMEOUT).run()
    at.segmented_control(key="language").set_value("de").run()
    assert not at.exception
    assert at.button(key="jb_primary_new").label == "Neue Sitzung"
    assert at.chat_input(key="case_input").placeholder.startswith("Beschreiben Sie den Fall")
    picks = at.session_state["example_picks"][at.session_state["session_id"]]
    at.pills[0].set_value(picks[0]).run()  # an example goes into the question box as a draft, in German
    assert at.chat_input(key="case_input").proto.value == examples.POOL[picks[0]].text["de"]


def test_library_lists_laws_cases_reports_and_sessions(monkeypatch):
    fakes(monkeypatch, [AIMessage("variant"), AIMessage("Indication [1]."), AIMessage("Why?\nHow long?\nWho pays?")])
    at = submit_case(AppTest.from_file(MAIN, default_timeout=APP_TIMEOUT).run())
    at.button(key="jb_primary_assess").click().run()
    sid = at.session_state["session_id"]
    assert any(b.key == f"report_pdf_{sid}" for b in at.get("download_button"))
    at.download_button(key=f"report_pdf_{sid}").click().run()  # records the report in the session
    assert not at.exception
    reports = at.session_state["sessions"][sid]["reports"]
    assert [r["format"] for r in reports] == ["pdf"] and "T" in reports[0]["created"]
    at.text_input(key="session_search").set_value("rejected").run()
    assert any(b.key == f"open_{sid}" for b in at.sidebar.button)
    at.text_input(key="session_search").set_value("no such words").run()
    assert not any(b.key == f"open_{sid}" for b in at.sidebar.button)
    at.text_input(key="session_search").set_value("").run()

    at.button(key="library_button").click().run()
    assert not at.exception and at.session_state["view"] == "library"
    assert len(at.tabs) == 4
    laws, cases = at.dataframe[0].value, at.dataframe[1].value
    assert "AGG" in set(laws["abbreviation"]) and len(cases) == 3
    assert any(b.key == f"report_docx_lib_{sid}" for b in at.get("download_button"))
    at.button(key=f"lib_open_{sid}").click().run()
    assert at.session_state["view"] == "session" and at.session_state["session_id"] == sid


def test_about_opens(monkeypatch):
    fakes(monkeypatch, [AIMessage("unused")])
    at = AppTest.from_file(MAIN, default_timeout=APP_TIMEOUT).run()
    at.button(key="about_button").click().run()
    assert not at.exception
    assert any("Jura Bot Compact" in m.value and "MIT" in m.value for m in at.markdown)
