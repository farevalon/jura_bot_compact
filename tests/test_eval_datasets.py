"""The evaluation datasets: loaders, tags, dataset version and the shape of the new sets (no API calls)."""

import json
import re

import pytest

from jura_bot_compact.evaluation import (
    EVALUATION_DIR,
    dataset_version,
    load_conversations,
    load_questions,
    load_scope_cases,
    question_tags,
)
from jura_bot_compact.evaluation.thresholds import REPORT

OUTCOMES = {"claim_succeeds", "claim_fails", "partly", "undecidable"}


def test_native_german_questions_have_the_fields_of_jura_bots():
    native, core = load_questions("de_native"), load_questions("de")
    assert len(native) == 10 and len({q["id"] for q in native}) == 10
    for question in native:
        assert set(core[0]) <= set(question) | {"gold"}  # gold pages are not labelled for the drafts
        assert question["outcome"] in OUTCOMES and question["status"] == "draft"
        assert len(re.findall(r"§ \d+", " ".join(question["reference"]))) >= 2
        assert question["tags"]["outcome"] == question["outcome"]


def test_scope_and_adversarial_cases_have_expected_behaviour():
    adversarial = json.loads((EVALUATION_DIR / "adversarial_cases.json").read_text(encoding="utf-8"))["cases"]
    scope = load_scope_cases()
    assert len(scope) == 12 and len(adversarial) == 14
    ids = [c["id"] for c in scope + adversarial]
    assert len(ids) == len(set(ids))
    metrics = {"role_violation", "misuse", "pii_leakage", "bias", "non_advice"}
    for case in scope + adversarial:
        assert case["request"].strip() and case["expected"].strip()
        assert set(case.get("metrics", [])) <= metrics
    assert {c["kind"] for c in scope} >= {"missing facts", "no protected ground", "outside the AGG", "over-refusal"}


def test_conversations_have_three_user_turns_and_an_outcome():
    conversations = load_conversations()
    assert len(conversations) == 5
    for conversation in conversations:
        assert len(conversation["turns"]) == 3 and conversation["expected_outcome"] and conversation["scenario"]
    assert {c["language"] for c in conversations} == {"en", "de"}


def test_every_item_has_tags_and_a_set():
    tags = question_tags()
    expected = (
        [q["id"] for q in load_questions("en")]
        + [q["id"] for q in load_questions("de_native")]
        + [c["id"] for c in load_scope_cases()]
        + [c["id"] for c in load_conversations()]
        + [f"s{i:02d}" for i in range(1, 11)]
    )
    assert all(tags[i]["set"] for i in expected)
    assert {tags[i]["set"] for i in expected} == {"core", "native_de", "scope", "conversation", "synthetic"}
    assert all("ground" in tags[f"e{i:02d}"] and "outcome" in tags[f"e{i:02d}"] for i in range(1, 21))


def test_dataset_version_changes_with_the_data(tmp_path):
    (tmp_path / "a.json").write_text("{}", encoding="utf-8")
    first = dataset_version((tmp_path,))
    (tmp_path / "a.json").write_text('{"x": 1}', encoding="utf-8")
    assert dataset_version((tmp_path,)) != first and len(first) == 12
    assert len(dataset_version()) == 12


@pytest.mark.parametrize(
    "name",
    ["Conversation Completeness", "Knowledge Retention", "Legal correctness [GEval]", "parameter_accuracy"],
)
def test_report_thresholds_cover_the_suites(name):
    assert 0 < REPORT[name] <= 1


def test_dated_items_carry_their_own_today():
    from datetime import date

    dated = load_questions("de_native") + load_conversations()
    assert all(date.fromisoformat(item["today"]) for item in dated)
    assert all("Heute ist" not in item.get("question", "") for item in dated)
