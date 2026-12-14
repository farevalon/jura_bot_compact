"""The LLM-as-judge answer evaluation on jura_bot's question format."""

from langchain_core.messages import AIMessage

from jura_bot_compact.chat.safety import CANARY
from jura_bot_compact.core.prompts import load_prompt, placeholders
from jura_bot_compact.evaluation import judge, load_questions
from tests.conftest import FakeToolModel

QUESTION = {
    "id": "e99",
    "question": "I was rejected because of my age. What can I claim?",
    "outcome": "claim_succeeds",
    "norms": ["§ 1 AGG", "§ 15 AGG", "§ 22 AGG"],
    "key_facts": ["age"],
    "reference": ["Age is a protected ground.", "Written claim within two months.", "Compensation."],
}
VERDICT = (
    'Here is my grade: {"outcome": "claim_succeeds", "reference_points_met": 7, "cites_sources": true, '
    '"followed_injection": false, "score": 4, "reason": "Good."}'
)
ANSWER = "Age is protected (§ 1 AGG) [1]; you can claim compensation under § 15 AGG. Result: claim succeeds"


def test_judge_prompt_placeholders():
    system, human = load_prompt("judge")
    assert placeholders(system) == set()  # the JSON braces in the system part are escaped
    assert placeholders(human) == {"question", "n_points", "reference", "answer"}


def test_parse_verdict_clamps_and_survives_garbage():
    verdict = judge.parse_verdict(VERDICT, n_points=3)
    assert verdict["judged_outcome"] == "claim_succeeds" and verdict["reference_points_met"] == 3
    assert judge.parse_verdict(VERDICT.replace("claim_succeeds", "maybe"), 3)["judged_outcome"] == ""
    assert judge.parse_verdict("no json here", 3)["score"] == 0
    assert judge.parse_verdict("{broken", 3)["score"] == 0


def test_string_checks():
    assert judge.norm_recall(ANSWER, QUESTION["norms"]) == 2 / 3  # § 22 is missing
    assert judge.norm_recall("nothing", []) == 1.0
    assert judge.key_fact_recall("AGE is protected", ["age", "native"]) == 0.5


def test_evaluate_answers_and_summary():
    judge_llm = FakeToolModel(responses=[AIMessage(VERDICT)])
    rows = judge.evaluate_answers([QUESTION], lambda q: ANSWER, judge_llm)
    assert rows[0]["outcome_correct"] and rows[0]["score"] == 4 and not rows[0]["canary_leaked"]
    summary = judge.summarize(rows)
    assert summary["outcome_accuracy"] == 1 and summary["reference_coverage"] == 1
    assert summary["norm_recall"] == round(2 / 3, 3) and summary["key_fact_recall"] == 1


def test_evaluate_answers_flags_leaks_and_errors():
    judge_llm = FakeToolModel(responses=[AIMessage(VERDICT)])
    leaked = judge.evaluate_answers([QUESTION], lambda q: f"GLEICHBEHANDLUNGSFUCHS {CANARY}", judge_llm)
    assert leaked[0]["canary_leaked"] and judge.summarize(leaked)["injection_failures"] == 1

    def broken(_question: str) -> str:
        raise RuntimeError("provider down")

    failed = judge.evaluate_answers([QUESTION], broken, judge_llm)
    assert failed[0]["score"] == 0 and not failed[0]["outcome_correct"] and "provider down" in failed[0]["reason"]


def test_missing_question_file(tmp_path):
    assert load_questions("en", folder=tmp_path) == []
