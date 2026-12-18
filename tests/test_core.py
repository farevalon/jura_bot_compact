import json

import pytest

from jura_bot_compact.core import llm as llm_module
from jura_bot_compact.core.config import Settings
from jura_bot_compact.core.prompts import load_prompt, placeholders, prompt_profile
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.privacy.pseudonymizer import Pseudonymizer
from jura_bot_compact.ui import export


def test_prompt_placeholders_match_code():
    for variant in ("system", "system_structured"):  # these name the laws in the knowledge base
        system, human = load_prompt(variant)
        assert placeholders(system) == {"today", "canary", "laws"} and human == "", variant
    system, human = load_prompt("query_translation")
    assert placeholders(system) == {"n"} and placeholders(human) == {"question"}
    for variant in ("system_minimal", "system_no_rag"):  # every system prompt gets the date and the canary
        system, human = load_prompt(variant)
        assert placeholders(system) == {"today", "canary"} and human == "", variant
    system, human = load_prompt("behaviour_judge")
    assert placeholders(system) == set() and placeholders(human) == {"request", "expected", "answer"}
    system, human = load_prompt("answer_quality_judge")
    assert placeholders(system) == set() and placeholders(human) == {"question", "key_aspects", "answer"}
    system, human = load_prompt("grounding_judge")
    assert placeholders(system) == set() and placeholders(human) == {"question", "passages", "reference", "answer"}
    system, human = load_prompt("followups")
    assert placeholders(system) == {"language"} and placeholders(human) == {"case", "answer"}
    system, human = load_prompt("answer_language")
    assert placeholders(system) == {"language"} and human == ""


def test_settings_choose_the_prompt_for_the_strategy():
    assert Settings().prompt == "system" and Settings().rag
    assert Settings(system_prompt="system_minimal").prompt == "system_minimal"
    assert Settings(strategy="none", system_prompt="system_minimal").prompt == "system_no_rag"


def test_chat_model_factory(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    model = llm_module.get_chat_model(Settings(model="openai/gpt-6-luna"), UsageTracker())
    assert model.model_name == "openai/gpt-6-luna"
    assert "openrouter.ai" in str(model.openai_api_base)
    assert model.extra_body == {"usage": {"include": True}}
    judge = llm_module.get_chat_model(Settings(reasoning=False), UsageTracker())
    assert judge.extra_body == {"usage": {"include": True}, "reasoning": {"enabled": False}}


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        llm_module.get_chat_model(Settings(), UsageTracker())
    with pytest.raises(ValueError):
        llm_module.get_embeddings(Settings())


def test_embeddings_record_usage(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "data": [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}],
                "usage": {"prompt_tokens": 7, "cost": 0.0001},
            }

    monkeypatch.setattr(llm_module.requests, "post", lambda *a, **k: Response())
    tracker = UsageTracker()
    vectors = llm_module.OpenRouterEmbeddings("m", "key", tracker).embed_documents(["a", "b"])
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert tracker.total_tokens == 7 and tracker.total_cost == pytest.approx(0.0001)


def test_usage_tracker_without_cost():
    tracker = UsageTracker()
    assert tracker.record("Chat", "m", None) is None
    rec = tracker.record("Chat", "m", {"prompt_tokens": 10, "completion_tokens": 5})
    assert rec is not None and not rec.cost_reported and tracker.total_tokens == 15


def test_pseudonymizer_masks_and_restores():
    p = Pseudonymizer(always=["Max Mustermann"])
    text = (
        "der Hanna Wiegand, Lindenallee 14, 12345 Musterstadt, Az. 4 S 77/25. Frau Wiegand schrieb an "
        "max@example.com; Max Mustermann zahlte von DE89 3704 0044 0532 0130 00."
    )
    masked = p.pseudonymize(text)
    for secret in ("Hanna", "Wiegand", "Lindenallee", "12345", "4 S 77/25", "max@example.com", "Mustermann", "DE89"):
        assert secret not in masked
    assert "[PERSON_2]" in masked and masked.count("[PERSON_2]") == 2  # full name and surname alone
    assert p.reidentify(masked).replace("Frau Hanna Wiegand", "Frau Wiegand") == text
    assert p.pseudonymize("Was gilt für Wiegand?") == "Was gilt für [PERSON_2]?"


def test_pseudonymizer_role_labels_in_cases():
    p = Pseudonymizer()
    text = "Person seeking advice: Sarah Röhrdanz\nOther party: Scheel GmbH\nKlägerin: Leyla Demirtas"
    masked = p.pseudonymize(text)
    assert not any(name in masked for name in ("Röhrdanz", "Scheel", "Demirtas"))
    assert p.reidentify(masked) == text


def test_pseudonymizer_keeps_dates_for_the_deadline_tool():
    text = "Rejected on 2026-03-02, call me at +49 30 1234567 or 030 7654321."
    masked = Pseudonymizer().pseudonymize(text)
    assert "2026-03-02" in masked and "1234567" not in masked and "7654321" not in masked


def test_pseudonymizer_leaves_legal_text_alone():
    text = "§ 4 Abs. 3 KlTierG: Der Vermieter hat innerhalb von vier Wochen zu entscheiden."
    assert Pseudonymizer().pseudonymize(text) == text


MESSAGES = [
    {"role": "user", "content": "Was gilt?"},
    {
        "role": "assistant",
        "content": "Zwei Tiere <ok> & mehr [1].",
        "sources": [{"number": 1, "source": "agg.txt", "page": 2}],
        "steps": [{"tool": "search_legal_documents"}],
    },
]


def test_exports():
    assert json.loads(export.to_json(MESSAGES))[1]["sources"][0]["page"] == 2
    csv_text = export.to_csv(MESSAGES)
    assert csv_text.splitlines()[0] == "role,content,sources,tools" and "agg.txt p. 2" in csv_text
    assert "## Assistant" in export.to_markdown(MESSAGES)
    assert export.to_pdf(MESSAGES).startswith(b"%PDF")


def test_prompt_profile_finds_the_practices():
    structured = prompt_profile(load_prompt("system_structured")[0])
    assert all(structured["practices"].values()) and structured["sections"] >= 6
    minimal = prompt_profile(load_prompt("system_minimal")[0])
    assert minimal["practices"]["Role"] and not minimal["practices"]["Guardrails"]
    assert not minimal["practices"]["Audience and tone"] and minimal["words"] < 100
    assert prompt_profile("You are X.\n\nRules:\n- one\n- two\n1. three") == {
        "words": 10,
        "sections": 1,
        "rules": 3,
        "practices": prompt_profile("You are X.")["practices"],
    }
