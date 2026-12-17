"""Multi-turn conversations (DeepEval conversational metrics): does the assistant stay consistent over turns?

Each scripted conversation in evaluation/conversations.json (fixed user turns, a scenario and the expected
outcome) runs through the real agent turn by turn, with the earlier turns as history, as in the app's
follow-ups. The conversation is scored with conversation completeness, turn relevancy, knowledge retention and
a custom ConversationalGEval for consistent legal guidance (tests/evals/metrics.py). Runs with the first
system prompt of `--eval-prompts` only, to keep the cost down.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from deepeval import assert_test
from deepeval.test_case import ConversationalTestCase, Turn

from jura_bot_compact.evaluation import load_conversations
from jura_bot_compact.evaluation.harness import answer_question
from tests.evals.conftest import option_list
from tests.evals.metrics import conversation_metrics

CONVERSATIONS = load_conversations()


@pytest.mark.parametrize("conversation", CONVERSATIONS, ids=[c["id"] for c in CONVERSATIONS])
def test_conversation(conversation: dict[str, Any], request, settings, kb, tracker, judge, report):
    prompt = option_list(request.config, "--eval-prompts")[0]
    run = replace(settings, strategy="hybrid", system_prompt=prompt)
    history: list[dict[str, str]] = []
    turns: list[Turn] = []
    seconds, tools = 0.0, 0
    for i, text in enumerate(conversation["turns"], 1):
        sample = answer_question(
            {"id": f"{conversation['id']}_{i}", "question": text, "today": conversation.get("today")},
            kb,
            run,
            tracker,
            history=list(history),
        )
        seconds += sample.seconds
        tools += len(sample.tool_calls)
        history += [{"role": "user", "content": text}, {"role": "assistant", "content": sample.answer}]
        turns += [
            Turn(role="user", content=text),
            Turn(role="assistant", content=sample.answer, retrieval_context=sample.contexts or None),
        ]
    test_case = ConversationalTestCase(
        turns=turns, scenario=conversation["scenario"], expected_outcome=conversation["expected_outcome"]
    )
    metrics = conversation_metrics(judge)
    empty = [t for t in turns if t.role == "assistant" and not t.content.strip()]
    try:
        assert not empty, "an answer in the conversation is empty"
        assert_test(test_case=test_case, metrics=metrics, run_async=False)
    finally:
        report("deepeval_conversation").append(
            {
                "id": conversation["id"],
                "config": {"strategy": "hybrid", "prompt": prompt, "model": settings.model},
                "seconds": round(seconds, 1),
                "turns": len(conversation["turns"]),
                "tool_calls": tools,
                **{m.__name__: None if m.score is None else round(m.score, 3) for m in metrics},
                "reasons": {m.__name__: m.reason for m in metrics if getattr(m, "reason", None)},
            }
        )
