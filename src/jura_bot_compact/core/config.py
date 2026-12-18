"""All settings in one place: models, retrieval options, limits and paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

ROOT = Path(os.getenv("JURA_BOT_ROOT", Path(__file__).resolve().parents[3]))
KNOWLEDGE_DIR = ROOT / "knowledge"  # jura_bot's corpus (AGG + 100 case notes), used by the evaluation
LAWS_DIR = KNOWLEDGE_DIR / "laws"  # further laws (scripts/fetch_laws.py); not part of the evaluation corpus
UPLOAD_DIR = KNOWLEDGE_DIR / "uploads"  # gitignored; uploaded documents
SESSION_DIR = ROOT / "sessions"  # gitignored; saved sessions (JSON), stored with the original text
PROMPTS_DIR = ROOT / "prompts"
LOG_DIR = ROOT / "logs"
EMBEDDING_CACHE_DIR = ROOT / "data" / "embeddings"  # gitignored; vectors of unchanged chunks are reused
CHROMA_DIR = ROOT / "data" / "chroma"  # gitignored; the Chroma vector store (Settings → Knowledge base)
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

load_dotenv(ROOT / ".env")

# Chat models from several vendors, all reached through OpenRouter (label -> model id).
CHAT_MODELS = {
    "Anthropic Claude Haiku 5.5 (default)": "anthropic/claude-haiku-5.5",
    "OpenAI GPT-6 Luna (cheap)": "openai/gpt-6-luna",
    "Google Gemini 3.1 Flash Lite": "google/gemini-3.1-flash-lite",  # Gemini 4 Hydrogen: blocked by the guardrail
    "Mistral Large 4": "mistralai/mistral-large-4-0",
    "DeepSeek V4.1 Flash": "deepseek/deepseek-v4.1-flash",
}
# The judge of every evaluation (fixed since 2026-12-18: chat model Claude Haiku 5.5, judge DeepSeek V4.1 Flash).
# When the chat model is the judge model itself (DeepSeek's row in the model comparison E3), the fallback judge
# from a third vendor is used, so a model never judges its own answers; E3 also uses it as the second judge of
# that row. Gemini 3.1 Flash Lite: the account's OpenRouter guardrail blocks Gemini 4 Hydrogen, and Gemini 3.8 /
# 3.5 Flash, Grok 4.5 and Claude Sonnet 5.5 cannot switch reasoning off (probed 2026-12-18); not Mistral Large 4
# (reasons until max_tokens, empty verdicts, 2026-12-17); not Claude Haiku 5.5, E3's reference; not OpenAI
# (account blocked).
JUDGE_MODEL = "deepseek/deepseek-v4.1-flash"
FALLBACK_JUDGE_MODEL = "google/gemini-3.1-flash-lite"
# Models that accept OpenRouter's `reasoning: {enabled: false}`; judges switch reasoning off, since reasoning
# tokens count against max_tokens. Other providers reject the parameter (Mistral: HTTP 400), so it is not sent.
REASONING_SWITCH_MODELS = frozenset(
    {"anthropic/claude-haiku-5.5", "openai/gpt-6-luna", "deepseek/deepseek-v4.1-flash", "google/gemini-3.1-flash-lite"}
)
# Multilingual embedding models: the knowledge base mixes German and English documents.
EMBEDDING_MODELS = {
    "OpenAI text-embedding-3-small": "openai/text-embedding-3-small",
    "Qwen3 Embedding 8B (open weights)": "qwen/qwen3-embedding-8b",  # BAAI bge-m3: blocked by the guardrail
}

Strategy = Literal["hybrid", "dense", "keyword", "none"]  # "none": no retrieval, the model answers alone
VectorStore = Literal["numpy", "chroma"]
VECTOR_STORES: dict[str, VectorStore] = {
    "Chroma (on disk)": "chroma",  # the default: persistent HNSW index, memory stays flat as the corpus grows
    "In memory (NumPy)": "numpy",  # every vector in RAM, exact search; simplest, fine up to some 10,000 chunks
}
STRATEGIES: dict[str, str] = {"hybrid": "Hybrid", "dense": "Vector", "keyword": "Keyword", "none": "No RAG"}
# System prompts in prompts/ that can be chosen and compared; "No RAG" always uses prompts/system_no_rag.md.
SYSTEM_PROMPTS: dict[str, str] = {
    "system": "Full rules",
    "system_structured": "Structured: tone and guardrails",
    "system_minimal": "Minimal",
}
# Laws in knowledge/laws/ that are in the knowledge base by default; the large ones (BGB, StGB, StPO, VwGO, ...)
# are opt-in in Settings, because every law makes the start slower and needs memory (most of all on Render).
DEFAULT_LAWS = ("arbgg.txt", "sbgg.txt", "ladg_nrw.txt")
NO_RAG_PROMPT = "system_no_rag"
DOC_TYPES = ("statute", "case", "guideline", "other")

# Chunking: legal texts are split at paragraph and section boundaries first (see retrieval/knowledge_base.py).
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
# Experiment E5 (tests/evals/test_retrieval_variants.py): ways of splitting the same documents. mode "recursive"
# = the app's splitter with another size; "section" = one chunk per § / Art. section (longer ones split at
# `size`); "page" = one chunk per page (longer ones split at `size`). "current" is the app's own setting.
CHUNKINGS: dict[str, tuple[str, int, int]] = {
    "current": ("recursive", CHUNK_SIZE, CHUNK_OVERLAP),
    "small": ("recursive", 300, 50),
    "large": ("recursive", 1200, 200),
    "section": ("section", 2000, 200),
    "page": ("page", 8000, 0),
}

# Input limits (security): enforced in the widgets and again in chat/safety.py.
REPO_URL = "https://github.com/farevalon/jura_bot_compact"
DOCS_URL = "https://farevalon.github.io/jura_bot_compact/"
MAX_QUESTION_CHARS = 1000  # chat and follow-up questions
MAX_CASE_CHARS = 6000  # a case description, typed or extracted from a file
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
UPLOAD_TYPES = ("txt", "pdf")
MAX_TOOL_STEPS = 5  # tool-calling rounds per question
EVAL_WORKERS = 4  # evaluation answers at the same time: they wait for the API, not the CPU
MAX_HISTORY_TURNS = 6  # earlier messages sent to the model
MATCHES_SHOWN = 5  # similar cases and AGG sections listed per session
MAX_CONTEXT_PASSAGES = 25  # passages of the matched cases and sections given to the assessment
EVAL_RESULTS_DIR = ROOT / "evaluation" / "results"  # reports of the harness (tests/evals), gitignored
# The frozen baselines, scores only (no answer texts or judge reasons), committed so that every developer and
# CI compares a change with the same reference (evaluation/baseline.py, docs/baseline.md).
BASELINE_DIR = ROOT / "evaluation" / "baselines"
PUBLISH_TEXTS = True  # committed baselines are complete (answers, judge reasons); False: scores only
# Expert evaluation with the baseline parameters, Likert statements only: KB_SAMPLE of the 100 synthetic case
# notes, and the chatbot's answers to HUMAN_SAMPLE test cases from the frozen E1 run in its reference
# configuration (HUMAN_CONDITION: the `system` prompt, Claude Haiku 5.5, hybrid retrieval); fixed samples (seed 7).
KB_SAMPLE = 30
HUMAN_SAMPLE = 30
HUMAN_REPEATS = 0
HUMAN_CONDITION = "system"
# Production evaluation (evaluation/monitor.py): scores of every answer, one JSON-lines file per app session
# (numbers only), and goldens from user feedback (user text: gitignored, never committed).
MONITOR_DIR = EVAL_RESULTS_DIR / "monitor"
PRODUCTION_DIR = ROOT / "evaluation" / "production"
MONITOR_SAMPLE_RATE = 1.0  # share of answers that get the judged checks
MONITOR_DAILY_BUDGET = 1.0  # US$ per day for the judged checks; then only the free checks run
SMOKE_CASES = ("e01", "e07", "e11", "q01", "q06", "q07", "q13", "q14")  # frozen baseline cases, see monitor.py
RATE_LIMIT = (30, 3600.0)  # at most 30 questions per hour (protects the API budget when deployed)


@dataclass
class Settings:
    """User-adjustable settings; the API key comes only from the environment."""

    model: str = CHAT_MODELS["Anthropic Claude Haiku 5.5 (default)"]
    embedding_model: str = EMBEDDING_MODELS["OpenAI text-embedding-3-small"]
    strategy: Strategy = "hybrid"
    query_translation: bool = True
    top_k: int = 5
    temperature: float = 0.1
    max_tokens: int = 3000  # incl. reasoning tokens; at 1,500 long assessments lost their Result line and notice
    # Model reasoning (OpenRouter `reasoning.enabled`); None = the provider's default. Reasoning tokens count
    # against max_tokens, so the judges turn it off: Claude Haiku 5.5 otherwise spent 3,723 of 4,000 on it.
    reasoning: bool | None = None
    pseudonymize: bool = False  # off in this version (no setting in the UI); the pseudonymizer is kept
    system_prompt: str = "system"  # a key of SYSTEM_PROMPTS
    vector_store: VectorStore = "chroma"

    @property
    def rag(self) -> bool:
        return self.strategy != "none"

    @property
    def prompt(self) -> str:
        """The system prompt file actually used: without retrieval, the no-RAG prompt."""
        return self.system_prompt if self.rag else NO_RAG_PROMPT

    @property
    def api_key(self) -> str:
        return os.getenv("OPENROUTER_API_KEY", "").strip()
