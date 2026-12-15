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
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

load_dotenv(ROOT / ".env")

# Chat models from several vendors, all reached through OpenRouter (label -> model id).
CHAT_MODELS = {
    "OpenAI GPT-6 Luna (default, cheap)": "openai/gpt-6-luna",
    "Anthropic Claude Haiku 5.5": "anthropic/claude-haiku-5.5",
    "Google Gemini 4 Hydrogen": "google/gemini-4-hydrogen",
    "Mistral Large 4": "mistralai/mistral-large-4-0",
    "DeepSeek V4.1 Flash": "deepseek/deepseek-v4.1-flash",
}
# The judge for the answer evaluation comes from another vendor than the default chat model.
JUDGE_MODEL = "anthropic/claude-haiku-5.5"
FALLBACK_JUDGE_MODEL = "openai/gpt-6-luna"  # used when the chat model is the judge model itself
# Multilingual embedding models: the knowledge base mixes German and English documents.
EMBEDDING_MODELS = {
    "OpenAI text-embedding-3-small": "openai/text-embedding-3-small",
    "BAAI bge-m3 (open weights)": "baai/bge-m3",
}

Strategy = Literal["hybrid", "dense", "keyword", "none"]  # "none": no retrieval, the model answers alone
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

# Input limits (security): enforced in the widgets and again in chat/safety.py.
MAX_QUESTION_CHARS = 1000  # chat and follow-up questions
MAX_CASE_CHARS = 6000  # a case description, typed or extracted from a file
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
UPLOAD_TYPES = ("txt", "pdf")
MAX_TOOL_STEPS = 5  # tool-calling rounds per question
EVAL_WORKERS = 4  # evaluation answers at the same time: they wait for the API, not the CPU
MAX_HISTORY_TURNS = 6  # earlier messages sent to the model
MATCHES_SHOWN = 5  # similar cases and AGG sections listed per session
MAX_CONTEXT_PASSAGES = 25  # passages of the matched cases and sections given to the assessment
RATE_LIMIT = (30, 3600.0)  # at most 30 questions per hour (protects the API budget when deployed)


@dataclass
class Settings:
    """User-adjustable settings; the API key comes only from the environment."""

    model: str = CHAT_MODELS["OpenAI GPT-6 Luna (default, cheap)"]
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
