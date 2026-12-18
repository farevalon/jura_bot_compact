# Future features

Features planned for a later version, not built yet. Open tasks for the current version are in
[Pending work](pending.md); known gaps of a public deployment are in [Security limitations](security.md).

| Feature | Why | Size |
|---|---|---|
| [Anonymization of cases and queries](#anonymization-of-cases-and-queries) | Case texts reach the provider and the knowledge base unmasked | medium |
| [Voice chat](#voice-chat) | Talk to the assistant instead of typing | medium |
| [Authentication](#authentication) | Anyone with the URL can use the app and see every session | small (shared login) to medium (per-person) |
| [Graph RAG](#graph-rag) | Statutes and cases cross-reference each other; vector search misses those links | medium to large |
| [Alternatives to plain RAG](#alternatives-to-plain-rag-cag-kag-neuro-symbolic) | Compare CAG, KAG and neuro-symbolic retrieval with today's hybrid RAG | medium to large |
| [Legal sources through MCP](#legal-sources-through-mcp) | The case notes are fictitious; no real court decisions | medium |

## Anonymization of cases and queries

**Today:** `privacy/pseudonymizer.py` (rule-based: names, addresses, dates of birth, e-mails, phone numbers,
IBANs) exists with its tests but is not offered: `main.py` sets `pseudonymizer = None`, so the case text and
every question go to OpenRouter unmasked, and uploaded case notes enter the knowledge base (and its embedding
cache, `data/embeddings/`, and Chroma, `data/chroma/`) with the people's real names.

**Planned:**

- **Queries:** mask the case text, follow-up questions and the history before any model call (chat, query
  translation, follow-up suggestions, production judges), and unmask the answer and sources for display; the
  `mask()` / `unmask()` hooks in `main.py` and `run_question` are already in place.
- **Knowledge base:** anonymize uploaded case notes *before* chunking and embedding, so names never reach the
  embedding provider, the embedding cache or the vector store. The mapping is irreversible there (placeholders
  such as `[Person 1]`), because the chunks are shared by every session; statutes are never anonymized.
- **Better detection:** add a NER model (e.g. spaCy `de_core_news_lg` / `en_core_web_lg`, or Presidio) to the
  rules, for names the patterns miss; keep the rules for structured data.
- **Setting and display:** a switch in Settings → *Knowledge base* (uploads) and *Model and prompt* (queries),
  a "masked" badge on answers, and the mapping kept only in the browser session, never in logs or exports.
- **Evaluation:** recall and precision of the masking on a small labelled set (names, addresses, dates), and
  the effect on answer quality (paired, like experiment E1).

## Voice chat

Let the user speak the case and the questions and, optionally, hear the answer.

- **Input:** `st.audio_input` records in the browser; speech-to-text through OpenRouter's STT API (or another
  provider through the `core/llm.py` factory, so usage and cost are recorded like every call). The transcript
  is shown in the chat input for correction before it is sent, because legal facts (dates, amounts) must be
  right.
- **Output:** text-to-speech of the short answer (the *Result* line and the next steps, not the citations),
  played with `st.audio`; a switch in Settings, off by default (cost).
- **Languages:** German and English, following the EN/DE switch.
- **Privacy:** audio is sent to the provider like text; it is not stored. With anonymization on, the
  transcript is masked before the chat model sees it (the audio itself cannot be masked: say so in the UI).
- **Limits:** recording length (e.g. 2 minutes), the same rate limit and input checks as typed text.

## Authentication

**Today:** no login (see [Security limitations → 1](security.md)): every visitor shares the sessions, ratings,
uploads and the API budget.

**Planned, in two steps:**

1. **Login for the whole app** before anything renders: Streamlit's built-in OIDC login (`st.login`,
   `st.user`, e.g. with Google or Microsoft Entra), with an allow-list of e-mail addresses in the secrets.
   Fixes the open access and the shared API budget.
2. **Per-person data:** sessions, uploads, ratings and feedback stored per user id (`sessions/<user>/`),
   developer mode and Settings → *Evaluation* only for an admin role, and a per-user daily spending cap.
   Needed before the app is offered to more than one person.

## Graph RAG

**Today:** retrieval is hybrid (dense + BM25, fused with RRF) over independent chunks. It finds passages that
resemble the question, but not what they are linked to: a case note that applies § 15 AGG, the section that
§ 15 (4) refers to, or the exception in § 20 that limits § 19.

**Planned:**

- **Graph:** nodes for statute sections (and their paragraphs), case notes, protected grounds, areas (work,
  housing, goods and services), outcomes and time limits; edges for *cites* (case → section, section →
  section, found in the text by the `§ n` / `Art. n` patterns already used for headings and the § checks),
  *concerns* (case → ground, area) and *excepts* (§ 8–10 → § 7, § 20 → § 19). Mostly built in code from the
  existing metadata and citations; an LLM extracts only what the patterns miss (grounds, outcomes), checked
  against a small labelled set.
- **Retrieval:** the current search finds the entry chunks; the graph adds their neighbours one or two hops
  away (the cited sections, the exceptions, similar cases with the same ground and area), ranked and capped
  so the context stays small. A new strategy (`graph`) next to `dense`, `bm25` and `hybrid`, so it can be
  compared in experiment E2 on the same questions.
- **Tool:** a `related_provisions(section)` tool for the agent, and the path (case → § 15 → § 15 (4)) shown in
  the search trace view.
- **Storage:** a small in-process graph (NetworkX), saved with the knowledge base fingerprint; no graph
  database is needed at this size (~1,200 chunks, ~11,800 with all laws).
- **Evaluation:** context recall and precision and § recall against hybrid search (paired, like E2), plus the
  extra cost of the extraction calls.

## Alternatives to plain RAG (CAG, KAG, neuro-symbolic)

**Today:** hybrid RAG (dense + BM25, RRF, query translation) feeds retrieved chunks to a tool-calling agent.
Other ways to give the model knowledge may fit parts of this domain better; each would be a new strategy next
to `dense`, `bm25`, `hybrid` and `none`, compared in experiment E2 on the same questions (paired, with cost and
latency).

- **CAG (cache-augmented generation):** the AGG is small (43 sections, ~40k characters), so it can sit in the
  prompt as a cached prefix (provider prompt caching) instead of being retrieved. No retrieval misses for the
  statute; cost per call drops with the cache. Retrieval stays for the 100 case notes and the further laws.
  Measure: § recall and precision, answer quality, cost and time to first token against hybrid RAG.
- **KAG (knowledge-augmented generation):** a knowledge graph built from the documents (sections, their
  conditions and exceptions, case notes with ground, area and outcome) with logical-form planning: the question
  is broken into steps (which ground? which area? which exception? which time limit?) that query the graph,
  and the answer is composed from the results. Builds on the [graph RAG](#graph-rag) graph.
- **Neuro-symbolic RAG:** the legal test as explicit rules in code (protected ground in § 1, scope in § 2 /
  § 19, justification in §§ 8–10 / § 20, time limits in § 15 (4) / § 21 (5), burden of proof in § 22),
  evaluated over facts the model extracts from the case; the model explains the result and cites the
  retrieved passages. The rule trace makes every step checkable; deadlines and amounts are already tools
  today, this extends the idea to the whole assessment. Needs a legal review of the rules.
- **Hybrid combinations:** CAG for the statute + RAG for cases; rules decide what is decidable, RAG supplies
  analogous cases; a router that picks the strategy per question (statute question, case comparison,
  calculation).
- **Evaluation:** the baseline experiments (E1–E5) as they are, plus the rule trace checked against the
  expected sections and outcome of each case; the production monitor tags each answer with its strategy.

## Legal sources through MCP

Court decisions and EU law as an optional tool through MCP servers (Open Legal Data, EUR-Lex). Details in
[Architecture → Known limitations](architecture.md#known-limitations); tracked in
[#22](https://github.com/farevalon/jura_bot_compact/issues/22).
