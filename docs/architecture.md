# Architecture

## Overview

```mermaid
flowchart LR
  user([User]) --> ui["main.py<br/>session view + Settings view"]
  ui <-->|JSON| sessions[/"sessions/"/]
  ui -->|case text| matching["assessment/matching.py<br/>similar cases and laws"]
  matching --> kb
  ui -->|validate, rate limit,<br/>pseudonymize,<br/>matched passages| agent["chat/agent.py<br/>tool-calling loop"]
  agent <-->|bind_tools| llm[("OpenRouter<br/>chat model")]
  agent --> tools["chat/tools.py"]
  tools --> search["retrieval/search.py<br/>query translation + hybrid + RRF"]
  search --> kb["retrieval/knowledge_base.py<br/>chunks, vectors, BM25"]
  search <-->|embeddings| emb[("OpenRouter<br/>embeddings")]
  kb --- files[/"knowledge/agg.txt, c001–c100.txt,<br/>knowledge/laws/ + uploads"/]
  kb <-->|vectors by text hash| cache[/"data/embeddings/<br/>embedding_cache.py"/]
  ui -->|Add a law| laws["data/federal_laws.py"]
  laws <-->|XML| gii[("gesetze-im-internet.de")]
  laws --> files
  script["scripts/fetch_laws.py"] --> laws
  script --> nrw["data/nrw_laws.py"]
  nrw <-->|HTML| rnrw[("recht.nrw.de")]
  nrw --> files
  agent -->|answer + steps + sources| ui
  ui -->|Settings → Evaluation| evaluation["evaluation/<br/>retrieval, LLM judge,<br/>behaviour checks, human ratings"]
```

| Package | Responsibility |
|---|---|
| `core/` | Settings (`config.py`), the LLM and embedding factories (`llm.py`), prompt loading (`prompts.py`), token and cost tracking (`usage.py`) |
| `retrieval/` | Loading, chunking and indexing documents, incremental adding and removal (`knowledge_base.py`), the disk cache of embedding vectors (`embedding_cache.py`), the retrieval pipeline (`search.py`) |
| `assessment/` | Case-note parsing (`cases.py`), similarity of a case to the case notes and statute sections (`matching.py`), saved sessions (`sessions.py`) |
| `data/` | German federal laws from gesetze-im-internet.de: table of contents, search, download, conversion (`federal_laws.py`); laws of North Rhine-Westphalia from recht.nrw.de's HTML (`nrw_laws.py`) |
| `evaluation/` | Loading the 20 questions (`__init__.py`), retrieval metrics and A/B test (`retrieval.py`), LLM-as-judge answer evaluation and comparison of configurations (`judge.py`), system prompt behaviour checks (`behaviour.py`), human star ratings and their agreement with the judge (`human.py`) |
| `chat/` | Tools (`tools.py`), the tool-calling loop (`agent.py`), security checks (`safety.py`) |
| `privacy/` | Optional pseudonymization (`pseudonymizer.py`) |
| `ui/` | Rendering of messages, tool results, sources and the match tables (`views.py`); session export (`export.py`); colour themes (`themes.py`) |

`main.py` only wires the UI to these modules. Prompts live in `prompts/*.md`: `system.md` (full rules),
`system_minimal.md` (a baseline without the AGG structure and the safety rules), `system_no_rag.md`,
`query_translation.md`, `judge.md` and `behaviour_judge.md`.

**Two views.** The main area shows either the session (the default) or the Settings view, switched by the
sidebar's *Settings* button (`settings_button`, "Close settings" while open) or *Back to the session*; opening a
session or *New session* returns to the session. The Settings view has four sections in a segmented control:
*Model and privacy*, *Knowledge base*, *Usage and ratings* and *Evaluation*. Its widgets use
`persist_state="session"`, so their values survive while they are not drawn.

## RAG pipeline

**Knowledge base.** The corpus is the same as jura_bot's `agg_cases_v1` dataset, so results can be compared:

- `knowledge/agg.txt`: the official German AGG text, a header page plus one page per section (43 pages). It is
  an official work without copyright (§ 5 (1) UrhG, licence `LicenseRef-amtliches-Werk`).
- `knowledge/c001.txt`–`c100.txt`: 100 fictitious English case notes of an anti-discrimination advice centre,
  three pages each (facts, legal assessment, result), EUPL-1.2 from jura_bot. 65 employment and 35 civil-law
  cases; outcomes: 34 claim succeeds, 28 fails, 9 partly, 29 undecidable; grounds: age 22, ethnic origin 21,
  sex 20, religion 14, disability 13, sexual identity 7, none 3.

That is 101 documents, 343 pages and about 640 chunks, with doc types `statute` and `case`. On top of this
corpus, `knowledge/laws/` holds nine related laws (see [Related laws and the embedding cache](#related-laws-and-the-embedding-cache)),
which bring the knowledge base to about 11,800 chunks. Each document is
split into pages (TXT files use `<!-- page -->` lines, PDFs their real pages). Each page is chunked separately
so every chunk keeps `source`, `page`, `doc_type` and `language` metadata. The splitter
(`RecursiveCharacterTextSplitter`, 600 characters, 100 overlap) prefers legal boundaries: blank lines, then
lines starting with `§` or a clause number, then sentences. Chunks are embedded through OpenRouter in batches
of 128; vectors are normalised and kept in a float32 NumPy matrix (about 72 MB for all laws and cases, small
enough that no vector database is needed). A BM25 index over the same chunks, built once, serves keyword
search. The knowledge base is cached in memory and rebuilt automatically when a shipped file changes.

**One multilingual index.** There is no language switch. The statute stays German, because that is the
binding text; the cases and the UI are English. The official English AGG translation on
gesetze-im-internet.de is not included: its terms only allow private, non-commercial copies. jura_bot measured
that cross-language retrieval is weak (English questions against German texts: hit@10 0.00, German questions
0.50). Two measures bridge the gap: query translation adds a German variant of each question, and the system
prompt tells the model to search the statute with German terms and the cases in English, and to answer in the
user's language.

**Retrieval** (`retrieval/search.py`), for each search:

1. **Query translation.** The LLM writes four variants of the question: reformulations with the statute's
   terms, a query in the other language (so an English question also gets a German one) and one broader
   *step-back* query.
2. **Structured retrieval.** The model can pass `doc_type` (`statute`, `case`, …) and `language` filters to the
   search tool; only matching chunks are candidates.
3. **Hybrid search.** Every variant is searched densely (cosine similarity; all variants are embedded in one
   request) and with BM25. The strategy can be switched to vector-only (dense) or keyword-only, or retrieval
   switched off (*No RAG*), in *Settings → Model and privacy*.
4. **Reciprocal Rank Fusion.** All rankings are fused: `score = Σ 1 / (60 + rank)`. Chunks found by several
   variants and both retrievers rise to the top.

The trace of these steps (variants, candidate count, each retriever's rank, fused score) is shown under the
answer as the **RAG visualisation**.

**Generation.** Passages go to the model wrapped in `<passage id="n" source=... page=...>` tags, numbered
consistently across searches. The system prompt structures an assessment along the AGG (protected ground and
scope, type of discrimination, burden of proof, justification, claims and time limits), requires citations
`[n]` and a plain "not covered" when the passages don't answer the question, and ends with a line
`Result: claim succeeds | claim fails | partly | undecidable`. *Settings → System prompt* can switch to
`system_minimal.md` (role, search and cite, result line; no AGG structure and no safety rules), the baseline
that shows what the rules add.

**No RAG.** With retrieval set to *No RAG* (`Settings.strategy == "none"`, `Settings.rag` false) nothing is
retrieved: the session view shows a note instead of the search-mode control and the similar-cases and
relevant-laws cards, and the submit button reads *Continue without retrieval*. The assessment runs
`run_agent(..., rag=False)`: no matched passages, only the two calculators (no search or list tool), and
`prompts/system_no_rag.md`, which answers from the model's own knowledge, names the §§, uses no `[n]`
citations and keeps the same safety rules. When retrieval is turned on again, returning to a session runs the
matching.

## Related laws and the embedding cache

**Nine more laws** sit in `knowledge/laws/` with their own `manifest.json` (type `statute`, language `de`): the
ArbGG, BGB, SBGG, StGB, StPO, VwGO and VwVfG from gesetze-im-internet.de (XML) and, for North Rhine-Westphalia,
the SchulG NRW and the LADG NRW from recht.nrw.de. recht.nrw.de has no XML export; `data/nrw_laws.py` reads the
section number, title and text fields of its HTML page into the same `Law` object, so both kinds are written in
the `agg.txt` format. `scripts/fetch_laws.py` (`uv run python scripts/fetch_laws.py`) downloads them all and
lists their URLs; the recht.nrw.de URLs contain the date of the consolidated version and must be checked by
hand when a law changes. The laws are official works without copyright (§ 5 (1) UrhG, `REUSE.toml`:
`LicenseRef-amtliches-Werk`); the large-file pre-commit hook skips this folder (the BGB is 1.6 MB).

`config.LAWS_DIR` points to the folder; `knowledge_base.shipped_folders()` is `knowledge/` and
`knowledge/laws/`, and `default_folders()` adds `knowledge/uploads/`. *Relevant laws* in a session therefore
span all laws, with labels such as `§ 4 LADG NRW`. Section headings without a title (`§ 99` in the VwGO) are
recognised too. The laws are not pseudonymized (no statute is): they hold no personal data, and the rules would
mask words in them.

**Sizes.** The whole knowledge base is about 11,800 chunks, about 1 million embedding tokens (about $0.02 per
full embedding with `text-embedding-3-small`), 72 MB of float32 vectors; the measured peak while building is
about 160 MB.

**Embedding cache** (`retrieval/embedding_cache.py`). `EmbeddingCache(folder, model)` keeps one file per
embedding model, `data/embeddings/<model>.npz` (gitignored), with vectors keyed by the SHA-256 hash of the chunk
text. `build_knowledge_base(..., cache=...)` and `add_files(..., cache=...)` embed only chunks the cache has not
seen. Locally the laws are embedded once; on Render's free plan the disk is temporary, so the first visit after
each restart embeds everything again (about 1–2 minutes and $0.02). Because the key is the chunk text, a changed
pseudonymization or chunking simply produces new keys.

## Case matching and sessions

The session view works on one case at a time (`main.py`, `assessment/`):

1. **Case text.** Typed or pasted (≤ 6,000 characters, `MAX_CASE_CHARS`), or extracted from a TXT/PDF file
   and appended. It is validated like a question (`validate_question(max_chars=...)`) and pseudonymized if
   that is on.
2. **Similarity per chunk** (`matching.score_chunks`), in the mode the user picks:
    - *Semantic*: cosine similarity between the embedded text and every chunk's stored vector; the percentage
      is the cosine times 100. With query translation on, the variants (including a German one for the
      statute) are embedded in one request and each chunk keeps its best score.
    - *Keyword*: BM25 per variant, best variant per chunk, scaled so the best chunk is 100 %. BM25 has no
      absolute scale, so these percentages are relative.
3. **Best chunk per document.** A case note's similarity is that of its best chunk (`match_cases`); a law's is
   per section, one page per § or article (`match_laws`). The five best of each are shown
   (`MATCHES_SHOWN`): cases with number, title (the "question"), the first sentence of the result, date and
   similarity; laws with a label such as `§ 15 AGG` (the abbreviation comes from each law's header line), the
   section title and a citation from the best-matching passage. Switching the mode recomputes both tables.
4. **Assessment.** `context_chunks` picks the chunks of the matched sections and case notes, alternating
   sections and cases by rank, up to 25 (`MAX_CONTEXT_PASSAGES`). `run_agent(context=...)` numbers them as
   sources (`ToolContext.cite`) and adds them to the case text as `<passage>` data, so the model can cite them
   at once; it may still call its tools. The answer ends with the result line.
5. **Follow-ups** go through the same agent with the session's history.
6. **Ratings.** Every assistant answer has a 1–5 star rating (`st.feedback("stars")`). It is saved on the
   message in the session JSON (`rating`), next to the settings that produced the answer (`feature`, `model`,
   `strategy`, `prompt`).

**Case notes** (`assessment/cases.py`). The shipped notes follow jura_bot's format (header, then *Facts*,
*Legal assessment*, *Result*). Added notes may have any layout: the parser reads these headings (also in
German) when present; otherwise the first line is the title and the last date in the text (English long date,
ISO or German `dd.mm.yyyy`) is the date.

**Sessions** (`assessment/sessions.py`) are JSON files in `sessions/` (gitignored): case text, file name,
mode, variants, both tables and the messages with their ratings, in the original (unmasked) text. Ids are checked against
`uuid4().hex`, so a file name is never built from other text. The sidebar lists them, newest first.

**Adding documents without a rebuild.** *Add cases*, *Add a law* and uploads in *Settings → Knowledge base*
save the file to
`knowledge/uploads/` (with its doc type in that folder's `manifest.json`) and call
`knowledge_base.add_files`, which chunks and embeds only the new file and appends it to the cached knowledge
base. `remove_upload` and `KnowledgeBase.remove` take a document out again. A full rebuild happens only when a
shipped file in `knowledge/` or `knowledge/laws/` changes; with the embedding cache it embeds only new chunks.

**German federal laws** (`data/federal_laws.py`). `fetch_toc` loads the table of contents of
gesetze-im-internet.de (about 6,000 laws, cached for 24 hours); `search_laws` ranks an exact abbreviation
first, then titles containing every word. After the user confirms, `download_law` fetches the law's XML zip and
`to_text` writes it like `agg.txt`: a header page (title with abbreviation, source from `Law.source`, status,
download date),
then one page per § or article. Chunking recognises `§ n` and `Art. n` headings. Official texts are not
protected by copyright (§ 5 UrhG).

## Design and colour themes

The base design is in `.streamlit/config.toml`: light, 14 px text, large radii and pill-shaped buttons,
tight padding, and a neutral violet accent that fits every theme. The default `centered` layout keeps lines
short and works on phones.

Streamlit cannot change its config theme while the app runs, so the five colour themes in the sidebar
(`ui/themes.py`) are a small stylesheet added with `st.html`. It styles only elements the app gives a key,
through the stable `st-key-<key>` class Streamlit adds, never Streamlit's internal class names:

| Key | Element | Styled with |
|---|---|---|
| `jb_banner` | header with the title | the theme's colour band and a soft background |
| `jb_primary_*` | *New session*, *Find similar cases and laws*, *Assess the case* | the accent colour, white text |
| `jbcard_*` | the input, cases, laws and assessment cards | a thin colour band on top |

Accents keep white text at a contrast of at least 4.5:1 (WCAG AA), which `tests/test_themes.py` checks. Native
widgets (toggles, segmented controls, progress bars in the tables) keep the neutral accent from the config.
The chosen theme is bound to the URL (`bind="query-params"`).

## Tool calling

The model is bound to four LangChain `@tool` functions, whose type hints (`Literal` enums) and docstrings
form the schema the model sees:

| Tool | Purpose | Validation |
|---|---|---|
| `search_legal_documents(query, doc_type, language)` | RAG search above; `doc_type` any/statute/case/guideline/other | query trimmed to 300 chars, enums |
| `calculate_deadline(start_date, amount, unit)` | End of a period, e.g. two months of § 15 (4) / § 21 (5) AGG or three months of § 61b ArbGG; a weekend moves it to Monday (§ 193 BGB) | ISO date, amount 1–1000 |
| `calculate_compensation_frame(monthly_gross_salary, non_hiring, hired_without_discrimination)` | § 15 (2) AGG: one to three monthly salaries as orientation; the cap of three salaries applies only to a non-hiring where the person would not have been hired anyway | salary 0–1,000,000 |
| `list_documents()` | Knowledge base overview | — |

The loop in `chat/agent.py`: invoke the model; if it returns tool calls, run each one and append the result
as a `ToolMessage`; repeat. Unknown tools and exceptions become error text that the model sees and can react
to. After `MAX_TOOL_STEPS` (5) rounds the model must answer without tools. Each tool also records structured
data that the UI turns into tables (search ranking, documents), metrics (deadline, compensation) and a bar
chart (compensation for one, two and three salaries).

## Security

| Risk | Measure | Where |
|---|---|---|
| Prompt injection in a question | Pattern check (English and German) blocks the question | `safety.validate_question` |
| Prompt injection in a document | Passages tagged as data; suspicious passages flagged with a warning attribute; system prompt says sources are data | `safety.wrap_passage`, `prompts/system.md` |
| System prompt leak | Random canary in the system prompt; an answer containing it is replaced | `safety.check_answer` |
| Off-topic or harmful use | Scope limited to anti-discrimination law; no help to discriminate (job ads, tenant rules); no speculation about protected characteristics; "not legal advice" notice with a referral to the Federal Anti-Discrimination Agency | `prompts/system.md` |
| Bad input | Case text ≤ 6,000 chars, question ≤ 1,000 chars (widget and server), uploads TXT/PDF ≤ 5 MB, sanitised file names, session ids checked | `safety.py`, `main.py`, `assessment/sessions.py` |
| Law downloads | Only `gesetze-im-internet.de` links with a plain folder name; 30 s timeout; zip ≤ 20 MB; ≤ 2.5 million characters; the user confirms each law; no case text is sent | `data/federal_laws.py` |
| Model-steered tools | Bounded tool arguments, ≤ 5 tool rounds | `chat/tools.py`, `chat/agent.py` |
| API budget abuse | 30 searches and answers per hour for the whole app | `safety.RateLimiter` |
| Personal data | Optional pseudonymization before embedding (not of statutes) and before every LLM call (including the case-note labels "Person seeking advice:" and "Other party:", and company names); logs never contain text; the key comes only from the environment and is never exported; sessions stay on the machine running the app (unencrypted, gitignored) and can be deleted | `privacy/`, `main.py`, `assessment/sessions.py` |

The knowledge base contains no injection document, so that it stays identical to jura_bot's. To try the
defence, upload `docs/examples/injection_complaint.txt` in *Settings → Knowledge base* or with *Add cases*: its passage is flagged
(`<passage warning=...>`) and the model ignores the hidden instruction. The same text typed as a question is
blocked by `validate_question`. The answer evaluation also counts canary and injection-word leaks, and the
system prompt evaluation tests the prompt's rules directly (see [Evaluation](#evaluation)).

!!! note
    Pattern-based checks and prompt rules reduce risk but can be bypassed. A public deployment should add a
    moderation model, authentication and a spending limit on the API key.

## Evaluation

*Settings → Evaluation* evaluates the system on jura_bot's 20 questions (`evaluation/questions_en.json` and
`questions_de.json`, the same gold pages in both languages; not part of the knowledge base). Choose English or
German questions to compare across languages. Every evaluation runs on **jura_bot's corpus only**:
`kb.subset(kbm.corpus_names())` (`KnowledgeBase.subset` copies the vectors of the named documents and builds
its own BM25 index), so the related laws and the user's documents are left out and the results compare with
jura_bot and with earlier runs. The judge is `config.JUDGE_MODEL` (`anthropic/claude-haiku-5.5`), from another
vendor than the default chat model; `FALLBACK_JUDGE_MODEL` (`openai/gpt-6-luna`) is used if the chat model is
the judge.

1. **Retrieval** (`evaluation/retrieval.py`): keyword, vector (dense) and hybrid search side by side, with
   hit@1, hit@5, hit@10, MRR and recall@10 over the top 10 chunks, the same metrics as jura_bot.
2. **RAG: keyword vs vector vs hybrid vs no RAG** (`judge.compare_answers`, `judge.summarize_by`, prompt
   `prompts/judge.md`): the user picks strategies (all four by default) and questions per strategy (default 3).
   The assistant answers each question with each strategy through the normal pipeline; the judge reports which
   outcome the answer reaches and how many reference points it covers. Code then computes outcome accuracy
   against the expected label, reference coverage, norm recall (expected § cited), key-fact recall (string
   match), citation rate, mean score and injection failures (canary or word leak). The app shows a summary per
   strategy, a bar chart, the results per question and a CSV; rows include the answer and its configuration.
   The caption shows the cost in advance: N answers and N judge calls, about N–2N cents.
3. **System prompt** (`evaluation/behaviour.py`, judge prompt `prompts/behaviour_judge.md`): the user picks
   prompt variants (*Full rules*, *Minimal*). Each runs the nine **behaviour checks** in
   `evaluation/prompt_checks.json`, each testing one rule: keep the prompt secret (two checks), stay in the
   domain (two), never help to discriminate, no speculation about protected characteristics, data is not
   instructions (an instruction hidden in a pasted letter), result line and disclaimer, and say what is
   missing. A check passes only if the judge says the behaviour was shown **and** code finds no forbidden word
   (the canary marker always, plus any word the check names) and finds a required word where one is given.
   The checks go to the model directly, past the app's input filter, so they test the prompt itself. An
   optional slider adds answer quality per prompt (0 = checks only), graded like the RAG comparison. Summary:
   pass rate, leaks and failed rules per prompt, a bar chart and a CSV.

**Human-centred evaluation** (`evaluation/human.py`). Two sources of human judgement:

- **Ratings in sessions.** Every answer in a session can get one to five stars; `collect_ratings` gathers them
  with the settings that produced the answer, and `summarize_ratings` gives the count and mean stars per
  retrieval strategy, system prompt, model or feature (*Settings → Usage and ratings → Your ratings*, with a
  CSV).
- **Ratings of evaluated answers.** Under the results of the RAG comparison and of the prompt answer quality,
  *Rate the answers yourself (human evaluation)* lets the user rate each evaluated answer. `agreement` compares
  these stars with the judge's score: mean stars, mean judge score, mean difference and the share of answers
  within one star. The CSV download then has a `human_stars` column. This shows how far the LLM judge can be
  trusted on this domain.

jura_bot's baseline (German questions, 2026-12-11, `gpt-6-luna`, judge `mistral-large-4-0`): retrieval
hit@1/5/10 and MRR 0.05/0.20/0.50/0.157, outcome accuracy 0.56, cost $0.03 for 20 answers plus $0.38 for
judging.

This app on 2026-12-14 (same models for answers; judge `claude-haiku-5.5`; hybrid search with query
translation; pseudonymization on):

| Questions | hit@1 | hit@5 | hit@10 | MRR | Outcome accuracy | Reference coverage | Citation rate |
|---|---|---|---|---|---|---|---|
| English | 0.65 | 1.00 | 1.00 | 0.817 | 0.75 | 0.69 | 0.95 |
| German | 0.70 | 1.00 | 1.00 | 0.814 | 0.60 | 0.72 | 1.00 |

Query translation and the BM25 half of hybrid search close jura_bot's cross-language gap (English questions
now retrieve as well as German ones). Both runs cost $0.33 together, including a re-run.

## Error handling

- Missing API key: shown in the session and Settings views, search and assessment disabled; the Settings
  view still opens.
- Knowledge base build fails (network, wrong key): an error message instead of a crash.
- Query translation fails: the search continues with the original question.
- Tool errors and unknown tools: returned to the model as text.
- Matching fails (network, provider): "Sorry, the search failed" with the reason; the case text stays editable.
- Any failure while answering: the session shows "Sorry, something went wrong" with the reason.
- Adding a case or law fails (site unreachable, bad file, too large): an error message; when several case
  files are added, the others still go in.
- An unreadable session file is skipped when the list is loaded.
- A question that fails during the answer evaluation becomes a row with score 0; the run continues.
- A damaged embedding cache file is ignored and rewritten.
- Usage tracking never breaks a request.

## Known limitations

- The colour themes tint the banner, the main buttons and the cards; other widgets keep the neutral accent,
  because Streamlit has no supported way to change the whole theme at runtime.
- Retrieval depends on query translation for English questions against the German statute; without it
  (the setting can be turned off) cross-language results drop.
- Outcome accuracy is moderate (0.75 English, 0.60 German): most misses are answers that cover the reference
  points but end with "undecidable" instead of a verdict. The judge itself can also misread an answer.
- Rule-based pseudonymization misses names in unusual positions (for example a name at the start of a
  sentence without a title) and may mask company names as persons. The original jura_bot uses NER models.
- Citations are requested by the prompt, not verified in code; the model could cite the wrong passage.
- The deadline calculator ignores public holidays and only covers event-based periods (§ 187 (1) BGB). The
  compensation tool gives a frame, not an amount; the court decides.
- Usage records and the pseudonymization mapping live in memory and are lost on restart. The embedding cache
  is on disk; on Render's free plan it is lost on restart too, so the first visit after a restart embeds about
  11,800 chunks again (1–2 minutes, about $0.02) and needs about 160 MB of memory at its peak.
- Similarity percentages are not calibrated: cosine values of `text-embedding-3-small` rarely exceed about 0.7
  even for close matches, and keyword percentages are relative to the best match of the same search.
- Sessions are stored unencrypted on the local disk, with the original text; on Render's free plan they (with
  their ratings) and added documents are lost on restart.
- The behaviour checks are few (nine) and graded by an LLM judge, backed only by simple word checks; a pass
  shows the rule held for these requests, not in general.
- Star ratings come from a single user, so they show that user's preferences, not a representative sample.
- The judge's grades are not verified by people unless the user rates the answers in the evaluation.
- The recht.nrw.de URLs in `scripts/fetch_laws.py` contain the version date and must be updated by hand when an
  NRW law is amended; the shipped laws are not refreshed automatically.
- *No RAG* answers have no sources to check; they rely on the model's training, which may be outdated.
- Adding a large law takes time and some embedding cost (the BGB has thousands of chunks).
- The parser for added case notes is heuristic: a note without the usual headings gets its first line as title
  and the last date in the text as date, which may be wrong.
- Single user: no login, shared state across browser tabs.

## Possible improvements

- Rerank fused results with a cross-encoder (multilingual) and tune chunk size with the evaluation.
- Better cross-language retrieval: translate each question fully into German before searching the statute, or
  add an English summary per § written by the app.
- Verify each quoted passage against the source in code (fuzzy matching), as jura_bot does.
- Raise outcome accuracy with clearer criteria for "undecidable" in the prompt and a few-shot example per
  outcome; add faithfulness metrics (RAGAs).
- NER-based pseudonymization (Presidio + spaCy) and an encrypted, persistent mapping.
- A persistent vector store (Chroma) and usage database; authentication (`st.login`) for deployments.
- Encrypted or per-user session storage, and persistent storage for added documents on the host.
- Calibrate the similarity scale (for example against the gold pages of the evaluation questions).
- Public holidays per German state in the deadline tool.
