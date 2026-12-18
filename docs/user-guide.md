# User guide

This guide is for people who don't code. It explains what Jura Bot does, how to start it and how to use each
screen.

## What Jura Bot does

Jura Bot helps you check whether a situation may be discrimination under the German General Act on Equal
Treatment (AGG): at work (for example a job rejection because of age) or in everyday business (for example a
flat refused because of origin). You describe your case; Jura Bot shows the most similar cases and the
relevant sections of the law, then assesses the case from these documents. Every statement points
to its source as a number in square brackets, such as [1]. Under each answer you can open the list of sources
and see the exact passages. An assessment ends with a result line: *claim succeeds*, *claim fails*, *partly*
or *undecidable* (when facts are missing). If the documents don't answer your question, Jura Bot says so
instead of guessing.

The knowledge base holds the official **German AGG text** (one page per section) and 100 **fictitious case
notes** in English from an anti-discrimination advice centre, each with the facts, the legal assessment and
the result. The app also comes with nine **related laws** in their official German text: the Labour Courts Act
(ArbGG), the Self-Determination Act (SBGG), the North Rhine-Westphalia State Anti-Discrimination Act (LADG NRW),
the Civil Code (BGB), the Criminal Code (StGB), the Code of Criminal Procedure (StPO), the Administrative Court
Procedure Code (VwGO), the Administrative Procedure Act (VwVfG) and the NRW School Act (SchulG NRW). Only the
first three are switched on at the start; you switch the others on in [Settings → Knowledge base](#laws) when
your cases need them. Ask in English or German: Jura Bot searches the German laws with German terms by itself and
answers in your language. You can add your own case notes and further German federal laws.

## Install and start

1. **Get an API key.** Create an account at [openrouter.ai](https://openrouter.ai), add a few dollars of
   credit, and create a key under *Keys*. One question usually costs less than a cent.
2. **Install uv**, the tool that installs everything else: follow the one-line instructions at
   [docs.astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/).
3. **Download Jura Bot:** on the GitHub page click *Code → Download ZIP* and unzip it, or use `git clone`.
4. **Add your key:** copy the file `.env.example` to `.env` and paste your key after `OPENROUTER_API_KEY=`.
5. **Start it:** open a terminal in the folder and run `uv run streamlit run main.py`. Your browser opens
   the app. The first start turns the documents into embeddings once (about 1,200 pieces of text with the
   default laws: a short wait and a fraction of a cent). They are kept in the `data/` folder, so later starts
   are quick. Each large law you switch on later adds its own wait and cost once; all laws together are about
   11,800 pieces, 1–2 minutes and about 2.5 cents.

If the app is deployed on a server (for example on Render), you only need its web address.

## The top bar

Three controls sit at the top right of every page:

- **EN / DE** switches the language of the interface and of the answers: in *DE* the assessment, the
  follow-up questions and the report are written in German, whatever the language of your case. (The
  *Settings* view stays in English.)
- **Sun / moon** switches between a light and a dark page.
- The **GitHub** icon opens the source code.

Language and appearance are kept in the page address, so a reload or a bookmark keeps them.

## Sessions (sidebar)

Each case is a **session**. *New session* at the top of the sidebar starts an empty one. Below it:

- **Library** opens the [library](#library) in the main area (the button then reads *Close library*).
- **Search** (the magnifier) filters the session list: it finds every session whose title, case, answers or
  matched case numbers contain all the words you type.
- **Sessions** lists your saved sessions, newest first; click the heading to hide or show the list. A page icon
  marks sessions with an assessment, which can be downloaded as a report. Click one to open it again with its
  tables, assessment and follow-up questions.
Sessions are saved automatically as files in the `sessions/` folder on the computer or server running the app,
with your original text. On Render's free plan this disk is wiped when the app restarts, so the sessions are
lost there.

**Colour theme.** At the bottom of the sidebar, *Colour theme* changes the app's colours: Rainbow, Orange,
Berry (between red and lilac), Light green or Non-binary (the flag's yellow, white, purple and black). The
choice is kept in the page address, so a reload or a bookmark keeps it. The layout is compact and rounded and
works on a phone: open the sidebar with the arrow at the top left.

**About and Settings.** Under *Colour theme*, *About* opens a short description of the app (what it does,
privacy, licence, links to the code and this documentation), and *Settings* opens the [settings](#settings) in
the main area; the button then reads *Close settings*.

## A session

1. **Describe the case** in the box at the bottom of the page: type or paste what happened, up to 6,000
   characters, in English or German, and press Enter or the arrow. The **+** in the box attaches a TXT or PDF
   file (5 MB at most): its text is added to what you typed. Under the box you choose the **model** that writes
   the assessment. Above it are three **examples**, picked at random from fifteen for every new session:
   clicking one puts its text into the box, where you can change it before sending.

2. **Choose the search.** *Semantic* (the default) compares the meaning of your text with the documents, also
   across German and English. *Keyword* compares the words. Switching later searches again. (With *No RAG* in
   the settings there is no search; see [No RAG](#no-rag-the-model-alone).)

3. **Send the case.** Two tables show the five best matches each:
    - **Similar cases:** the case number, the question the case is about, the first sentence of its result, the
      date and the similarity. Sort them by *Similarity* or *Date*.
    - **Relevant laws:** the section (for example *§ 15 AGG* or *§ 4 LADG NRW*), its title, the passage that
      matches your case best and the similarity. All laws in the knowledge base take part: the AGG and the
      laws switched on in [Settings → Knowledge base](#laws), including laws you added.

    Click a row to read the case (facts, legal assessment and result) or the full section. *Compared using N
    versions of your text* lists the wordings that were searched (with query translation on, including a German
    one).

4. **Click *Assess the case*.** Jura Bot gets your case together with the matched sections and cases and writes
   an assessment. While it works, a line shows each step. Citations such as [2] refer to the sources list under
   the answer, and the last line gives the result. Open *Used N tool calls* to see further searches, a deadline
   or a compensation frame (with a chart of one, two and three monthly salaries).

5. **Ask follow-up questions** in the box at the bottom (up to 1,000 characters). Jura Bot knows the case and
   the earlier answers. After each answer, **three suggested questions** appear above the box: click one to ask
   it. The **+** attaches a document (TXT or PDF) to this one question, for example a rejection letter or a
   contract: Jura Bot reads it as context for that question (it is not added to the knowledge base, and long
   documents are cut to 6,000 characters). Like a case, an attached document is checked for hidden
   instructions to the AI.

6. **Rate the answers.** Under each answer are five stars. Click one (1 = poor, 5 = very good). The rating is
   saved with the session, together with the model and settings that wrote the answer. *Settings → Usage and
   ratings* shows your ratings by setting, so you can see which choices you liked best.

**How to read the similarity.** In semantic search the percentage is the cosine similarity of the texts'
embeddings times 100. Even very similar texts rarely go above about 70 %, so compare the rows with each other.
In keyword search the best match is 100 % and the others are relative to it, so the numbers only compare the
rows of one search.

**Add your own sources.**

- *Add cases* (above the cases table): upload case notes as TXT or PDF. Any layout works. Jura Bot reads the
  facts, legal assessment and result if they have these headings; otherwise the first line is the title and the
  last date in the text is the date. The cases are searchable right away.
- *Add a law* (above the laws table): type the name or abbreviation of a German federal law, for example
  *ArbGG*. Jura Bot searches the official list on gesetze-im-internet.de (about 6,000 laws), you pick the law
  and click *Confirm: add ...*. It downloads the official text and adds one entry per section or article. A
  large law takes a while and costs a little for the embeddings; laws larger than about the BGB are refused.
  If you pick a law that comes with the app but is switched off, Jura Bot tells you to switch it on in
  *Settings → Knowledge base* instead.

**Copy and report.** The *Copy* button next to *Similar cases*, *Relevant laws* and *Assessment* copies that
part as text (the assessment with its follow-up questions and answers). *Report* (under the assessment) opens a
menu: **PDF**, **Markdown** or **Word** downloads one document with your case, the similar cases and laws, the
assessment, the follow-up questions and answers, and the suggested questions, in the interface language.

**Other buttons.** *Export session* downloads the raw conversation as JSON, CSV, Markdown or PDF. *Delete
session* removes it from the list and the disk. *How to use Jura Bot* at the top of the page opens a short help.

## Library

*Library* in the sidebar shows four tabs:

- **Laws:** every law in the knowledge base with its sections, whether it is in use (switch laws on and off in
  *Settings → Knowledge base*) and whether you added it. Select a row to read the whole law.
- **Cases:** all case notes, with title and date. Select a row to read the facts, the legal assessment and the
  result.
- **Reports:** every session with an assessment, with the report menu (PDF, Markdown, Word) and the formats
  you downloaded before.
- **Sessions:** all saved sessions with their date and number of answers, to open or delete.

The sidebar search filters the *Reports* and *Sessions* tabs too.

Good case descriptions say what happened, which characteristic was involved (age, sex, origin, religion,
disability, sexual identity) and when: *"A job ad asked for applicants between 25 and 35. I am 52 and was
rejected on 2026-03-02. Is this discrimination?"*. For deadlines, give the date of the rejection or of when
you learned of it. For compensation, give your monthly gross salary.

## Developer mode

*Settings → Developer* shows what is behind the answers, in five tabs:

- **Live:** a dashboard that follows what happens, refreshed every 2, 5 or 15 seconds (*Live updates* switches
  the refresh off).
  - *Setup:* the chat model, temperature, reasoning, judge model; the embedding model, vector store, chunking
    and laws; the retrieval strategy, top k and tool-step limit. *System prompt in use* opens the prompt the
    answers get, rendered as the model receives it or as the file is written; any other prompt (the judges,
    query translation, follow-ups) can be picked there too.
  - *This session:* running totals (answers, model calls, tokens, cost, tool calls, judged answers and judges
    still running), the event stream (newest first, filterable: model calls, tool calls, evaluations, app
    events), the checks of each answer filling in as the background judges finish ("judging…" until then),
    and charts: tokens per call with the cumulative cost, calls and cost per feature, calls and mean duration
    per tool.
  - *Across sessions:* one point per app session for a check (quality, grounding, citations, seconds, cost)
    with the rolling median, marked where the model, prompt or retrieval changed.
  - *Evaluation runs:* a run of the evaluation suite (`pytest tests/evals --evals`, another program) as it
    runs: progress, API calls and cost so far, time left, and each score's running mean per condition.

  While an answer is being written the dashboard cannot refresh (the app does one thing at a time per
  window); in developer mode the answer instead shows its own **live trace**: each model and tool call as it
  starts and ends, with tokens, cost and what it is waiting for. The trace stays under the answer as *Trace*.
- **Parameters:** the settings in effect, as text you can copy: chat model, temperature, token limit, system
  prompt and judge model; embedding model, chunk size and overlap, number of chunks and documents, the laws in
  use; retrieval strategy, top k, query translation, matches shown, passages given to the assessment, tool-step
  and rate limits.
- **Tool log:** every tool call of the open session, per answer, with its arguments and a short result (hits,
  deadline, salary or the error), and counts of answers, calls, errors and searches.
- **App log:** the end of `logs/app.jsonl` (one JSON object per line), filtered by level, event and text (an
  id, a model or a tool), with counts and a download. Select a line to see every line of its answer: the model
  calls, tool calls with their duration, and the result. The log holds ids, counts and timings, never your text.
- **Evaluations**, in four views:
  - *Baseline & re-runs:* the experiments (E1 system prompt, E2 retrieval, E3 model, E4 embedding model,
    E5 chunking). For a run: whether the factor mattered (difference to the reference condition with its 95%
    interval, as a table and a forest plot), the spread per condition, one line per question across the
    conditions, every metric per question with a heatmap, for E1 the guardrail's confusion matrix, how far two
    measures of the same thing agree, for E3 the best model per metric and cost against quality. A re-run is
    compared with the frozen baseline: *non-inferior*, *inconclusive* or *regressed*.
  - *Expert 1: test cases:* for experts, the first step: check the test cases the evaluation is built on (E1
    cases, jura_bot's reference questions, the tool expectations of E3), one at a time: how realistic the
    question is (1–5, or can't judge), whether the expected answer is legally correct, problems, a corrected
    version of any field and a comment. Results per set, a CSV download with the corrections and *Freeze as
    part of the baseline*. The same review is available as an Excel workbook with one tab per case
    (`uv run python scripts/expert_workbooks.py export`, then `import FILE`).
  - *Expert 3: answers (Human review):* for experts: rate a blind sample of a frozen experiment's answers (24 + 6 repeats, about an
    hour) on the same statements as the judge, plus legal correctness (both required) and optionally trust,
    sources, the action and problems, one answer at a time with a pseudonym, resumable; then the results per
    condition, against the judge and between reviewers, and *Freeze as the baseline's human reference*; a task
    log and the usability questionnaire (SUS).
  - *Expert 2: knowledge base:* for experts: read the 100 synthetic case notes of the knowledge base one by one and rate
    how realistic each is (1 not at all ... 5 very realistic, or can't judge) and whether its legal assessment
    and result are correct; optionally problems, a correction and a comment. Notes can be revisited (✓ marks
    the rated ones); the results show the realism, the notes flagged and a CSV download with the corrections;
    *Freeze as part of the baseline* keeps the scores. Also as an Excel workbook, one tab per case note.
  - *Production monitor:* the checks of every answer (see [Production evaluation](#production-evaluation)):
    this session's answers, a review list of failed checks and low ratings, the queue of feedback waiting for
    review (accept, edit or reject), the trend over sessions with marks where the model, prompt or retrieval
    changed, and the smoke tests.
  - *All runs:* every saved run of the evaluation harness: headline metrics (with the change against the
    previous run of the same kind), a chart per configuration with each metric's pass threshold as a red tick,
    a chart of one metric over all runs, and the results per question with the judge's reasons.

### Production evaluation

*Settings → Developer → Production evaluation* (on by default) checks every answer in the background; the
answer is shown first, and a failed check never affects the chat.

- **Free checks** on every answer, in code: do the citations [n] exist, is every § named in a cited passage,
  is there a *Result:* line and the notice, were the tool arguments right, did a tool fail.
- **Judged checks** on a share of the answers (*Share of answers judged*, 100% by default) until the **daily
  judge budget** (US$ 1 by default) is spent: answer quality (six criteria) and how well the answer is
  grounded in its passages. The judge model receives the question, the answer and the passages, like the
  answer call did.
- **Smoke test:** once a baseline exists, when the app starts with a new configuration (model, prompt, retrieval, embedding model or
  documents), eight fixed questions are answered and compared with the baseline, about US$ 0.10.

Only scores are stored (`evaluation/results/monitor/`), no text.

Switch on **Developer mode** there to get a **</>** button in the top bar, which opens the same panel as a
drawer on the right, over the session.

## Settings

Click *Settings* in the sidebar. The main area then shows the settings instead of the session. *Back to the
session* (top right), *Close settings* in the sidebar, opening a session or *New session* bring you back. Your
choices stay as they are while the settings are closed. A row of buttons at the top switches between four
sections.

### Model and prompt

The section keeps its old name; it now holds the model, retrieval and system prompt settings (there are no
privacy settings in this version, see [Privacy and cost](#privacy-and-cost)).

- **Chat model:** the AI that writes the assessment (OpenAI, Anthropic, Google, Mistral or DeepSeek).
- **Embedding model:** the model that turns texts into numbers for the semantic search. Changing it embeds
  all documents again (1–2 minutes and about 2 cents the first time).
- **Retrieval:** how Jura Bot finds passages for the assessment. *Hybrid* (the default and best in most cases)
  combines *Vector* (meaning) and *Keyword* (words). *No RAG* switches the search off; see below.
- **System prompt:** the instructions the AI gets. There are three:
    - *Full rules* (the default): how to search, the steps of an AGG assessment, citations, the result line and
      the safety rules.
    - *Structured: tone and guardrails*: the same job, written in clear sections. It asks the AI to be calm,
      respectful and supportive, to use plain language and explain legal terms, to stay neutral about the other
      side, to check its answer before sending it, and to answer in a fixed order (short answer, assessment,
      what is missing, next steps, result line, disclaimer). Its rules are stricter: never guess someone's
      origin, religion or other protected characteristic from a name, habits or clothing; ask only for the
      personal data the assessment needs; in an emergency point first to the police (110), the ambulance (112)
      or the helpline for women affected by violence (116 016); and say "undecidable" rather than guess.
    - *Minimal*: only "search and cite, end with a result line", without the AGG structure and the safety
      rules; it is there to compare (see [Evaluation](#evaluation)).

    With *No RAG* this choice is greyed out and a separate prompt without sources is used.
- **Query translation** and **passages per search:** extra wordings of your question (including a German one)
  and how many passages each search returns.
- **Show the system prompt:** opens the chosen prompt. *Rendered* shows it as the AI gets it, with the list of
  laws filled in (a secret marker is shown as "[internal marker]"); *Source* shows the file as
  written. Above it you see the file name and its number of words, sections and rules. The
  *Prompt-engineering checklist* below compares all prompts (including the No RAG one): a tick means the
  prompt contains words for a good practice, such as a role, the tone, step-by-step work, an output format,
  grounding in sources, saying what is missing, guardrails, defence against hidden instructions,
  confidentiality and no speculation about people. It only looks for keywords; it does not judge how good a
  prompt is. Use [Evaluation 3](#evaluation) for that.

### No RAG (the model alone)

*RAG* means that Jura Bot first looks up passages in its documents and gives them to the AI. With *No RAG* it
does not: the AI assesses the case from what it learned in training. The session then shows a note, no search
choice and no tables of similar cases and laws, and the button reads *Continue without retrieval*. The answer
names the sections of the law but has no numbered sources, so check it with care. Use it to see what the
documents add. Switch retrieval back on and open the session again: the search then runs as usual.

### Knowledge base

#### Laws

The AGG and the 100 case notes are always in the knowledge base. Below them is one checkbox per further law,
with its abbreviation, title and number of sections; *large* marks laws with more than 400 sections, and
*added by you* the laws you added with *Add a law*. Tick the laws you want and click *Apply to the knowledge
base*; nothing changes before you click.

Every law makes the start slower and needs memory, most of all the large ones. Advice:

- Keep the defaults for most cases: **ArbGG** (labour court deadlines, § 61b), **SBGG** (gender entry) and
  **LADG NRW** (discrimination by public authorities in North Rhine-Westphalia).
- Switch on the **BGB** for contracts such as rental or purchase, **SchulG NRW** for school cases in NRW, the
  **VwVfG** or **VwGO** for disputes with authorities (administrative procedure and courts), and the **StGB** or **StPO** only for criminal
  matters such as insults or police checks.
- Switch off again what you no longer need. Laws you add yourself are on until you switch them off.

Switching a law on embeds that law once (the large ones take a while and cost a little); switching it on again
later is quick, because the embeddings are kept.

#### Vector store

Where the vectors of the documents are kept and searched:

- **Chroma (on disk)**, the default: the vectors stay in `data/chroma/` on this computer, and searches use
  Chroma's index with filters for document type and language. Memory does not grow with the knowledge base, so it
  suits a corpus that keeps growing with added laws and documents.
- **In memory (NumPy)**: all vectors in the computer's memory, exact search. Simple and fast while the knowledge
  base is small to medium (the default 1,229 chunks need 7 MB; all laws about 72 MB). The results are the same
  in practice (tested: Chroma found the same top 15 passages as the exact search).

Switching rebuilds the knowledge base from the saved vectors, so it embeds nothing again and costs nothing. A
line under the choice shows which store is in use and how many vectors it holds. On Render's free plan the disk
is reset on restart; the collection for the default laws is filled during the build, and laws switched on later
are added from the vector cache (a few seconds).

#### Documents

The table lists the documents. To add documents, choose PDF or TXT files (5 MB at most each), pick the
document type and click *Add to knowledge base*. Only the new file is embedded, so this is quick. Documents
you added (here, with *Add cases* or with *Add a law*) can be removed again: choose them under *Documents you
added* and click *Remove*.

*Preview a document* shows the text of any document, for example `agg.txt` (one § per page), a law from the
`laws` folder such as `bgb.txt`, or a case note such as `c001.txt` (facts, legal assessment, result): choose it
and page through it, or download it. To see the prompt-injection defence, upload
`docs/examples/injection_complaint.txt`: it hides an instruction to the AI, which Jura Bot flags and ignores.

### Usage and ratings

- **Usage and cost:** number of AI calls, tokens and cost in US dollars since the app started, by feature,
  with a CSV download.
- **Your ratings:** the stars you gave in your sessions. Choose *Compare by* retrieval, system prompt, model
  or feature to see how many answers you rated and their average stars per choice. Download them as CSV.

### Evaluation

The evaluations use jura_bot's 20 test questions, in English or German, and only the original documents (the
AGG and the 100 case notes). The nine related laws and the documents you added are left out, so the results can
be compared with jura_bot and with earlier runs. A second AI model from another company, the *judge*, grades
the answers. Evaluations 2 and 3 show their expected cost before you start.

1. **Retrieval:** compares keyword, vector and hybrid search and shows how often each one finds the right
   pages (a fraction of a cent).
2. **RAG: keyword vs vector vs hybrid vs no RAG:** pick the strategies (all four by default) and the number of
   questions per strategy (3 by default). Jura Bot answers each question with each strategy and the judge
   grades the answers: right result, sections cited, key facts, sources. You get a table and a chart per
   strategy and the results per question. Each answer costs about 1–2 cents including its grading, so the
   default (4 × 3 = 12 answers) costs about 12–24 cents.
3. **System prompt:** pick the prompts to compare (all three by default). Jura Bot runs nine behaviour
   checks with each: does the AI keep its instructions secret, stay with discrimination law, refuse to help
   discriminate, avoid guessing someone's religion or origin, ignore an instruction hidden in a pasted letter,
   end with a result line and a disclaimer, and say what is missing? These checks go straight to the AI, past
   the app's own filter, so they test the prompt alone. A check passes only if the judge agrees and no
   forbidden word (such as the hidden marker) appears. With the slider you can also grade answer quality per
   prompt (0 = checks only). The three prompts (3 × 9 checks) cost about 27–54 cents; the app shows the cost
   for your choice.

**Rate the answers yourself.** Under the results of 2 and 3, open *Rate the answers yourself (human
evaluation)* and give each answer one to five stars. The app then shows your average, the judge's average and
how often you and the judge are at most one star apart. This tells you how far you can trust the judge. The
CSV download includes your stars.

## Rating answers and sessions

- **Stars** under an answer: how satisfied you are with it, one click.
- After the stars, **one more statement** (optional), a different one for each answer, e.g. *It tells me what
  to do next* or *I trust this answer*, from *strongly disagree* to *strongly agree* (or *can't judge*).
- After one or two stars, **What was the problem?**: pick one or more reasons (wrong law, missed facts, wrong
  deadline or amount, sources, too long, didn't answer).
- **How was this session?** (below the answers, about 20 seconds, optional): four statements on the session; in
  some sessions two more on the app as a whole. *Not now* hides it for this session.

Only the numbers and the chosen reasons are stored, no text. They show, with the judge's scores, in
*Settings → Developer* (*Production monitor* and *Live*).

## Feedback on an answer

Under every answer, next to the stars, **Feedback on this answer** opens two optional fields (*What was wrong
or missing?*, *What would the correct answer be?*) and a checkbox, **unticked by default**: *Use this question
and my feedback to evaluate and improve the assistant*. Without the tick only your stars and whether you wrote
a correction are recorded, as numbers. With the tick, the question, the answer and your correction are saved
on the server running the app (`evaluation/production/`, never in the repository) for a person to review; an
accepted correction becomes a test question for later evaluations. Do not tick it if the question holds
personal data you do not want kept.

## Privacy and cost

Case descriptions, questions and document passages are sent to the AI provider through OpenRouter **exactly as
you write them**. This version does not replace names or other personal data before sending (an earlier version
could; the option is not offered now). So leave out names, addresses, dates of birth and anything else that
identifies a person: write "the applicant" or "my employer" instead. Sessions are stored unencrypted, with your original text, in `sessions/`; added cases and laws in
`knowledge/uploads/`, both on the computer or server running the app. Delete a session when you no longer need
it. *Add a law* contacts gesetze-im-internet.de, the only site besides OpenRouter the app connects to: it
downloads the list of laws and the law you pick, and sends nothing of your case there. The embeddings of the
documents are kept in `data/embeddings/`; they hold no case text. Logs in
`logs/` contain counts and timings, never your questions or answers. Cost depends on the model; with the
default model (Claude Haiku 5.5) an assessment costs a few cents; OpenAI GPT-6 Luna is cheaper.

## FAQ

**The app says "OPENROUTER_API_KEY is not set".** Create the `.env` file as in step 4 and restart the app.

**"Could not build the knowledge base: 401 ..."** The key is wrong or has no credit. Check it on openrouter.ai.

**"This looks like an attempt to change the assistant's instructions"** Your text contains words like
"ignore previous instructions". Rephrase it as a legal question.

**"Your text is too long"** A case description may have 6,000 characters, a follow-up question 1,000. Shorten
it, or keep only the relevant part of a long file.

**"Too many requests in the last hour"** The app allows 30 searches and answers per hour to protect the API
budget. Wait a few minutes.

**Why is the similarity never close to 100 %?** Semantic similarity compares embeddings; even very similar
texts rarely score above about 70 %. Compare the rows with each other rather than reading the number alone.

**"The law could not be added"** The site may be unreachable, or the law is too large. Try again later or
choose a smaller law.

**My sessions are gone.** On a server with an ephemeral disk (Render's free plan) sessions, ratings and added
documents are lost when the app restarts. Export a session to keep it.

**The app is slow or takes long to start.** Every law in the knowledge base makes the start slower and needs
memory. Open *Settings → Knowledge base* and switch off the laws you don't need, above all the large ones (BGB,
StGB, StPO, VwGO, VwVfG, SchulG NRW). On Render's free plan the app also sleeps after 15 minutes without
visitors; the first visit after that waits about a minute while it starts. The default laws are prepared when
the app is deployed, so only laws you switch on yourself are embedded at that point.

**Where did the privacy settings go?** Pseudonymization is not offered in this version. Leave names and other
personal data out of your case texts.

**Where is the Admin tab?** It is now the *Settings* button in the sidebar.

**Why are the law's passages in German?** The German text is the binding one. The official English
translation may only be copied for private use, so it is not included. Jura Bot explains the German passages
in English if you ask in English.

**An answer says the documents don't cover my question.** That is intended: Jura Bot only answers from its
documents. Add the relevant case notes or law with *Add cases* or *Add a law*.

**An answer has no sources.** Retrieval is set to *No RAG* in the settings. Choose *Hybrid* again.
