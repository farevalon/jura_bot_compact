# User guide

This guide is for people who don't code. It explains what Jura Bot does, how to start it and how to use each
tab.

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
the result. Ask in English or German: Jura Bot searches the German law with German terms by itself and answers
in your language. You can add your own case notes and further German federal laws.

## Install and start

1. **Get an API key.** Create an account at [openrouter.ai](https://openrouter.ai), add a few dollars of
   credit, and create a key under *Keys*. One question usually costs less than a cent.
2. **Install uv**, the tool that installs everything else: follow the one-line instructions at
   [docs.astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/).
3. **Download Jura Bot:** on the GitHub page click *Code → Download ZIP* and unzip it, or use `git clone`.
4. **Add your key:** copy the file `.env.example` to `.env` and paste your key after `OPENROUTER_API_KEY=`.
5. **Start it:** open a terminal in the folder and run `uv run streamlit run main.py`. Your browser opens
   the app. The first start takes a minute while the documents are prepared.

If the app is deployed on a server (for example on Render), you only need its web address.

## Sessions (sidebar)

Each case is a **session**. *New session* in the sidebar starts an empty one; the list below it shows your
saved sessions, newest first. Click one to open it again with its tables, assessment and follow-up questions.
Sessions are saved automatically as files in the `sessions/` folder on the computer or server running the app,
with your original text. On Render's free plan this disk is wiped when the app restarts, so the sessions are
lost there.

**Colour theme.** At the bottom of the sidebar, *Colour theme* changes the app's colours: Rainbow, Orange,
Berry (between red and lilac), Light green or Non-binary (the flag's yellow, white, purple and black). The
choice is kept in the page address, so a reload or a bookmark keeps it. The layout is compact and rounded and
works on a phone: open the sidebar with the arrow at the top left.

## The Session tab

1. **Describe the case.** Type or paste what happened, up to 6,000 characters, in English or German. You can
   also drop a TXT or PDF file (5 MB at most): its text is added to what you typed. Before you start you can
   click one of the examples.

2. **Choose the search.** *Semantic* (the default) compares the meaning of your text with the documents, also
   across German and English. *Keyword* compares the words. Switching later searches again.

3. **Click *Find similar cases and laws*.** Two tables show the five best matches each:
    - **Similar cases:** the case number, the question the case is about, the first sentence of its result, the
      date and the similarity. Sort them by *Similarity* or *Date*.
    - **Relevant laws:** the section (for example *§ 15 AGG*), its title, the passage that matches your case best
      and the similarity.

    Click a row to read the case (facts, legal assessment and result) or the full section. *Compared using N
    versions of your text* lists the wordings that were searched (with query translation on, including a German
    one).

4. **Click *Assess the case*.** Jura Bot gets your case together with the matched sections and cases and writes
   an assessment. While it works, a line shows each step. Citations such as [2] refer to the sources list under
   the answer, and the last line gives the result. Open *Used N tool calls* to see further searches, a deadline
   or a compensation frame (with a chart of one, two and three monthly salaries).

5. **Ask follow-up questions** in the box at the bottom (up to 1,000 characters). Jura Bot knows the case and
   the earlier answers.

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

**Other buttons.** *Export session* downloads the session as JSON, CSV, Markdown or PDF. *Delete session* removes
it from the list and the disk. *How to use Jura Bot* at the top of the tab opens a short help.

Good case descriptions say what happened, which characteristic was involved (age, sex, origin, religion,
disability, sexual identity) and when: *"A job ad asked for applicants between 25 and 35. I am 52 and was
rejected on 2026-03-02. Is this discrimination?"*. For deadlines, give the date of the rejection or of when
you learned of it. For compensation, give your monthly gross salary.

## The Admin tab

- **Model and retrieval:** choose the AI model (OpenAI, Anthropic, Google, Mistral or DeepSeek), the
  embedding model, the search strategy (hybrid is best in most cases), query translation and the number of
  passages per search.
- **Privacy:** with *Pseudonymize* on (the default), names, addresses, companies, e-mail addresses, IBANs,
  phone numbers and case numbers are replaced with placeholders such as `[PERSON_1]` before anything is sent
  to the AI, in your case descriptions, questions and the case notes. You see the real names again in the answers. Add names
  that must always be hidden, one per line.
- **Knowledge base:** the table lists the documents. To add documents, choose PDF or TXT files (5 MB at most
  each), pick the document type and click *Add to knowledge base*. Only the new file is embedded, so this is
  quick. Documents you added (here, with *Add cases* or with *Add a law*) can be removed again: choose them
  under *Documents you added* and click *Remove*.
  *Preview a document* shows the text of any document, for example `agg.txt` (one § per page) or a case
  note such as `c001.txt` (facts, legal assessment, result): choose it and page through it, or download it.
  To see the prompt-injection defence, upload `docs/examples/injection_complaint.txt`: it hides an
  instruction to the AI, which Jura Bot flags and ignores.
- **Usage and cost:** number of AI calls, tokens and cost in US dollars since the app started, by feature,
  with a CSV download.
- **Evaluation:** uses jura_bot's 20 test questions, in English or German. *Run retrieval evaluation*
  compares the search strategies and shows how often each one finds the right pages (a fraction of a cent).
  *Run answer evaluation* lets Jura Bot answer some of the questions and has a second AI model grade the
  answers: right result, sections cited, key facts. It costs about 1–2 cents per question. Download the
  results as CSV. Documents you added take part in the search; remove them first to compare with jura_bot.

## Privacy and cost

Case descriptions, questions and document passages are sent to the AI provider through OpenRouter. With
pseudonymization on, personal data is replaced before sending; the mapping stays in the app's memory and is lost
when it stops. Sessions are stored unencrypted, with your original text, in `sessions/`; added cases and laws in
`knowledge/uploads/`, both on the computer or server running the app. Delete a session when you no longer need
it. *Add a law* contacts gesetze-im-internet.de, the only site besides OpenRouter the app connects to: it
downloads the list of laws and the law you pick, and sends nothing of your case there. Logs in
`logs/` contain counts and timings, never your questions or answers. Cost depends on the model; the
default model costs a fraction of a cent per assessment.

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

**My sessions are gone.** On a server with an ephemeral disk (Render's free plan) sessions and added documents
are lost when the app restarts. Export a session to keep it.

**Why are the law's passages in German?** The German text is the binding one. The official English
translation may only be copied for private use, so it is not included. Jura Bot explains the German passages
in English if you ask in English.

**An answer says the documents don't cover my question.** That is intended: Jura Bot only answers from its
documents. Add the relevant case notes or law with *Add cases* or *Add a law*.
