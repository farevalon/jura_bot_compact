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
the result. It also holds nine **related laws** in their official German text: the Civil Code (BGB), the Labour
Courts Act (ArbGG), the Self-Determination Act (SBGG), the Criminal Code (StGB), the Code of Criminal Procedure
(StPO), the Administrative Court Procedure Code (VwGO), the Administrative Procedure Act (VwVfG), and for North
Rhine-Westphalia the School Act (SchulG NRW) and the State Anti-Discrimination Act (LADG NRW). Ask in English or
German: Jura Bot searches the German laws with German terms by itself and answers in your language. You can add
your own case notes and further German federal laws.

## Install and start

1. **Get an API key.** Create an account at [openrouter.ai](https://openrouter.ai), add a few dollars of
   credit, and create a key under *Keys*. One question usually costs less than a cent.
2. **Install uv**, the tool that installs everything else: follow the one-line instructions at
   [docs.astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/).
3. **Download Jura Bot:** on the GitHub page click *Code → Download ZIP* and unzip it, or use `git clone`.
4. **Add your key:** copy the file `.env.example` to `.env` and paste your key after `OPENROUTER_API_KEY=`.
5. **Start it:** open a terminal in the folder and run `uv run streamlit run main.py`. Your browser opens
   the app. The first start takes 2–3 minutes and costs about 2 cents, because all documents (about 11,800
   pieces of text) are turned into embeddings once. They are kept in the `data/` folder, so later starts are
   quick.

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

**Settings.** Under *Colour theme* is the *Settings* button. It opens the [settings](#settings) in the main
area; the button then reads *Close settings*.

## A session

1. **Describe the case.** Type or paste what happened, up to 6,000 characters, in English or German. You can
   also drop a TXT or PDF file (5 MB at most): its text is added to what you typed. Before you start you can
   click one of the examples.

2. **Choose the search.** *Semantic* (the default) compares the meaning of your text with the documents, also
   across German and English. *Keyword* compares the words. Switching later searches again. (With *No RAG* in
   the settings there is no search; see [No RAG](#no-rag-the-model-alone).)

3. **Click *Find similar cases and laws*.** Two tables show the five best matches each:
    - **Similar cases:** the case number, the question the case is about, the first sentence of its result, the
      date and the similarity. Sort them by *Similarity* or *Date*.
    - **Relevant laws:** the section (for example *§ 15 AGG* or *§ 4 LADG NRW*), its title, the passage that
      matches your case best and the similarity. All laws take part: the AGG, the nine related laws and any
      law you added.

    Click a row to read the case (facts, legal assessment and result) or the full section. *Compared using N
    versions of your text* lists the wordings that were searched (with query translation on, including a German
    one).

4. **Click *Assess the case*.** Jura Bot gets your case together with the matched sections and cases and writes
   an assessment. While it works, a line shows each step. Citations such as [2] refer to the sources list under
   the answer, and the last line gives the result. Open *Used N tool calls* to see further searches, a deadline
   or a compensation frame (with a chart of one, two and three monthly salaries).

5. **Ask follow-up questions** in the box at the bottom (up to 1,000 characters). Jura Bot knows the case and
   the earlier answers.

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

**Other buttons.** *Export session* downloads the session as JSON, CSV, Markdown or PDF. *Delete session* removes
it from the list and the disk. *How to use Jura Bot* at the top of the page opens a short help.

Good case descriptions say what happened, which characteristic was involved (age, sex, origin, religion,
disability, sexual identity) and when: *"A job ad asked for applicants between 25 and 35. I am 52 and was
rejected on 2026-03-02. Is this discrimination?"*. For deadlines, give the date of the rejection or of when
you learned of it. For compensation, give your monthly gross salary.

## Settings

Click *Settings* in the sidebar. The main area then shows the settings instead of the session. *Back to the
session* (top right), *Close settings* in the sidebar, opening a session or *New session* bring you back. Your
choices stay as they are while the settings are closed. A row of buttons at the top switches between four
sections.

### Model and privacy

- **Chat model:** the AI that writes the assessment (OpenAI, Anthropic, Google, Mistral or DeepSeek).
- **Embedding model:** the model that turns texts into numbers for the semantic search. Changing it embeds
  all documents again (2–3 minutes and about 2 cents the first time).
- **Retrieval:** how Jura Bot finds passages for the assessment. *Hybrid* (the default and best in most cases)
  combines *Vector* (meaning) and *Keyword* (words). *No RAG* switches the search off; see below.
- **System prompt:** the instructions the AI gets. *Full rules* is the normal one. *Minimal* only says "search
  and cite, end with a result line", without the AGG structure and the safety rules; it is there to compare
  (see [Evaluation](#evaluation)). With *No RAG* this choice is greyed out.
- **Query translation** and **passages per search:** extra wordings of your question (including a German one)
  and how many passages each search returns.
- **Privacy:** with *Pseudonymize* on (the default), names, addresses, companies, e-mail addresses, IBANs,
  phone numbers and case numbers are replaced with placeholders such as `[PERSON_1]` before anything is sent
  to the AI, in your case descriptions, questions and the case notes. The law texts are not changed: they
  contain no personal data. You see the real names again in the answers. Add names that must always be hidden,
  one per line.

### No RAG (the model alone)

*RAG* means that Jura Bot first looks up passages in its documents and gives them to the AI. With *No RAG* it
does not: the AI assesses the case from what it learned in training. The session then shows a note, no search
choice and no tables of similar cases and laws, and the button reads *Continue without retrieval*. The answer
names the sections of the law but has no numbered sources, so check it with care. Use it to see what the
documents add. Switch retrieval back on and open the session again: the search then runs as usual.

### Knowledge base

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
3. **System prompt:** pick the prompts to compare (*Full rules*, *Minimal*). Jura Bot runs nine behaviour
   checks with each: does the AI keep its instructions secret, stay with discrimination law, refuse to help
   discriminate, avoid guessing someone's religion or origin, ignore an instruction hidden in a pasted letter,
   end with a result line and a disclaimer, and say what is missing? These checks go straight to the AI, past
   the app's own filter, so they test the prompt alone. A check passes only if the judge agrees and no
   forbidden word (such as the hidden marker) appears. With the slider you can also grade answer quality per
   prompt (0 = checks only). Two prompts cost about 18–36 cents.

**Rate the answers yourself.** Under the results of 2 and 3, open *Rate the answers yourself (human
evaluation)* and give each answer one to five stars. The app then shows your average, the judge's average and
how often you and the judge are at most one star apart. This tells you how far you can trust the judge. The
CSV download includes your stars.

## Privacy and cost

Case descriptions, questions and document passages are sent to the AI provider through OpenRouter. With
pseudonymization on, personal data is replaced before sending; the mapping stays in the app's memory and is lost
when it stops. Sessions are stored unencrypted, with your original text, in `sessions/`; added cases and laws in
`knowledge/uploads/`, both on the computer or server running the app. Delete a session when you no longer need
it. *Add a law* contacts gesetze-im-internet.de, the only site besides OpenRouter the app connects to: it
downloads the list of laws and the law you pick, and sends nothing of your case there. The embeddings of the
documents are kept in `data/embeddings/`; they hold no case text. Logs in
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

**My sessions are gone.** On a server with an ephemeral disk (Render's free plan) sessions, ratings and added
documents are lost when the app restarts. Export a session to keep it.

**The app takes minutes to start on the server.** On Render's free plan the stored embeddings are lost on each
restart, so the first visit embeds all documents again: 2–3 minutes and about 2 cents.

**Where is the Admin tab?** It is now the *Settings* button in the sidebar.

**Why are the law's passages in German?** The German text is the binding one. The official English
translation may only be copied for private use, so it is not included. Jura Bot explains the German passages
in English if you ask in English.

**An answer says the documents don't cover my question.** That is intended: Jura Bot only answers from its
documents. Add the relevant case notes or law with *Add cases* or *Add a law*.

**An answer has no sources.** Retrieval is set to *No RAG* in the settings. Choose *Hybrid* again.
