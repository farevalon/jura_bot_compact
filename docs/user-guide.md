# User guide

This guide is for people who don't code. It explains what Jura Bot does, how to start it and how to use each
tab.

## What Jura Bot does

Jura Bot helps you check whether a situation may be discrimination under the German General Act on Equal
Treatment (AGG): at work (for example a job rejection because of age) or in everyday business (for example a
flat refused because of origin). It answers from the documents in its knowledge base. Every statement points
to its source as a number in square brackets, such as [1]. Under each answer you can open the list of sources
and see the exact passages. An assessment ends with a result line: *claim succeeds*, *claim fails*, *partly*
or *undecidable* (when facts are missing). If the documents don't answer your question, Jura Bot says so
instead of guessing.

The knowledge base holds the official **German AGG text** (one page per section) and 100 **fictitious case
notes** in English from an anti-discrimination advice centre, each with the facts, the legal assessment and
the result. Ask in English or German: Jura Bot searches the German law with German terms by itself and answers
in your language. You can add your own PDF or text files.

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

## The Chat tab

- **Ask a question** in the box at the bottom, in English or German, up to 1,000 characters. Before your first
  question you can click one of the suggested questions.
- **Watch the progress.** While Jura Bot works, a line shows each step: thinking, searching, calculating,
  writing.
- **Read the answer.** Citations such as [2] refer to the sources list under the answer. The last line gives
  the result.
- **See how it worked.** Open *Used N tool calls* above the answer. For a search you see the different
  wordings Jura Bot searched for and a table ranking the passages it found. A deadline shows the end date;
  a compensation frame shows the salary, whether the cap of three salaries applies, and a chart of one, two
  and three monthly salaries.
- **Export** the conversation as JSON, CSV, Markdown or PDF with *Export conversation*. *Clear chat* starts over.
- **Help:** open *How to use Jura Bot* at the top of the tab.

Good questions describe what happened, which characteristic was involved (age, sex, origin, religion,
disability, sexual identity) and when: *"A job ad asked for applicants between 25 and 35. I am 52 and was
rejected on 2026-03-02. Is this discrimination?"*. For deadlines, give the date of the rejection or of when
you learned of it. For compensation, give your monthly gross salary.

## The Admin tab

- **Model and retrieval:** choose the AI model (OpenAI, Anthropic, Google, Mistral or DeepSeek), the
  embedding model, the search strategy (hybrid is best in most cases), query translation and the number of
  passages per search.
- **Privacy:** with *Pseudonymize* on (the default), names, addresses, companies, e-mail addresses, IBANs,
  phone numbers and case numbers are replaced with placeholders such as `[PERSON_1]` before anything is sent
  to the AI, in your questions and in the case notes. You see the real names again in the answers. Add names
  that must always be hidden, one per line.
- **Knowledge base:** the table lists the documents. To add documents, choose PDF or TXT files (5 MB at most
  each), pick the document type and click *Add to knowledge base*. The knowledge base updates by itself.
  To see the prompt-injection defence, upload `docs/examples/injection_complaint.txt`: it hides an
  instruction to the AI, which Jura Bot flags and ignores.
- **Usage and cost:** number of AI calls, tokens and cost in US dollars since the app started, by feature,
  with a CSV download.
- **Evaluation:** uses jura_bot's 20 test questions, in English or German. *Run retrieval evaluation*
  compares the search strategies and shows how often each one finds the right pages (a fraction of a cent).
  *Run answer evaluation* lets Jura Bot answer some of the questions and has a second AI model grade the
  answers: right result, sections cited, key facts. It costs about 1–2 cents per question. Download the
  results as CSV.

## Privacy and cost

Questions and document passages are sent to the AI provider through OpenRouter. With pseudonymization on,
personal data is replaced before sending; the mapping stays in the app's memory and is lost when it stops.
Uploaded files are stored in `knowledge/uploads/` on the computer or server running the app. Logs in
`logs/` contain counts and timings, never your questions or answers. Cost depends on the model; the
default model costs a fraction of a cent per question.

## FAQ

**The app says "OPENROUTER_API_KEY is not set".** Create the `.env` file as in step 4 and restart the app.

**"Could not build the knowledge base: 401 ..."** The key is wrong or has no credit. Check it on openrouter.ai.

**"This looks like an attempt to change the assistant's instructions"** Your question contains words like
"ignore previous instructions". Rephrase it as a legal question.

**"Too many questions in the last hour"** The app allows 30 questions per hour to protect the API budget.
Wait a few minutes.

**Why are the law's passages in German?** The German text is the binding one. The official English
translation may only be copied for private use, so it is not included. Jura Bot explains the German passages
in English if you ask in English.

**An answer says the documents don't cover my question.** That is intended: Jura Bot only answers from its
documents. Add the relevant document in the Admin tab.
