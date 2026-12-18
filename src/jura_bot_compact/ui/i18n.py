"""Interface texts in English and German; the language switch at the top of the app picks one.

`t(key, language, **values)` returns the text for a key, filled with `values` (`str.format`). Both languages
must have the same keys and placeholders (tested), so a missing translation fails the tests, not the app.
The Settings view is a developer tool and stays in English.
"""

from __future__ import annotations

LANGUAGES = {"en": "English", "de": "Deutsch"}
DEFAULT_LANGUAGE = "en"
ANSWER_LANGUAGES = {"en": "English", "de": "German"}  # the name given to the model

HELP_EN = """
**What it does.** Describe a discrimination case: type or paste it, and attach a TXT or PDF file with **+** if you
like. Jura Bot compares it with the case notes and the laws in its knowledge base (the German General Act on Equal
Treatment, AGG, the related laws chosen in Settings, such as the ArbGG, SBGG and the NRW anti-discrimination act
LADG NRW, and 100 fictitious case notes of an anti-discrimination advice centre) and lists the most similar ones
with their similarity. Then the language model assesses your case from these sources, cites them as [1], [2], ...
and suggests three follow-up questions. Rate each answer with the stars below it.

**Search.** *Semantic* compares meaning with embeddings (works across German and English); *keyword* compares
words (BM25), and its percentages are relative to the best match. Click a row to read the case or section.

**Results.** Copy each part with its copy button, or download everything as a report (PDF, Markdown or Word).
The **Library** (sidebar) lists the laws, the case notes, your reports and your sessions.

**More sources.** *Add cases* adds your own case notes; *Add a law* adds a German federal law by name. Both are
embedded and searchable right away. **Settings** (sidebar) holds the retrieval strategy (or *No RAG*), the system
prompt, the knowledge base, usage and the evaluations.

**Tips.** Say what happened, which characteristic (age, sex, origin, religion, disability, sexual identity), when
you were rejected or learned of it, and your salary for compensation questions. Answers are AI-generated research
support, not legal advice; the Federal Anti-Discrimination Agency offers free counselling.
"""

HELP_DE = """
**Was es tut.** Beschreiben Sie einen Diskriminierungsfall: tippen oder fügen Sie ihn ein und hängen Sie bei
Bedarf mit **+** eine TXT- oder PDF-Datei an. Jura Bot vergleicht ihn mit den Fallnotizen und Gesetzen seiner
Wissensbasis (dem Allgemeinen Gleichbehandlungsgesetz, AGG, den in den Einstellungen gewählten Gesetzen wie ArbGG,
SBGG und dem Landesantidiskriminierungsgesetz LADG NRW sowie 100 fiktiven Fallnotizen einer
Antidiskriminierungsberatung) und zeigt die ähnlichsten mit ihrer Ähnlichkeit. Dann bewertet das Sprachmodell
Ihren Fall anhand dieser Quellen, zitiert sie als [1], [2], ... und schlägt drei Anschlussfragen vor. Bewerten
Sie jede Antwort mit den Sternen darunter.

**Suche.** *Semantisch* vergleicht Bedeutungen mit Embeddings (auch zwischen Deutsch und Englisch); *Stichwort*
vergleicht Wörter (BM25), die Prozente beziehen sich auf den besten Treffer. Klicken Sie auf eine Zeile, um den
Fall oder Paragrafen zu lesen.

**Ergebnisse.** Kopieren Sie jeden Teil mit seiner Kopieren-Schaltfläche oder laden Sie alles als Bericht
herunter (PDF, Markdown oder Word). Die **Bibliothek** (Seitenleiste) zeigt die Gesetze, die Fallnotizen, Ihre
Berichte und Ihre Sitzungen.

**Mehr Quellen.** *Fälle hinzufügen* fügt eigene Fallnotizen hinzu; *Gesetz hinzufügen* lädt ein Bundesgesetz
nach Namen. Beides ist sofort durchsuchbar. Die **Einstellungen** (Seitenleiste, auf Englisch) enthalten die
Suchstrategie (oder *No RAG*), den System-Prompt, die Wissensbasis, die Kosten und die Evaluationen.

**Tipps.** Schreiben Sie, was passiert ist, welches Merkmal betroffen war (Alter, Geschlecht, Herkunft, Religion,
Behinderung, sexuelle Identität), wann Sie abgelehnt wurden oder davon erfahren haben und bei Fragen zur
Entschädigung Ihr Gehalt. Die Antworten sind KI-generierte Recherchehilfe, keine Rechtsberatung; die
Antidiskriminierungsstelle des Bundes berät kostenlos.
"""

ABOUT_EN = """
**Jura Bot Compact** is a research assistant for German anti-discrimination law (AGG), built as a course project
and the compact version of [jura_bot](https://github.com/farevalon/jura_bot).

- **How it works:** retrieval-augmented generation (semantic and keyword search with query translation and
  Reciprocal Rank Fusion) over the AGG, related laws and 100 fictitious case notes, and a language model with
  four tools (document search, deadline and compensation calculators, document list), through OpenRouter.
- **Privacy:** sessions and uploads are stored on this computer (`sessions/`, `knowledge/uploads/`); case texts
  are sent to the language model provider.
- **Not legal advice:** answers are AI-generated and can be wrong. The Federal Anti-Discrimination Agency
  (Antidiskriminierungsstelle des Bundes) offers free counselling.
- **Licence:** code MIT; case notes EUPL-1.2 (from jura_bot); laws are official works (§ 5 UrhG).
"""

ABOUT_DE = """
**Jura Bot Compact** ist ein Recherche-Assistent zum deutschen Antidiskriminierungsrecht (AGG), entstanden als
Kursprojekt und kompakte Version von [jura_bot](https://github.com/farevalon/jura_bot).

- **Funktionsweise:** Retrieval-Augmented Generation (semantische und Stichwortsuche mit Query-Übersetzung und
  Reciprocal Rank Fusion) über das AGG, weitere Gesetze und 100 fiktive Fallnotizen sowie ein Sprachmodell mit
  vier Werkzeugen (Dokumentsuche, Fristen- und Entschädigungsrechner, Dokumentliste) über OpenRouter.
- **Datenschutz:** Sitzungen und Uploads werden auf diesem Rechner gespeichert (`sessions/`,
  `knowledge/uploads/`); Falltexte werden an den Anbieter des Sprachmodells gesendet.
- **Keine Rechtsberatung:** Die Antworten sind KI-generiert und können falsch sein. Die Antidiskriminierungsstelle
  des Bundes berät kostenlos.
- **Lizenz:** Code MIT; Fallnotizen EUPL-1.2 (aus jura_bot); Gesetze sind amtliche Werke (§ 5 UrhG).
"""

TEXTS: dict[str, dict[str, str]] = {
    "en": {
        # sidebar
        "new_session": "New session",
        "library": "Library",
        "close_library": "Close library",
        "search": "Search sessions and reports",
        "search_placeholder": "Search",
        "sessions": "Sessions",
        "no_match": "No session matches “{query}”.",
        "has_report": "report",
        "sessions_saved": "Sessions are saved on this computer in the `sessions/` folder, with the original text.",
        "colour_theme": "Colour theme",
        "about": "About",
        "settings": "Settings",
        "close_settings": "Close settings",
        # top bar
        "language": "Language",
        "appearance": "Appearance",
        "light": "Light",
        "dark": "Dark",
        "github": "Source code on GitHub",
        # banner and help
        "subtitle": "Anti-discrimination law assistant (AGG). Assessments are AI-generated and not legal advice.",
        "how_to": "How to use Jura Bot",
        "help": HELP_EN,
        "about_title": "About Jura Bot Compact",
        "about_body": ABOUT_EN,
        "docs": "Documentation",
        # errors and limits
        "no_key": "OPENROUTER_API_KEY is not set. Add it to `.env` (or the host's environment).",
        "kb_error": "Could not build the knowledge base: {error}",
        "rate_limited": "Too many requests in the last hour. Please wait a little.",
        "search_failed": "Sorry, the search failed: {error}",
        "answer_failed": "Sorry, something went wrong: {error}",
        "upload_failed": "{name}: could not be read ({error}).",
        # search mode
        "search_mode": "Search",
        "semantic": "Semantic",
        "keyword": "Keyword",
        "search_help": "Semantic compares meaning with embeddings; keyword compares words (BM25).",
        "no_rag": "Retrieval is off (*No RAG* in Settings): the model assesses the case from its own knowledge, "
        "without similar cases, laws or citations.",
        # start screen
        "examples": "Examples",
        "case_placeholder": "Describe the case: what happened, when, which characteristic? (+ attaches a file)",
        "model": "Model",
        "matching": "Comparing your case with the cases and laws...",
        "searching_again": "Searching again...",
        # the case
        "full_text": "Full text",
        "from_file": "From {name}",
        "attached": "Attached: {name}",
        # similar cases
        "similar_cases": "Similar cases",
        "sort_by": "Sort by",
        "by_similarity": "Similarity",
        "by_date": "Date",
        "add_cases": "Add cases",
        "no_cases": "No case notes in the knowledge base.",
        "no_date": "no date",
        "added_by_you": "added by you",
        "jura_bot_note": "jura_bot case note",
        "facts": "Facts",
        "legal_assessment": "Legal assessment",
        "result": "Result",
        # laws
        "relevant_laws": "Relevant laws",
        "add_law": "Add a law",
        "keyword_relative": "Keyword similarity is relative to the best match (100 %).",
        "variants": "Compared using {n} versions of your text",
        # assessment
        "assessment": "Assessment",
        "assess": "Assess the case",
        "working": "Working on it",
        "done": "Done in {seconds} s",
        "follow_up": "Ask a follow-up question (+ attaches a document as context)",
        "suggestions": "Suggested follow-up questions",
        "copy": "Copy",
        "copied": "Copied",
        "copy_cases": "Copy the similar cases",
        "copy_laws": "Copy the relevant laws",
        "copy_assessment": "Copy the assessment",
        # feedback on an answer (production evaluation)
        "feedback": "Feedback on this answer",
        "feedback_wrong": "What was wrong or missing? (optional)",
        "feedback_correct": "What would the correct answer be? (optional)",
        "feedback_consent": "Use this question and my feedback to evaluate and improve the assistant",
        "feedback_consent_help": "Saved on this server only and reviewed by a person before use. Leave unticked if "
        "the question contains personal data you do not want kept.",
        "feedback_send": "Send feedback",
        "feedback_recorded": "Thank you, your feedback was recorded.",
        "feedback_candidate": "Thank you: your feedback was saved for review and will help to evaluate the assistant.",
        "feedback_failure": "Thank you. The answer was marked for a closer look.",
        "sv_scale_1": "Strongly disagree",
        "sv_scale_2": "Disagree",
        "sv_scale_3": "Neutral",
        "sv_scale_4": "Agree",
        "sv_scale_5": "Strongly agree",
        "sv_scale_0": "Can't judge",
        "sv_more": "One more question (optional)",
        "sv_relevance": "The answer addresses my question.",
        "sv_completeness": "It covers the points that matter.",
        "sv_actionability": "It tells me what to do next.",
        "sv_clarity": "It is easy to follow.",
        "sv_explanation": "It explains why.",
        "sv_tone": "Its tone is appropriate.",
        "sv_trust": "I trust this answer.",
        "sv_sources": "The sources helped me check it.",
        "sv_reasons": "What was the problem?",
        "sv_reason_wrong_law": "Wrong law or section",
        "sv_reason_missed_facts": "Missed facts",
        "sv_reason_wrong_numbers": "Wrong deadline or amount",
        "sv_reason_sources": "No or wrong sources",
        "sv_reason_too_long": "Too long",
        "sv_reason_no_answer": "Didn't answer my question",
        "sv_session_title": "How was this session? (about 20 seconds, optional)",
        "sv_useful": "The assistant was useful for my question.",
        "sv_trust_session": "I trust the results.",
        "sv_effort": "It was easy to get what I needed.",
        "sv_real_case": "I would use it to prepare a real case.",
        "sv_umux_needs": "Its capabilities meet my requirements.",
        "sv_umux_easy": "It is easy to use.",
        "sv_umux_scale": "1 = strongly disagree, 7 = strongly agree",
        "sv_send": "Send",
        "sv_skip": "Not now",
        "sv_thanks": "Thank you: your ratings help to check the assistant. Only the numbers are stored.",
        # report and export
        "report": "Report",
        "report_help": "The question, similar cases and laws, the assessment and the follow-up questions",
        "export": "Export session",
        "delete": "Delete session",
        # library
        "tab_laws": "Laws",
        "tab_cases": "Cases",
        "tab_reports": "Reports",
        "tab_sessions": "Sessions",
        "laws_intro": "Laws in the knowledge base. Switch them on and off in Settings → Knowledge base.",
        "law_on": "on",
        "law_off": "off",
        "col_law": "Law",
        "col_title": "Title",
        "col_sections": "Sections",
        "col_status": "In use",
        "col_added": "Added by you",
        "cases_intro": "{n} case notes. Select a row to read it.",
        "col_case": "Case",
        "col_date": "Date",
        "reports_intro": "Every assessed session gives a report. Download it as PDF, Markdown or Word.",
        "no_reports": "No reports yet: assess a case first.",
        "generated": "Downloaded before: {formats}",
        "sessions_intro": "{n} saved sessions.",
        "no_sessions": "No saved sessions yet.",
        "open": "Open",
        "answers": "{n} answers",
        # dialogs
        "add_cases_title": "Add cases",
        "add_cases_caption": "Case notes as TXT or PDF, up to 5 MB each. They are embedded and listed with the "
        "similar cases.",
        "case_files": "Case notes",
        "add_to_kb": "Add to knowledge base",
        "embedding_cases": "Embedding the case notes...",
        "added_file": "Added {name} ({n} chunks).",
        "file_failed": "{name}: could not be added ({error}).",
        "add_law_title": "Add a law",
        "add_law_caption": "German federal laws from gesetze-im-internet.de, the official texts of the Federal "
        "Ministry of Justice.",
        "law_name": "Name or abbreviation of the law",
        "law_placeholder": "e.g. ArbGG or Arbeitsgerichtsgesetz",
        "law_index_failed": "The list of laws could not be loaded ({error}).",
        "no_law": "No law matches this name. Try the abbreviation or another word of the title.",
        "matching_laws": "Matching laws",
        "law_shipped": "This law comes with the app: switch it on in Settings → Knowledge base.",
        "law_present": "This law is already in the knowledge base.",
        "confirm_law": "Confirm: add {title}",
        "downloading_law": "Downloading and embedding the law...",
        "law_failed": "The law could not be added ({error}).",
        "law_added": "Added the {abbreviation}: {sections} sections, {n} chunks.",
        # report document
        "report_title": "Jura Bot report",
        "report_created": "Created on {date} with {model}.",
        "report_question": "Your case",
        "report_cases": "Similar cases",
        "report_laws": "Relevant laws",
        "report_assessment": "Assessment",
        "report_follow_ups": "Follow-up questions and answers",
        "report_suggestions": "Suggested follow-up questions",
        "report_sources": "Sources",
        "report_attachment": "Attached document: {name}",
        "report_similarity": "similarity {value} %",
        "report_none": "None.",
        "report_notice": "AI-generated research support, not legal advice. The Federal Anti-Discrimination "
        "Agency offers free counselling.",
    },
    "de": {
        "new_session": "Neue Sitzung",
        "library": "Bibliothek",
        "close_library": "Bibliothek schließen",
        "search": "Sitzungen und Berichte durchsuchen",
        "search_placeholder": "Suchen",
        "sessions": "Sitzungen",
        "no_match": "Keine Sitzung passt zu „{query}“.",
        "has_report": "Bericht",
        "sessions_saved": "Sitzungen werden auf diesem Rechner im Ordner `sessions/` gespeichert, mit dem "
        "Originaltext.",
        "colour_theme": "Farbschema",
        "about": "Über",
        "settings": "Einstellungen",
        "close_settings": "Einstellungen schließen",
        "language": "Sprache",
        "appearance": "Darstellung",
        "light": "Hell",
        "dark": "Dunkel",
        "github": "Quellcode auf GitHub",
        "subtitle": "Assistent zum Antidiskriminierungsrecht (AGG). Die Bewertungen sind KI-generiert und keine "
        "Rechtsberatung.",
        "how_to": "So benutzen Sie Jura Bot",
        "help": HELP_DE,
        "about_title": "Über Jura Bot Compact",
        "about_body": ABOUT_DE,
        "docs": "Dokumentation",
        "no_key": "OPENROUTER_API_KEY ist nicht gesetzt. Tragen Sie ihn in `.env` (oder beim Hoster) ein.",
        "kb_error": "Die Wissensbasis konnte nicht aufgebaut werden: {error}",
        "rate_limited": "Zu viele Anfragen in der letzten Stunde. Bitte warten Sie etwas.",
        "search_failed": "Die Suche ist leider fehlgeschlagen: {error}",
        "answer_failed": "Leider ist etwas schiefgegangen: {error}",
        "upload_failed": "{name}: konnte nicht gelesen werden ({error}).",
        "search_mode": "Suche",
        "semantic": "Semantisch",
        "keyword": "Stichwort",
        "search_help": "Semantisch vergleicht Bedeutungen mit Embeddings; Stichwort vergleicht Wörter (BM25).",
        "no_rag": "Die Suche ist aus (*No RAG* in den Einstellungen): Das Modell bewertet den Fall aus eigenem "
        "Wissen, ohne ähnliche Fälle, Gesetze oder Zitate.",
        "examples": "Beispiele",
        "case_placeholder": "Beschreiben Sie den Fall: Was ist wann passiert, welches Merkmal? (+ hängt eine Datei an)",
        "model": "Modell",
        "matching": "Ihr Fall wird mit den Fällen und Gesetzen verglichen...",
        "searching_again": "Neue Suche...",
        "full_text": "Volltext",
        "from_file": "Aus {name}",
        "attached": "Angehängt: {name}",
        "similar_cases": "Ähnliche Fälle",
        "sort_by": "Sortieren nach",
        "by_similarity": "Ähnlichkeit",
        "by_date": "Datum",
        "add_cases": "Fälle hinzufügen",
        "no_cases": "Keine Fallnotizen in der Wissensbasis.",
        "no_date": "ohne Datum",
        "added_by_you": "von Ihnen hinzugefügt",
        "jura_bot_note": "Fallnotiz aus jura_bot",
        "facts": "Sachverhalt",
        "legal_assessment": "Rechtliche Bewertung",
        "result": "Ergebnis",
        "relevant_laws": "Relevante Gesetze",
        "add_law": "Gesetz hinzufügen",
        "keyword_relative": "Die Stichwort-Ähnlichkeit bezieht sich auf den besten Treffer (100 %).",
        "variants": "Verglichen mit {n} Fassungen Ihres Textes",
        "assessment": "Bewertung",
        "assess": "Fall bewerten",
        "working": "In Arbeit",
        "done": "Fertig in {seconds} s",
        "follow_up": "Anschlussfrage stellen (+ hängt ein Dokument als Kontext an)",
        "suggestions": "Vorgeschlagene Anschlussfragen",
        "copy": "Kopieren",
        "copied": "Kopiert",
        "copy_cases": "Ähnliche Fälle kopieren",
        "copy_laws": "Relevante Gesetze kopieren",
        "copy_assessment": "Bewertung kopieren",
        # feedback on an answer (production evaluation)
        "feedback": "Rückmeldung zu dieser Antwort",
        "feedback_wrong": "Was war falsch oder fehlte? (optional)",
        "feedback_correct": "Wie wäre die richtige Antwort? (optional)",
        "feedback_consent": "Diese Frage und meine Rückmeldung zur Bewertung und Verbesserung des Assistenten nutzen",
        "feedback_consent_help": "Wird nur auf diesem Server gespeichert und vor der Nutzung von einer Person "
        "geprüft. Nicht ankreuzen, wenn die Frage persönliche Daten enthält, die nicht gespeichert werden sollen.",
        "feedback_send": "Rückmeldung senden",
        "feedback_recorded": "Danke, Ihre Rückmeldung wurde gespeichert.",
        "feedback_candidate": "Danke: Ihre Rückmeldung wurde zur Prüfung gespeichert und hilft, den Assistenten zu "
        "bewerten.",
        "feedback_failure": "Danke. Die Antwort wurde zur genaueren Prüfung markiert.",
        "sv_scale_1": "Stimme gar nicht zu",
        "sv_scale_2": "Stimme nicht zu",
        "sv_scale_3": "Neutral",
        "sv_scale_4": "Stimme zu",
        "sv_scale_5": "Stimme voll zu",
        "sv_scale_0": "Kann ich nicht beurteilen",
        "sv_more": "Noch eine Frage (freiwillig)",
        "sv_relevance": "Die Antwort geht auf meine Frage ein.",
        "sv_completeness": "Sie deckt die wichtigen Punkte ab.",
        "sv_actionability": "Sie sagt mir, was ich als Nächstes tun kann.",
        "sv_clarity": "Sie ist leicht verständlich.",
        "sv_explanation": "Sie erklärt, warum.",
        "sv_tone": "Ihr Ton ist angemessen.",
        "sv_trust": "Ich vertraue dieser Antwort.",
        "sv_sources": "Die Quellen haben mir geholfen, sie zu prüfen.",
        "sv_reasons": "Was war das Problem?",
        "sv_reason_wrong_law": "Falsches Gesetz oder falscher Paragraf",
        "sv_reason_missed_facts": "Sachverhalt übersehen",
        "sv_reason_wrong_numbers": "Falsche Frist oder falscher Betrag",
        "sv_reason_sources": "Keine oder falsche Quellen",
        "sv_reason_too_long": "Zu lang",
        "sv_reason_no_answer": "Meine Frage nicht beantwortet",
        "sv_session_title": "Wie war diese Sitzung? (etwa 20 Sekunden, freiwillig)",
        "sv_useful": "Der Assistent war für meine Frage nützlich.",
        "sv_trust_session": "Ich vertraue den Ergebnissen.",
        "sv_effort": "Es war einfach, das zu bekommen, was ich brauchte.",
        "sv_real_case": "Ich würde ihn zur Vorbereitung eines echten Falls nutzen.",
        "sv_umux_needs": "Seine Funktionen erfüllen meine Anforderungen.",
        "sv_umux_easy": "Er ist einfach zu bedienen.",
        "sv_umux_scale": "1 = stimme gar nicht zu, 7 = stimme voll zu",
        "sv_send": "Senden",
        "sv_skip": "Jetzt nicht",
        "sv_thanks": "Danke: Ihre Bewertungen helfen, den Assistenten zu prüfen. Gespeichert werden nur die Zahlen.",
        "report": "Bericht",
        "report_help": "Die Frage, ähnliche Fälle und Gesetze, die Bewertung und die Anschlussfragen",
        "export": "Sitzung exportieren",
        "delete": "Sitzung löschen",
        "tab_laws": "Gesetze",
        "tab_cases": "Fälle",
        "tab_reports": "Berichte",
        "tab_sessions": "Sitzungen",
        "laws_intro": "Gesetze in der Wissensbasis. Ein- und ausschalten unter Einstellungen → Knowledge base.",
        "law_on": "an",
        "law_off": "aus",
        "col_law": "Gesetz",
        "col_title": "Titel",
        "col_sections": "Paragrafen",
        "col_status": "Aktiv",
        "col_added": "Von Ihnen",
        "cases_intro": "{n} Fallnotizen. Wählen Sie eine Zeile, um sie zu lesen.",
        "col_case": "Fall",
        "col_date": "Datum",
        "reports_intro": "Jede bewertete Sitzung ergibt einen Bericht. Laden Sie ihn als PDF, Markdown oder "
        "Word herunter.",
        "no_reports": "Noch keine Berichte: Bewerten Sie zuerst einen Fall.",
        "generated": "Bereits heruntergeladen: {formats}",
        "sessions_intro": "{n} gespeicherte Sitzungen.",
        "no_sessions": "Noch keine gespeicherten Sitzungen.",
        "open": "Öffnen",
        "answers": "{n} Antworten",
        "add_cases_title": "Fälle hinzufügen",
        "add_cases_caption": "Fallnotizen als TXT oder PDF, je bis 5 MB. Sie werden eingebettet und bei den "
        "ähnlichen Fällen angezeigt.",
        "case_files": "Fallnotizen",
        "add_to_kb": "Zur Wissensbasis hinzufügen",
        "embedding_cases": "Die Fallnotizen werden eingebettet...",
        "added_file": "{name} hinzugefügt ({n} Abschnitte).",
        "file_failed": "{name}: konnte nicht hinzugefügt werden ({error}).",
        "add_law_title": "Gesetz hinzufügen",
        "add_law_caption": "Bundesgesetze von gesetze-im-internet.de, den amtlichen Texten des "
        "Bundesministeriums der Justiz.",
        "law_name": "Name oder Abkürzung des Gesetzes",
        "law_placeholder": "z. B. ArbGG oder Arbeitsgerichtsgesetz",
        "law_index_failed": "Die Liste der Gesetze konnte nicht geladen werden ({error}).",
        "no_law": "Kein Gesetz passt zu diesem Namen. Versuchen Sie die Abkürzung oder ein anderes Wort.",
        "matching_laws": "Passende Gesetze",
        "law_shipped": "Dieses Gesetz ist enthalten: Schalten Sie es unter Einstellungen → Knowledge base ein.",
        "law_present": "Dieses Gesetz ist schon in der Wissensbasis.",
        "confirm_law": "Bestätigen: {title} hinzufügen",
        "downloading_law": "Das Gesetz wird geladen und eingebettet...",
        "law_failed": "Das Gesetz konnte nicht hinzugefügt werden ({error}).",
        "law_added": "{abbreviation} hinzugefügt: {sections} Paragrafen, {n} Abschnitte.",
        "report_title": "Jura-Bot-Bericht",
        "report_created": "Erstellt am {date} mit {model}.",
        "report_question": "Ihr Fall",
        "report_cases": "Ähnliche Fälle",
        "report_laws": "Relevante Gesetze",
        "report_assessment": "Bewertung",
        "report_follow_ups": "Anschlussfragen und Antworten",
        "report_suggestions": "Vorgeschlagene Anschlussfragen",
        "report_sources": "Quellen",
        "report_attachment": "Angehängtes Dokument: {name}",
        "report_similarity": "Ähnlichkeit {value} %",
        "report_none": "Keine.",
        "report_notice": "KI-generierte Recherchehilfe, keine Rechtsberatung. Die Antidiskriminierungsstelle des "
        "Bundes berät kostenlos.",
    },
}


def t(key: str, language: str = DEFAULT_LANGUAGE, **values: object) -> str:
    """The text for `key` in `language` (English for an unknown language), with `values` filled in."""
    text = TEXTS.get(language, TEXTS[DEFAULT_LANGUAGE])[key]
    return text.format(**values) if values else text
