"""Optional pseudonymization: replace personal data with tokens such as [PERSON_1] before any text is
embedded or sent to a model, and restore the originals only for display.

Detection is rule-based (no NER model, to keep the app small):
- patterns: e-mail, IBAN, phone, German case number (Aktenzeichen), street address, postcode + city;
- names: after a title (Herr, Frau, Mr, Ms, Dr), after a role label ("Claimant: ...", "Klägerin: ..."), or as
  a party in a judgment ("der Hanna Wiegand, ...");
- an always-list of names the user enters.
Once found, a value is replaced everywhere (also in later documents and questions); a person's surname alone
maps to the same token. Rule-based detection misses names in unusual positions: check before relying on it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

NAME = r"[A-ZÄÖÜ][a-zäöüß]+(?:[ -][A-ZÄÖÜ][a-zäöüß]+){1,2}"
ROLES = (
    r"Person seeking advice|Other party|"
    r"Claimants?|Respondent|Applicant|Tenant|Landlord|Client|Kläger(?:in)?|Beklagter?|Bewerber(?:in)?"
    r"|Absender(?:in)?|Mieter(?:in)?|Vermieter(?:in)?|Mandant(?:in)?"
)
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,4})?\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+\d|0)[\d /-]{7,}\d\b")),  # +49 ... or 0..., not dates
    ("CASE_NO", re.compile(r"\b\d{1,3} [A-Z][a-z]? \d{1,5}/\d{2}\b")),
    (
        "ADDRESS",
        re.compile(
            r"\b(?:[A-ZÄÖÜ][a-zäöüß]*(?:straße|strasse|str\.|allee|weg|platz|gasse|ring|damm)"
            r"|(?:Flat \d+, )?\d+ [A-Z][a-z]+ (?:Road|Street|Lane|Avenue|Way))(?: \d+[a-z]?)?\b"
        ),
    ),
    ("ADDRESS", re.compile(r"\b\d{5} [A-ZÄÖÜ][a-zäöüß]+\b")),
    ("PERSON", re.compile(rf"\b(?:Herrn?|Frau|Mr\.?|Mrs\.?|Ms\.?|Dr\.?) ({NAME})")),
    ("PERSON", re.compile(rf"\b(?:{ROLES}): ({NAME})\b")),
    ("PERSON", re.compile(rf"\b(?:der|den|dem|des|die) ({NAME})(?=, )")),
]
ORG_SUFFIX = re.compile(r"\b([A-Z][\w&]*(?: [A-Z][\w&]*){0,3} (?:GmbH|AG|KG|Ltd|LLC|Inc)\b\.?)")
TOKEN_RE = re.compile(r"\[[A-Z_]+_\d+\]")


class Pseudonymizer:
    """Keeps a two-way mapping (the vault) between originals and tokens for the running app."""

    def __init__(self, always: Iterable[str] = ()):
        self.to_token: dict[str, str] = {}
        self.vault: dict[str, str] = {}  # token -> original
        self.counts: Counter[str] = Counter()
        for name in always:
            if name.strip():
                self._register("PERSON", name.strip())

    def _register(self, label: str, value: str) -> None:
        if value in self.to_token or TOKEN_RE.fullmatch(value):
            return
        self.counts[label] += 1
        token = f"[{label}_{self.counts[label]}]"
        self.to_token[value], self.vault[token] = token, value
        if label == "PERSON" and " " in value:  # the surname alone refers to the same person
            self.to_token.setdefault(value.split()[-1], token)

    def detect(self, text: str) -> list[tuple[str, str]]:
        """(label, value) pairs found in the text by the rules."""
        found = []
        for label, pattern in PATTERNS:
            for match in pattern.finditer(text):
                found.append((label, match.group(match.lastindex or 0)))
        found += [("ORG", m.group(1)) for m in ORG_SUFFIX.finditer(text)]
        return found

    def pseudonymize(self, text: str) -> str:
        for label, value in self.detect(text):
            self._register(label, value)
        if not self.to_token:
            return text
        originals = sorted(self.to_token, key=len, reverse=True)  # longest first: "Hanna Wiegand" before "Wiegand"
        pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, originals)) + r")(?!\w)")
        return pattern.sub(lambda m: self.to_token[m.group(0)], text)

    def reidentify(self, text: str) -> str:
        """Put the originals back (for display only)."""
        return TOKEN_RE.sub(lambda m: self.vault.get(m.group(0), m.group(0)), text)
