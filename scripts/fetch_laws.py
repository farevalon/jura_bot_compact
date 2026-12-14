"""Download the laws shipped in knowledge/laws/ and write them in the knowledge-base format.

    uv run python scripts/fetch_laws.py

Federal laws come from gesetze-im-internet.de (XML), the NRW laws from recht.nrw.de (HTML). Run it again to
update the texts; recht.nrw.de puts the date of the current version into its URLs, so check NRW_LAWS when a
law has been amended. The AGG stays in knowledge/agg.txt (jura_bot's copy, used by the evaluation).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jura_bot_compact.data import federal_laws, nrw_laws  # noqa: E402

LAWS_DIR = ROOT / "knowledge" / "laws"
FEDERAL_LAWS = ("arbgg", "bgb", "sbgg", "stgb", "stpo", "vwgo", "vwvfg")
NRW_LAWS = {  # file stem: (page of the consolidated version, abbreviation)
    "schulg_nrw": ("https://recht.nrw.de/lrgv/gesetz/01082026-schulgesetz-nrw-schulg", "SchulG NRW"),
    "ladg_nrw": ("https://recht.nrw.de/lrgv/gesetz/01102026-landesantidiskriminierungsgesetz-ladg-nrw/", "LADG NRW"),
}
DESCRIPTION = (
    "German federal laws (gesetze-im-internet.de) and laws of North Rhine-Westphalia (recht.nrw.de), official "
    "texts without copyright (Section 5 (1) UrhG), one page per section. Written by scripts/fetch_laws.py; not "
    "part of jura_bot's corpus, so the evaluation leaves them out."
)


def main() -> None:
    federal_laws.MAX_LAW_CHARS = 5_000_000  # the BGB is above the limit for laws added in the app
    LAWS_DIR.mkdir(parents=True, exist_ok=True)
    laws = [federal_laws.download_law(slug) for slug in FEDERAL_LAWS]
    for stem, (url, abbreviation) in NRW_LAWS.items():
        laws.append(nrw_laws.download_law(url, stem, abbreviation))
    documents = []
    for law in laws:
        (LAWS_DIR / law.file_name).write_text(federal_laws.to_text(law).rstrip() + "\n", encoding="utf-8", newline="\n")
        documents.append({"file": law.file_name, "type": "statute", "language": "de"})
        print(f"{law.abbreviation:<12} {len(law.sections):>5} sections  {law.file_name}")
    manifest = {"id": "laws", "description": DESCRIPTION, "page_separator": "<!-- page -->", "documents": documents}
    (LAWS_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
