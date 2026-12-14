"""Colour themes the user picks in the sidebar: rainbow, orange, berry, light green and non-binary.

Streamlit sets its theme in `.streamlit/config.toml` and cannot switch it while the app runs, so each theme is a
small stylesheet on top of the compact base design. It styles only elements the app gives a `key` (Streamlit
adds the stable class `st-key-<key>`), never Streamlit's internal class names:
- `jb_banner`: the header with the title (a colour band and a soft background),
- `jb_primary_*`: the main buttons (accent colour, white text),
- `jbcard_*`: the section cards (a coloured top edge).
Accent colours keep white button text at a contrast of at least 4.5:1 (WCAG AA).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    label: str
    accent: str  # buttons; dark enough for white text
    soft: str  # light background of the banner
    band: tuple[str, ...]  # colours of the band (the flag or gradient), left to right


THEMES = {
    "rainbow": Theme(
        "Rainbow", "#5b21b6", "#faf5ff", ("#e40303", "#ff8c00", "#ffed00", "#008026", "#004dff", "#750787")
    ),
    "orange": Theme("Orange", "#c2410c", "#fff7ed", ("#fdba74", "#f97316", "#c2410c")),
    "berry": Theme("Berry", "#9d174d", "#fdf2f8", ("#e11d48", "#be185d", "#86198f")),  # between red and lilac
    "light_green": Theme("Light green", "#15803d", "#f0fdf4", ("#bbf7d0", "#4ade80", "#16a34a")),
    "non_binary": Theme(
        "Non-binary (black and white)", "#2c2c2c", "#faf8fd", ("#fcf434", "#ffffff", "#9c59d1", "#2c2c2c")
    ),
}
DEFAULT_THEME = "rainbow"


def _band(colours: tuple[str, ...]) -> str:
    """A gradient with hard stops, so a flag shows its stripes side by side."""
    step = 100 / len(colours)
    stops = ", ".join(f"{c} {i * step:.2f}% {(i + 1) * step:.2f}%" for i, c in enumerate(colours))
    return f"linear-gradient(90deg, {stops})"


def theme_css(name: str) -> str:
    """The stylesheet for one theme (unknown names fall back to the default)."""
    theme = THEMES.get(name, THEMES[DEFAULT_THEME])
    band = _band(theme.band)
    return f"""
.st-key-jb_banner {{
  background: {band} top / 100% 6px no-repeat, {theme.soft};
  border-radius: 1rem;
  padding: 1rem 1rem 0.5rem;
}}
[class*="st-key-jb_primary"] button {{
  background: {theme.accent};
  border-color: {theme.accent};
  color: #ffffff;
}}
[class*="st-key-jb_primary"] button:hover {{
  filter: brightness(1.12);
  color: #ffffff;
}}
[class*="st-key-jbcard_"] {{
  background: {band} top / 100% 4px no-repeat;
  padding-top: 0.75rem;
}}
""".strip()
