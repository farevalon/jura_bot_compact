"""Colour themes: readable button text, only stable selectors, and every theme renders in the app."""

import re

import pytest
from streamlit.testing.v1 import AppTest

from jura_bot_compact.ui.themes import DEFAULT_THEME, THEMES, theme_css
from tests.test_app import APP_TIMEOUT, MAIN, isolated  # noqa: F401  (the fixture isolates the knowledge folders)


def luminance(hex_colour: str) -> float:
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a: str, b: str) -> float:
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("name", list(THEMES))
def test_white_button_text_is_readable(name):
    assert contrast(THEMES[name].accent, "#ffffff") >= 4.5


@pytest.mark.parametrize("name", list(THEMES))
def test_stylesheet_uses_only_key_classes(name):
    css = theme_css(name)
    selectors = re.findall(r"^([^{}\n]+)\{", css, re.MULTILINE)
    assert selectors and all("st-key-j" in sel for sel in selectors)
    assert "data-testid" not in css and THEMES[name].accent in css


def test_unknown_theme_falls_back_and_flag_has_stripes():
    assert theme_css("nope") == theme_css(DEFAULT_THEME)
    assert "#9c59d1 50.00% 75.00%" in theme_css("non_binary")  # the purple stripe of the non-binary flag


def test_every_theme_renders(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    at = AppTest.from_file(MAIN, default_timeout=APP_TIMEOUT).run()
    for name in THEMES:
        at.selectbox(key="colour_theme").set_value(name).run()
        assert not at.exception
        assert any(THEMES[name].accent in h.proto.body for h in at.get("html"))  # the theme's stylesheet is applied
