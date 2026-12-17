"""A one-click copy button. Streamlit has no native one, so this is a tiny inline custom component (CCv2).

The text travels in `data`; the browser's Clipboard API copies it (it needs HTTPS or localhost, which the app
runs on). The button uses Streamlit's theme variables (`--st-*`), so it matches the app and the dark mode.
"""

from __future__ import annotations

import streamlit as st

_HTML = """<button type="button" class="jb-copy"><span class="icon" aria-hidden="true"></span><span class="label">
</span></button>"""

_CSS = """
.jb-copy {
  display: inline-flex; align-items: center; gap: 0.35rem; cursor: pointer;
  font: inherit; font-size: 0.875rem; color: var(--st-text-color);
  background: transparent; border: 1px solid var(--st-border-color); border-radius: 999px;
  padding: 0.25rem 0.75rem;
}
.jb-copy:hover { border-color: var(--st-primary-color); color: var(--st-primary-color); }
.jb-copy:focus-visible { outline: 2px solid var(--st-primary-color); outline-offset: 2px; }
.jb-copy .icon::before { content: "⧉"; }
.jb-copy.done .icon::before { content: "✓"; }
"""

_JS = """
export default function (component) {
  const { data, parentElement } = component
  const button = parentElement.querySelector(".jb-copy")
  const label = parentElement.querySelector(".label")
  label.textContent = data.label
  button.setAttribute("aria-label", data.help)
  button.title = data.help
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(data.text)
      button.classList.add("done")
      label.textContent = data.done
      setTimeout(() => { button.classList.remove("done"); label.textContent = data.label }, 1500)
    } catch (error) {
      label.textContent = "!"
    }
  }
}
"""

_COPY = st.components.v2.component("jb_copy_button", html=_HTML, css=_CSS, js=_JS)


def copy_button(text: str, *, label: str, done: str, help: str, key: str) -> None:
    """A button that copies `text`; `label` and `done` are shown before and after, `help` names it."""
    _COPY(data={"text": text, "label": label, "done": done, "help": help}, key=key, width="content")
