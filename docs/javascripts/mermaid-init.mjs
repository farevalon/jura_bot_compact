// Renders Mermaid diagrams on the docs site: the Read the Docs theme has no Mermaid support.
// The Markdown fence produces <pre class="mermaid"><code>...</code></pre>; Mermaid needs the plain
// source in a block element, so each one is unwrapped before rendering. Version pinned.
import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.esm.min.mjs";

mermaid.initialize({ startOnLoad: false, securityLevel: "strict", theme: "neutral" });

const blocks = document.querySelectorAll("pre.mermaid");
for (const pre of blocks) {
  const div = document.createElement("div");
  div.className = "mermaid";
  div.textContent = pre.textContent;
  pre.replaceWith(div);
}
if (blocks.length) {
  await mermaid.run({ querySelector: "div.mermaid" });
}
