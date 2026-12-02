"""Build the styled HTML and PDF versions of the Phase 1 paper.

The Markdown source is converted with Python-Markdown, math spans are protected
from Markdown emphasis parsing, MathJax renders the equations, and headless
Chrome prints the result to PDF.

Run from the repository root::

    python scripts/build_paper.py

Requires Google Chrome (or Edge) at one of the default Windows locations.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "reports" / "paper"
SOURCE = PAPER_DIR / "MTP_Phase1_Paper.md"
HTML_OUT = PAPER_DIR / "MTP_Phase1_Paper.html"
PDF_OUT = PAPER_DIR / "MTP_Phase1_Paper.pdf"

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CSS = r"""
@page {
  size: A4;
  margin: 17mm 17mm 18mm 17mm;
}
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  font-family: "Georgia", "Times New Roman", serif;
  font-size: 10.4pt;
  line-height: 1.52;
  color: #1d2328;
  max-width: 100%;
  margin: 0;
}
h1 {
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 23pt;
  line-height: 1.15;
  text-align: center;
  margin: 2mm 0 4mm 0;
  color: #16324f;
  letter-spacing: -0.3pt;
}
h1 + p strong { color: #16324f; }
h2 {
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 14pt;
  color: #16324f;
  margin: 8mm 0 2.5mm 0;
  padding-bottom: 1.1mm;
  border-bottom: 0.6pt solid #b9c7d4;
  break-after: avoid;
}
h3 {
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 11.4pt;
  color: #244b6d;
  margin: 5.5mm 0 1.8mm 0;
  break-after: avoid;
}
p { margin: 0 0 2.6mm 0; text-align: justify; hyphens: auto; }
ul, ol { margin: 1.5mm 0 3mm 5mm; padding-left: 4mm; }
li { margin-bottom: 1.2mm; }
a { color: #1f5d8a; text-decoration: none; }
strong { color: #132c42; }
code {
  font-family: "Cascadia Mono", "Consolas", monospace;
  font-size: 8.8pt;
  background: #eef2f5;
  padding: 0.2mm 1mm;
  border-radius: 1.5mm;
}
pre {
  font-family: "Cascadia Mono", "Consolas", monospace;
  font-size: 8.5pt;
  line-height: 1.35;
  background: #f4f6f8;
  border: 0.5pt solid #d7dee4;
  border-radius: 2mm;
  padding: 2.2mm 3mm;
  overflow-wrap: normal;
  white-space: pre-wrap;
  break-inside: avoid;
}
blockquote {
  margin: 3mm 0;
  padding: 2.5mm 3.5mm;
  background: #fff7e8;
  border-left: 2.2pt solid #d38b2c;
  color: #4a3a22;
}
blockquote p { margin-bottom: 0; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 3mm 0 4mm 0;
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 8.7pt;
  line-height: 1.3;
  break-inside: avoid;
}
th {
  background: #e8eef3;
  color: #16324f;
  font-weight: 600;
  text-align: left;
  border-top: 1.1pt solid #879aa9;
  border-bottom: 0.7pt solid #879aa9;
  padding: 1.4mm 1.6mm;
}
td {
  border-bottom: 0.4pt solid #d5dde3;
  padding: 1.25mm 1.6mm;
  vertical-align: top;
}
tr:nth-child(even) td { background: #fafbfc; }
img {
  display: block;
  max-width: 100%;
  max-height: 105mm;
  margin: 3mm auto 1.5mm auto;
  break-inside: avoid;
}
figure {
  margin: 3mm 0 4mm 0;
  break-inside: avoid;
}
figcaption {
  text-align: center;
  font-size: 8.8pt;
  color: #4b5a66;
  margin-top: 1.2mm;
  line-height: 1.35;
}
img[src$="gradient_alignment.png"] {
  max-height: 62mm;
}
.table-block {
  margin: 3mm 0 4mm 0;
  break-inside: avoid;
}
.table-caption {
  margin: 0 0 1.2mm 0 !important;
  break-after: avoid;
  page-break-after: avoid;
  text-align: left;
}
.table-block table {
  margin-top: 0;
}
p > em:only-child {
  display: block;
  text-align: center;
  font-size: 8.8pt;
  color: #4b5a66;
  margin: -0.5mm 0 4mm 0;
}
hr {
  border: 0;
  border-top: 0.6pt solid #c9d2da;
  margin: 7mm 0;
}
mjx-container[display="true"] { margin: 2.5mm 0 !important; }
@media print {
  h2, h3 { break-after: avoid; }
  table, figure, pre, blockquote { break-inside: avoid; }
}
"""


def protect_math(text: str) -> tuple[str, list[str]]:
    """Replace math spans with tokens so Markdown cannot alter them."""

    stored: list[str] = []

    def store(match: re.Match[str]) -> str:
        stored.append(match.group(0))
        return f"MATHPROTECTEDTOKEN{len(stored) - 1}END"

    text = re.sub(r"\$\$.+?\$\$", store, text, flags=re.DOTALL)
    text = re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)", store, text)
    return text, stored


def restore_math(html: str, stored: list[str]) -> str:
    for index, original in enumerate(stored):
        if original.startswith("$$"):
            replacement = r"\[" + original[2:-2] + r"\]"
        else:
            replacement = r"\(" + original[1:-1] + r"\)"
        html = html.replace(f"MATHPROTECTEDTOKEN{index}END", replacement)
    return html


def group_blocks(html: str) -> str:
    """Keep table captions with tables and image captions with images."""

    html = re.sub(
        r"<p><strong>(Table\s+\d+\..*?)</strong></p>\s*(<table>.*?</table>)",
        r'<div class="table-block"><p class="table-caption"><strong>\1</strong></p>\2</div>',
        html,
        flags=re.DOTALL,
    )
    html = re.sub(
        r"<p>(<img\b[^>]*>)</p>\s*<p><em>(.*?)</em></p>",
        r"<figure>\1<figcaption><em>\2</em></figcaption></figure>",
        html,
        flags=re.DOTALL,
    )
    return html


def build_html() -> str:
    source = SOURCE.read_text(encoding="utf-8")
    protected, stored = protect_math(source)
    body = markdown.markdown(
        protected,
        extensions=["tables", "fenced_code", "sane_lists", "toc"],
        extension_configs={"toc": {"permalink": False}},
    )
    body = restore_math(body, stored)
    body = group_blocks(body)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Standard Multi-Token Prediction at Small Scale — AIE417 Phase 1</title>
<script>
window.MathJax = {{
  tex: {{ inlineMath: [['\\\\(', '\\\\)']], displayMath: [['\\\\[', '\\\\]']] }},
  svg: {{ fontCache: 'global' }},
  options: {{ enableMenu: false }}
}};
</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""


def find_chrome() -> Path:
    for candidate in CHROME_CANDIDATES:
        if candidate.is_file():
            return candidate
    found = shutil.which("chrome") or shutil.which("msedge")
    if found:
        return Path(found)
    raise FileNotFoundError("Chrome or Edge was not found; install one or edit CHROME_CANDIDATES.")


def build_pdf() -> None:
    chrome = find_chrome()
    profile = Path(r"E:\temp\opencode\chrome-paper-profile")
    profile.mkdir(parents=True, exist_ok=True)
    command = [
        str(chrome),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--user-data-dir={profile}",
        "--virtual-time-budget=30000",
        f"--print-to-pdf={PDF_OUT}",
        HTML_OUT.as_uri(),
    ]
    print("running:", " ".join(command))
    completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if completed.returncode != 0:
        print(completed.stdout)
        print(completed.stderr, file=sys.stderr)
        raise RuntimeError(f"Chrome exited with code {completed.returncode}")
    if not PDF_OUT.is_file() or PDF_OUT.stat().st_size == 0:
        raise RuntimeError("PDF was not produced")
    print(f"wrote {PDF_OUT} ({PDF_OUT.stat().st_size:,} bytes)")


def main() -> None:
    html = build_html()
    HTML_OUT.write_text(html, encoding="utf-8", newline="\n")
    print(f"wrote {HTML_OUT} ({HTML_OUT.stat().st_size:,} bytes)")
    build_pdf()


if __name__ == "__main__":
    main()
