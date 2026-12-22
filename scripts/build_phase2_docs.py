"""Build crisp PDFs for the IEEE Phase 2 paper and the Project Guide.

Uses pure Python stdlib Markdown-to-HTML conversion + Windows/Linux headless Chrome
so it runs cleanly without extra pip or TeX packages.

Run from the repository root::

    python3 scripts/build_phase2_docs.py
"""

from __future__ import annotations

import base64
import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHROME_CANDIDATES = [
    Path("/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"),
    Path("/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
    Path("/usr/bin/google-chrome"),
    Path("/usr/bin/chromium"),
    Path("/usr/bin/chromium-browser"),
]


def find_chrome() -> Path:
    for cand in CHROME_CANDIDATES:
        if cand.is_file():
            return cand
    raise FileNotFoundError("Could not find Chrome or Edge for headless PDF export.")


def to_windows_path(p: Path) -> str:
    resolved = str(p.resolve())
    if resolved.startswith("/mnt/"):
        drive = resolved[5].upper()
        rest = resolved[6:].replace("/", "\\")
        return f"{drive}:{rest}"
    # WSL UNC path via wslpath -w
    out = subprocess.check_output(["wslpath", "-w", resolved], text=True).strip()
    return out


def embed_image(src_rel: str, base_dir: Path) -> str:
    img_path = (base_dir / src_rel).resolve()
    if not img_path.is_file():
        return ""
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    ext = img_path.suffix.lower().lstrip(".") or "png"
    return f"data:image/{ext};base64,{b64}"


def render_inline(text: str) -> str:
    # Protect inline code first
    codes: list[str] = []

    def _code(m: re.Match[str]) -> str:
        codes.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(codes)-1}\x00"

    text = re.sub(r"`([^`]+)`", _code, text)

    # Simple TeX inline math -> clean HTML math
    def _math(m: re.Match[str]) -> str:
        s = m.group(1).strip()
        s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\!", "")
        s = s.replace(r"\cdot", "·").replace(r"\times", "×").replace(r"\dots", "…").replace(r"\in", "∈")
        s = s.replace(r"\nabla", "∇").replace(r"\theta", "θ")
        s = s.replace(r"\pm", "±").replace(r"\approx", "≈").replace(r"\leq", "≤").replace(r"\geq", "≥")
        s = s.replace(r"\Delta", "Δ").replace(r"\lambda", "λ").replace(r"\tau", "τ")
        s = s.replace(r"\mu", "μ").replace(r"\varepsilon", "ε").replace(r"\ell", "ℓ")
        s = s.replace(r"\langle", "⟨").replace(r"\rangle", "⟩")
        s = s.replace(r"\lVert", "‖").replace(r"\rVert", "‖")
        s = s.replace(r"\mathcal{L}", "L")
        s = re.sub(r"\\operatorname\{([^}]+)\}", r"\1", s)
        s = re.sub(r"\\text\{([^}]+)\}", r"\1", s)
        s = re.sub(r"\\tilde\{([^}]+)\}", r"\1&#771;", s)
        s = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
        s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", s)
        s = re.sub(r"\^([a-zA-Z0-9])", r"<sup>\1</sup>", s)
        s = re.sub(r"_([a-zA-Z0-9ℓ])", r"<sub>\1</sub>", s)
        s = s.replace(r"\ ", " ").replace("\\", "")
        return f"<span class='math'>{s}</span>"

    text = re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)", _math, text)
    text = text.replace(r"vs.\ ", "vs. ").replace(r"vs.\", ", "vs. ")

    # Links [label](url)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"<a href='\2'>\1</a>", text)
    # Bold + italic
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)

    for i, c in enumerate(codes):
        text = text.replace(f"\x00CODE{i}\x00", c)
    return text


def render_display_math(tex: str) -> str:
    s = tex.strip()
    if "c_\\ell(t)" in s:
        return (
            "<div class='eq'><i>c</i><sub>ℓ</sub>(<i>t</i>) = "
            "<span class='frac'><span class='num'>⟨<i>g</i><sub>ℓ</sub><sup><i>p</i></sup>, <i>g</i><sub>ℓ</sub><sup><i>a</i></sup>⟩</span>"
            "<span class='den'>‖<i>g</i><sub>ℓ</sub><sup><i>p</i></sup>‖<sub>2</sub> ‖<i>g</i><sub>ℓ</sub><sup><i>a</i></sup>‖<sub>2</sub> + ε</span></span></div>"
        )
    if "\\tilde{g}" in s or "\\tilde g" in s:
        cond = " &nbsp; if ⟨<i>g</i><sub>ℓ</sub><sup><i>a</i></sup>, <i>g</i><sub>ℓ</sub><sup><i>p</i></sup>⟩ &lt; 0" if "if" in s else ""
        return (
            "<div class='eq'><i>g̃</i><sub>ℓ</sub><sup><i>a</i></sup> = <i>g</i><sub>ℓ</sub><sup><i>a</i></sup> − "
            "<span class='frac'><span class='num'>⟨<i>g</i><sub>ℓ</sub><sup><i>a</i></sup>, <i>g</i><sub>ℓ</sub><sup><i>p</i></sup>⟩</span>"
            "<span class='den'>‖<i>g</i><sub>ℓ</sub><sup><i>p</i></sup>‖<sub>2</sub><sup>2</sup></span></span> "
            f"<i>g</i><sub>ℓ</sub><sup><i>p</i></sup>{cond}</div>"
        )
    if "\\lambda_t" in s and "clip" in s:
        return (
            "<div class='eq'><i>λ</i><sub><i>t</i></sub> = clip( "
            "<span class='frac'><span class='num'>‖<i>g</i><sub><i>p</i></sub>‖<sub>2</sub></span>"
            "<span class='den'>‖<i>g</i><sub><i>a</i></sub>‖<sub>2</sub> + ε</span></span>"
            ", 0.05, 2.0 )</div>"
        )
    return f"<div class='eq'>{render_inline('$' + s + '$')}</div>"


def md_to_html_blocks(md_text: str, base_dir: Path, *, ieee: bool = False) -> tuple[str, str, str]:
    """Convert Markdown to (title, meta, body_html)."""
    lines = md_text.splitlines()
    title = ""
    meta_lines: list[str] = []
    body_parts: list[str] = []
    i = 0
    n = len(lines)

    # Extract top H1 and metadata lines before first ---
    while i < n and not lines[i].strip():
        i += 1
    if i < n and lines[i].startswith("# "):
        title = lines[i][2:].strip()
        i += 1
    while i < n and lines[i].strip() != "---" and not lines[i].startswith("## "):
        if lines[i].strip():
            meta_lines.append(render_inline(lines[i].strip()))
        i += 1
    if i < n and lines[i].strip() == "---":
        i += 1

    roman = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
    sec_num = 0
    sub_num = 0
    in_abstract = False
    abstract_paras: list[str] = []
    index_terms = ""

    def flush_abstract() -> None:
        nonlocal in_abstract
        if not in_abstract:
            return
        in_abstract = False
        if abstract_paras:
            joined = " ".join(abstract_paras)
            body_parts.append(f"<div class='abstract'><strong>Abstract—</strong>{joined}</div>")
        if index_terms:
            body_parts.append(f"<div class='keywords'><strong>Index Terms—</strong>{index_terms}</div>")

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Display math $$ ... $$
        if stripped.startswith("$$"):
            math_lines = [stripped[2:]]
            if stripped.endswith("$$") and len(stripped) > 4:
                tex = stripped[2:-2]
            else:
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                if i < n:
                    math_lines.append(lines[i].strip()[:-2])
                tex = " ".join(math_lines)
            body_parts.append(render_display_math(tex))
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            body_parts.append("<pre><code>" + html.escape("\n".join(code_lines)) + "</code></pre>")
            i += 1
            continue

        # Headings
        if stripped.startswith("## "):
            flush_abstract()
            heading = stripped[3:].strip()
            if ieee and heading.lower() == "abstract":
                in_abstract = True
                i += 1
                continue
            if ieee:
                # Strip any existing leading digits like "1. "
                clean_h = re.sub(r"^\d+\.\s*", "", heading)
                if clean_h.lower() == "references":
                    body_parts.append("<h2 class='refs-h'>References</h2>")
                else:
                    sec_num += 1
                    sub_num = 0
                    prefix = f"{roman[sec_num]}. " if sec_num < len(roman) else f"{sec_num}. "
                    body_parts.append(f"<h2>{prefix}{html.escape(clean_h)}</h2>")
            else:
                body_parts.append(f"<h2>{render_inline(heading)}</h2>")
            i += 1
            continue

        if stripped.startswith("### "):
            flush_abstract()
            heading = stripped[4:].strip()
            if ieee:
                clean_h = re.sub(r"^\d+\.\d+\s*", "", heading)
                sub_num += 1
                letter = chr(ord("A") + sub_num - 1)
                body_parts.append(f"<h3>{letter}. {html.escape(clean_h)}</h3>")
            else:
                body_parts.append(f"<h3>{render_inline(heading)}</h3>")
            i += 1
            continue

        # Blockquote
        if stripped.startswith("> "):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            body_parts.append("<blockquote><p>" + render_inline(" ".join(q_lines)) + "</p></blockquote>")
            continue

        # Image + optional caption on next line
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            alt, src = img_m.group(1), img_m.group(2)
            data_uri = embed_image(src, base_dir)
            caption = ""
            if i + 1 < n and lines[i + 1].strip().startswith("*") and lines[i + 1].strip().endswith("*"):
                caption = render_inline(lines[i + 1].strip().strip("*"))
                i += 1
            if data_uri:
                cls = " class='span-all'" if ieee else ""
                body_parts.append(
                    f"<figure{cls}><img src='{data_uri}' alt='{html.escape(alt)}'>"
                    f"<figcaption>{caption or html.escape(alt)}</figcaption></figure>"
                )
            i += 1
            continue

        # Table caption followed by Markdown table
        cap_m = re.match(r"^\*\*(Table\s+\d+\..*?)\*\*$", stripped)
        if cap_m and i + 2 < n and lines[i + 2].strip().startswith("|"):
            cap_text = render_inline(cap_m.group(1))
            i += 2  # skip blank line
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            body_parts.append(render_table(tbl_lines, caption=cap_text, ieee=ieee))
            continue

        # Standalone Markdown table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            body_parts.append(render_table(tbl_lines, caption="", ieee=ieee))
            continue

        # Bullet list
        if stripped.startswith("- ") or stripped.startswith("* "):
            items = []
            while i < n and (lines[i].strip().startswith("- ") or lines[i].strip().startswith("* ")):
                item_parts = [lines[i].strip()[2:].strip()]
                i += 1
                while i < n and lines[i].startswith("  ") and lines[i].strip() and not lines[i].strip().startswith(("-", "*")):
                    item_parts.append(lines[i].strip())
                    i += 1
                items.append("<li>" + render_inline(" ".join(item_parts)) + "</li>")
            body_parts.append("<ul>" + "".join(items) + "</ul>")
            continue

        # Numbered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                item_parts = [re.sub(r"^\d+\.\s+", "", lines[i].strip())]
                i += 1
                while i < n and lines[i].startswith("  ") and lines[i].strip() and not re.match(r"^\d+\.\s+", lines[i].strip()):
                    item_parts.append(lines[i].strip())
                    i += 1
                items.append("<li>" + render_inline(" ".join(item_parts)) + "</li>")
            body_parts.append("<ol>" + "".join(items) + "</ol>")
            continue

        # Reference item [1] ...
        if ieee and re.match(r"^\[\d+\]\s+", stripped):
            ref_parts = [stripped]
            i += 1
            while i < n and lines[i].strip() and not re.match(r"^\[\d+\]\s+", lines[i].strip()) and not lines[i].strip().startswith(("#", "---")):
                ref_parts.append(lines[i].strip())
                i += 1
            body_parts.append("<p class='ref'>" + render_inline(" ".join(ref_parts)) + "</p>")
            continue

        # Normal paragraph
        p_lines = [stripped]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "|", "- ", "* ", "> ", "```", "$$", "![", "---"))
            and not re.match(r"^\d+\.\s+", lines[i].strip())
            and not re.match(r"^\[\d+\]\s+", lines[i].strip())
            and not re.match(r"^\*\*Table\s+\d+\.", lines[i].strip())
        ):
            p_lines.append(lines[i].strip())
            i += 1
        para = " ".join(p_lines)
        if in_abstract:
            if para.startswith("**Index terms:**"):
                index_terms = render_inline(para.replace("**Index terms:**", "").strip())
            else:
                abstract_paras.append(render_inline(para))
        else:
            body_parts.append("<p>" + render_inline(para) + "</p>")

    flush_abstract()
    return title, " &nbsp;·&nbsp; ".join(meta_lines), "\n".join(body_parts)


def render_table(tbl_lines: list[str], *, caption: str = "", ieee: bool = False) -> str:
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in tbl_lines]
    if len(rows) < 2:
        return ""
    header = rows[0]
    body_rows = rows[2:]
    wide = len(header) >= 6
    cls = " class='table-wrap span-all'" if (ieee and wide) else " class='table-wrap'"
    cap_html = f"<div class='tbl-cap'>{caption}</div>" if caption else ""
    ths = "".join(f"<th>{render_inline(h)}</th>" for h in header)
    trs = []
    for r in body_rows:
        tds = "".join(f"<td>{render_inline(c)}</td>" for c in r)
        trs.append(f"<tr>{tds}</tr>")
    return f"<div{cls}>{cap_html}<table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"


IEEE_CSS = """
@page { size: letter; margin: 15mm 14mm 16mm 14mm; }
* { box-sizing: border-box; }
body {
  font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
  font-size: 9pt;
  line-height: 1.24;
  color: #111;
  margin: 0;
}
.title-block {
  text-align: center;
  margin-bottom: 10pt;
  padding-bottom: 6pt;
  border-bottom: 0.75pt solid #ccc;
}
.title-block h1 {
  font-size: 17pt;
  line-height: 1.15;
  margin: 0 0 5pt 0;
  font-weight: 700;
}
.title-block .meta {
  font-size: 9pt;
  color: #333;
}
.columns {
  column-count: 2;
  column-gap: 14pt;
  text-align: justify;
}
.span-all {
  column-span: all;
}
.abstract {
  font-size: 8.5pt;
  line-height: 1.22;
  margin-bottom: 5pt;
  font-style: normal;
}
.keywords {
  font-size: 8.3pt;
  margin-bottom: 8pt;
  font-style: italic;
}
h2 {
  font-size: 9.5pt;
  text-transform: uppercase;
  text-align: center;
  letter-spacing: 0.4pt;
  margin: 9pt 0 4pt 0;
  break-after: avoid;
}
h3 {
  font-size: 9pt;
  font-style: italic;
  font-weight: 700;
  margin: 6pt 0 2.5pt 0;
  break-after: avoid;
}
p { margin: 0 0 4.5pt 0; text-indent: 0; }
ul, ol { margin: 2pt 0 5pt 0; padding-left: 13pt; }
li { margin-bottom: 2pt; }
code {
  font-family: "Consolas", "Liberation Mono", monospace;
  font-size: 7.8pt;
  background: #f3f4f6;
  padding: 0.5pt 2pt;
  border-radius: 2pt;
}
.eq {
  text-align: center;
  margin: 5pt 0;
  font-size: 9pt;
  break-inside: avoid;
}
.frac {
  display: inline-flex;
  flex-direction: column;
  vertical-align: middle;
  text-align: center;
  font-size: 8pt;
  margin: 0 2pt;
}
.frac .num { border-bottom: 0.6pt solid #111; padding: 0 2pt; }
.frac .den { padding: 0 2pt; }
.table-wrap {
  margin: 6pt 0 7pt 0;
  break-inside: avoid;
}
.tbl-cap {
  font-size: 8pt;
  font-weight: 700;
  text-align: center;
  margin-bottom: 3pt;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 7.6pt;
  line-height: 1.2;
}
th {
  border-top: 1pt solid #111;
  border-bottom: 0.6pt solid #111;
  padding: 2.5pt 3pt;
  text-align: left;
  background: #f7f7f7;
}
td {
  padding: 2pt 3pt;
  border-bottom: 0.3pt solid #ddd;
  vertical-align: top;
}
tbody tr:last-child td { border-bottom: 1pt solid #111; }
figure {
  margin: 6pt 0 7pt 0;
  text-align: center;
  break-inside: avoid;
}
figure img {
  max-width: 92%;
  max-height: 195pt;
  object-fit: contain;
  border: 0.4pt solid #ddd;
}
figcaption {
  font-size: 8pt;
  color: #333;
  margin-top: 2.5pt;
}
p.ref {
  font-size: 7.8pt;
  line-height: 1.18;
  margin-bottom: 2.5pt;
  text-align: left;
}
"""

GUIDE_CSS = """
@page { size: A4; margin: 16mm 16mm 17mm 16mm; }
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 9.8pt;
  line-height: 1.48;
  color: #1b2430;
  margin: 0;
}
.title-block {
  background: linear-gradient(135deg, #0f2942 0%, #1e4b75 100%);
  color: #fff;
  padding: 18pt 20pt;
  border-radius: 6pt;
  margin-bottom: 14pt;
}
.title-block h1 {
  font-size: 19pt;
  margin: 0 0 5pt 0;
  line-height: 1.2;
}
.title-block .meta {
  font-size: 9.2pt;
  color: #d6e6f5;
}
.title-block code {
  background: rgba(255, 255, 255, 0.16);
  color: #ffffff;
}
.title-block a {
  color: #93d5ff;
  text-decoration: underline;
}
h2 {
  font-size: 13pt;
  color: #0f2942;
  margin: 14pt 0 5pt 0;
  padding-bottom: 3pt;
  border-bottom: 1.2pt solid #c9d8e6;
  break-after: avoid;
}
h3 {
  font-size: 10.6pt;
  color: #1e4b75;
  margin: 10pt 0 3.5pt 0;
  break-after: avoid;
}
p { margin: 0 0 6pt 0; }
ul, ol { margin: 2pt 0 7pt 0; padding-left: 16pt; }
li { margin-bottom: 2.5pt; }
blockquote {
  margin: 7pt 0;
  padding: 7pt 10pt;
  background: #f0f6fc;
  border-left: 3pt solid #1e4b75;
  border-radius: 0 4pt 4pt 0;
}
blockquote p { margin: 0; }
code {
  font-family: "Consolas", "Liberation Mono", monospace;
  font-size: 8.6pt;
  background: #eef3f7;
  padding: 1pt 3pt;
  border-radius: 2.5pt;
}
pre {
  background: #f5f7fa;
  border: 0.6pt solid #d4dde6;
  border-radius: 4pt;
  padding: 7pt 9pt;
  font-size: 8.2pt;
  line-height: 1.35;
  overflow-x: auto;
  break-inside: avoid;
}
pre code { background: none; padding: 0; }
.eq {
  text-align: center;
  margin: 7pt 0;
  padding: 6pt;
  background: #f8fafc;
  border: 0.5pt solid #dce4ec;
  border-radius: 4pt;
  font-family: "Times New Roman", Georgia, serif;
  font-size: 10.5pt;
  break-inside: avoid;
}
.frac {
  display: inline-flex;
  flex-direction: column;
  vertical-align: middle;
  text-align: center;
  font-size: 9pt;
  margin: 0 2pt;
}
.frac .num { border-bottom: 0.7pt solid #111; padding: 0 3pt; }
.frac .den { padding: 0 3pt; }
.table-wrap { margin: 7pt 0 9pt 0; break-inside: avoid; }
.tbl-cap { font-size: 8.8pt; font-weight: 700; color: #0f2942; margin-bottom: 3pt; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 8.6pt;
  line-height: 1.3;
}
th {
  background: #e9f0f7;
  color: #0f2942;
  font-weight: 700;
  text-align: left;
  padding: 4pt 5pt;
  border-top: 1pt solid #8aa4bd;
  border-bottom: 0.8pt solid #8aa4bd;
}
td {
  padding: 3.5pt 5pt;
  border-bottom: 0.4pt solid #d9e2ea;
  vertical-align: top;
}
tr:nth-child(even) td { background: #fafcff; }
figure {
  margin: 8pt 0 10pt 0;
  text-align: center;
  break-inside: avoid;
}
figure img {
  max-width: 96%;
  max-height: 230pt;
  object-fit: contain;
  border: 0.5pt solid #d4dde6;
  border-radius: 4pt;
}
figcaption {
  font-size: 8.5pt;
  color: #4b5d70;
  margin-top: 3pt;
}
"""


def render_pdf(md_path: Path, pdf_path: Path, *, ieee: bool) -> None:
    chrome = find_chrome()
    title, meta, body = md_to_html_blocks(md_path.read_text(encoding="utf-8"), md_path.parent, ieee=ieee)
    css = IEEE_CSS if ieee else GUIDE_CSS
    inner = f"<div class='columns'>{body}</div>" if ieee else body
    full_html = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title><style>{css}</style></head><body>"
        f"<div class='title-block'><h1>{html.escape(title)}</h1><div class='meta'>{meta}</div></div>"
        f"{inner}</body></html>"
    )
    html_tmp = pdf_path.with_suffix(".tmp.html")
    html_tmp.write_text(full_html, encoding="utf-8")

    # Chrome on Windows needs Windows paths
    use_win = str(chrome).startswith("/mnt/")
    pdf_arg = to_windows_path(pdf_path) if use_win else str(pdf_path.resolve())
    html_arg = ("file:///" + to_windows_path(html_tmp).replace("\\", "/")) if use_win else html_tmp.resolve().as_uri()

    cmd = [
        str(chrome),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_arg}",
        html_arg,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    html_tmp.unlink(missing_ok=True)
    if res.returncode != 0 or not pdf_path.is_file():
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Failed to build {pdf_path}")
    print(f"Built {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


def main() -> None:
    targets = [
        (ROOT / "reports" / "paper" / "MTP_Phase2_Paper.md", ROOT / "reports" / "paper" / "MTP_Phase2_Paper.pdf", True),
    ]
    for name in ("PROJECT_GUIDE.md", "PROJECT_REPORT.md"):
        p = ROOT / name
        if p.is_file():
            targets.append((p, p.with_suffix(".pdf"), False))
    for md_p, pdf_p, is_ieee in targets:
        render_pdf(md_p, pdf_p, ieee=is_ieee)


if __name__ == "__main__":
    main()
