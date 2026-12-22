"""Build the 10-slide 16:9 Discussion 2 presentation (HTML + PDF).

Embeds real Phase 2 figures from reports/figures/ and exports a crisp 16:9
widescreen PDF via headless Chrome.

Run from the repository root::

    python3 scripts/build_presentation.py
"""

from __future__ import annotations

import base64
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "presentation"
HTML_OUT = OUT_DIR / "PERSIST_MTP_Presentation.html"
PDF_OUT = OUT_DIR / "PERSIST_MTP_Presentation.pdf"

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
    raise FileNotFoundError("Chrome/Edge not found for PDF export.")


def to_windows_path(p: Path) -> str:
    resolved = str(p.resolve())
    if resolved.startswith("/mnt/"):
        drive = resolved[5].upper()
        rest = resolved[6:].replace("/", "\\")
        return f"{drive}:{rest}"
    return subprocess.check_output(["wslpath", "-w", resolved], text=True).strip()


def b64_img(rel_path: str) -> str:
    p = ROOT / rel_path
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def build_html() -> str:
    fig_comp = b64_img("reports/figures/phase2_comparison.png")
    fig_conf = b64_img("reports/figures/phase2_conflict_diagnostics.png")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>PERSIST-MTP — AIE417 Phase 2 Presentation</title>
<style>
  @page {{
    size: 13.333in 7.5in;
    margin: 0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    background: #0d1b2a;
    color: #1b263b;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .slide {{
    width: 13.333in;
    height: 7.5in;
    padding: 0.55in 0.68in 0.5in 0.68in;
    background: #ffffff;
    position: relative;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
    display: flex;
    flex-direction: column;
  }}
  .slide:last-child {{ page-break-after: auto; break-after: auto; }}
  .slide.hero {{
    background: linear-gradient(135deg, #0b1f3a 0%, #163b66 55%, #1f5c8f 100%);
    color: #ffffff;
    justify-content: center;
  }}
  .hero .eyebrow {{
    font-size: 14pt;
    letter-spacing: 2pt;
    text-transform: uppercase;
    color: #7cc4fa;
    font-weight: 700;
    margin-bottom: 18pt;
  }}
  .hero h1 {{
    font-size: 40pt;
    line-height: 1.12;
    font-weight: 800;
    margin-bottom: 16pt;
    max-width: 11.2in;
  }}
  .hero .subtitle {{
    font-size: 18pt;
    line-height: 1.38;
    color: #dceefb;
    max-width: 10.4in;
    margin-bottom: 34pt;
  }}
  .hero .meta-row {{
    display: flex;
    gap: 28pt;
    font-size: 13pt;
    color: #b6d9f7;
    border-top: 1pt solid rgba(255,255,255,0.22);
    padding-top: 16pt;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 2.2pt solid #163b66;
    padding-bottom: 8pt;
    margin-bottom: 18pt;
  }}
  .header h2 {{
    font-size: 24pt;
    color: #0b1f3a;
    font-weight: 800;
  }}
  .header .tag {{
    font-size: 11pt;
    color: #1f5c8f;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1pt;
  }}
  .footer {{
    position: absolute;
    bottom: 0.24in;
    left: 0.68in;
    right: 0.68in;
    display: flex;
    justify-content: space-between;
    font-size: 9.5pt;
    color: #6b7c93;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24pt;
    flex: 1;
    align-items: start;
  }}
  .grid-60-40 {{
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 22pt;
    flex: 1;
    align-items: start;
  }}
  .grid-3 {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 16pt;
  }}
  .card {{
    background: #f5f8fc;
    border: 1pt solid #d8e3ef;
    border-radius: 8pt;
    padding: 14pt 16pt;
  }}
  .card.accent {{
    background: #edf5ff;
    border-left: 4pt solid #1f5c8f;
  }}
  .card.good {{
    background: #eefaf2;
    border-left: 4pt solid #1e874b;
  }}
  .card.warn {{
    background: #fff7eb;
    border-left: 4pt solid #d47b16;
  }}
  .card h3 {{
    font-size: 14pt;
    color: #0b1f3a;
    margin-bottom: 7pt;
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14pt;
    margin-bottom: 16pt;
  }}
  .kpi {{
    background: #0b1f3a;
    color: #fff;
    border-radius: 8pt;
    padding: 12pt 14pt;
    text-align: center;
  }}
  .kpi.green {{ background: #156d3d; }}
  .kpi.blue {{ background: #1b4f82; }}
  .kpi .val {{ font-size: 22pt; font-weight: 800; line-height: 1.1; }}
  .kpi .lbl {{ font-size: 9.5pt; color: #d5e6f7; margin-top: 4pt; }}
  p, li {{ font-size: 13pt; line-height: 1.42; }}
  ul {{ padding-left: 18pt; }}
  li {{ margin-bottom: 6pt; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11.5pt;
    margin-top: 4pt;
  }}
  th {{
    background: #0b1f3a;
    color: #ffffff;
    text-align: left;
    padding: 7pt 9pt;
    font-weight: 700;
  }}
  td {{
    padding: 6.5pt 9pt;
    border-bottom: 0.7pt solid #d7e0ea;
  }}
  tr:nth-child(even) td {{ background: #f7faff; }}
  tr.highlight td {{ background: #e6f6ec; font-weight: 700; color: #0c4724; }}
  tr.neg td {{ background: #fff1f0; color: #8c2318; }}
  .eq-box {{
    background: #0b1f3a;
    color: #ffffff;
    border-radius: 6pt;
    padding: 9pt 12pt;
    font-family: "Times New Roman", Georgia, serif;
    font-size: 14pt;
    text-align: center;
    margin: 7pt 0;
  }}
  .fig-box {{
    text-align: center;
    background: #fff;
    border: 1pt solid #d8e3ef;
    border-radius: 8pt;
    padding: 8pt;
  }}
  .fig-box img {{
    max-width: 100%;
    max-height: 4.35in;
    object-fit: contain;
  }}
  .fig-cap {{
    font-size: 10pt;
    color: #4f6278;
    margin-top: 5pt;
  }}
  code {{
    font-family: "Consolas", monospace;
    font-size: 11pt;
    background: #e9eff6;
    padding: 1pt 4pt;
    border-radius: 3pt;
    color: #0b1f3a;
  }}
  .pill {{
    display: inline-block;
    padding: 2pt 8pt;
    border-radius: 99pt;
    font-size: 10pt;
    font-weight: 700;
  }}
  .pill.green {{ background: #d6f5e3; color: #116634; }}
  .pill.amber {{ background: #fdebd0; color: #9c5700; }}
  .pill.red {{ background: #fadbd8; color: #922b21; }}
</style>
</head>
<body>

<!-- SLIDE 1: TITLE -->
<section class="slide hero">
  <div class="eyebrow">AIE417 / AIE418 · Selected Topics in AI · Final Project Defense</div>
  <h1>PERSIST-MTP: Persistence-Aware Selective Gradient Projection for Multi-Token Prediction</h1>
  <div class="subtitle">
    A controlled 8-condition × 3-seed study on GPT-2 (124M) &amp; WikiText-2 — diagnosing late-layer gradient conflict,
    norm-balanced auxiliary weighting, and Fast Attention (SDPA) inference acceleration.
  </div>
  <div class="meta-row">
    <div><strong>Team:</strong> AIE417 MTP Research Team</div>
    <div><strong>Models:</strong> 22 Trained Checkpoints (3 Seeds)</div>
    <div><strong>Bonus:</strong> Fast Attention (1.18× Lossless)</div>
    <div><strong>Date:</strong> December 2026</div>
  </div>
</section>

<!-- SLIDE 2: PHASE 1 RECAP & MOTIVATION -->
<section class="slide">
  <div class="header">
    <h2>1. Motivation &amp; Phase 1 Findings</h2>
    <div class="tag">Why Standard MTP Struggled</div>
  </div>
  <div class="grid-2">
    <div>
      <div class="card warn" style="margin-bottom:14pt;">
        <h3>Phase 1 Baseline Gap (GPT-2 124M, 1 Epoch, WikiText-2)</h3>
        <ul>
          <li><strong>Base NTP</strong> beat <strong>Standard 2-head MTP</strong> on every quality metric.</li>
          <li>Validation PPL: <strong>24.53</strong> (Base) vs. <strong>25.94</strong> (MTP, +5.76% worse).</li>
          <li>Top-1 Accuracy: <strong>41.12%</strong> vs. <strong>40.63%</strong> (−0.49 pp).</li>
          <li>Training cost: <strong>+20.55% time</strong> and <strong>+34.33% peak VRAM</strong> for only +0.47% params.</li>
        </ul>
      </div>
      <div class="card accent">
        <h3>Target Metric for Phase 2</h3>
        <p>Improve <strong>primary-head (+1) validation &amp; test perplexity</strong> over Standard MTP under an identical 1-epoch compute budget, while tracking per-layer gradient conflict and overhead honestly.</p>
      </div>
    </div>
    <div>
      <div class="card" style="height:100%;">
        <h3>Phase 1 Gradient Conflict Discovery</h3>
        <p style="margin-bottom:10pt;">Measuring cosine similarity between primary (+1) and auxiliary (+2) gradients per Transformer block revealed a clear depth trend:</p>
        <table>
          <thead><tr><th>Transformer Layers</th><th>Mean Cosine</th><th>Conflict Rate</th></tr></thead>
          <tbody>
            <tr><td>Early Blocks (0–7)</td><td>+0.33 to +0.49</td><td>0% (aligned)</td></tr>
            <tr><td>Block 8</td><td>+0.195</td><td>0%</td></tr>
            <tr><td>Block 9–10</td><td>+0.139 → +0.047</td><td>20% → 60%</td></tr>
            <tr class="neg"><td>Final Block (11)</td><td>−0.104 (Phase 1) / −0.664 (Phase 2)</td><td>80% → 100%</td></tr>
          </tbody>
        </table>
        <p style="margin-top:10pt; font-size:12pt; color:#334e68;">
          <strong>Hypothesis:</strong> The auxiliary (+2) objective repeatedly pushes late shared layers in a direction opposing the primary (+1) head.
        </p>
      </div>
    </div>
  </div>
  <div class="footer"><span>PERSIST-MTP · AIE417 Final Project</span><span>Slide 2 / 11</span></div>
</section>

<!-- SLIDE 3: METHOD -->
<section class="slide">
  <div class="header">
    <h2>2. Proposed Method: PERSIST-MTP + Norm-Balanced Weighting</h2>
    <div class="tag">What Changed &amp; Why</div>
  </div>
  <div class="grid-2">
    <div>
      <div class="card" style="margin-bottom:12pt;">
        <h3>1. Persistence-Gated Conflict Monitor</h3>
        <p>Track primary–auxiliary gradient cosine per late block (blocks 8–11) over a FIFO window (<i>w</i> = 50):</p>
        <div class="eq-box">c<sub>ℓ</sub>(t) = ⟨g<sub>ℓ</sub><sup>p</sup>, g<sub>ℓ</sub><sup>a</sup>⟩ / (‖g<sub>ℓ</sub><sup>p</sup>‖<sub>2</sub> ‖g<sub>ℓ</sub><sup>a</sup>‖<sub>2</sub> + ε)</div>
        <p>Flag layer ℓ as <strong>persistently conflicted</strong> only if rolling mean μ<sub>ℓ</sub>(t) &lt; 0 for <i>c</i> = 3 consecutive checks (avoids single-batch noise).</p>
      </div>
      <div class="card">
        <h3>2. Asymmetric Selective Projection</h3>
        <p>Only when persistently conflicted <em>and</em> ⟨g<sub>ℓ</sub><sup>a</sup>, g<sub>ℓ</sub><sup>p</sup>⟩ &lt; 0, project <strong>only the auxiliary gradient</strong>:</p>
        <div class="eq-box">g̃<sub>ℓ</sub><sup>a</sup> = g<sub>ℓ</sub><sup>a</sup> − (⟨g<sub>ℓ</sub><sup>a</sup>, g<sub>ℓ</sub><sup>p</sup>⟩ / ‖g<sub>ℓ</sub><sup>p</sup>‖<sub>2</sub><sup>2</sup>) · g<sub>ℓ</sub><sup>p</sup></div>
        <p>Primary gradient g<sub>ℓ</sub><sup>p</sup> is <strong>never</strong> altered or down-weighted.</p>
      </div>
    </div>
    <div>
      <div class="card good" style="margin-bottom:12pt;">
        <h3>3. Norm-Balanced Auxiliary Weighting (Phase 2b)</h3>
        <p>Because the +2 head has higher loss (~5.3 vs ~3.0), its raw gradient norm dominates at fixed λ = 0.5. We balance global gradient L<sub>2</sub> norms each step:</p>
        <div class="eq-box">λ<sub>t</sub> = clip( ‖g<sub>p</sub>‖<sub>2</sub> / (‖g<sub>a</sub>‖<sub>2</sub> + ε), &nbsp;0.05, &nbsp;2.0 )</div>
        <p>Effective mean weight settles at <strong>λ ≈ 0.32–0.34</strong> — stopping the +2 task from drowning out the +1 head.</p>
      </div>
      <div class="card accent">
        <h3>How PERSIST-MTP Differs from Prior Work</h3>
        <ul>
          <li><strong>vs. PCGrad:</strong> Persistence-gated &amp; late-layer selective, not every batch.</li>
          <li><strong>vs. CAGrad:</strong> Asymmetric — never compromises primary (+1) gradient.</li>
          <li><strong>Zero Inference Overhead:</strong> Auxiliary head &amp; projection are training-only.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer"><span>PERSIST-MTP · AIE417 Final Project</span><span>Slide 3 / 11</span></div>
</section>

<!-- SLIDE 4: CONTROLLED EXPERIMENTAL SETUP -->
<section class="slide">
  <div class="header">
    <h2>3. Controlled Experimental Setup</h2>
    <div class="tag">Fair, Reproducible Protocol</div>
  </div>
  <div class="grid-2">
    <div class="card">
      <h3>Matched Hyperparameters &amp; Budget</h3>
      <table>
        <tbody>
          <tr><td><strong>Dataset</strong></td><td>WikiText-2 Raw (<code>Salesforce/wikitext</code>)</td></tr>
          <tr><td><strong>Splits (Block 256)</strong></td><td>9,486 train / 980 val / 1,123 test blocks</td></tr>
          <tr><td><strong>Backbone</strong></td><td>Fresh pretrained GPT-2 (124M, 12 blocks, d=768)</td></tr>
          <tr><td><strong>MTP Head (+2)</strong></td><td>Zero-init <code>ResidualHead</code> (+590,592 params, tied LM head)</td></tr>
          <tr><td><strong>Optimizer</strong></td><td>AdamW, lr = 5e-5, wd = 0.01, batch = 8, FP32</td></tr>
          <tr><td><strong>Budget</strong></td><td>1 epoch (1,185 steps) — identical across all models</td></tr>
          <tr><td><strong>Seeds</strong></td><td><code>42, 123, 7</code> (22 full training jobs on 2× Kaggle T4)</td></tr>
          <tr><td><strong>Evaluation</strong></td><td>Token-weighted primary-head (+1) loss, PPL, top-1</td></tr>
        </tbody>
      </table>
    </div>
    <div class="card">
      <h3>8-Condition Ablation Matrix (22 Runs)</h3>
      <table>
        <thead><tr><th>ID</th><th>Condition</th><th>Seeds</th><th>Role</th></tr></thead>
        <tbody>
          <tr><td><strong>A</strong></td><td>Base NTP</td><td>3</td><td>Next-token baseline</td></tr>
          <tr><td><strong>B</strong></td><td>Standard MTP (λ=0.5)</td><td>3</td><td>Phase 1 MTP baseline</td></tr>
          <tr><td><strong>C</strong></td><td>Immediate PCGrad</td><td>1</td><td>Naive every-step control</td></tr>
          <tr><td><strong>D</strong></td><td>PERSIST-MTP (L8–11)</td><td>3</td><td>Fixed-λ proposal</td></tr>
          <tr><td><strong>E</strong></td><td>PERSIST-MTP (all 12)</td><td>3</td><td>Layer-scope ablation</td></tr>
          <tr><td><strong>G</strong></td><td>MTP + Balanced λ</td><td>3</td><td>Isolates weighting</td></tr>
          <tr class="highlight"><td><strong>H</strong></td><td>PERSIST + Balanced λ</td><td>3</td><td>Best full recipe</td></tr>
          <tr><td><strong>I</strong></td><td>Adam Sign Masking</td><td>3</td><td>Negative control</td></tr>
        </tbody>
      </table>
    </div>
  </div>
  <div class="footer"><span>PERSIST-MTP · AIE417 Final Project</span><span>Slide 4 / 11</span></div>
</section>

<!-- SLIDE 5: REQUIRED 3-MODEL COMPARISON -->
<section class="slide">
  <div class="header">
    <h2>4. Main Three-Model Comparison (3 Seeds)</h2>
    <div class="tag">Required Core Deliverable</div>
  </div>
  <div class="kpi-row">
    <div class="kpi green"><div class="val">−0.58 PPL</div><div class="lbl">Test PPL Gain vs Standard MTP (H vs B)</div></div>
    <div class="kpi blue"><div class="val">±0.009</div><div class="lbl">Tightest Multi-Seed Std (3/3 Seeds Won)</div></div>
    <div class="kpi"><div class="val">42%</div><div class="lbl">Of MTP-vs-NTP Gap Recovered</div></div>
    <div class="kpi blue"><div class="val">0 Extra</div><div class="lbl">Parameters vs Standard MTP (125.03M)</div></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th>Val Loss / PPL (mean ± std)</th>
        <th>Test Loss / PPL (mean ± std)</th>
        <th>Val / Test Top-1</th>
        <th>Train Time (mean)</th>
        <th>Peak VRAM</th>
        <th>Target Metric (Block-11 Cosine / Proj.)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Base NTP (A)</strong></td>
        <td>3.201 / <strong>24.558 ± 0.021</strong></td>
        <td>3.184 / <strong>24.153 ± 0.025</strong></td>
        <td><strong>41.18% / 41.55%</strong></td>
        <td>737 s</td>
        <td>5.49 GB</td>
        <td>N/A (single head)</td>
      </tr>
      <tr>
        <td><strong>Standard MTP (B)</strong></td>
        <td>3.256 / 25.938 ± 0.027</td>
        <td>3.240 / 25.540 ± 0.034</td>
        <td>40.64% / 41.02%</td>
        <td>1,828 s</td>
        <td>6.85 GB</td>
        <td>cos = −0.664 · 0 proj.</td>
      </tr>
      <tr class="highlight">
        <td><strong>Improved MTP (H: PERSIST + Balanced)</strong></td>
        <td>3.233 / <strong>25.363 ± 0.009</strong></td>
        <td>3.217 / <strong>24.959 ± 0.009</strong></td>
        <td><strong>40.85% / 41.21%</strong></td>
        <td><strong>1,701 s</strong></td>
        <td><strong>6.85 GB</strong></td>
        <td><strong>cos = −0.491 · 4,497 proj.</strong></td>
      </tr>
    </tbody>
  </table>
  <div class="card accent" style="margin-top:16pt;">
    <p><strong>Key Takeaway:</strong> Condition <strong>H</strong> improves over Standard MTP on <strong>every seed</strong> (−0.575 val PPL, −0.581 test PPL, +0.19 pp test top-1) with <strong>zero extra parameters or memory</strong> and no wall-clock penalty — while honestly still trailing Base NTP by +0.81 PPL at 124M / 1-epoch scale.</p>
  </div>
  <div class="footer"><span>PERSIST-MTP · AIE417 Final Project</span><span>Slide 5 / 11</span></div>
</section>

<!-- SLIDE 6: ABLATIONS & VISUAL COMPARISON -->
<section class="slide">
  <div class="header">
    <h2>5. Ablations: Isolating Weighting vs. Projection</h2>
    <div class="tag">Paired Per-Seed Analysis</div>
  </div>
  <div class="grid-60-40">
    <div class="fig-box">
      <img src="{fig_comp}" alt="Phase 2 Comparison">
      <div class="fig-cap">Fig 1. Validation PPL, Test PPL, and Peak GPU Memory across all 8 Phase 2 conditions.</div>
    </div>
    <div>
      <div class="card" style="margin-bottom:10pt;">
        <h3>Paired Per-Seed Δ Val PPL (Negative = Better)</h3>
        <table style="font-size:10.5pt;">
          <thead><tr><th>Comparison</th><th>Δ Val PPL</th><th>Verdict</th></tr></thead>
          <tbody>
            <tr class="highlight"><td><strong>G − B</strong> (Weighting alone)</td><td><strong>−0.554 ± 0.023</strong></td><td>Dominant lever</td></tr>
            <tr class="highlight"><td><strong>H − G</strong> (PERSIST on top)</td><td><strong>−0.021 ± 0.013</strong></td><td>Consistent 3/3</td></tr>
            <tr class="highlight"><td><strong>H − B</strong> (Full recipe)</td><td><strong>−0.575 ± 0.025</strong></td><td>Best MTP</td></tr>
            <tr><td><strong>E − B</strong> (All-layer PERSIST)</td><td>−0.049 ± 0.014</td><td>Small win (+1.2GB)</td></tr>
            <tr><td><strong>D − B</strong> (Fixed-λ PERSIST)</td><td>+0.022 ± 0.015</td><td>Neutral</td></tr>
            <tr class="neg"><td><strong>I − B</strong> (Sign mask)</td><td><strong>+0.460 ± 0.042</strong></td><td>Harmful</td></tr>
          </tbody>
        </table>
      </div>
      <div class="card warn">
        <p style="font-size:11.5pt;"><strong>Why D ≈ B mattered:</strong> Directional projection alone couldn't overcome a 1.5× gradient-norm imbalance. Adding norm balancing (G/H) unlocked the full −0.58 PPL gain.</p>
      </div>
    </div>
  </div>
  <div class="footer"><span>PERSIST-MTP · AIE417 Final Project</span><span>Slide 6 / 11</span></div>
</section>

<!-- SLIDE 7: CONFLICT DIAGNOSTICS -->
<section class="slide">
  <div class="header">
    <h2>6. Per-Layer Gradient Conflict Diagnostics</h2>
    <div class="tag">Mechanistic Evidence</div>
  </div>
  <div class="grid-60-40">
    <div class="fig-box">
      <img src="{fig_conf}" alt="Gradient Conflict Diagnostics">
      <div class="fig-cap">Fig 2. Mean primary–auxiliary cosine similarity across Transformer blocks during training (1,185 steps).</div>
    </div>
    <div>
      <div class="card accent" style="margin-bottom:12pt;">
        <h3>Conflict Is Persistent, Not Noise</h3>
        <ul>
          <li>In Standard MTP (B), <strong>Block 11</strong> has mean cosine <strong>−0.6636</strong> and negative dot product on <strong>1,185 / 1,185 steps (100%)</strong>.</li>
          <li>Blocks 8–10 also show negative alignment on 95%–99% of steps.</li>
          <li>Early blocks (0–4) stay positively aligned (+0.02 to +0.13).</li>
        </ul>
      </div>
      <div class="card good">
        <h3>Intervention Reduces Conflict</h3>
        <ul>
          <li><strong>H (PERSIST + Balanced)</strong> improves Block 11 mean cosine from <strong>−0.664 → −0.491</strong>.</li>
          <li><strong>I (Sign Mask)</strong> lowers cosine further (−0.363) but masks <strong>44%</strong> of auxiliary coordinates, destroying useful signal (+0.46 PPL worse).</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer"><span>PERSIST-MTP · AIE417 Final Project</span><span>Slide 7 / 11</span></div>
</section>

<!-- SLIDE 8: BONUS INFERENCE OPTIMIZATION -->
<section class="slide">
  <div class="header">
    <h2>7. Bonus (+5): Alternative LLM Inference Optimization</h2>
    <div class="tag">Fast Attention (SDPA) — Submitted</div>
  </div>
  <div class="grid-2">
    <div>
      <div class="card good" style="margin-bottom:12pt;">
        <h3>Submitted Bonus: Fast Attention (SDPA vs. Eager)</h3>
        <p style="font-size:12pt; margin-bottom:6pt;">Same GPT-2 weights (<strong>SHA-256 verified identical</strong>), 15 prompts, greedy + KV cache, FP32, Tesla T4 (memory-efficient fused kernel):</p>
        <table style="font-size:10.5pt;">
          <thead><tr><th>Budget</th><th>Eager</th><th>SDPA</th><th>Speedup</th><th>Agreement</th></tr></thead>
          <tbody>
            <tr class="highlight"><td>32 tok</td><td>5.69 s · 84.4 t/s</td><td>4.79 s · 100.1 t/s</td><td><strong>1.186×</strong></td><td>100%</td></tr>
            <tr class="highlight"><td>128 tok</td><td>22.65 s · 84.8 t/s</td><td>19.37 s · 99.1 t/s</td><td><strong>1.169×</strong></td><td>100%</td></tr>
            <tr><td>Ctx L=512</td><td>3.98 s · 80.5 t/s</td><td>3.25 s · 98.5 t/s</td><td><strong>1.225×</strong></td><td>100%</td></tr>
            <tr><td>Ctx L=960</td><td>4.11 s · 77.9 t/s</td><td>3.40 s · 94.0 t/s</td><td><strong>1.207×</strong></td><td>100%</td></tr>
          </tbody>
        </table>
        <p style="font-size:11.5pt; margin-top:7pt;"><strong>Quality:</strong> WikiText-2 val PPL <strong>28.7703 = 28.7703 (Δ = 0.0000)</strong>, max |Δlogits| = 6.9×10<sup>−5</sup>, equal peak VRAM (1.778 GB).</p>
      </div>
    </div>
    <div>
      <div class="card warn" style="margin-bottom:12pt;">
        <h3>Attempt 1 (Documented Negative): Speculative Decoding</h3>
        <p style="font-size:12pt; margin-bottom:6pt;"><code>gpt2</code> (124M) target + <code>distilgpt2</code> (82M) draft, 15 prompts, T4:</p>
        <table style="font-size:10.5pt;">
          <thead><tr><th>Budget</th><th>Baseline</th><th>Speculative</th><th>Speedup</th><th>Match</th></tr></thead>
          <tbody>
            <tr class="neg"><td>32 tok</td><td>0.320 s (100 t/s)</td><td>0.550 s (58 t/s)</td><td><strong>0.581×</strong></td><td>15/15</td></tr>
            <tr class="neg"><td>128 tok</td><td>1.249 s (102 t/s)</td><td>1.745 s (73 t/s)</td><td><strong>0.716×</strong></td><td>15/15</td></tr>
          </tbody>
        </table>
        <p style="font-size:11.5pt; margin-top:7pt;"><strong>Why it lost:</strong> At 1.5× draft/target ratio (82M vs 124M) and batch 1, draft overhead exceeds verification savings.</p>
      </div>
      <div class="card accent">
        <h3>FP16 Precision Trade-Off Discovered</h3>
        <p style="font-size:11.5pt;">Matched FP16 gave identical speedup (1.17×–1.20×) on T4 but dropped token agreement to <strong>86.0%</strong> due to rounding near argmax ties → <strong>FP32 SDPA</strong> is the lossless sweet spot.</p>
      </div>
    </div>
  </div>
  <div class="footer"><span>PERSIST-MTP · AIE417 Final Project</span><span>Slide 8 / 11</span></div>
</section>

<!-- SLIDE 9: FINALIZED SCORES MASTER SCORECARD -->
<section class="slide">
  <div class="header">
    <h2>8. Finalized Scores Master Scorecard (All Runs)</h2>
    <div class="tag">Complete Verified Numbers</div>
  </div>
  <div class="grid-60-40">
    <div>
      <table style="font-size:10.4pt;">
        <thead>
          <tr><th>ID</th><th>Condition (3 Seeds)</th><th>Val PPL</th><th>Test PPL</th><th>Test Top-1</th><th>Δ vs B</th></tr>
        </thead>
        <tbody>
          <tr><td><strong>A</strong></td><td>Base NTP</td><td><strong>24.558 ± 0.021</strong></td><td><strong>24.153 ± 0.025</strong></td><td><strong>41.55%</strong></td><td>−1.380</td></tr>
          <tr><td><strong>B</strong></td><td>Standard MTP (λ=0.5)</td><td>25.938 ± 0.027</td><td>25.540 ± 0.034</td><td>41.02%</td><td>0.000</td></tr>
          <tr><td><strong>C</strong></td><td>Immediate PCGrad (s42)</td><td>25.930</td><td>25.520</td><td>41.00%</td><td>+0.020</td></tr>
          <tr><td><strong>D</strong></td><td>PERSIST (L8–11, λ=0.5)</td><td>25.960 ± 0.031</td><td>25.559 ± 0.037</td><td>40.96%</td><td>+0.022</td></tr>
          <tr><td><strong>E</strong></td><td>PERSIST (All 12 layers)</td><td>25.889 ± 0.034</td><td>25.482 ± 0.040</td><td>40.98%</td><td>−0.049</td></tr>
          <tr><td><strong>G</strong></td><td>MTP + Balanced λ</td><td>25.384 ± 0.011</td><td>24.984 ± 0.013</td><td>41.23%</td><td>−0.554</td></tr>
          <tr class="highlight"><td><strong>H</strong></td><td>PERSIST + Balanced λ</td><td><strong>25.363 ± 0.009</strong></td><td><strong>24.959 ± 0.009</strong></td><td><strong>41.21%</strong></td><td><strong>−0.575</strong></td></tr>
          <tr class="neg"><td><strong>I</strong></td><td>Adam Sign Masking</td><td>26.397 ± 0.022</td><td>25.990 ± 0.017</td><td>40.71%</td><td>+0.460</td></tr>
        </tbody>
      </table>
    </div>
    <div>
      <div class="card good" style="margin-bottom:10pt;">
        <h3>Bonus Scorecard (T4, 15 Prompts)</h3>
        <table style="font-size:10pt;">
          <thead><tr><th>Method</th><th>Speedup</th><th>Quality</th></tr></thead>
          <tbody>
            <tr class="highlight"><td><strong>SDPA (32 / 128)</strong></td><td><strong>1.186× / 1.169×</strong></td><td>100% · ΔPPL 0</td></tr>
            <tr class="highlight"><td><strong>SDPA (L=512 / 960)</strong></td><td><strong>1.225× / 1.207×</strong></td><td>100% match</td></tr>
            <tr class="neg"><td>Speculative (32 / 128)</td><td>0.581× / 0.716×</td><td>15/15 exact</td></tr>
          </tbody>
        </table>
      </div>
      <div class="card accent">
        <h3>Standalone HTML Dashboard</h3>
        <p style="font-size:11pt;">All finalized tables, deltas, conflict curves, and links are packaged in <code>FINAL_SUMMARY.html</code> (works offline in any browser).</p>
      </div>
    </div>
  </div>
  <div class="footer"><span>PERSIST-MTP · AIE417 Final Project</span><span>Slide 9 / 11</span></div>
</section>

<!-- SLIDE 9: LIVE DEMO -->
<section class="slide">
  <div class="header">
    <h2>9. Live Demonstration &amp; Reproducible Artifacts</h2>
    <div class="tag">ZeroGPU Gradio Space</div>
  </div>
  <div class="grid-3" style="margin-bottom:18pt;">
    <div class="card good">
      <h3>Live Interactive Demo</h3>
      <p style="font-size:11.5pt; margin-bottom:8pt;"><code>huggingface.co/spaces/AdhamAshraf/persist-mtp-demo</code></p>
      <ul style="font-size:11.5pt;">
        <li><strong>Tab 1:</strong> Side-by-side generation &amp; perplexity for <strong>Base NTP (A)</strong>, <strong>Standard MTP (B)</strong>, and <strong>PERSIST + Balanced (H)</strong> (plus dropdown for D/E/G/I).</li>
        <li><strong>Tab 2:</strong> Live <strong>Fast Attention (SDPA vs Eager)</strong> latency &amp; exact-match benchmark.</li>
      </ul>
    </div>
    <div class="card accent">
      <h3>22 Checkpoints &amp; Logs</h3>
      <p style="font-size:11.5pt; margin-bottom:8pt;"><code>huggingface.co/AdhamAshraf/persist-mtp-checkpoints</code></p>
      <ul style="font-size:11.5pt;">
        <li>All 22 trained <code>.pt</code> checkpoints across seeds 42, 123, 7.</li>
        <li>Full JSON/CSV summaries, per-step conflict logs, and both bonus JSONs.</li>
        <li>Static results viewer: <code>persist-mtp-results</code>.</li>
      </ul>
    </div>
    <div class="card">
      <h3>Public GitHub Repository</h3>
      <p style="font-size:11.5pt; margin-bottom:8pt;"><code>github.com/adhamashraf7788/Multi-Token-Prediction-Speculative-Decoding</code></p>
      <ul style="font-size:11.5pt;">
        <li>Modular code (<code>models/</code>, <code>training/</code>, <code>configs/</code>, <code>tests/</code>).</li>
        <li>Standalone Colab/Kaggle notebooks.</li>
        <li>IEEE 2-column paper (5 pp) + full Project Guide PDF.</li>
      </ul>
    </div>
  </div>
  <div class="card" style="text-align:center; background:#0b1f3a; color:#fff; padding:18pt;">
    <div style="font-size:18pt; font-weight:800; margin-bottom:4pt;">▶ Switching to Live Demo Now</div>
    <div style="font-size:12.5pt; color:#b6d9f7;">Tab 1: Base NTP vs. Standard MTP vs. PERSIST-MTP (H) &nbsp;|&nbsp; Tab 2: Eager vs. SDPA Fast Attention</div>
  </div>
  <div class="footer"><span>PERSIST-MTP · AIE417 Final Project</span><span>Slide 10 / 11</span></div>
</section>

<!-- SLIDE 10: CONCLUSION & Q&A -->
<section class="slide">
  <div class="header">
    <h2>10. Conclusions, Limitations &amp; Q&amp;A</h2>
    <div class="tag">Summary</div>
  </div>
  <div class="grid-2">
    <div class="card good">
      <h3>Key Conclusions</h3>
      <ul>
        <li><strong>Diagnosis works:</strong> Late-layer primary/auxiliary conflict in MTP is persistent (100% of steps in block 11, mean cosine −0.664).</li>
        <li><strong>Magnitude + Direction together:</strong> Norm-balanced weighting (G: −0.554 PPL) + persistence-gated projection (H: extra −0.021 PPL) achieves <strong>24.959 ± 0.009</strong> test PPL vs. <strong>25.540</strong> Standard MTP across all 3 seeds.</li>
        <li><strong>Negative results documented rigorously:</strong> Fixed-λ PERSIST (D neutral), sign masking (I harmful), speculative decoding (0.58×–0.72× slower).</li>
        <li><strong>Bonus win:</strong> Fast Attention (SDPA) gives a free, lossless <strong>1.17×–1.23×</strong> inference speedup (ΔPPL = 0.0000).</li>
      </ul>
    </div>
    <div>
      <div class="card warn" style="margin-bottom:14pt;">
        <h3>Honest Limitations</h3>
        <ul>
          <li>Best MTP (H) still trails Base NTP by <strong>+0.805 PPL</strong> — consistent with Gloeckle et al. (2024), where MTP benefits emerge at multi-billion parameter scale and longer schedules.</li>
          <li>Evaluated on one dataset (WikiText-2), one model size (124M), 1 epoch, and greedy decoding.</li>
          <li>Two-head MTP training costs ~2.4× Base NTP wall time due to extra backward passes.</li>
        </ul>
      </div>
      <div class="card" style="text-align:center; background:#0b1f3a; color:#fff; padding:16pt;">
        <div style="font-size:22pt; font-weight:800;">Thank You — Questions?</div>
        <div style="font-size:11.5pt; color:#b6d9f7; margin-top:4pt;">Ready to defend code, math, ablations, and live demo</div>
      </div>
    </div>
  </div>
  <div class="footer"><span>PERSIST-MTP · AIE417 Final Project</span><span>Slide 11 / 11</span></div>
</section>

</body>
</html>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(build_html(), encoding="utf-8")
    print(f"Wrote {HTML_OUT} ({HTML_OUT.stat().st_size:,} bytes)")

    chrome = find_chrome()
    use_win = str(chrome).startswith("/mnt/")
    pdf_arg = to_windows_path(PDF_OUT) if use_win else str(PDF_OUT.resolve())
    html_arg = ("file:///" + to_windows_path(HTML_OUT).replace("\\", "/")) if use_win else HTML_OUT.resolve().as_uri()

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
    if res.returncode != 0 or not PDF_OUT.is_file():
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError("Failed to export presentation PDF.")
    print(f"Built {PDF_OUT} ({PDF_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
