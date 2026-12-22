"""Build standalone FINAL_SUMMARY.html with all finalized scores, figures, and links.

Run from repository root::

    python3 scripts/build_final_summary.py
"""

from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "FINAL_SUMMARY.html"


def b64_img(rel_path: str) -> str:
    data = base64.b64encode((ROOT / rel_path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def main() -> None:
    fig_comp = b64_img("reports/figures/phase2_comparison.png")
    fig_conf = b64_img("reports/figures/phase2_conflict_diagnostics.png")

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PERSIST-MTP — Finalized Scores &amp; Project Summary (AIE417/AIE418)</title>
<style>
  :root {{
    --navy: #0b1f3a;
    --blue: #1b4f82;
    --sky: #e8f2fc;
    --green: #146c3b;
    --green-bg: #e7f6ed;
    --red: #9b2226;
    --red-bg: #fdecec;
    --amber-bg: #fff6e6;
    --amber: #b8620a;
    --border: #d5e0ec;
    --text: #1a2533;
    --muted: #52657a;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    background: #f3f6fa;
    color: var(--text);
    line-height: 1.5;
  }}
  .hero {{
    background: linear-gradient(135deg, #0b1f3a 0%, #163b66 55%, #1f5c8f 100%);
    color: #fff;
    padding: 36px 24px 32px;
  }}
  .container {{
    max-width: 1140px;
    margin: 0 auto;
    padding: 0 20px;
  }}
  .eyebrow {{
    font-size: 12px;
    letter-spacing: 1.6px;
    text-transform: uppercase;
    color: #8fd3ff;
    font-weight: 700;
    margin-bottom: 8px;
  }}
  .hero h1 {{
    margin: 0 0 10px;
    font-size: 32px;
    line-height: 1.18;
  }}
  .hero p {{
    margin: 0 0 18px;
    color: #d7e9fa;
    max-width: 900px;
    font-size: 15px;
  }}
  .links-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
  }}
  .btn {{
    display: inline-block;
    padding: 8px 14px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 700;
    text-decoration: none;
    background: rgba(255,255,255,0.14);
    color: #fff;
    border: 1px solid rgba(255,255,255,0.28);
  }}
  .btn.primary {{ background: #1e874b; border-color: #1e874b; }}
  .btn:hover {{ opacity: 0.9; }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 14px;
    margin: -22px auto 26px;
  }}
  .kpi {{
    background: #fff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 4px 12px rgba(11,31,58,0.06);
  }}
  .kpi .val {{ font-size: 26px; font-weight: 800; color: var(--navy); }}
  .kpi.good .val {{ color: var(--green); }}
  .kpi .lbl {{ font-size: 12.5px; color: var(--muted); margin-top: 3px; }}
  .section {{
    background: #fff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 22px 24px;
    margin-bottom: 22px;
    box-shadow: 0 2px 8px rgba(11,31,58,0.04);
  }}
  .section h2 {{
    margin: 0 0 12px;
    font-size: 20px;
    color: var(--navy);
    border-bottom: 2px solid #e4edf6;
    padding-bottom: 8px;
  }}
  .section h3 {{
    margin: 18px 0 8px;
    font-size: 15.5px;
    color: var(--blue);
  }}
  .callout {{
    padding: 13px 16px;
    border-radius: 8px;
    margin: 12px 0;
    font-size: 14px;
  }}
  .callout.good {{ background: var(--green-bg); border-left: 4px solid var(--green); }}
  .callout.info {{ background: var(--sky); border-left: 4px solid var(--blue); }}
  .callout.warn {{ background: var(--amber-bg); border-left: 4px solid var(--amber); }}
  .table-scroll {{ overflow-x: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13.2px;
    margin-top: 6px;
  }}
  th {{
    background: var(--navy);
    color: #fff;
    text-align: left;
    padding: 9px 10px;
    font-weight: 700;
    white-space: nowrap;
  }}
  td {{
    padding: 8px 10px;
    border-bottom: 1px solid #e3ebf3;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #f8fbff; }}
  tr.win td {{ background: var(--green-bg); font-weight: 700; color: #0e4f2b; }}
  tr.neg td {{ background: var(--red-bg); color: var(--red); }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 99px;
    font-size: 11px;
    font-weight: 700;
    white-space: nowrap;
  }}
  .badge.green {{ background: #d2f4df; color: #0e592f; }}
  .badge.blue {{ background: #dceeff; color: #124678; }}
  .badge.amber {{ background: #fdebd0; color: #8c4d03; }}
  .badge.red {{ background: #fadbd8; color: #8e2319; }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 18px;
  }}
  figure {{
    margin: 0;
    background: #fff;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    text-align: center;
  }}
  figure img {{ max-width: 100%; height: auto; border-radius: 4px; }}
  figcaption {{ font-size: 12.5px; color: var(--muted); margin-top: 8px; }}
  code {{
    font-family: "Consolas", monospace;
    font-size: 12.2px;
    background: #edf2f7;
    padding: 1px 5px;
    border-radius: 4px;
  }}
  footer {{
    text-align: center;
    padding: 22px;
    color: var(--muted);
    font-size: 12.5px;
  }}
</style>
</head>
<body>

<header class="hero">
  <div class="container">
    <div class="eyebrow">AIE417 / AIE418 · Selected Topics in AI · Finalized Results &amp; Summary</div>
    <h1>PERSIST-MTP: Persistence-Aware Selective Gradient Projection for Multi-Token Prediction</h1>
    <p>
      Complete finalized scores across <strong>8 training conditions × 3 seeds (22 trained checkpoints)</strong>
      on GPT-2 (124M) &amp; WikiText-2 Raw, plus <strong>2 inference-acceleration bonus benchmarks</strong>
      (Fast Attention SDPA submitted; Speculative Decoding documented as a negative control).
    </p>
    <div class="links-row">
      <a class="btn primary" href="https://huggingface.co/spaces/AdhamAshraf/persist-mtp-demo" target="_blank">Live ZeroGPU Demo</a>
      <a class="btn" href="https://huggingface.co/AdhamAshraf/persist-mtp-checkpoints" target="_blank">22 Checkpoints &amp; Raw Logs (HF)</a>
      <a class="btn" href="https://github.com/HamdySameh55/MTP-Research" target="_blank">Team GitHub Repo</a>
      <a class="btn" href="https://github.com/adhamashraf7788/Multi-Token-Prediction-Speculative-Decoding" target="_blank">Mirror GitHub Repo</a>
    </div>
  </div>
</header>

<main class="container">
  <section class="kpis">
    <div class="kpi good">
      <div class="val">−0.58 PPL</div>
      <div class="lbl">Test PPL gain: H (24.96) vs Standard MTP (25.54)</div>
    </div>
    <div class="kpi good">
      <div class="val">±0.009</div>
      <div class="lbl">Tightest 3-seed std (H beats B on 3/3 seeds)</div>
    </div>
    <div class="kpi">
      <div class="val">42%</div>
      <div class="lbl">Of MTP-vs-NTP gap recovered (1.39 → 0.81 PPL)</div>
    </div>
    <div class="kpi good">
      <div class="val">1.186×</div>
      <div class="lbl">Bonus Fast Attention (SDPA) speedup, ΔPPL = 0.0000</div>
    </div>
    <div class="kpi">
      <div class="val">22 Runs</div>
      <div class="lbl">8 conditions × seeds {42, 123, 7} on 2× T4</div>
    </div>
  </section>

  <!-- EXECUTIVE SUMMARY -->
  <section class="section">
    <h2>1. Executive Summary</h2>
    <p>
      In <strong>Phase 1</strong>, standard 2-head Multi-Token Prediction (MTP) on GPT-2 (124M, 1 epoch, WikiText-2 Raw)
      underperformed Base Next-Token Prediction (NTP) on every metric (val PPL <code>25.94</code> vs. <code>24.53</code>)
      while costing +20.6% time and +34.3% peak VRAM. A per-layer gradient diagnostic revealed severe directional conflict
      between primary (+1) and auxiliary (+2) gradients in late shared Transformer blocks (block 11 cosine <code>−0.104</code> in Phase 1,
      and <code>−0.6636</code> across 1,185/1,185 steps in Phase 2).
    </p>
    <div class="callout good">
      <strong>Headline Phase 2 Finding:</strong> Combining <strong>norm-balanced auxiliary weighting</strong>
      (<code>λₜ = clip(‖gₚ‖₂ / (‖gₐ‖₂ + ε), 0.05, 2.0)</code>, mean effective weight ≈ <code>0.32–0.34</code>)
      with <strong>persistence-gated selective gradient projection (PERSIST-MTP)</strong> on blocks 8–11
      (<strong>Condition H</strong>) improves Standard MTP from <code>25.938 ± 0.027</code> to
      <code>25.363 ± 0.009</code> val PPL (and <code>25.540</code> → <code>24.959</code> test PPL,
      <strong>−0.575 paired across all 3 seeds</strong>) with zero extra parameters or VRAM.
    </div>
    <div class="callout info">
      <strong>Bonus (+5 Marks) Finding:</strong> <strong>Fast Attention (PyTorch SDPA vs. Eager)</strong> on
      SHA-256-identical GPT-2 weights delivers <strong>1.186× (32 tok)</strong> / <strong>1.169× (128 tok)</strong>
      and up to <strong>1.225× (L=512 context)</strong> end-to-end speedup with <strong>0.0000 PPL difference</strong>
      and <strong>100% greedy token agreement</strong>. Speculative decoding (<code>gpt2</code> + <code>distilgpt2</code>)
      was lossless (15/15) but slower (<code>0.581×–0.716×</code>) due to the small 1.5× draft/target ratio and is documented honestly.
    </div>
  </section>

  <!-- REQUIRED 3-MODEL COMPARISON -->
  <section class="section">
    <h2>2. Finalized Three-Model Comparison (3 Seeds: 42, 123, 7)</h2>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>Val Loss / PPL (mean ± std)</th>
            <th>Test Loss / PPL (mean ± std)</th>
            <th>Val / Test Top-1</th>
            <th>Mean Train Time</th>
            <th>Peak VRAM</th>
            <th>Params</th>
            <th>Target Metric (Block-11 Cosine / Proj.)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Base NTP (A)</strong></td>
            <td>3.201 / <strong>24.558 ± 0.021</strong></td>
            <td>3.184 / <strong>24.153 ± 0.025</strong></td>
            <td><strong>41.18% / 41.55%</strong></td>
            <td>736.9 s</td>
            <td>5.49 GB</td>
            <td>124,439,808</td>
            <td>N/A (single head)</td>
          </tr>
          <tr>
            <td><strong>Standard MTP (B)</strong></td>
            <td>3.256 / 25.938 ± 0.027</td>
            <td>3.240 / 25.540 ± 0.034</td>
            <td>40.64% / 41.02%</td>
            <td>1,827.8 s</td>
            <td>6.85 GB</td>
            <td>125,030,400</td>
            <td>cos = −0.6636 · 0 proj.</td>
          </tr>
          <tr class="win">
            <td><strong>Improved MTP (H: PERSIST + Balanced)</strong></td>
            <td>3.233 / <strong>25.363 ± 0.009</strong></td>
            <td>3.217 / <strong>24.959 ± 0.009</strong></td>
            <td><strong>40.85% / 41.21%</strong></td>
            <td><strong>1,700.6 s</strong></td>
            <td><strong>6.85 GB</strong></td>
            <td>125,030,400</td>
            <td><strong>cos = −0.4908 · 4,497 proj.</strong></td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- ALL 8 CONDITIONS + PAIRED DELTAS -->
  <section class="section">
    <h2>3. Complete 8-Condition Ablation Scorecard</h2>
    <h3>3.1 Multi-Seed Summary (Seeds 42, 123, 7) &amp; Seed-42 Details</h3>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Condition</th>
            <th>Seeds</th>
            <th>Val PPL (mean ± std)</th>
            <th>Test PPL (mean ± std)</th>
            <th>Val Top-1</th>
            <th>Test Top-1</th>
            <th>Train Time</th>
            <th>Peak VRAM</th>
            <th>Proj. Events (s42)</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>A</strong></td><td>Base NTP</td><td>3</td>
            <td><strong>24.558 ± 0.021</strong></td><td><strong>24.153 ± 0.025</strong></td>
            <td><strong>41.18%</strong></td><td><strong>41.55%</strong></td><td>736.9 s</td><td>5.49 GB</td><td>—</td>
            <td><span class="badge blue">Baseline</span></td>
          </tr>
          <tr>
            <td><strong>B</strong></td><td>Standard MTP (fixed λ=0.5)</td><td>3</td>
            <td>25.938 ± 0.027</td><td>25.540 ± 0.034</td>
            <td>40.64%</td><td>41.02%</td><td>1,827.8 s</td><td>6.85 GB</td><td>0</td>
            <td><span class="badge blue">MTP Base</span></td>
          </tr>
          <tr>
            <td><strong>C</strong></td><td>Immediate PCGrad (L8–11)</td><td>1 (42)</td>
            <td>25.930</td><td>25.520</td>
            <td>40.57%</td><td>41.00%</td><td>1,888.8 s</td><td>6.85 GB</td><td>4,601</td>
            <td><span class="badge amber">Neutral</span></td>
          </tr>
          <tr>
            <td><strong>D</strong></td><td>PERSIST-MTP (L8–11, fixed λ)</td><td>3</td>
            <td>25.960 ± 0.031</td><td>25.559 ± 0.037</td>
            <td>40.58%</td><td>40.96%</td><td>1,839.9 s</td><td>6.85 GB</td><td>4,596</td>
            <td><span class="badge amber">Neutral</span></td>
          </tr>
          <tr>
            <td><strong>E</strong></td><td>PERSIST-MTP (all 12 layers)</td><td>3</td>
            <td>25.889 ± 0.034</td><td>25.482 ± 0.040</td>
            <td>40.61%</td><td>40.98%</td><td>1,784.7 s</td><td>8.07 GB</td><td>7,900</td>
            <td><span class="badge green">Small Win</span></td>
          </tr>
          <tr>
            <td><strong>G</strong></td><td>Standard MTP + Balanced λ</td><td>3</td>
            <td>25.384 ± 0.011</td><td>24.984 ± 0.013</td>
            <td>40.86%</td><td>41.23%</td><td>1,696.1 s</td><td>6.85 GB</td><td>0</td>
            <td><span class="badge green">Strong Win</span></td>
          </tr>
          <tr class="win">
            <td><strong>H</strong></td><td>PERSIST-MTP + Balanced λ</td><td>3</td>
            <td><strong>25.363 ± 0.009</strong></td><td><strong>24.959 ± 0.009</strong></td>
            <td><strong>40.85%</strong></td><td><strong>41.21%</strong></td><td>1,700.6 s</td><td>6.85 GB</td><td>4,497</td>
            <td><span class="badge green">Best MTP</span></td>
          </tr>
          <tr class="neg">
            <td><strong>I</strong></td><td>Adam-Aware Sign Masking</td><td>3</td>
            <td>26.397 ± 0.022</td><td>25.990 ± 0.017</td>
            <td>40.35%</td><td>40.71%</td><td>1,677.4 s</td><td>6.85 GB</td><td>4,740</td>
            <td><span class="badge red">Harmful</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <h3>3.2 Paired Per-Seed Deltas (Same Seed; Negative Δ = Better)</h3>
    <div class="table-scroll">
      <table>
        <thead>
          <tr><th>Comparison</th><th>Δ Val PPL (mean ± std)</th><th>Per-Seed (42, 123, 7)</th><th>Interpretation</th></tr>
        </thead>
        <tbody>
          <tr class="win"><td><strong>G − B</strong> (Norm-balanced weighting alone)</td><td><strong>−0.554 ± 0.023</strong></td><td>−0.531, −0.577, −0.554</td><td>Dominant lever across all 3 seeds</td></tr>
          <tr class="win"><td><strong>H − G</strong> (PERSIST projection on top)</td><td><strong>−0.021 ± 0.013</strong></td><td>−0.030, −0.027, −0.006</td><td>Small, consistent refinement (3/3 seeds)</td></tr>
          <tr class="win"><td><strong>H − B</strong> (Full recipe vs Standard MTP)</td><td><strong>−0.575 ± 0.025</strong></td><td>−0.561, −0.604, −0.560</td><td>Best MTP recipe vs Standard MTP</td></tr>
          <tr><td><strong>E − B</strong> (All-layer PERSIST, fixed λ)</td><td>−0.049 ± 0.014</td><td>−0.065, −0.045, −0.037</td><td>Consistent small win (+1.22 GB VRAM)</td></tr>
          <tr><td><strong>D − B</strong> (Fixed-λ PERSIST, L8–11)</td><td>+0.022 ± 0.015</td><td>+0.008, +0.021, +0.038</td><td>Neutral (honest negative for fixed λ)</td></tr>
          <tr class="neg"><td><strong>I − B</strong> (Sign masking ablation)</td><td><strong>+0.460 ± 0.042</strong></td><td>+0.461, +0.418, +0.501</td><td>Harmful (~44% aux coords zeroed)</td></tr>
          <tr><td><strong>H − A</strong> (Best MTP vs Base NTP)</td><td>+0.805 ± 0.034</td><td>—</td><td>Phase 1 gap (1.38) nearly halved, not closed</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- VISUAL FIGURES -->
  <section class="section">
    <h2>4. Visual Results &amp; Gradient Conflict Diagnostics</h2>
    <div class="grid-2">
      <figure>
        <img src="{fig_comp}" alt="Phase 2 Comparison">
        <figcaption><strong>Figure 1.</strong> Validation PPL, Test PPL, and Peak GPU Memory across all 8 Phase 2 conditions.</figcaption>
      </figure>
      <figure>
        <img src="{fig_conf}" alt="Gradient Conflict Diagnostics">
        <figcaption><strong>Figure 2.</strong> Per-layer primary–auxiliary gradient cosine similarity across training (1,185 steps). Block 11 improves from −0.6636 (B) to −0.4908 (H).</figcaption>
      </figure>
    </div>
  </section>

  <!-- BONUS BENCHMARKS -->
  <section class="section">
    <h2>5. Bonus (+5 Marks): Inference Acceleration Benchmarks (T4 GPU, 15 Prompts)</h2>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Technique</th>
            <th>Role</th>
            <th>Setting / Budget</th>
            <th>Baseline</th>
            <th>Optimized</th>
            <th>Speedup</th>
            <th>Peak VRAM</th>
            <th>Quality / Exact Agreement</th>
          </tr>
        </thead>
        <tbody>
          <tr class="win">
            <td><strong>Fast Attention (SDPA vs Eager)</strong></td>
            <td><span class="badge green">Submitted</span></td>
            <td>FP32 · 32 new tok</td>
            <td>5.686 s · 84.4 tok/s</td>
            <td>4.794 s · 100.1 tok/s</td>
            <td><strong>1.186×</strong></td>
            <td>1.771 = 1.771 GB</td>
            <td><strong>100% exact · ΔPPL = 0.0000</strong></td>
          </tr>
          <tr class="win">
            <td><strong>Fast Attention (SDPA vs Eager)</strong></td>
            <td><span class="badge green">Submitted</span></td>
            <td>FP32 · 128 new tok</td>
            <td>22.651 s · 84.8 tok/s</td>
            <td>19.374 s · 99.1 tok/s</td>
            <td><strong>1.169×</strong></td>
            <td>1.778 = 1.778 GB</td>
            <td><strong>100% exact · ΔPPL = 0.0000</strong></td>
          </tr>
          <tr>
            <td><strong>Fast Attention (Context Sweep)</strong></td>
            <td><span class="badge green">Submitted</span></td>
            <td>FP32 · L = 128 / 512 / 960</td>
            <td>3.81 s / 3.98 s / 4.11 s</td>
            <td>3.21 s / 3.25 s / 3.40 s</td>
            <td><strong>1.190× / 1.225× / 1.207×</strong></td>
            <td>1.79 / 1.85 / 1.91 GB</td>
            <td><strong>100% exact token match</strong></td>
          </tr>
          <tr>
            <td><strong>Fast Attention (FP16 Control)</strong></td>
            <td><span class="badge amber">Trade-off</span></td>
            <td>FP16 · 32 / 128 tok</td>
            <td>5.85 s / 22.93 s</td>
            <td>4.88 s / 19.63 s</td>
            <td>1.199× / 1.168×</td>
            <td>1.29 = 1.29 GB</td>
            <td>95.2% / 86.0% token agr. (rounding)</td>
          </tr>
          <tr class="neg">
            <td><strong>Speculative Decoding</strong> (<code>gpt2</code> + <code>distilgpt2</code>)</td>
            <td><span class="badge red">Neg. Attempt</span></td>
            <td>FP32 · 32 / 128 tok</td>
            <td>0.320 s / 1.249 s</td>
            <td>0.550 s / 1.745 s</td>
            <td><strong>0.581× / 0.716×</strong></td>
            <td>0.52 → 0.88 GB</td>
            <td>15/15 exact match (lossless)</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="callout warn" style="margin-top:12px;">
      <strong>Verification Proof:</strong> Eager and SDPA models were SHA-256 hash-verified identical
      (<code>dba84d2c855de566de82c528dfbb95cca860ca1e9fe345cfc0abbb53fb7460af</code>), with WikiText-2 validation
      PPL <code>28.7703</code> vs. <code>28.7703</code> (<code>Δ = 0.0000</code>) and max <code>|Δlogits| = 6.9×10⁻⁵</code>.
    </div>
  </section>
</main>

<footer>
  AIE417 / AIE418 Final Project · PERSIST-MTP + Fast Attention Bonus · Generated from authoritative HF/repo artifacts · December 2026
</footer>

</body>
</html>
"""
    OUT.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
