---
title: PERSIST-MTP Demo
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# MTP Phase 2 Demo — Base NTP vs Standard MTP vs PERSIST-MTP

A Gradio demo comparing three GPT-2 models fine-tuned on WikiText-2:
- **Base NTP** — next-token prediction baseline
- **Standard MTP** — two-head multi-token prediction
- **PERSIST-MTP** — persistence-aware selective gradient projection (the Phase 2 improvement)

Type a prompt and click **Generate** to see all three models complete it side by side
(greedy decoding, 48 new tokens, KV-cached), along with each model's perplexity on a fixed
validation snippet — a live, numbers-backed three-model comparison.

## Hardware: free ZeroGPU

The Space runs on the free **ZeroGPU** tier (no PRO plan needed). Inference happens inside a
`@spaces.GPU` function; checkpoint downloads and model loading happen on CPU first, so they
never consume GPU quota. Generation is light (48 tokens × 3 models per click), so quota use is
minimal; if the quota is exhausted the app falls back to CPU (a few seconds slower per click).

## Checkpoints

Loaded from [`AdhamAshraf/persist-mtp-checkpoints`](https://huggingface.co/AdhamAshraf/persist-mtp-checkpoints):

```
checkpoints/A_base_ntp.pt
checkpoints/B_standard_mtp.pt
checkpoints/D_persist_mtp.pt
```

## Results, paper and code

- Full results (tables, figures, diagnostics): see `reports/` in the source repository
- Source: https://github.com/HamdySameh55/MTP-Research
