"""
MTP Phase 2 Demo — Gradio Space
Tab 1: Compares Base NTP (A), Standard MTP (B), and Improved MTP (H: PERSIST + Balanced,
       with optional selector for D/E/G/I) loaded from Hugging Face Hub.
Tab 2: Bonus — Fast Attention (PyTorch SDPA fused kernels vs Eager attention) live
       latency, throughput, speedup, and exact-token agreement benchmark.

Defaults work out of the box for the public checkpoint repo:
  HF_REPO_ID = "AdhamAshraf/persist-mtp-checkpoints"
Override via Space settings (Variables and Secrets):
- HF_REPO_ID: your HF repo id (e.g. "username/mtp-phase2-checkpoints")
- HF_TOKEN: your HF read token (only needed if the checkpoint repo is private)

ZeroGPU notes: CUDA is only visible inside @spaces.GPU functions, so all checkpoints are
prepared on CPU first (downloading/loading never consumes GPU quota) and only the actual
generation + perplexity pass runs on the GPU.
"""

import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, AutoTokenizer
from huggingface_hub import hf_hub_download
import gradio as gr
import spaces

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HF_REPO_ID = os.getenv("HF_REPO_ID", "AdhamAshraf/persist-mtp-checkpoints")
HF_TOKEN = os.getenv("HF_TOKEN", None)

DEVICE = "cpu"
BLOCK_SIZE = 256
IGNORE_INDEX = -100
MAX_NEW_TOKENS = 48

CKPT_MAP = {
    "Base NTP": "checkpoints/A_base_ntp.pt",
    "Standard MTP": "checkpoints/B_standard_mtp.pt",
    "H: PERSIST-MTP + Balanced (Best)": "checkpoints/H_persist_balanced.pt",
    "D: PERSIST-MTP (Fixed λ=0.5)": "checkpoints/D_persist_mtp.pt",
    "E: PERSIST-MTP (All 12 Layers)": "checkpoints/E_persist_all_layers.pt",
    "G: Balanced Weighting Only": "checkpoints/G_mtp_balanced.pt",
    "I: Sign Mask (Neg. Control)": "checkpoints/I_sign_mask.pt",
}

IMPROVED_CHOICES = [
    "H: PERSIST-MTP + Balanced (Best)",
    "D: PERSIST-MTP (Fixed λ=0.5)",
    "E: PERSIST-MTP (All 12 Layers)",
    "G: Balanced Weighting Only",
    "I: Sign Mask (Neg. Control)",
]

VAL_SNIPPET = (
    "The quick brown fox jumps over the lazy dog. "
    "In a quiet village, the people gathered to celebrate the harvest festival. "
    "Children played in the fields while elders shared stories of the past. "
    "The sun set behind the hills, painting the sky in shades of orange and pink."
)


# ---------------------------------------------------------------------------
# Model definitions (must match training code)
# ---------------------------------------------------------------------------
class CausalLMOutput:
    def __init__(self, logits, loss=None):
        self.logits = logits
        self.loss = loss


class ResidualHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.fc = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, hidden):
        return hidden + F.gelu(self.fc(hidden))


class BaseNTP(nn.Module):
    def __init__(self, gpt2):
        super().__init__()
        self.transformer = gpt2.transformer
        self.lm_head = gpt2.lm_head
        self.config = gpt2.config
        self.lm_head.weight = self.transformer.wte.weight

    @classmethod
    def from_pretrained_with_ckpt(cls, ckpt_path, device):
        base = GPT2LMHeadModel.from_pretrained("gpt2")
        model = cls(base).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        return model

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        hidden = self.transformer(
            input_ids=input_ids, attention_mask=attention_mask, **kwargs
        ).last_hidden_state
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=IGNORE_INDEX,
            )
        return CausalLMOutput(logits=logits, loss=loss)


class GPT2MTP(nn.Module):
    def __init__(self, gpt2, k=2):
        super().__init__()
        self.backbone = gpt2.transformer
        self.lm_head = gpt2.lm_head
        self.config = gpt2.config
        hidden_size = gpt2.config.n_embd
        self.extra = nn.ModuleList([ResidualHead(hidden_size) for _ in range(k - 1)])
        self.k = k
        self.lm_head.weight = self.backbone.wte.weight

    @classmethod
    def from_pretrained_with_ckpt(cls, ckpt_path, device, k=2):
        base = GPT2LMHeadModel.from_pretrained("gpt2")
        model = cls(base, k=k).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        return model

    def forward(self, input_ids, attention_mask=None, **kwargs):
        hidden = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask, **kwargs
        ).last_hidden_state
        outputs = [self.lm_head(hidden)]
        for block in self.extra:
            outputs.append(self.lm_head(block(hidden)))
        return outputs


# ---------------------------------------------------------------------------
# Model loader (lazy, cached on CPU)
# ---------------------------------------------------------------------------
_models = {}
_bonus_models = {}
_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained("gpt2")
        _tokenizer.pad_token = _tokenizer.eos_token
    return _tokenizer


def load_model(name):
    if name in _models:
        return _models[name]
    if HF_REPO_ID == "":
        raise ValueError("HF_REPO_ID not set. Configure it in Space Settings -> Variables.")
    ckpt_name = CKPT_MAP[name]
    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=ckpt_name,
        repo_type="model",
        token=HF_TOKEN,
    )
    if name == "Base NTP":
        model = BaseNTP.from_pretrained_with_ckpt(path, "cpu")
    else:
        model = GPT2MTP.from_pretrained_with_ckpt(path, "cpu", k=2)
    _models[name] = model
    return model


def load_bonus_models():
    if "eager" not in _bonus_models:
        _bonus_models["eager"] = GPT2LMHeadModel.from_pretrained(
            "gpt2", attn_implementation="eager"
        ).eval()
    if "sdpa" not in _bonus_models:
        _bonus_models["sdpa"] = GPT2LMHeadModel.from_pretrained(
            "gpt2", attn_implementation="sdpa"
        ).eval()
    return _bonus_models["eager"], _bonus_models["sdpa"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_text(model, tokenizer, prompt, max_new_tokens=MAX_NEW_TOKENS):
    """Greedy decoding with the KV cache for BaseNTP / GPT2MTP."""
    model.eval()
    transformer = model.transformer if isinstance(model, BaseNTP) else model.backbone
    lm_head = model.lm_head
    enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    generated = enc.input_ids
    next_input = generated
    past_key_values = None
    for _ in range(max_new_tokens):
        out = transformer(input_ids=next_input, past_key_values=past_key_values, use_cache=True)
        past_key_values = out.past_key_values
        logits = lm_head(out.last_hidden_state[:, -1:, :])
        next_tok = logits.argmax(dim=-1)
        generated = torch.cat([generated, next_tok], dim=1)
        if next_tok.item() == tokenizer.eos_token_id:
            break
        next_input = next_tok
    return tokenizer.decode(generated[0], skip_special_tokens=True)


@torch.no_grad()
def compute_perplexity(model, tokenizer, text):
    enc = tokenizer(text, return_tensors="pt").to(DEVICE)
    input_ids = enc.input_ids
    if isinstance(model, BaseNTP):
        out = model(input_ids, labels=input_ids)
        loss = out.loss
    else:
        outs = model(input_ids)
        logits = outs[0]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=IGNORE_INDEX,
        )
    ppl = math.exp(float(loss.item()))
    return round(float(loss.item()), 4), round(ppl, 2)


# ---------------------------------------------------------------------------
# Tab 1: Three-model comparison
# ---------------------------------------------------------------------------
def compare_models(prompt, improved_variant):
    if not prompt or not prompt.strip():
        return "Please enter a prompt.", "", "", "", "-", "-", "-"
    get_tokenizer()
    load_errors = {}
    targets = ["Base NTP", "Standard MTP", improved_variant]
    for name in targets:
        try:
            load_model(name)
        except Exception as e:
            load_errors[name] = str(e)
    return _compare_on_gpu(prompt, improved_variant, load_errors)


@spaces.GPU(duration=60)
def _compare_on_gpu(prompt, improved_variant, load_errors):
    global DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = get_tokenizer()
    results = {}
    targets = ["Base NTP", "Standard MTP", improved_variant]
    for name in targets:
        if name in load_errors:
            results[name] = (f"Error loading {name}: {load_errors[name]}", None, None)
            continue
        try:
            model = _models[name].to(DEVICE)
            gen = generate_text(model, tokenizer, prompt)
            loss, ppl = compute_perplexity(model, tokenizer, VAL_SNIPPET)
            results[name] = (gen, loss, ppl)
        except Exception as e:
            results[name] = (f"Error generating with {name}: {e}", None, None)
        finally:
            if name in _models:
                _models[name].to("cpu")
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    DEVICE = "cpu"

    base_gen, base_loss, base_ppl = results.get("Base NTP", ("", None, None))
    mtp_gen, mtp_loss, mtp_ppl = results.get("Standard MTP", ("", None, None))
    imp_gen, imp_loss, imp_ppl = results.get(improved_variant, ("", None, None))

    summary_lines = []
    if base_ppl is not None:
        summary_lines.append(f"- **Base NTP (A):** val_loss={base_loss}, PPL={base_ppl}")
    if mtp_ppl is not None:
        summary_lines.append(f"- **Standard MTP (B):** val_loss={mtp_loss}, PPL={mtp_ppl}")
    if imp_ppl is not None:
        summary_lines.append(f"- **{improved_variant}:** val_loss={imp_loss}, PPL={imp_ppl}")
    summary = "\n".join(summary_lines)

    return (
        summary,
        base_gen,
        mtp_gen,
        imp_gen,
        str(base_loss if base_loss is not None else "-"),
        str(mtp_loss if mtp_loss is not None else "-"),
        str(imp_loss if imp_loss is not None else "-"),
    )


def clear_all():
    return "", "", "", "", "", "", "", ""


# ---------------------------------------------------------------------------
# Tab 2: Bonus — Fast Attention (SDPA vs Eager)
# ---------------------------------------------------------------------------
def run_fast_attention_demo(prompt, max_new_tokens):
    if not prompt or not prompt.strip():
        return "Please enter a prompt.", "", ""
    get_tokenizer()
    load_bonus_models()
    return _run_fast_attention_on_gpu(prompt, int(max_new_tokens))


@spaces.GPU(duration=60)
def _run_fast_attention_on_gpu(prompt, max_new_tokens):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = get_tokenizer()
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    eager = _bonus_models["eager"].to(device)
    sdpa = _bonus_models["sdpa"].to(device)

    def _bench(model):
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        if device == "cuda":
            torch.cuda.synchronize()
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
        else:
            peak_gb = 0.0
        dt = time.perf_counter() - t0
        n_gen = int(out.shape[1] - enc["input_ids"].shape[1])
        return out[0], dt, n_gen, peak_gb

    try:
        # Warm-up
        with torch.no_grad():
            eager.generate(**enc, max_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
            sdpa.generate(**enc, max_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)

        eager_ids, t_eager, n_eager, mem_eager = _bench(eager)
        sdpa_ids, t_sdpa, n_sdpa, mem_sdpa = _bench(sdpa)
    finally:
        eager.to("cpu")
        sdpa.to("cpu")
        if device == "cuda":
            torch.cuda.empty_cache()

    eager_txt = tokenizer.decode(eager_ids, skip_special_tokens=True)
    sdpa_txt = tokenizer.decode(sdpa_ids, skip_special_tokens=True)
    exact = torch.equal(eager_ids, sdpa_ids)
    speedup = t_eager / t_sdpa if t_sdpa > 0 else 0.0
    tps_eager = n_eager / t_eager if t_eager > 0 else 0.0
    tps_sdpa = n_sdpa / t_sdpa if t_sdpa > 0 else 0.0

    report = (
        f"### Live Fast-Attention Benchmark ({device.upper()}, FP32, greedy + KV cache)\n"
        f"| Backend | Latency | Throughput | Peak VRAM | Exact Token Match |\n"
        f"|---|---:|---:|---:|---|\n"
        f"| Eager (baseline) | {t_eager:.3f} s | {tps_eager:.1f} tok/s | {mem_eager:.2f} GB | — |\n"
        f"| **SDPA (fused)** | **{t_sdpa:.3f} s** | **{tps_sdpa:.1f} tok/s** | {mem_sdpa:.2f} GB | **{'100% Match' if exact else 'Differs'}** |\n\n"
        f"**Measured speedup:** `{speedup:.3f}×`"
    )
    return report, eager_txt, sdpa_txt


# ---------------------------------------------------------------------------
# Gradio interface
# ---------------------------------------------------------------------------
with gr.Blocks(title="PERSIST-MTP Phase 2 + Bonus Demo") as demo:
    gr.Markdown(
        "# PERSIST-MTP — Phase 2 & Bonus Live Demo\n"
        "Compare **Base NTP (A)**, **Standard MTP (B)**, and **Improved MTP (H: PERSIST + Balanced)** "
        "trained on WikiText-2, plus a live **Bonus: Fast Attention (SDPA vs Eager)** benchmark."
    )

    with gr.Tab("Phase 2: 3-Model Comparison"):
        with gr.Row():
            prompt_in = gr.Textbox(
                label="Prompt",
                placeholder="Enter a prompt...",
                value="The history of artificial intelligence began in",
                lines=2,
            )
            variant_dd = gr.Dropdown(
                choices=IMPROVED_CHOICES,
                value="H: PERSIST-MTP + Balanced (Best)",
                label="Improved MTP Variant",
            )
        with gr.Row():
            generate_btn = gr.Button("Compare Models", variant="primary")
            clear_btn = gr.Button("Clear")

        gr.Markdown("### Validation Perplexity (fixed snippet, lower is better)")
        summary_out = gr.Markdown()

        with gr.Row():
            base_out = gr.Textbox(label="Base NTP (A) generation", lines=6, interactive=False)
            mtp_out = gr.Textbox(label="Standard MTP (B) generation", lines=6, interactive=False)
            persist_out = gr.Textbox(label="Improved MTP generation", lines=6, interactive=False)

        with gr.Row():
            base_loss_out = gr.Textbox(label="Base NTP val loss", interactive=False)
            mtp_loss_out = gr.Textbox(label="Standard MTP val loss", interactive=False)
            persist_loss_out = gr.Textbox(label="Improved MTP val loss", interactive=False)

        generate_btn.click(
            fn=compare_models,
            inputs=[prompt_in, variant_dd],
            outputs=[
                summary_out,
                base_out,
                mtp_out,
                persist_out,
                base_loss_out,
                mtp_loss_out,
                persist_loss_out,
            ],
        )
        clear_btn.click(
            fn=clear_all,
            inputs=None,
            outputs=[
                prompt_in,
                summary_out,
                base_out,
                mtp_out,
                persist_out,
                base_loss_out,
                mtp_loss_out,
                persist_loss_out,
            ],
        )

    with gr.Tab("Bonus: Fast Attention (SDPA vs Eager)"):
        gr.Markdown(
            "Benchmarks **identical GPT-2 weights** loaded with `attn_implementation='eager'` vs "
            "`attn_implementation='sdpa'` (fused scaled dot-product attention) under greedy decoding."
        )
        with gr.Row():
            bonus_prompt = gr.Textbox(
                label="Prompt",
                value="Machine learning models learn patterns from large amounts of",
                lines=2,
            )
            bonus_tokens = gr.Slider(16, 128, value=64, step=16, label="Max new tokens")
        bonus_btn = gr.Button("Run Eager vs SDPA Benchmark", variant="primary")
        bonus_summary = gr.Markdown()
        with gr.Row():
            eager_out = gr.Textbox(label="Eager attention output", lines=5, interactive=False)
            sdpa_out = gr.Textbox(label="SDPA fused attention output", lines=5, interactive=False)

        bonus_btn.click(
            fn=run_fast_attention_demo,
            inputs=[bonus_prompt, bonus_tokens],
            outputs=[bonus_summary, eager_out, sdpa_out],
        )

if __name__ == "__main__":
    demo.launch()
