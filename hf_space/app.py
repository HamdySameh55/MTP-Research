"""
MTP Phase 2 Demo — Gradio Space
Compares Base NTP, Standard MTP, and PERSIST-MTP checkpoints loaded from Hugging Face Hub.

Defaults work out of the box for the public checkpoint repo:
  HF_REPO_ID = "AdhamAshraf/persist-mtp-checkpoints"
Override via Space settings (Variables and Secrets):
- HF_REPO_ID: your HF repo id (e.g. "username/mtp-phase2-checkpoints")
- HF_TOKEN: your HF read token (only needed if the checkpoint repo is private)

ZeroGPU notes: CUDA is only visible inside @spaces.GPU functions, so all checkpoints are
prepared on CPU first (downloading/loading never consumes GPU quota) and only the actual
generation + perplexity pass runs on the GPU.
"""

import os
import math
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

# Resolved inside the @spaces.GPU function: on ZeroGPU CUDA is not visible at import time.
DEVICE = "cpu"
BLOCK_SIZE = 256
IGNORE_INDEX = -100
MAX_NEW_TOKENS = 48

CKPT_MAP = {
    "Base NTP": "checkpoints/A_base_ntp.pt",
    "Standard MTP": "checkpoints/B_standard_mtp.pt",
    "PERSIST-MTP": "checkpoints/D_persist_mtp.pt",
}

# Fixed validation snippet for perplexity comparison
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
        hidden = self.transformer(input_ids=input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state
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
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state
        outputs = [self.lm_head(hidden)]
        for block in self.extra:
            outputs.append(self.lm_head(block(hidden)))
        return outputs


# ---------------------------------------------------------------------------
# Model loader (lazy, cached)
# ---------------------------------------------------------------------------
_models = {}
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
        raise ValueError("HF_REPO_ID not set. Configure it in Space Settings → Variables.")
    ckpt_name = CKPT_MAP[name]
    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=ckpt_name,
        repo_type="model",
        token=HF_TOKEN,
    )
    if name == "Base NTP":
        model = BaseNTP.from_pretrained_with_ckpt(path, DEVICE)
    else:
        model = GPT2MTP.from_pretrained_with_ckpt(path, DEVICE, k=2)
    _models[name] = model
    return model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_text(model, tokenizer, prompt, max_new_tokens=MAX_NEW_TOKENS):
    """Greedy decoding with the KV cache for BaseNTP / GPT2MTP.

    The demo models wrap a GPT-2 backbone and LM head rather than subclassing
    ``PreTrainedModel``, so we call the backbone directly and reuse its
    ``past_key_values`` instead of re-running the full prefix at every token.
    GPT2MTP's primary head is the same LM head on the shared hidden states.
    """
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
        # primary head only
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
# Gradio interface
# ---------------------------------------------------------------------------
def compare_models(prompt):
    """CPU entry point: prepare checkpoints (downloads never consume GPU quota),
    then hand the actual inference over to the ZeroGPU function below."""
    if not prompt or not prompt.strip():
        return "Please enter a prompt.", "", "", "", "", ""
    get_tokenizer()
    load_errors = {}
    for name in ["Base NTP", "Standard MTP", "PERSIST-MTP"]:
        try:
            load_model(name)  # CPU: download + load weights, cached across clicks
        except Exception as e:
            load_errors[name] = str(e)
    return _compare_on_gpu(prompt, load_errors)


@spaces.GPU(duration=60)
def _compare_on_gpu(prompt, load_errors):
    global DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = get_tokenizer()
    results = {}
    for name in ["Base NTP", "Standard MTP", "PERSIST-MTP"]:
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
            # Keep the CPU cache authoritative: the ZeroGPU device is released
            # after this function returns, so never leave CUDA tensors behind.
            if name in _models:
                _models[name].to("cpu")
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    DEVICE = "cpu"  # CUDA is not visible outside @spaces.GPU on ZeroGPU

    base_gen, base_loss, base_ppl = results.get("Base NTP", ("", None, None))
    mtp_gen, mtp_loss, mtp_ppl = results.get("Standard MTP", ("", None, None))
    persist_gen, persist_loss, persist_ppl = results.get("PERSIST-MTP", ("", None, None))

    # Build comparison summary (the static heading above already labels this block)
    summary_lines = []
    if base_ppl is not None:
        summary_lines.append(f"- Base NTP: val_loss={base_loss}, PPL={base_ppl}")
    if mtp_ppl is not None:
        summary_lines.append(f"- Standard MTP: val_loss={mtp_loss}, PPL={mtp_ppl}")
    if persist_ppl is not None:
        summary_lines.append(f"- PERSIST-MTP: val_loss={persist_loss}, PPL={persist_ppl}")
    summary = "\n".join(summary_lines)

    return summary, base_gen, mtp_gen, persist_gen, str(base_loss or "-"), str(mtp_loss or "-"), str(persist_loss or "-")


def clear_all():
    return "", "", "", "", "", "", "", ""


with gr.Blocks(title="MTP Phase 2 Demo") as demo:
    gr.Markdown("# MTP Phase 2 Demo\n\nCompare **Base NTP**, **Standard MTP**, and **PERSIST-MTP** on text generation and validation perplexity.\n\nCheckpoints are loaded from Hugging Face Hub. Set `HF_REPO_ID` (and `HF_TOKEN` if private) in Space Settings → Variables and Secrets.")

    with gr.Row():
        prompt_in = gr.Textbox(label="Prompt", placeholder="Enter a prompt...", lines=3)
        generate_btn = gr.Button("Generate", variant="primary")
        clear_btn = gr.Button("Clear")

    gr.Markdown("### Validation Perplexity (fixed snippet, lower is better)")
    summary_out = gr.Markdown()

    with gr.Row():
        base_out = gr.Textbox(label="Base NTP generation", lines=6, interactive=False)
        mtp_out = gr.Textbox(label="Standard MTP generation", lines=6, interactive=False)
        persist_out = gr.Textbox(label="PERSIST-MTP generation", lines=6, interactive=False)

    with gr.Row():
        base_loss_out = gr.Textbox(label="Base NTP val loss", interactive=False)
        mtp_loss_out = gr.Textbox(label="Standard MTP val loss", interactive=False)
        persist_loss_out = gr.Textbox(label="PERSIST-MTP val loss", interactive=False)

    generate_btn.click(
        fn=compare_models,
        inputs=prompt_in,
        outputs=[summary_out, base_out, mtp_out, persist_out, base_loss_out, mtp_loss_out, persist_loss_out],
    )
    clear_btn.click(
        fn=clear_all,
        inputs=None,
        outputs=[prompt_in, summary_out, base_out, mtp_out, persist_out, base_loss_out, mtp_loss_out, persist_loss_out],
    )

if __name__ == "__main__":
    demo.launch()