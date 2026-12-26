"""
Bilingual (Urdu-English) chat application for Qwen2.5-0.5B.

Streamlit app that runs locally and on Hugging Face Spaces.

Model loading order:
  1. MODEL_ID env var       -> merged model repo/folder (recommended)
  2. ../cpt_sft/merged      -> local merged CPT+SFT model (auto-detected)
  3. ADAPTER_ID env var     -> BASE_MODEL + LoRA adapter (merge at load time)
  4. fallback               -> Qwen/Qwen2.5-0.5B-Instruct (clearly labeled)

Environment variables:
  MODEL_ID           Merged model repo id or local folder
  ADAPTER_ID         LoRA adapter repo id or local folder
  BASE_MODEL         Base model for ADAPTER_ID (default: Qwen/Qwen2.5-0.5B)
  FALLBACK_MODEL     Model used when MODEL_ID/ADAPTER_ID are not set or fail
  MAX_HISTORY_TURNS  Number of previous user/assistant pairs kept (default: 4)
"""

import html
import json
import math
import os
import time

import streamlit as st

SYSTEM_PROMPT_DEFAULT = (
    "You are a helpful bilingual assistant. Reply in the same language the user writes in: "
    "Urdu if the user writes in Urdu, English if the user writes in English."
)

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_MERGED_DIR = os.path.normpath(os.path.join(HERE, "..", "cpt_sft", "merged"))

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B").strip()
ADAPTER_ID = os.getenv("ADAPTER_ID", "").strip()
MODEL_ID = os.getenv("MODEL_ID", "").strip()
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "Qwen/Qwen2.5-0.5B-Instruct").strip()
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "4") or "4")

PALETTE = ["#4F46E5", "#F59E0B", "#10B981", "#EF4444", "#0EA5E9", "#8B5CF6"]

PRESETS = {
    "Deterministic": {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.05},
    "Balanced": {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15},
    "Creative": {"temperature": 1.0, "top_p": 0.95, "repetition_penalty": 1.10},
}

DEFAULT_EXAMPLES = [
    {
        "label": "Urdu QA: capital of Pakistan",
        "category": "QA",
        "language": "Urdu",
        "prompt": "پاکستان کا دارالحکومت کیا ہے؟ مختصر جواب دیں۔",
    },
    {
        "label": "English QA: capital of Pakistan",
        "category": "QA",
        "language": "English",
        "prompt": "What is the capital of Pakistan? Answer in one sentence.",
    },
    {
        "label": "Urdu to English translation",
        "category": "Translation",
        "language": "Urdu to English",
        "prompt": "اس جملے کا انگریزی میں ترجمہ کریں اور صرف ترجمہ لکھیں:\nصبح کی سیر صحت کے لیے اچھی ہے۔",
    },
    {
        "label": "English summarization",
        "category": "Summarization",
        "language": "English",
        "prompt": "Summarize in two sentences: A bakery tested reusable boxes for a month. Customers paid a refundable deposit, waste fell, but staff spent more time washing the boxes.",
    },
    {
        "label": "Urdu math word problem",
        "category": "Math",
        "language": "Urdu",
        "prompt": "ایک دکان پر تین کاپیاں ۲۴۰ روپے کی ہیں۔ پانچ کاپیاں کتنے روپے کی ہوں گی؟ سادہ حساب لکھیں۔",
    },
    {
        "label": "English to Urdu translation",
        "category": "Translation",
        "language": "English to Urdu",
        "prompt": "Translate into Urdu and output only the translation:\nPlease close the window before you leave.",
    },
]

APP_CSS = """
<style>
:root {
  --brand: #4F46E5;
  --brand-dark: #3730A3;
  --brand-soft: #EEF2FF;
  --ink: #0F172A;
  --muted: #64748B;
  --line: #E2E8F0;
  --surface: #FFFFFF;
  --bg: #F5F7FB;
}
html, body, .stApp {
  background: var(--bg);
  color: var(--ink);
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, Arial, sans-serif;
}
.block-container {
  max-width: 1160px;
  padding-top: 1.2rem;
  padding-bottom: 3rem;
}
[data-testid="stHeader"] {
  background: transparent;
}
[data-testid="stSidebar"] {
  background: #FFFFFF;
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.1rem;
}
h1, h2, h3, h4 {
  color: var(--ink) !important;
  letter-spacing: -0.02em;
  font-weight: 750;
}
h1 { font-size: 2.1rem !important; line-height: 1.15 !important; margin-bottom: 0.3rem !important; }
h2 { font-size: 1.5rem !important; margin-top: 1.2rem !important; }
h3 { font-size: 1.14rem !important; margin-top: 1.15rem !important; }
p, li, .stMarkdown, .stText, label, .stCaption, [data-testid="stCaptionContainer"] {
  color: var(--ink);
}
[data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
a { color: var(--brand) !important; }

/* Hero */
.hero {
  position: relative;
  overflow: hidden;
  border-radius: 20px;
  padding: 1.9rem 2rem 1.7rem 2rem;
  margin-bottom: 1.1rem;
  background: linear-gradient(125deg, #1E1B4B 0%, #4338CA 48%, #0EA5E9 100%);
  color: #FFFFFF;
  box-shadow: 0 18px 40px -22px rgba(67, 56, 202, 0.55);
}
.hero::after {
  content: "";
  position: absolute;
  inset: 0;
  background: radial-gradient(circle at 82% 18%, rgba(255,255,255,0.22), transparent 46%);
  pointer-events: none;
}
.hero .eyebrow {
  color: rgba(255,255,255,0.78);
  font-size: 0.72rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  font-weight: 800;
  margin-bottom: 0.55rem;
}
.hero h1 { color: #FFFFFF !important; font-size: 2.15rem !important; margin: 0 0 0.45rem 0 !important; }
.hero .lede {
  color: rgba(255,255,255,0.92);
  font-size: 0.98rem;
  line-height: 1.65;
  max-width: 720px;
  margin: 0 0 1rem 0;
}

/* Badges */
.badge-row { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.8rem; }
.badge {
  display: inline-block;
  border: 1px solid var(--brand);
  border-radius: 999px;
  padding: 0.22rem 0.68rem;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  background: var(--brand-soft);
  color: var(--brand-dark);
}
.badge.solid { background: var(--brand); color: #FFFFFF; }
.badge.soft { border-color: var(--line); background: #FFFFFF; color: var(--muted); }
.badge.warn { background: #FEF3C7; border-color: #F59E0B; color: #92400E; }
.hero .badge { border: 1px solid rgba(255,255,255,0.4); background: rgba(255,255,255,0.12); color: #FFFFFF; }
.hero .badge.solid { background: #FFFFFF; color: var(--brand-dark); border-color: #FFFFFF; }
.hero .badge.warn { background: #FBBF24; color: #78350F; border-color: #FBBF24; }

/* Stat cards */
.stat-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.8rem;
  margin: 0.9rem 0 1.1rem 0;
}
.stat-card {
  border: 1px solid var(--line);
  border-top: 3px solid var(--brand);
  border-radius: 14px;
  padding: 0.9rem 1rem;
  background: var(--surface);
  box-shadow: 0 6px 18px -14px rgba(15, 23, 42, 0.35);
}
.stat-card:nth-child(2) { border-top-color: #0EA5E9; }
.stat-card:nth-child(3) { border-top-color: #10B981; }
.stat-card:nth-child(4) { border-top-color: #F59E0B; }
.stat-value { font-size: 1.6rem; font-weight: 800; line-height: 1.1; color: var(--brand-dark); font-variant-numeric: tabular-nums; }
.stat-label { font-size: 0.8rem; font-weight: 700; margin-top: 0.35rem; }
.stat-note { font-size: 0.73rem; color: var(--muted); margin-top: 0.15rem; }

/* Pipeline */
.pipeline-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.65rem;
  margin: 0.8rem 0 1rem 0;
}
.pipeline-card {
  border: 1px solid var(--line);
  border-top: 3px solid var(--brand);
  border-radius: 12px;
  padding: 0.85rem;
  background: var(--surface);
}
.pipeline-card:nth-child(2) { border-top-color: #0EA5E9; }
.pipeline-card:nth-child(3) { border-top-color: #10B981; }
.pipeline-card:nth-child(4) { border-top-color: #F59E0B; }
.pipeline-card:nth-child(5) { border-top-color: #8B5CF6; }
.pipeline-stage { font-size: 0.66rem; letter-spacing: 0.12em; text-transform: uppercase; font-weight: 800; color: var(--brand); }
.pipeline-title { font-weight: 750; margin: 0.3rem 0 0.35rem 0; font-size: 0.93rem; line-height: 1.25; }
.pipeline-text { font-size: 0.76rem; line-height: 1.5; color: #475569; }

/* Cards and callouts */
.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 0.85rem; margin: 0.75rem 0; }
.info-card {
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 1rem 1.1rem;
  background: var(--surface);
  box-shadow: 0 6px 18px -16px rgba(15, 23, 42, 0.35);
}
.info-card h4 { font-size: 0.74rem; letter-spacing: 0.1em; text-transform: uppercase; margin: 0 0 0.6rem 0; color: var(--brand-dark); font-weight: 800; }
.kv { display: grid; grid-template-columns: 160px 1fr; gap: 0.45rem 0.7rem; font-size: 0.84rem; line-height: 1.5; }
.kv dt { font-weight: 700; margin: 0; color: var(--ink); }
.kv dd { margin: 0; color: #475569; }
.callout {
  border-left: 4px solid var(--brand);
  background: var(--brand-soft);
  border-radius: 0 12px 12px 0;
  padding: 0.9rem 1.05rem;
  margin: 0.8rem 0;
  line-height: 1.62;
  font-size: 0.92rem;
}
.callout .label { font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase; font-weight: 800; margin-bottom: 0.3rem; color: var(--brand-dark); }
.notice {
  border: 1px solid #FCD34D;
  border-radius: 12px;
  padding: 0.85rem 1rem;
  background: #FFFBEB;
  margin: 0.7rem 0;
  font-size: 0.88rem;
  line-height: 1.55;
  color: #78350F;
}
.notice .notice-title { font-weight: 800; margin-bottom: 0.2rem; }

/* Tables */
.table-wrap { overflow-x: auto; margin: 0.55rem 0 0.9rem 0; border: 1px solid var(--line); border-radius: 12px; background: var(--surface); }
table.data { width: 100%; border-collapse: collapse; font-size: 0.82rem; background: var(--surface); }
table.data th {
  text-align: left;
  font-weight: 800;
  border-bottom: 2px solid var(--line);
  padding: 0.55rem 0.7rem;
  background: #F8FAFC;
  color: var(--muted);
  white-space: nowrap;
  font-size: 0.72rem;
  letter-spacing: 0.05em;
  text-transform: uppercase;
}
table.data td { border-bottom: 1px solid var(--line); padding: 0.5rem 0.7rem; color: #334155; vertical-align: top; }
table.data tr:last-child td { border-bottom: none; }
table.data td:first-child { font-weight: 700; color: var(--ink); }
table.data tbody tr:hover td { background: #F8FAFC; }
.num { text-align: right; font-variant-numeric: tabular-nums; }

/* Charts */
.chart-card {
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 0.9rem 1rem 0.75rem 1rem;
  background: var(--surface);
  box-shadow: 0 6px 18px -16px rgba(15, 23, 42, 0.35);
  margin: 0.6rem 0 0.9rem 0;
}
.chart-title { font-size: 0.92rem; font-weight: 750; color: var(--ink); }
.chart-sub { font-size: 0.75rem; color: var(--muted); margin-top: 0.15rem; margin-bottom: 0.45rem; }

/* Streamlit widgets */
.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { color: var(--muted); font-weight: 700; padding-left: 0; padding-right: 0; }
.stTabs [aria-selected="true"] { color: var(--brand) !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--brand) !important; height: 3px; border-radius: 3px; }
.stButton > button, .stDownloadButton > button {
  background: #FFFFFF;
  color: var(--ink);
  border: 1px solid #CBD5E1;
  border-radius: 10px;
  font-weight: 600;
  transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  background: var(--brand-soft);
  border-color: var(--brand);
  color: var(--brand-dark);
}
.stButton > button:hover p, .stDownloadButton > button:hover p,
.stButton > button:hover div, .stDownloadButton > button:hover div {
  color: var(--brand-dark) !important;
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
textarea:focus-visible, input:focus-visible, [role="slider"]:focus-visible {
  outline: 3px solid rgba(79, 70, 229, 0.45) !important;
  outline-offset: 2px;
}
[data-testid="stSidebar"] .stButton > button { text-align: left; font-size: 0.8rem; }
[data-testid="stChatMessage"] {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 0.85rem 1rem;
  margin-bottom: 0.7rem;
  box-shadow: 0 6px 18px -18px rgba(15, 23, 42, 0.4);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--brand-soft);
  border-color: #C7D2FE;
}
.msg-body { white-space: pre-wrap; unicode-bidi: plaintext; line-height: 1.72; font-size: 0.97rem; color: var(--ink); }
.msg-meta { margin-top: 0.55rem; font-size: 0.72rem; color: var(--muted); letter-spacing: 0.02em; }
.empty-state {
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 1.5rem 1.5rem 1.2rem 1.5rem;
  text-align: center;
  background: linear-gradient(180deg, #FFFFFF, #F8FAFF);
  margin: 0.8rem 0 0.9rem 0;
}
.empty-state .empty-title { font-size: 1.3rem; font-weight: 800; margin-bottom: 0.35rem; color: var(--brand-dark); }
.empty-state .empty-text { color: #475569; font-size: 0.9rem; line-height: 1.55; max-width: 600px; margin: 0 auto; }
.section-note { color: var(--muted); font-size: 0.82rem; margin-top: -0.2rem; margin-bottom: 0.7rem; }
.kicker { font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase; color: var(--brand); font-weight: 800; margin-bottom: 0.3rem; }
.side-card {
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.75rem 0.85rem;
  background: var(--surface);
  margin-bottom: 0.8rem;
  font-size: 0.8rem;
  line-height: 1.45;
}
.side-card .model-name { font-weight: 700; word-break: break-word; }
.status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #10B981; margin-right: 0.35rem; }
.status-dot.warn { background: #F59E0B; }
.side-brand { display: flex; align-items: center; gap: 0.65rem; margin-bottom: 1rem; }
.brand-mark {
  width: 40px; height: 40px; border-radius: 12px;
  background: linear-gradient(135deg, #4338CA, #0EA5E9);
  color: #FFFFFF; display: flex; align-items: center; justify-content: center;
  font-size: 1.15rem; font-weight: 800; flex: 0 0 40px;
}
.footer-note {
  border-top: 1px solid var(--line);
  margin-top: 1.6rem;
  padding-top: 0.9rem;
  color: var(--muted);
  font-size: 0.76rem;
  line-height: 1.55;
}

@media (max-width: 900px) {
  .stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .pipeline-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .two-col { grid-template-columns: 1fr; }
  .hero h1 { font-size: 1.7rem !important; }
}
</style>
"""


def load_project_data():
    """Load shared project metadata, with a small fallback if the file is missing."""
    path = os.path.join(HERE, "project_data.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {
            "project": {
                "title": "Building a Bilingual (Urdu-English) Compact Language Model",
                "subtitle": "Continual Pre-Training and Instruction Tuning of Qwen2.5-0.5B",
                "date": "December 2026",
            },
            "hero_stats": [],
            "pipeline": [],
            "dataset": {"rows": []},
            "cpt": {"settings": [], "mixes": []},
            "sft": {"runs": [], "settings": "", "data_note": ""},
            "evaluation": {"overall": [], "by_task_language": [], "findings": [], "q1": {}, "q2": {}},
            "failures": [],
            "limitations": [],
            "deployment": {"env_vars": [], "space_files": [], "model_files": []},
            "features": [],
        }


def load_examples():
    path = os.path.join(HERE, "sample_prompts.json")
    try:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        out = []
        for row in rows:
            if isinstance(row, dict) and row.get("prompt"):
                out.append(
                    {
                        "label": row.get("label", row["prompt"][:40]),
                        "category": row.get("category", ""),
                        "language": row.get("language", ""),
                        "prompt": row["prompt"],
                    }
                )
        if out:
            return out
    except Exception:
        pass
    return DEFAULT_EXAMPLES


def local_merged_exists():
    return os.path.isfile(os.path.join(LOCAL_MERGED_DIR, "config.json")) and os.path.isfile(
        os.path.join(LOCAL_MERGED_DIR, "model.safetensors")
    )


def resolve_target():
    """Pick the model source from environment variables or the local merged folder."""
    if MODEL_ID:
        return {
            "mode": "merged",
            "source_kind": "hub" if not os.path.isdir(MODEL_ID) else "local",
            "label": MODEL_ID,
            "model_id": MODEL_ID,
            "adapter_id": "",
            "fallback": False,
            "trained": True,
        }
    if local_merged_exists():
        return {
            "mode": "merged",
            "source_kind": "local",
            "label": "Local merged CPT+SFT model (cpt_sft/merged)",
            "model_id": LOCAL_MERGED_DIR,
            "adapter_id": "",
            "fallback": False,
            "trained": True,
        }
    if ADAPTER_ID:
        return {
            "mode": "adapter",
            "source_kind": "adapter",
            "label": f"{BASE_MODEL} + LoRA adapter ({ADAPTER_ID})",
            "model_id": BASE_MODEL,
            "adapter_id": ADAPTER_ID,
            "fallback": False,
            "trained": True,
        }
    return {
        "mode": "merged",
        "source_kind": "fallback",
        "label": FALLBACK_MODEL,
        "model_id": FALLBACK_MODEL,
        "adapter_id": "",
        "fallback": True,
        "trained": False,
    }


def _from_pretrained(cls, source, dtype):
    """Support older (torch_dtype=) and newer (dtype=) transformers releases."""
    try:
        import transformers

        major = int(str(transformers.__version__).split(".")[0])
    except Exception:
        major = 4
    if major >= 5:
        try:
            return cls.from_pretrained(source, dtype=dtype, trust_remote_code=True)
        except TypeError:
            return cls.from_pretrained(source, torch_dtype=dtype, trust_remote_code=True)
    try:
        return cls.from_pretrained(source, torch_dtype=dtype, trust_remote_code=True)
    except TypeError:
        return cls.from_pretrained(source, dtype=dtype, trust_remote_code=True)


@st.cache_resource(show_spinner=False)
def load_bundle(model_id, adapter_id):
    """Load tokenizer and model once per process."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer_source = adapter_id or model_id
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
        if getattr(tokenizer, "chat_template", None) is None:
            alt = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            if getattr(alt, "chat_template", None):
                tokenizer = alt
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    if adapter_id:
        from peft import PeftModel

        base = _from_pretrained(AutoModelForCausalLM, BASE_MODEL, dtype)
        model = PeftModel.from_pretrained(base, adapter_id)
        model = model.merge_and_unload()
    else:
        model = _from_pretrained(AutoModelForCausalLM, model_id, dtype)

    model.to(device)
    model.eval()
    try:
        model.config.use_cache = True
    except Exception:
        pass

    eos_ids = []
    for token in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(token)
        if tid is not None and tid != getattr(tokenizer, "unk_token_id", None) and tid not in eos_ids:
            eos_ids.append(int(tid))
    if tokenizer.eos_token_id is not None and int(tokenizer.eos_token_id) not in eos_ids:
        eos_ids.append(int(tokenizer.eos_token_id))
    if not eos_ids:
        eos_ids = [tokenizer.eos_token_id or 0]

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = eos_ids[0]

    return {
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "eos_ids": eos_ids,
    }


def build_prompt(tokenizer, system_prompt, history):
    """Create a ChatML prompt from system prompt and conversation history."""
    messages = [{"role": "system", "content": system_prompt}] + history
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    chunks = []
    for msg in messages:
        chunks.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
    chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


def recent_history(messages, max_turns):
    """Keep the current user message plus up to max_turns previous pairs."""
    if not messages:
        return []
    hist = list(messages[-(2 * max_turns + 1):])
    while hist and hist[0]["role"] != "user":
        hist = hist[1:]
    return hist


def generate_reply(
    bundle,
    system_prompt,
    history,
    max_new_tokens,
    temperature,
    top_p,
    repetition_penalty=1.0,
):
    """Generate an assistant reply and return text plus status metadata."""
    import torch

    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    device = bundle["device"]

    prompt = build_prompt(tokenizer, system_prompt, history)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids)).to(device)

    kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": tokenizer.pad_token_id or bundle["eos_ids"][0],
        "eos_token_id": bundle["eos_ids"],
        "repetition_penalty": float(repetition_penalty),
    }
    if temperature is not None and temperature > 0.01:
        kwargs.update(
            do_sample=True,
            temperature=float(temperature),
            top_p=float(top_p),
        )
    else:
        kwargs.update(do_sample=False)

    started = time.time()
    with torch.inference_mode():
        output = model.generate(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
    elapsed = time.time() - started

    new_tokens = output[0][input_ids.shape[1]:]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    for marker in ("<|im_end|>", "<|endoftext|>"):
        reply = reply.replace(marker, "").strip()

    meta = {
        "elapsed": elapsed,
        "tokens": int(new_tokens.shape[0]),
        "hit_limit": int(new_tokens.shape[0]) >= int(max_new_tokens),
        "greedy": temperature is None or temperature <= 0.01,
    }
    return reply, meta


def load_with_fallback(target):
    """Load the requested model; fall back to FALLBACK_MODEL if it fails."""
    try:
        bundle = load_bundle(target["model_id"], target["adapter_id"])
        return bundle, target["label"], target["fallback"], None
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        if target["fallback"]:
            raise RuntimeError(err)
        bundle = load_bundle(FALLBACK_MODEL, "")
        label = f"{FALLBACK_MODEL} (fallback; requested model failed)"
        return bundle, label, True, err


def is_urdu_text(text):
    urdu = sum(1 for ch in text if "\u0600" <= ch <= "\u06FF")
    return urdu > 0


def esc(value):
    return html.escape(str(value))


def _pct(value):
    try:
        return float(str(value).replace("%", "").replace("+", "").strip())
    except Exception:
        return 0.0


def _num(value, default=0.0):
    try:
        return float(str(value).strip())
    except Exception:
        return default


# ---------------------------------------------------------------------------
# Colored SVG charts
# ---------------------------------------------------------------------------

def _nice_bounds(values, ticks=5):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        vals = [0.0, 1.0]
    lo = min(0.0, min(vals))
    hi = max(0.0, max(vals))
    span = max(hi - lo, 1e-6)
    if lo < 0:
        lo -= span * 0.10
    hi += span * 0.12
    raw = (hi - lo) / ticks
    exp = math.floor(math.log10(raw))
    base = 10 ** exp
    step = base
    for mult in (1, 2, 2.5, 5, 10):
        step = mult * base
        if step >= raw:
            break
    lo_t = math.floor(lo / step) * step
    hi_t = math.ceil(hi / step) * step
    if hi_t == lo_t:
        hi_t = lo_t + step
    return lo_t, hi_t, step


def _ticks(lo, hi, step):
    out = []
    t = lo
    guard = 0
    while t <= hi + step * 1e-6 and guard < 60:
        out.append(round(t, 10))
        t += step
        guard += 1
    return out


def _tick_label(value):
    if abs(value) < 1e-9:
        return "0"
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.1f}"


def svg_grouped_bar(labels, series, y_title="", fmt="{:.2f}", height=300, show_values=True):
    """Draw a colored grouped bar chart as inline SVG.

    series: list of dicts with keys "name", "color" and "values".
    """
    width = 760
    ml, mr, mt, mb = 56, 16, 56, 46
    plot_w = width - ml - mr
    plot_h = height - mt - mb
    all_values = [float(v) for s in series for v in s["values"]]
    lo, hi, step = _nice_bounds(all_values)

    def yv(v):
        return mt + plot_h * (hi - float(v)) / (hi - lo)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'style="width:100%;height:auto;display:block;" xmlns="http://www.w3.org/2000/svg">'
    ]

    lx = ml
    for s in series:
        parts.append(
            f'<rect x="{lx:.1f}" y="12" width="12" height="12" rx="3" fill="{s["color"]}"></rect>'
        )
        parts.append(
            f'<text x="{lx + 17:.1f}" y="22.5" font-size="12" fill="#334155">{esc(s["name"])}</text>'
        )
        lx += 17 + len(s["name"]) * 6.6 + 22

    for t in _ticks(lo, hi, step):
        y = yv(t)
        parts.append(
            f'<line x1="{ml}" y1="{y:.2f}" x2="{width - mr}" y2="{y:.2f}" '
            'stroke="#e2e8f0" stroke-width="1"></line>'
        )
        parts.append(
            f'<text x="{ml - 8}" y="{y + 4:.2f}" font-size="11" fill="#64748b" '
            f'text-anchor="end">{_tick_label(t)}</text>'
        )
    if y_title:
        cy = mt + plot_h / 2
        parts.append(
            f'<text x="14" y="{cy:.2f}" font-size="11.5" fill="#64748b" text-anchor="middle" '
            f'transform="rotate(-90 14 {cy:.2f})">{esc(y_title)}</text>'
        )

    count = max(len(labels), 1)
    n_series = max(len(series), 1)
    group_w = plot_w / count
    inner = group_w * 0.74
    bar_w = inner / n_series
    zero_y = yv(0)

    for i, label in enumerate(labels):
        gx = ml + i * group_w + (group_w - inner) / 2
        for j, s in enumerate(series):
            value = float(s["values"][i])
            x = gx + j * bar_w
            bw = max(bar_w - 2.0, 2.0)
            if value >= 0:
                y = yv(value)
                h = max(zero_y - y, 0.5)
            else:
                y = zero_y
                h = max(yv(value) - zero_y, 0.5)
            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{bw:.2f}" height="{h:.2f}" rx="2" '
                f'fill="{s["color"]}" fill-opacity="0.92"></rect>'
            )
            if show_values and abs(value) > 1e-9:
                cx = x + bw / 2
                ty = y - 4 if value >= 0 else y + h + 11
                parts.append(
                    f'<text x="{cx:.2f}" y="{ty:.2f}" font-size="9.5" fill="#475569" '
                    f'text-anchor="middle">{esc(fmt.format(value))}</text>'
                )
        parts.append(
            f'<text x="{ml + i * group_w + group_w / 2:.2f}" y="{mt + plot_h + 20}" '
            f'font-size="11.5" fill="#334155" text-anchor="middle">{esc(label)}</text>'
        )

    parts.append(
        f'<line x1="{ml}" y1="{zero_y:.2f}" x2="{width - mr}" y2="{zero_y:.2f}" '
        'stroke="#94a3b8" stroke-width="1"></line>'
    )
    parts.append("</svg>")
    return "".join(parts)


def chart_card(title, subtitle, svg):
    return (
        '<div class="chart-card">'
        '<div class="chart-title">' + esc(title) + "</div>"
        + ('<div class="chart-sub">' + esc(subtitle) + "</div>" if subtitle else "")
        + svg
        + "</div>"
    )


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------

def render_table(headers, rows, numeric_from=1):
    """Render a clean HTML table. Rows are lists of cell values."""
    parts = ['<div class="table-wrap"><table class="data"><thead><tr>']
    for idx, header in enumerate(headers):
        cls = ' class="num"' if idx >= numeric_from else ""
        parts.append(f"<th{cls}>{esc(header)}</th>")
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for idx, value in enumerate(row):
            cls = ' class="num"' if idx >= numeric_from else ""
            parts.append(f"<td{cls}>{esc(value)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def render_kv(rows):
    parts = ['<dl class="kv">']
    for label, value in rows:
        parts.append(f"<dt>{esc(label)}</dt><dd>{esc(value)}</dd>")
    parts.append("</dl>")
    return "".join(parts)


def render_message(msg):
    role = msg.get("role", "assistant")
    content = msg.get("content", "")
    with st.chat_message(role):
        direction = "rtl" if is_urdu_text(content) else "auto"
        align = "right" if direction == "rtl" else "left"
        st.markdown(
            '<div class="msg-body" dir="' + direction + '" style="text-align:' + align + ';">'
            + esc(content)
            + "</div>",
            unsafe_allow_html=True,
        )
        meta = msg.get("meta")
        if meta:
            st.markdown('<div class="msg-meta">' + esc(meta) + "</div>", unsafe_allow_html=True)


def render_hero(target, model_label, is_fallback):
    if is_fallback:
        status_badge = '<span class="badge warn">FALLBACK MODEL</span>'
    elif target["source_kind"] == "local":
        status_badge = '<span class="badge solid">TRAINED MODEL · LOCAL</span>'
    elif target["source_kind"] == "hub":
        status_badge = '<span class="badge solid">TRAINED MODEL · HUB</span>'
    else:
        status_badge = '<span class="badge solid">TRAINED ADAPTER</span>'
    st.markdown(
        '<div class="hero">'
        '<div class="eyebrow">Qwen2.5-0.5B &nbsp;·&nbsp; Urdu + English</div>'
        '<h1>Urdu-English Bilingual Assistant</h1>'
        '<div class="lede">A compact 0.5B model adapted with continual pre-training and '
        'supervised fine-tuning. Ask in Urdu or English and the model replies in the same '
        'language. Use the tabs below to inspect the model, its evaluation and its deployment.</div>'
        '<div class="badge-row">' + status_badge
        + '<span class="badge">CPT + SFT</span>'
        + '<span class="badge">ChatML</span>'
        + '<span class="badge">Urdu ⇄ English</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_notice(title, body):
    st.markdown(
        '<div class="notice"><div class="notice-title">' + esc(title) + "</div>"
        + esc(body) + "</div>",
        unsafe_allow_html=True,
    )


def build_transcript(messages, model_label):
    lines = [
        "Urdu-English Bilingual Assistant (Qwen2.5-0.5B, CPT + SFT)",
        "Model: " + str(model_label),
        "Exported: " + time.strftime("%Y-%m-%d %H:%M"),
        "=" * 64,
        "",
    ]
    for msg in messages:
        role = "User" if msg.get("role") == "user" else "Assistant"
        lines.append(role + ":")
        lines.append(msg.get("content", ""))
        if msg.get("meta"):
            lines.append("[" + msg["meta"] + "]")
        lines.append("")
    return "\n".join(lines)


def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    for key, value in (
        ("preset_name", "Balanced"),
        ("temperature", 0.7),
        ("top_p", 0.9),
        ("max_new_tokens", 160),
        ("repetition_penalty", 1.15),
        ("history_turns", MAX_HISTORY_TURNS),
        ("system_prompt", SYSTEM_PROMPT_DEFAULT),
    ):
        if key not in st.session_state:
            st.session_state[key] = value


def apply_preset():
    preset = PRESETS.get(st.session_state.preset_name)
    if preset:
        st.session_state.temperature = preset["temperature"]
        st.session_state.top_p = preset["top_p"]
        st.session_state.repetition_penalty = preset["repetition_penalty"]


def reset_settings():
    st.session_state.preset_name = "Balanced"
    st.session_state.temperature = 0.7
    st.session_state.top_p = 0.9
    st.session_state.max_new_tokens = 160
    st.session_state.repetition_penalty = 1.15
    st.session_state.history_turns = MAX_HISTORY_TURNS
    st.session_state.system_prompt = SYSTEM_PROMPT_DEFAULT


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def sidebar(bundle, model_label, is_fallback, target, examples):
    with st.sidebar:
        st.markdown(
            '<div class="side-brand">'
            '<div class="brand-mark">⇄</div>'
            '<div><div style="font-size:1.02rem;font-weight:800;line-height:1.2;">Bilingual Assistant</div>'
            '<div style="font-size:0.74rem;color:#64748B;">Qwen2.5-0.5B · Urdu + English</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )

        if is_fallback:
            badge = '<span class="badge warn">FALLBACK</span>'
            dot = '<span class="status-dot warn"></span>'
            status_text = "Fallback model active"
        elif target["source_kind"] == "local":
            badge = '<span class="badge solid">READY</span>'
            dot = '<span class="status-dot"></span>'
            status_text = "Ready · local model"
        elif target["source_kind"] == "hub":
            badge = '<span class="badge solid">READY</span>'
            dot = '<span class="status-dot"></span>'
            status_text = "Ready · Hub model"
        else:
            badge = '<span class="badge solid">READY</span>'
            dot = '<span class="status-dot"></span>'
            status_text = "Ready · adapter"
        st.markdown(
            '<div class="side-card">'
            '<div style="display:flex;justify-content:space-between;align-items:center;'
            'gap:0.5rem;margin-bottom:0.45rem;">'
            '<span style="font-size:0.7rem;letter-spacing:0.1em;text-transform:uppercase;'
            'font-weight:800;color:#64748B;">Active model</span>' + badge + "</div>"
            '<div style="font-weight:700;margin-bottom:0.25rem;">' + dot + esc(status_text) + "</div>"
            '<div class="model-name">' + esc(model_label) + "</div>"
            '<div style="color:#64748B;margin-top:0.35rem;">Device: '
            + esc(bundle["device"].upper()) + " &nbsp;|&nbsp; History: "
            + str(st.session_state.history_turns) + " turns</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Generation settings")
        st.selectbox(
            "Sampling preset",
            list(PRESETS.keys()),
            key="preset_name",
            on_change=apply_preset,
            help="Presets set temperature, top-p and repetition penalty. Move a slider to customize.",
        )
        st.slider(
            "Temperature (0 = deterministic)",
            min_value=0.0,
            max_value=1.2,
            step=0.1,
            key="temperature",
            help="Higher values give more varied replies. Zero repeats the same answer for the same prompt.",
        )
        st.slider(
            "Top-p",
            min_value=0.1,
            max_value=1.0,
            step=0.05,
            key="top_p",
            help="Nucleus sampling limit. Lower values keep the reply focused on likely tokens.",
        )
        st.slider(
            "Max new tokens",
            min_value=32,
            max_value=384,
            step=16,
            key="max_new_tokens",
            help="Hard limit on reply length. Longer replies are slower on CPU.",
        )
        st.slider(
            "Repetition penalty",
            min_value=1.0,
            max_value=1.5,
            step=0.05,
            key="repetition_penalty",
            help="Penalizes repeated tokens. A small value reduces loops without changing the language.",
        )
        st.slider(
            "History turns",
            min_value=1,
            max_value=8,
            step=1,
            key="history_turns",
            help="Number of previous question and answer pairs sent to the model.",
        )

        with st.expander("System prompt and reset", expanded=False):
            st.text_area(
                "System prompt",
                key="system_prompt",
                height=120,
                help="The instruction placed before every conversation. Clear or edit it to change model behaviour.",
            )
            st.button(
                "Reset settings",
                use_container_width=True,
                on_click=reset_settings,
                help="Restore the default preset, sliders and system prompt.",
            )

        st.markdown("#### Example prompts")
        st.caption("Click one to send it to the chat.")
        for idx, example in enumerate(examples[:8]):
            if st.button(example["label"], key=f"example_{idx}", use_container_width=True):
                st.session_state.pending_prompt = example["prompt"]

        st.markdown("#### Conversation")
        if st.session_state.messages:
            transcript = build_transcript(st.session_state.messages, model_label)
            st.download_button(
                "Download transcript",
                data=transcript,
                file_name="urdu-english-chat-transcript.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with st.popover("Clear conversation", use_container_width=True):
            st.write("This removes all messages from this session.")
            if st.button("Confirm clear", key="confirm_clear", use_container_width=True):
                st.session_state.messages = []
                st.session_state.pending_prompt = None
                st.toast("Conversation cleared.")
                st.rerun()

        st.markdown(
            '<div style="font-size:0.72rem;color:#64748B;line-height:1.5;margin-top:0.8rem;">'
            "Small research model: 0.5B parameters. Replies can be wrong, repeat text or mix languages. "
            "Check important facts.</div>",
            unsafe_allow_html=True,
        )


def chat_tab(bundle, model_label, examples, system_prompt, max_new_tokens, temperature, top_p, repetition_penalty):
    if not st.session_state.messages and not st.session_state.pending_prompt:
        st.markdown(
            '<div class="empty-state">'
            '<div class="empty-title">Start a bilingual conversation</div>'
            '<div class="empty-text">Type a question in Urdu or English below, or choose a starter prompt. '
            "Urdu text is shown right to left automatically.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        quick = examples[:4]
        cols = st.columns(2)
        for idx, example in enumerate(quick):
            with cols[idx % 2]:
                if st.button(example["label"], key=f"quick_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = example["prompt"]
                    st.rerun()

        with st.expander("Quick guide", expanded=False):
            st.markdown(
                "- Type in Urdu or English. The model should answer in the same language.\n"
                "- Pick a preset in the sidebar, or move the sliders for full control.\n"
                "- Click an example prompt to test a typical QA, summary or translation task.\n"
                "- The caption under each answer shows time, tokens and whether the reply hit the token limit.\n"
                "- Use **Download transcript** to keep a copy of the conversation."
            )

    for msg in st.session_state.messages:
        render_message(msg)

    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        if st.button(
            "Regenerate last reply",
            key="regenerate",
            help="Remove the last answer and generate a new one for the same question.",
        ):
            last_user = None
            for msg in reversed(st.session_state.messages):
                if msg["role"] == "user":
                    last_user = msg["content"]
                    break
            if last_user:
                st.session_state.messages.pop()
                if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
                    st.session_state.messages.pop()
                st.session_state.pending_prompt = last_user
                st.rerun()

    typed_prompt = st.chat_input(
        "Type in Urdu or English... / اردو یا انگریزی میں لکھیں",
        max_chars=2000,
    )
    prompt = typed_prompt or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if not prompt:
        return

    prompt = str(prompt).strip()
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    render_message(st.session_state.messages[-1])

    history = recent_history(st.session_state.messages, st.session_state.history_turns)
    with st.chat_message("assistant"):
        with st.spinner("Generating reply... / جواب تیار ہو رہا ہے"):
            try:
                reply, meta = generate_reply(
                    bundle,
                    (system_prompt or SYSTEM_PROMPT_DEFAULT).strip(),
                    history,
                    max_new_tokens,
                    temperature,
                    top_p,
                    repetition_penalty,
                )
                if not reply:
                    reply = "(Empty reply. Raise Max new tokens or change the temperature and try again.)"
                parts = [
                    f"{meta['elapsed']:.1f}s",
                    f"{meta['tokens']} tokens",
                    "greedy" if meta["greedy"] else f"T={temperature:.2f}",
                ]
                if meta["hit_limit"]:
                    parts.append("reached token limit")
                meta_text = "  |  ".join(parts)
                st.markdown(
                    '<div class="msg-body" dir="' + ("rtl" if is_urdu_text(reply) else "auto") + '" '
                    'style="text-align:' + ("right" if is_urdu_text(reply) else "left") + ';">'
                    + esc(reply) + "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="msg-meta">' + esc(meta_text) + "</div>", unsafe_allow_html=True)
            except Exception as exc:
                reply = "Generation error: " + type(exc).__name__ + ": " + str(exc)
                meta_text = "error"
                st.markdown(
                    '<div class="msg-body" dir="auto">' + esc(reply) + "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="msg-meta">' + esc(meta_text) + "</div>", unsafe_allow_html=True)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "meta": meta_text}
    )


def overview_tab(data):
    st.markdown('<div class="kicker">Overview</div>', unsafe_allow_html=True)
    st.markdown("## From data to bilingual assistant")
    subtitle = data.get("project", {}).get("subtitle", "")
    if subtitle:
        st.markdown('<div class="section-note">' + esc(subtitle) + "</div>", unsafe_allow_html=True)

    stats = data.get("hero_stats", [])
    if stats:
        cards = []
        for item in stats:
            cards.append(
                '<div class="stat-card">'
                '<div class="stat-value">' + esc(item.get("value", "")) + "</div>"
                '<div class="stat-label">' + esc(item.get("label", "")) + "</div>"
                '<div class="stat-note">' + esc(item.get("note", "")) + "</div>"
                "</div>"
            )
        st.markdown('<div class="stat-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)

    pipeline = data.get("pipeline", [])
    if pipeline:
        st.markdown("### Five-stage pipeline")
        cards = []
        for item in pipeline:
            cards.append(
                '<div class="pipeline-card">'
                '<div class="pipeline-stage">' + esc(item.get("stage", "")) + "</div>"
                '<div class="pipeline-title">' + esc(item.get("title", "")) + "</div>"
                '<div class="pipeline-text">' + esc(item.get("text", "")) + "</div>"
                "</div>"
            )
        st.markdown('<div class="pipeline-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)

    rows = data.get("dataset", {}).get("rows", [])
    if rows:
        st.markdown("### Dataset summary")
        st.markdown(
            render_table(
                ["Component", "Size and composition"],
                [[r.get("component", ""), r.get("detail", "")] for r in rows],
                numeric_from=99,
            ),
            unsafe_allow_html=True,
        )

    cpt = data.get("cpt", {})
    sft = data.get("sft", {})
    left = render_kv(
        [
            ("Base model", cpt.get("model", "Qwen/Qwen2.5-0.5B")),
            ("Objective", "Next-token prediction on mixed Urdu and English text"),
        ]
        + [(s.get("label", ""), s.get("value", "")) for s in cpt.get("settings", [])]
    )
    sft_rows = [
        ("Objective", "Instruction following with a standard ChatML template"),
        ("Settings", sft.get("settings", "")),
    ]
    for run in sft.get("runs", []):
        sft_rows.append(
            (
                run.get("name", ""),
                "Start: " + run.get("start", "") + " | val loss " + run.get("val_loss", "")
                + " | token accuracy " + run.get("token_accuracy", ""),
            )
        )
    right = render_kv(sft_rows)
    st.markdown(
        '<div class="two-col">'
        '<div class="info-card"><h4>Continual pre-training</h4>' + left + "</div>"
        '<div class="info-card"><h4>Supervised fine-tuning</h4>' + right + "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    if sft.get("data_note"):
        st.markdown(
            '<div class="callout"><div class="label">Data quality fix</div>'
            + esc(sft["data_note"]) + "</div>",
            unsafe_allow_html=True,
        )


def evaluation_tab(data):
    ev = data.get("evaluation", {})
    st.markdown('<div class="kicker">Evaluation</div>', unsafe_allow_html=True)
    st.markdown("## Results and research questions")
    if ev.get("protocol"):
        st.markdown('<div class="section-note">' + esc(ev["protocol"]) + "</div>", unsafe_allow_html=True)

    st.markdown("### Q1. Urdu proportion versus English retention")
    q1 = ev.get("q1", {})
    if q1.get("question"):
        st.markdown(
            '<div class="callout"><div class="label">Research question</div>'
            + esc(q1["question"]) + "</div>",
            unsafe_allow_html=True,
        )
    mixes = data.get("cpt", {}).get("mixes", [])
    if mixes:
        rows = []
        for m in mixes:
            rows.append(
                [
                    m.get("name", ""),
                    m.get("steps", ""),
                    m.get("val_loss", ""),
                    m.get("ur_ppl", "") + " (" + m.get("ur_change", "") + ")",
                    m.get("en_ppl", "") + " (" + m.get("en_change", "") + ")",
                ]
            )
        st.markdown(
            render_table(
                ["Model", "Steps", "Val loss", "Urdu PPL (% vs Base)", "English PPL (% vs Base)"],
                rows,
                numeric_from=1,
            ),
            unsafe_allow_html=True,
        )

        names = [m.get("name", "") for m in mixes]
        st.markdown(
            chart_card(
                "Held-out perplexity by mix",
                "Lower is better. Urdu falls sharply while English stays close to the base model.",
                svg_grouped_bar(
                    names,
                    [
                        {
                            "name": "Urdu PPL",
                            "color": PALETTE[0],
                            "values": [_num(m.get("ur_ppl")) for m in mixes],
                        },
                        {
                            "name": "English PPL",
                            "color": PALETTE[1],
                            "values": [_num(m.get("en_ppl")) for m in mixes],
                        },
                    ],
                    y_title="Perplexity",
                    fmt="{:.1f}",
                ),
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            chart_card(
                "Perplexity change from Base",
                "Negative Urdu values are gains. Positive English values are drift from the base model.",
                svg_grouped_bar(
                    names,
                    [
                        {
                            "name": "Urdu change (%)",
                            "color": PALETTE[0],
                            "values": [_pct(m.get("ur_change")) for m in mixes],
                        },
                        {
                            "name": "English change (%)",
                            "color": PALETTE[1],
                            "values": [_pct(m.get("en_change")) for m in mixes],
                        },
                    ],
                    y_title="Change (%)",
                    fmt="{:.1f}%",
                ),
            ),
            unsafe_allow_html=True,
        )
    if q1.get("answer"):
        st.markdown(
            '<div class="callout"><div class="label">Finding</div>' + esc(q1["answer"]) + "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("### Q2. CPT+SFT versus Direct-SFT")
    q2 = ev.get("q2", {})
    if q2.get("question"):
        st.markdown(
            '<div class="callout"><div class="label">Research question</div>'
            + esc(q2["question"]) + "</div>",
            unsafe_allow_html=True,
        )
    stats = q2.get("stats", [])
    if stats:
        cards = []
        for item in stats:
            cards.append(
                '<div class="stat-card">'
                '<div class="stat-value" style="font-size:1.3rem;">' + esc(item.get("value", "")) + "</div>"
                '<div class="stat-label">' + esc(item.get("label", "")) + "</div>"
                "</div>"
            )
        st.markdown(
            '<div class="stat-grid" style="grid-template-columns:repeat(3,minmax(0,1fr));">'
            + "".join(cards) + "</div>",
            unsafe_allow_html=True,
        )

    overall = ev.get("overall", [])
    if overall:
        st.markdown("#### Mean judge score by rubric dimension (1 to 5, higher is better)")
        rows = [
            [
                m.get("model", ""),
                m.get("correctness", ""),
                m.get("instruction_following", ""),
                m.get("language_consistency", ""),
                m.get("fluency", ""),
                m.get("overall", ""),
            ]
            for m in overall
        ]
        st.markdown(
            render_table(
                ["Model", "Correctness", "Instruction follow.", "Language consist.", "Fluency", "Overall"],
                rows,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            chart_card(
                "Mean bilingual instruction score by rubric dimension",
                "Score from 1 to 5. Higher is better.",
                svg_grouped_bar(
                    [m.get("model", "") for m in overall],
                    [
                        {
                            "name": "Correctness",
                            "color": PALETTE[0],
                            "values": [_num(m.get("correctness")) for m in overall],
                        },
                        {
                            "name": "Instruction follow.",
                            "color": PALETTE[1],
                            "values": [_num(m.get("instruction_following")) for m in overall],
                        },
                        {
                            "name": "Language consist.",
                            "color": PALETTE[2],
                            "values": [_num(m.get("language_consistency")) for m in overall],
                        },
                        {
                            "name": "Fluency",
                            "color": PALETTE[3],
                            "values": [_num(m.get("fluency")) for m in overall],
                        },
                    ],
                    y_title="Score (1 to 5)",
                    fmt="{:.2f}",
                ),
            ),
            unsafe_allow_html=True,
        )

    by_task = ev.get("by_task_language", [])
    if by_task:
        st.markdown("#### Mean judge score by task and target language (n = 10 prompts per cell)")
        rows = [
            [
                m.get("model", ""),
                m.get("qa_en", ""),
                m.get("qa_ur", ""),
                m.get("sum_en", ""),
                m.get("sum_ur", ""),
                m.get("tr_en", ""),
                m.get("tr_ur", ""),
                m.get("overall", ""),
            ]
            for m in by_task
        ]
        st.markdown(
            render_table(
                ["Model", "QA en", "QA ur", "Summ. en", "Summ. ur", "Transl. en", "Transl. ur", "Overall"],
                rows,
            ),
            unsafe_allow_html=True,
        )
    if q2.get("answer"):
        st.markdown(
            '<div class="callout"><div class="label">Finding</div>' + esc(q2["answer"]) + "</div>",
            unsafe_allow_html=True,
        )
    findings = ev.get("findings", [])
    if findings:
        st.markdown("#### Additional observations")
        for item in findings:
            st.markdown("- " + esc(item), unsafe_allow_html=True)

    failures = data.get("failures", [])
    if failures:
        st.markdown("### Failure-case analysis")
        for item in failures:
            st.markdown(
                '<div class="info-card" style="margin-bottom:0.6rem;">'
                '<div style="font-weight:750;margin-bottom:0.25rem;">'
                + esc(item.get("title", "")) + "</div>"
                '<div style="font-size:0.86rem;line-height:1.55;color:#475569;">'
                + esc(item.get("text", "")) + "</div></div>",
                unsafe_allow_html=True,
            )

    limitations = data.get("limitations", [])
    if limitations:
        with st.expander("Limitations", expanded=False):
            for item in limitations:
                st.markdown("- " + esc(item), unsafe_allow_html=True)


def deployment_tab(data, target, model_label, bundle, is_fallback):
    dep = data.get("deployment", {})
    st.markdown('<div class="kicker">Deployment</div>', unsafe_allow_html=True)
    st.markdown("## Model and deployment")

    st.markdown("### Active configuration")
    st.markdown(
        '<div class="info-card">'
        + render_kv(
            [
                ("Source", model_label),
                ("Mode", target.get("mode", "") + " / " + target.get("source_kind", "")),
                ("Trained weights", "No (fallback model active)" if is_fallback else "Yes"),
                ("Device", bundle["device"].upper()),
                ("Model folder", dep.get("model_path", "cpt_sft/merged")),
                ("Model size", dep.get("model_size", "1.98 GB (float32)")),
            ]
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    model_files = dep.get("model_files", [])
    space_files = dep.get("space_files", [])
    left = '<ul style="margin:0.2rem 0 0 1.1rem;padding:0;font-size:0.86rem;line-height:1.65;">' + "".join(
        "<li>" + esc(f) + "</li>" for f in model_files
    ) + "</ul>"
    right = '<ul style="margin:0.2rem 0 0 1.1rem;padding:0;font-size:0.86rem;line-height:1.65;">' + "".join(
        "<li>" + esc(f) + "</li>" for f in space_files
    ) + "</ul>"
    st.markdown(
        '<div class="two-col">'
        '<div class="info-card"><h4>Model repository files</h4>' + left + "</div>"
        '<div class="info-card"><h4>Application files</h4>' + right + "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    env_vars = dep.get("env_vars", [])
    if env_vars:
        st.markdown("### Environment variables")
        st.markdown(
            render_table(
                ["Variable", "Meaning"],
                [[e.get("name", ""), e.get("meaning", "")] for e in env_vars],
                numeric_from=99,
            ),
            unsafe_allow_html=True,
        )

    features = data.get("features", [])
    if features:
        st.markdown("### Capabilities")
        for item in features:
            st.markdown("- " + esc(item), unsafe_allow_html=True)

    st.markdown("### Run locally")
    st.code(
        "pip install -r requirements.txt\n"
        "streamlit run app.py\n\n"
        "# Use an uploaded Hub model instead of the local folder\n"
        'export MODEL_ID="<account>/qwen2.5-0.5b-urdu-english-cpt-sft"\n'
        "streamlit run app.py",
        language="bash",
    )
    st.markdown(
        '<div class="section-note">The application runs locally or on Hugging Face Spaces. '
        "Deployment steps are in DEPLOYMENT_INSTRUCTIONS.txt.</div>",
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="Urdu-English Bilingual Assistant | Qwen2.5-0.5B",
        page_icon="🌐",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)
    init_state()
    data = load_project_data()
    examples = load_examples()
    target = resolve_target()

    with st.spinner("Loading model. The first load can take a minute on CPU..."):
        try:
            bundle, model_label, is_fallback, load_error = load_with_fallback(target)
        except Exception as exc:
            st.markdown("## Model could not be loaded")
            render_notice(
                "No model is available",
                "Check the Space logs and the MODEL_ID variable, then reload. Details: " + str(exc),
            )
            st.stop()

    sidebar(bundle, model_label, is_fallback, target, examples)

    render_hero(target, model_label, is_fallback)
    if is_fallback:
        render_notice(
            "Fallback model active",
            "No trained model is configured, so the application uses " + model_label
            + ". Set MODEL_ID to the trained model, or place the merged model at "
            "cpt_sft/merged next to this folder.",
        )
    if load_error:
        render_notice(
            "Requested model could not be loaded",
            "The fallback model is active. Error: " + load_error,
        )

    tab_chat, tab_overview, tab_eval, tab_deploy = st.tabs(
        ["Chat", "Overview", "Evaluation", "Deployment"]
    )
    with tab_chat:
        chat_tab(
            bundle=bundle,
            model_label=model_label,
            examples=examples,
            system_prompt=st.session_state.system_prompt,
            max_new_tokens=st.session_state.max_new_tokens,
            temperature=st.session_state.temperature,
            top_p=st.session_state.top_p,
            repetition_penalty=st.session_state.repetition_penalty,
        )
    with tab_overview:
        overview_tab(data)
    with tab_eval:
        evaluation_tab(data)
    with tab_deploy:
        deployment_tab(data, target, model_label, bundle, is_fallback)

    st.markdown(
        '<div class="footer-note">Urdu-English Bilingual Assistant · Qwen2.5-0.5B adapted with '
        "continual pre-training and supervised fine-tuning. Small research model: verify "
        "important information.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
