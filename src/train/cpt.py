"""Continual Pre-Training (CPT) for Qwen/Qwen2.5-0.5B on mixed Urdu-English corpora.

Supports:
- QLoRA (4-bit NF4, default for 4GB+ GPUs), LoRA (fp16/bf16), and full fine-tuning.
- Direct training on a pre-built JSONL mix (e.g., data/cpt/mix_80ur_20en.jsonl).
- Deterministic Q1 ablation resampling via --ur-ratio (e.g., 1.0, 0.75, 0.50).
- Tokenized sequence packing into fixed-length blocks for next-token prediction.
- Automatic training/validation loss logging, perplexity calculation, and curve plotting.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint


QWEN_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continual Pre-Training (CPT) for Qwen2.5-0.5B on Urdu-English text."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen/Qwen2.5-0.5B",
        help="Base Hugging Face model ID or local path.",
    )
    parser.add_argument(
        "--train-file",
        type=str,
        default="data/cpt/mix_80ur_20en.jsonl",
        help="Path to CPT training JSONL file (expects 'text' and optional 'lang').",
    )
    parser.add_argument(
        "--val-file",
        type=str,
        default=None,
        help="Optional separate validation JSONL file. If omitted, splits from train-file.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.01,
        help="Fraction of docs held out for validation when --val-file is not provided.",
    )
    parser.add_argument(
        "--max-val-docs",
        type=int,
        default=1000,
        help="Maximum number of validation documents when carving from --train-file.",
    )
    parser.add_argument(
        "--ur-ratio",
        type=float,
        default=None,
        help="Optional target Urdu ratio in [0.0, 1.0] for Q1 ablation (e.g., 1.0, 0.75, 0.50).",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Optional cap on total documents loaded (useful for bounded runs or smoke tests).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=512,
        help="Packed sequence length in tokens for next-token prediction.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["qlora", "lora", "full"],
        default="qlora",
        help="Fine-tuning mode: qlora (4-bit), lora (16-bit), or full.",
    )
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints/cpt/mix_80ur_20en",
        help="Directory to save checkpoints, final adapter/model, metrics, and loss curve.",
    )
    parser.add_argument("--epochs", type=float, default=1.0, help="Number of training epochs.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="If > 0, overrides --epochs and stops after this many optimizer steps.",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device train batch size.")
    parser.add_argument(
        "--eval-batch-size", type=int, default=1, help="Per-device eval batch size."
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=16,
        help="Gradient accumulation steps.",
    )
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate.")
    parser.add_argument("--warmup-ratio", type=float, default=0.03, help="Warmup ratio.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--logging-steps", type=int, default=10, help="Log every N steps.")
    parser.add_argument("--eval-steps", type=int, default=100, help="Evaluate every N steps.")
    parser.add_argument("--save-steps", type=int, default=200, help="Save checkpoint every N steps.")
    parser.add_argument("--save-total-limit", type=int, default=2, help="Max checkpoints to keep.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing (faster on high-VRAM GPUs).",
    )
    parser.add_argument(
        "--num-proc",
        type=int,
        default=1 if os.name == "nt" else min(4, os.cpu_count() or 1),
        help="Number of processes for dataset tokenization/packing.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of auto-resuming from the latest checkpoint in --output-dir.",
    )
    return parser.parse_args()


def load_and_prepare_docs(
    train_file: str,
    val_file: str | None,
    val_ratio: float,
    max_val_docs: int,
    ur_ratio: float | None,
    max_docs: int | None,
    seed: int,
) -> tuple[Dataset, Dataset, dict[str, Any]]:
    """Load JSONL documents, optionally resample to target Urdu ratio, and split train/val."""
    if ur_ratio is not None and not (0.0 <= ur_ratio <= 1.0):
        raise ValueError(f"--ur-ratio must be between 0.0 and 1.0, got {ur_ratio}")

    rng = random.Random(seed)
    raw_train = load_dataset("json", data_files=train_file, split="train")

    if ur_ratio is not None:
        if "lang" not in raw_train.column_names:
            raise ValueError("--ur-ratio requires a 'lang' column ('ur'/'en') in --train-file.")
        ur_indices = [i for i, lang in enumerate(raw_train["lang"]) if lang == "ur"]
        en_indices = [i for i, lang in enumerate(raw_train["lang"]) if lang == "en"]
        rng.shuffle(ur_indices)
        rng.shuffle(en_indices)

        if ur_ratio == 1.0:
            selected = ur_indices
        elif ur_ratio == 0.0:
            selected = en_indices
        else:
            # Maximize total docs while respecting exact ur_ratio
            max_total_by_ur = int(len(ur_indices) / ur_ratio)
            max_total_by_en = int(len(en_indices) / (1.0 - ur_ratio))
            total_target = min(max_total_by_ur, max_total_by_en)
            n_ur = int(round(total_target * ur_ratio))
            n_en = total_target - n_ur
            selected = ur_indices[:n_ur] + en_indices[:n_en]
            rng.shuffle(selected)

        raw_train = raw_train.select(selected)

    if max_docs is not None and max_docs > 0 and len(raw_train) > max_docs:
        raw_train = raw_train.shuffle(seed=seed).select(range(max_docs))

    if val_file is not None:
        val_ds = load_dataset("json", data_files=val_file, split="train")
        train_ds = raw_train
    else:
        n_total = len(raw_train)
        n_val = min(max_val_docs, max(1, int(n_total * val_ratio)))
        if n_val >= n_total:
            n_val = max(1, n_total // 10)
        split = raw_train.train_test_split(test_size=n_val, seed=seed, shuffle=True)
        train_ds = split["train"]
        val_ds = split["test"]

    lang_counts: dict[str, int] = {}
    if "lang" in train_ds.column_names:
        for lang in train_ds["lang"]:
            lang_counts[lang] = lang_counts.get(lang, 0) + 1

    meta = {
        "train_docs": len(train_ds),
        "val_docs": len(val_ds),
        "train_lang_counts": lang_counts,
        "ur_ratio_requested": ur_ratio,
    }
    return train_ds, val_ds, meta


def tokenize_and_pack(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    block_size: int,
    num_proc: int,
) -> Dataset:
    """Tokenize texts, append EOS, concatenate, and chunk into fixed block_size sequences."""
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer must define eos_token_id for CPT packing.")

    def tokenize_fn(examples: dict[str, list[Any]]) -> dict[str, list[list[int]]]:
        texts = [t for t in examples["text"] if isinstance(t, str) and t.strip()]
        tokenized = tokenizer(texts, add_special_tokens=False)
        input_ids = [ids + [eos_id] for ids in tokenized["input_ids"] if len(ids) > 0]
        return {"input_ids": input_ids}

    tokenized_ds = dataset.map(
        tokenize_fn,
        batched=True,
        num_proc=num_proc,
        remove_columns=dataset.column_names,
        desc="Tokenizing documents",
    )

    def group_texts(examples: dict[str, list[list[int]]]) -> dict[str, list[list[int]]]:
        concatenated = []
        for ids in examples["input_ids"]:
            concatenated.extend(ids)
        total_length = (len(concatenated) // block_size) * block_size
        if total_length == 0:
            return {"input_ids": [], "attention_mask": [], "labels": []}
        chunks = [
            concatenated[i : i + block_size] for i in range(0, total_length, block_size)
        ]
        masks = [[1] * block_size for _ in chunks]
        return {
            "input_ids": chunks,
            "attention_mask": masks,
            "labels": [c[:] for c in chunks],
        }

    packed_ds = tokenized_ds.map(
        group_texts,
        batched=True,
        num_proc=num_proc,
        desc=f"Packing into {block_size}-token blocks",
    )
    return packed_ds


def build_model(args: argparse.Namespace) -> tuple[Any, bool, bool]:
    """Load base model and optionally wrap with QLoRA/LoRA."""
    has_cuda = torch.cuda.is_available()
    use_bf16 = has_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = has_cuda and not use_bf16
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1

    if args.mode == "qlora":
        if not has_cuda:
            raise RuntimeError("QLoRA mode requires a CUDA GPU. Use --mode lora or --mode full on CPU.")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            quantization_config=bnb_config,
            device_map={"": local_rank} if is_ddp else "auto",
        )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=not args.no_gradient_checkpointing
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            torch_dtype=compute_dtype,
            device_map=None if is_ddp else ("auto" if has_cuda else None),
        )
        if not args.no_gradient_checkpointing:
            model.gradient_checkpointing_enable()

    if args.mode in ("qlora", "lora"):
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=QWEN_LORA_TARGETS,
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    model.config.use_cache = False
    return model, use_fp16, use_bf16


def save_loss_curve(log_history: list[dict[str, Any]], out_path: Path) -> None:
    """Plot training and validation loss curves from Trainer log_history."""
    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []

    for entry in log_history:
        step = entry.get("step")
        if step is None:
            continue
        if "loss" in entry:
            train_steps.append(step)
            train_losses.append(entry["loss"])
        if "eval_loss" in entry:
            eval_steps.append(step)
            eval_losses.append(entry["eval_loss"])

    if not train_steps and not eval_steps:
        return

    plt.figure(figsize=(8, 5))
    if train_steps:
        plt.plot(train_steps, train_losses, label="Train Loss", marker="o", markersize=3)
    if eval_steps:
        plt.plot(eval_steps, eval_losses, label="Val Loss", marker="s", markersize=4)
    plt.xlabel("Optimizer Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("CPT Training & Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[CPT] Loading tokenizer for {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[CPT] Loading dataset from {args.train_file}...")
    train_raw, val_raw, data_meta = load_and_prepare_docs(
        train_file=args.train_file,
        val_file=args.val_file,
        val_ratio=args.val_ratio,
        max_val_docs=args.max_val_docs,
        ur_ratio=args.ur_ratio,
        max_docs=args.max_docs,
        seed=args.seed,
    )
    print(f"[CPT] Data summary: {data_meta}")

    train_packed = tokenize_and_pack(train_raw, tokenizer, args.block_size, args.num_proc)
    val_packed = tokenize_and_pack(val_raw, tokenizer, args.block_size, args.num_proc)
    print(
        f"[CPT] Packed blocks ({args.block_size} tokens): "
        f"train={len(train_packed):,}, val={len(val_packed):,}"
    )
    if len(train_packed) == 0 or len(val_packed) == 0:
        raise RuntimeError(
            "Packed dataset is empty. Increase --max-docs or decrease --block-size."
        )

    print(f"[CPT] Loading model in '{args.mode}' mode...")
    model, use_fp16, use_bf16 = build_model(args)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    optim_name = "paged_adamw_8bit" if args.mode == "qlora" else "adamw_torch"
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "warmup_ratio" in ta_params:
        warmup_kwargs: dict[str, Any] = {"warmup_ratio": args.warmup_ratio}
    else:
        steps_per_epoch = max(
            1, math.ceil(len(train_packed) / max(1, args.batch_size * args.grad_accum * world_size))
        )
        total_steps = args.max_steps if args.max_steps > 0 else max(1, int(steps_per_epoch * args.epochs))
        warmup_kwargs = {
            "warmup_steps": max(1, int(total_steps * args.warmup_ratio)) if args.warmup_ratio > 0 else 0
        }

    ddp_kwargs: dict[str, Any] = {"ddp_find_unused_parameters": False} if world_size > 1 else {}

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        fp16=use_fp16,
        bf16=use_bf16,
        optim=optim_name,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        report_to="none",
        seed=args.seed,
        dataloader_pin_memory=torch.cuda.is_available(),
        **ddp_kwargs,
        **warmup_kwargs,
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_packed,
        eval_dataset=val_packed,
        data_collator=collator,
    )

    last_checkpoint = None if args.no_resume else get_last_checkpoint(str(output_dir))
    if last_checkpoint is not None:
        print(f"[CPT] Resuming from checkpoint: {last_checkpoint}")
    else:
        print("[CPT] Starting training...")
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)
    eval_metrics = trainer.evaluate()
    eval_loss = eval_metrics.get("eval_loss")
    eval_ppl = math.exp(eval_loss) if eval_loss is not None and eval_loss < 20 else None

    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))

    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(str(final_dir))

        metrics_payload = {
            "args": vars(args),
            "data_meta": data_meta,
            "train_blocks": len(train_packed),
            "val_blocks": len(val_packed),
            "train_metrics": train_result.metrics,
            "eval_metrics": eval_metrics,
            "eval_perplexity": eval_ppl,
            "log_history": trainer.state.log_history,
        }
        metrics_path = output_dir / "training_metrics.json"
        metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

        curve_path = output_dir / "loss_curve.png"
        save_loss_curve(trainer.state.log_history, curve_path)

        print(f"[CPT] Done! Final model saved to: {final_dir}")
        print(f"[CPT] Metrics saved to: {metrics_path}")
        print(f"[CPT] Loss curve saved to: {curve_path}")
        if eval_ppl is not None:
            print(f"[CPT] Final Val Loss={eval_loss:.4f}, Val PPL={eval_ppl:.2f}")


if __name__ == "__main__":
    main()
