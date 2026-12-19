# Project Status — Bilingual (Urdu–English) Compact LLM (`Qwen2.5-0.5B`)

> **Last Updated:** 2026-12-19 23:39 PKT

---

## 1. What Is Done

### Stage 1: Data Curation & Preprocessing (Member 1)
- **Project Structure & Dependencies**: Created `d:\LLM_Project\requirements.txt` and `src/data/` package.
- **Urdu CPT Corpus Conversion (Completed & Verified)**:
  - Ran `python -m src.data.prepare_urdu_cpt` on `D:\urdu-bpe-tokenzier\corpus\{train,val,test}.txt` (already cleaned, Unicode-normalized, and deduplicated in Assignment 1).
  - Generated `d:\LLM_Project\data\processed\urdu_train.jsonl` (**187,948 docs**, ~331.8M chars).
  - Generated `d:\LLM_Project\data\processed\urdu_val.jsonl` (**1,915 docs**, ~3.6M chars).
  - Generated `d:\LLM_Project\data\processed\urdu_test.jsonl` (**1,912 docs**, ~3.1M chars).
- **Remaining Data Scripts Written (Ready to Run)**:
  - `src/data/prepare_english_replay.py` — streams `HuggingFaceFW/fineweb-edu` (`sample-10BT`) for the English replay buffer (`en_train.jsonl`) and held-out English validation set (`en_val.jsonl`).
  - `src/data/build_cpt_mixes.py` — builds deterministic (`seed=42`) Urdu/English CPT mixes and computes Qwen2.5 token statistics (`dataset_stats.json`).
  - `src/data/prepare_sft_dataset.py` — curates bilingual Urdu + English ChatML instruction data (`data/sft/train.jsonl`, `data/sft/val.jsonl`).

---

## 2. What Needs To Be Done

### Stage 1: Finish Data Execution (Member 1) — **COMPLETED**
- [x] Run `python -m src.data.prepare_english_replay` (`85,000` train docs, `2,000` val docs).
- [x] Run `python -m src.data.build_cpt_mixes` (`mix_70ur_30en.jsonl`, `mix_80ur_20en.jsonl`, `mix_90ur_10en.jsonl`, `dataset_stats.json`).
- [x] Run `python -m src.data.prepare_sft_dataset` (`38,000` train samples, `2,000` val samples).

### Stage 2: Continual Pre-Training — CPT (Member 2) — **COMPLETED**
- [x] Installed required training dependencies (`transformers`, `datasets`, `tokenizers`, `huggingface_hub`, `peft`, `accelerate`, `bitsandbytes`) into `hamza-ai-ml-env` (preserving `torch 2.5.1+cu121`) and updated `requirements.txt`.
- [x] Implemented `src/train/cpt.py` for `Qwen/Qwen2.5-0.5B` next-token prediction using `transformers` + `peft` (`qlora`, `lora`, and `full` modes), sequence packing, deterministic `--ur-ratio` Q1 ablation resampling from `data/cpt/mix_80ur_20en.jsonl`, validation perplexity calculation, auto-resume, multi-GPU DDP (`torchrun`), and automatic `loss_curve.png` / `training_metrics.json` export.
- [x] Implemented `src/train/plot_curves.py` to overlay and compare train/validation loss curves across Q1 ablation runs.
- [x] Verified end-to-end QLoRA CPT pipeline locally on GTX 1650 Ti and completed all 4 LoRA CPT runs on Kaggle 2× T4 (`block_size=1024`, `effective_batch_size=32`):
  - `mix_80ur_20en` (500 steps): `train_loss=2.1308`, `eval_loss=1.9896`, `eval_ppl=7.31` (saved `checkpoints/cpt/mix_80ur_20en/final` + `checkpoint-200`).
  - `mix_100ur_0en` (200 steps): `train_loss=2.1609`, `eval_loss=1.9998`, `eval_ppl=7.39` (saved `checkpoints/cpt/mix_100ur_0en/final`).
  - `mix_75ur_25en` (200 steps): `train_loss=2.3095`, `eval_loss=2.2172`, `eval_ppl=9.18` (saved `checkpoints/cpt/mix_75ur_25en/final`).
  - `mix_50ur_50en` (200 steps): `train_loss=2.4592`, `eval_loss=2.3982`, `eval_ppl=11.00` (saved `checkpoints/cpt/mix_50ur_50en/final`).
- [x] Generated combined comparison plot at `outputs/cpt_comparison_loss_curve.png`.

### Stage 3: Supervised Fine-Tuning — SFT (Member 3)
- [ ] Implement `src/train/sft.py` using `trl` (`SFTTrainer`) with ChatML template.
- [ ] Fine-tune the best CPT checkpoint (`CPT+SFT`).
- [ ] Fine-tune untouched `Qwen/Qwen2.5-0.5B` directly (`Direct-SFT`) as the Research Q2 baseline.

### Stage 4: Evaluation & Ablation Analysis (Member 4)
- [ ] Implement `src/eval/ppl.py` to measure Urdu & English Perplexity (PPL) before and after CPT across all mixes.
- [ ] Curate 50+ bilingual evaluation prompts (QA, summarization, translation).
- [ ] Implement `src/eval/judge.py` (LLM-as-a-Judge) comparing `Base`, `Instruct`, `Direct-SFT`, and `CPT+SFT`.
- [ ] Answer Required Experimental Investigation Q1 & Q2 with quantitative tables and failure-case analysis.

### Stage 5: Demo, HF Hub & Technical Report (Member 5)
- [ ] Build Gradio or Streamlit bilingual chat demo (`app.py`).
- [ ] Upload final LoRA adapters / merged model weights to Hugging Face Hub.
- [ ] Compile the 4–6 page Technical Report (dataset stats, hyperparameters, loss curves, eval results, failure analysis).
