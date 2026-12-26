# Project Status — Bilingual (Urdu–English) Compact LLM (`Qwen2.5-0.5B`)

> **Last Updated:** 2026-12-18  
> **Final status:** All five stages are complete. This file keeps the original working plan; see the repository `README.md` and `results/` for the final artifacts.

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

### Stage 2: Continual Pre-Training — CPT (Member 2)
- [x] Implement `src/train/cpt.py` for `Qwen/Qwen2.5-0.5B` using `transformers` + `peft` (LoRA/QLoRA or full fine-tuning).
- [x] Train CPT on the primary mix and Q1 ablation mixes (`100% UR`, `75/25`, `50/50`).
- [x] Log training/validation loss curves and save CPT checkpoints.

### Stage 3: Supervised Fine-Tuning — SFT (Member 3)
- [x] Implement `src/train/sft.py` using `trl` (`SFTTrainer`) with ChatML template.
- [x] Fine-tune the best CPT checkpoint (`CPT+SFT`).
- [x] Fine-tune untouched `Qwen/Qwen2.5-0.5B` directly (`Direct-SFT`) as the Research Q2 baseline.

### Stage 4: Evaluation & Ablation Analysis (Member 4)
- [x] Implement `src/eval/ppl.py` to measure Urdu & English Perplexity (PPL) before and after CPT across all mixes.
- [x] Curate 50+ bilingual evaluation prompts (QA, summarization, translation).
- [x] Implement `src/eval/judge.py` (LLM-as-a-Judge) comparing `Base`, `Instruct`, `Direct-SFT`, and `CPT+SFT`.
- [x] Answer Required Experimental Investigation Q1 & Q2 with quantitative tables and failure-case analysis.

### Stage 5: Demo, HF Hub & Technical Report (Member 5)
- [x] Build Gradio or Streamlit bilingual chat demo (`app.py`).
- [x] Upload final LoRA adapters / merged model weights to Hugging Face Hub.
- [x] Compile the 4–6 page Technical Report (dataset stats, hyperparameters, loss curves, eval results, failure analysis).
