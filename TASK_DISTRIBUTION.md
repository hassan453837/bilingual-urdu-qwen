# Team Task Distribution (5 Members)

**Project:** Building a Bilingual (Urdu–English) Compact Language Model (`Qwen2.5-0.5B`) via Continual Pre-Training and Instruction Tuning

---

| Member | Role | Core Responsibilities | Handoff / Deliverables |
|---|---|---|---|
| **Member 1 (You)** | **CPT Data Engineering Lead** | Clean Assignment 1 Urdu corpus (HTML, noise, Unicode/ZWNJ normalization), deduplicate, carve out `val_urdu` & `val_en`, sample 20–30% English replay buffer (FineWeb/Wiki), generate Q1 mix splits (`100% UR`, `75/25`, `50/50`), and compute dataset stats. Also curate the bilingual ChatML SFT dataset. | • `data/processed/urdu_{train,val,test}.jsonl` *(Done)*<br>• `data/processed/en_{train,val}.jsonl`<br>• `data/cpt/` mixes + `dataset_stats.json`<br>• `data/sft/{train,val}.jsonl` |
| **Member 2** | **Continual Pre-Training (CPT) Lead** | Set up `Qwen/Qwen2.5-0.5B` next-token prediction training (`transformers` + `peft` LoRA/QLoRA or full FT). Run CPT on the primary mix and Q1 ablation mixes (`100% UR`, `75/25`, `50/50`). Monitor and log train/val loss curves. | • `src/train/cpt.py`<br>• CPT model checkpoints<br>• Training & validation loss curves |
| **Member 3** | **Supervised Fine-Tuning (SFT) Lead** | Fine-tune the best CPT checkpoint using `trl` (`SFTTrainer`) with standardized ChatML template for turn-taking and language consistency (Urdu→Urdu, English→English). Also run **Direct SFT** on untouched `Qwen2.5-0.5B` for Research Q2. | • `src/train/sft.py`<br>• `CPT+SFT` checkpoint<br>• `Direct-SFT` baseline checkpoint |
| **Member 4** | **Evaluation & Ablation Lead** | Benchmark `Base`, `Instruct`, `Direct-SFT`, and `CPT+SFT` models. Compute Urdu & English Perplexity (PPL) before/after CPT. Curate 50+ bilingual prompts (QA, summarization, translation) and run LLM-as-a-Judge scoring. Answer Research Q1 & Q2. | • `src/eval/ppl.py` & `src/eval/judge.py`<br>• 50+ bilingual eval prompt set<br>• Quantitative tables & failure-case analysis |
| **Member 5** | **Demo, Deployment & Report Lead** | Build a live Gradio or Streamlit bilingual chat demo. Host final LoRA adapters / merged weights on Hugging Face Hub. Compile the 4–6 page Technical Report using stats, curves, and results from Members 1–4. | • `app.py` (Gradio/Streamlit demo)<br>• Hugging Face Hub model repo<br>• 4–6 page Technical Report |
