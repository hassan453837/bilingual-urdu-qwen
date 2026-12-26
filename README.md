# Building a Bilingual (Urdu-English) Compact Language Model

**Qwen2.5-0.5B adapted to Urdu and English with Continual Pre-Training (CPT) and Supervised Fine-Tuning (SFT).**

This repository holds the complete project: data notes, training notebooks, evaluation code and results, the technical report, and the Streamlit demonstration app.

---

## Team

| Member | Name | ID |
|---|---|---|
| 1 | Muhammad Hassan | 453837 |
| 2 | Hamza Sultan | 458446 |
| 3 | Mahad Jawad | 453833 |
| 4 | Muhammad Ahmad | 479599 |
| 5 | Zakriya Mansoor | 458368 |

---

## Project pipeline

1. **Data curation:** Cleaned Urdu corpus (187,948 train documents), English replay data from FineWeb-Edu (85,000 documents), CPT mixes and bilingual ChatML SFT data.
2. **Continual pre-training:** LoRA CPT of `Qwen/Qwen2.5-0.5B` on four Urdu/English mixes (100/0, 75/25, 50/50, 80/20) with loss tracking.
3. **Supervised fine-tuning:** `trl` SFTTrainer with ChatML on the best CPT checkpoint (CPT+SFT) and on the untouched base model (Direct-SFT).
4. **Evaluation and ablation:** Urdu and English perplexity, 60 bilingual prompts scored by a blind LLM judge, and answers to research questions Q1 and Q2.
5. **Demo and report:** Streamlit bilingual chat app, Hugging Face deployment files, and the technical report.

---

## Repository structure

```text
.
├── app/                     Streamlit bilingual chat app and Hugging Face deployment files
│   ├── app.py               Chat, overview, evaluation and deployment views
│   ├── requirements.txt     Packages for local runs and Hugging Face Spaces
│   ├── README.md            Hugging Face Space card
│   ├── sample_prompts.json  Example prompts
│   ├── project_data.json    Project facts and results shown in the app
│   ├── upload_to_hf.py      Upload helper for the model repo and Space repo
│   ├── DEPLOYMENT_INSTRUCTIONS.txt
│   └── .streamlit/config.toml
├── checkpoints/cpt/         CPT LoRA adapter weights and tokenizers (large, gitignored)
├── cpt_sft/merged/          Merged CPT+SFT model (weights gitignored; configs and card tracked)
├── data/                    Held-out validation files (large, gitignored)
├── docs/
│   ├── Semester_Project.pdf
│   ├── PROJECT_STATUS.md
│   ├── TASK_DISTRIBUTION.md
│   └── screenshots/
├── notebooks/
│   ├── sft_kaggle.ipynb         SFT runs: CPT+SFT and Direct-SFT
│   └── evaluation_kaggle.ipynb  Perplexity, prompt benchmark, LLM judge and analysis
├── reports/
│   ├── Technical_Report.docx    Final 4-6 page technical report
│   ├── build_report.py          Rebuilds the report and colored figures
│   └── figures/
├── results/
│   ├── cpt/                 CPT training metrics and loss curves for all mixes
│   └── evaluation/          Prompts, generations, scores, plots and analysis
├── src/eval/
│   ├── ppl.py               Sliding-window perplexity
│   └── judge.py             LLM-as-a-Judge scoring
├── LICENSE
├── requirements.txt
└── .gitignore
```

### Large files and Git

Model weights and raw data are **not** stored in Git. They stay in their folders on the local machine and are ignored by `.gitignore`:

- `checkpoints/` (CPT LoRA adapters, about 179 MB)
- `cpt_sft/merged/model.safetensors` and `tokenizer.json` (about 1.98 GB merged model)
- `data/` (held-out Urdu and English validation files)

To fetch these files, use the links below.

---

## Results summary

| Model | Urdu PPL | English PPL | Judge overall (1-5) |
|---|---|---|---|
| Base Qwen2.5-0.5B | 12.48 | 14.94 | 2.17 |
| Qwen2.5-0.5B-Instruct | - | - | 2.56 |
| Direct-SFT | - | - | 2.27 |
| CPT+SFT | 7.46 | 16.56 | 2.31 |

- **Q1 (Urdu proportion vs English):** More Urdu data lowers Urdu PPL. A clear English cost appears at 100% Urdu (+4.22% English PPL). At equal 200-step budgets, 75/25 gives the best balance.
- **Q2 (CPT+SFT vs Direct-SFT):** No clear winner on the 60-prompt set. The mean difference is +0.0417 on a 1-5 scale; the 95% interval includes zero.
- **Known weaknesses:** Translation is weak, both SFT models hit the 192-token limit on every response, and English summarization drops after SFT.

See `reports/Technical_Report.docx` and `results/evaluation/member4_analysis.md` for full details.

---

## Live demo and model

- **Streamlit app:** https://hfdeploymentapp-649c8ww4oj8tkffomrkfd8.streamlit.app/
- **Hugging Face Space:** https://huggingface.co/spaces/zakriya50/urdu-english-chat-demo
- **Hugging Face model:** https://huggingface.co/zakriya50/qwen2.5-0.5b-urdu-english-cpt-sft

Run the app locally from the repository root:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

The app auto-detects `cpt_sft/merged` when the merged model files are present locally. Otherwise set `MODEL_ID` to the Hugging Face model repo. See `app/DEPLOYMENT_INSTRUCTIONS.txt` for deployment steps.

---

## Other links

- **GitHub repository:** https://github.com/hassan453837/bilingual-urdu-qwen
- **Deployment repository:** https://github.com/zakriya505/hf_deployment_streamlit
- **SFT Kaggle notebook:** https://www.kaggle.com/code/immahad/notebook461e54a3de
- **Evaluation Kaggle notebook:** https://www.kaggle.com/code/muhammadahmadnaul/notebook71d2be1916
- **Data folder (Google Drive):** https://drive.google.com/drive/folders/1dDO3AtKpVju8ArfU-ZEqtax4TbOeX8YR?usp=sharing
- **CPT adapters and metrics (Google Drive):** https://drive.google.com/file/d/1Hky4EOPnfN6mUpkCSBKsOpOcDN7JSEfM/view?usp=drive_link

---

## Rebuild the report

```bash
pip install -r requirements.txt
python reports/build_report.py
```

The script reads `results/cpt/` and `results/evaluation/` and writes `reports/Technical_Report.docx` and the figures in `reports/figures/`.

---

## License

Apache-2.0. See `LICENSE`.
