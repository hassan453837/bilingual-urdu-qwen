# Member 4 evaluation handoff

## Experimental setup
- Seed: 42; device: cuda:0; precision: torch.float16.
- PPL context/stride: 1024/512; cap: 65536 tokens per language.
- Frozen shared corpus streams, token-weighted loss; corpus hashes are in corpus_manifest.json.
- Four-model instruction benchmark: Base, official Instruct, Direct-SFT, CPT+SFT.
- 60 authored prompts, balanced across QA/summarization/translation and target languages.
- Greedy generation; max new tokens=192; identical system instructions.
- Blind, position-randomized pointwise Groq judge: openai/gpt-oss-120b; rubric member4-v1.

## Q1: Urdu proportion versus English retention
- Base: Urdu PPL=12.4795 (+0.00% vs Base); English PPL=14.9354 (+0.00% vs Base).
- CPT-50: Urdu PPL=7.6423 (-38.76% vs Base); English PPL=14.8789 (-0.38% vs Base).
- CPT-75: Urdu PPL=7.2889 (-41.59% vs Base); English PPL=14.9835 (+0.32% vs Base).
- CPT-100: Urdu PPL=7.0054 (-43.86% vs Base); English PPL=15.5663 (+4.22% vs Base).
- CPT-80: Urdu PPL=5.9593 (-52.25% vs Base); English PPL=15.0782 (+0.96% vs Base).
- Inspect whether raising Urdu proportion improves Urdu while worsening English; a trade-off is supported only where both measured directions occur.
- Required: verify matched 200-step runs and actual token budgets. 80/20 final has a reported 500-step budget and cannot isolate the ratio effect.

## Q2: CPT+SFT versus Direct-SFT
- Mean paired score difference (CPT+SFT minus Direct-SFT): +0.0417.
- 95% bilingual-pair cluster-bootstrap interval: [-0.0417, +0.1250].
- Wins/ties/losses: 14/37/9.
- The interval includes zero: no clear advantage is established on this prompt set.
- Compare sft_run_configs.json before claiming matched SFT settings; CPT+SFT had extra CPT compute. This is a pipeline comparison, not equal total-compute training.

## Failure analysis — MANUAL WORK REQUIRED
- Review failure_review.csv; verify examples from both languages and all three tasks.
- Add at least 6 confirmed failures and representative successes with prompt/answer excerpts.
- Explain hallucinations, code-switching, reasoning/translation errors and truncation separately.

## Limitations
- Small short-form authored benchmark; paired prompts are not independent.
- Single training seed; bootstrap does not measure training-run uncertainty.
- Judge bias/Urdu capability; blind labels reduce but do not remove bias.
- Script flags are heuristic; PPL is not task accuracy.
- Confirm held-out exclusions with Member 1; exact prompt checks do not prove no semantic leakage.
- Verify document versus token mixture proportions and unequal CPT budgets.
- Check output truncation rates before comparing response quality.

## Completeness
- PPL complete: True.
- Instruction judging complete: True.
- Manual failure review/training-budget verification: pending human completion.