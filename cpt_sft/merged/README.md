---
library_name: transformers
pipeline_tag: text-generation
license: apache-2.0
language:
  - ur
  - en
base_model: Qwen/Qwen2.5-0.5B
tags:
  - qwen2.5
  - urdu
  - english
  - bilingual
  - continual-pretraining
  - sft
  - chatml
---

# Qwen2.5-0.5B Urdu-English CPT+SFT (Merged)

This repository contains the merged checkpoint of
"Building a Bilingual (Urdu-English) Compact Language Model via Continual
Pre-Training and Instruction Tuning".

## Model summary

- Base model: Qwen/Qwen2.5-0.5B
- Stage 1: Continual pre-training with LoRA (r = 16, alpha = 32) on an 80/20
  Urdu/English mix for 500 steps.
- Stage 2: Supervised fine-tuning with LoRA (r = 32, alpha = 64) using a
  ChatML template and the bilingual system prompt:
  "Reply in the same language the user writes in: Urdu if the user writes in
  Urdu, English if the user writes in English."
- Adapter merged into the base weights and saved in float32 (about 1.98 GB).
- Tokenizer, chat template and generation config are included.

## Files

- `config.json`: model configuration
- `model.safetensors`: merged model weights
- `tokenizer.json`, `tokenizer_config.json`: tokenizer files
- `generation_config.json`: default generation settings
- `chat_template.jinja`: ChatML chat template

## Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "YOUR_USERNAME/qwen2.5-0.5b-urdu-english-cpt-sft"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
model.eval()

messages = [
    {
        "role": "system",
        "content": "Reply in the same language the user writes in: "
                   "Urdu if the user writes in Urdu, English if the user writes in English.",
    },
    {"role": "user", "content": "What is the capital of Pakistan? Answer in one sentence."},
]

prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=160,
        do_sample=False,
        eos_token_id=[151645, 151643],
        pad_token_id=151643,
    )
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Evaluation summary

- Held-out Urdu perplexity: 7.46 (Base 12.48).
- Held-out English perplexity: 16.56 (Base 14.94).
- LLM-judge overall score: 2.31 on 60 bilingual prompts.
- Direct-SFT baseline overall score: 2.27. The paired difference is not
  clearly different from zero (95% interval includes zero).

## Known limitations

- Small research model (0.5B parameters). It can make mistakes, repeat text,
  mix languages or fail on translation.
- All SFT responses in the evaluation reached the 192-token limit, so stop
  token behaviour is a known weakness.
- The model is not a production assistant. Check important facts.

## Authors

Muhammad Hassan (453837), Hamza Sultan (458446), Mahad Jawad (453833),
Muhammad Ahmad (479599), Zakriya Mansoor (458368). December 2026.
