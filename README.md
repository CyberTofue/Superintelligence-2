<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo.svg?v=3" />
    <img src="assets/logo.svg?v=3" alt="Superintelligence" width="84" />
  </picture>
</p>

<h1 align="center">Superintelligence 2</h1>

<p align="center">
  151.6M SOTA frontier reasoning language model.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python" />
  <img src="https://img.shields.io/badge/pytorch-2.4%2B-ee4c2c" alt="PyTorch" />
  <img src="https://img.shields.io/badge/params-151.6M-d97706" alt="Params" />
  <img src="https://img.shields.io/badge/tokens-50B-7c3aed" alt="Tokens" />
  <img src="https://img.shields.io/badge/context-4K-0284c7" alt="Context" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-65a30d" alt="License" />
  <a href="https://huggingface.co/plasmova/Superintelligence-2"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000" alt="Hugging Face" /></a>
</p>

<p align="center">
  Superintelligence 2 is a <strong>151.6M-parameter</strong> frontier reasoning language model trained on <strong>50B tokens</strong> with a <strong>4K context window</strong>. It improves on Superintelligence 1 (<code>v1.1.0</code>, 72.9M) across all 8 evaluated benchmarks, reaching <strong>27.07%</strong> greedy <code>pass@1</code> on <code>GSM8K</code> (+8.12 pp) and <strong>6.60%</strong> greedy <code>pass@1</code> on <code>MATH-500</code> (+2.60 pp), outperforming models up to <strong>1,154x larger</strong> while using far fewer training tokens than modern small models.
</p>

## Benchmarks

Superintelligence 2 (`v1.0.0`, published checkpoint `checkpoints/grpo/best.pt` at step `200`, `151.59M` parameters, `50B` pretraining tokens) beats `Superintelligence 1` (`v1.1.0`) on every single benchmark below.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-gsm8k-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-gsm8k.png" />
    <img src="assets/bench-gsm8k.png" alt="Math Reasoning GSM8K Benchmark" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-science-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-science.png" />
    <img src="assets/bench-science.png" alt="Hard Science and Competition Math Benchmarks" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-general-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-general.png" />
    <img src="assets/bench-general.png" alt="General Knowledge and Commonsense Benchmarks" width="100%" />
  </picture>
</p>

| Benchmark | Superintelligence 2 (151.6M) | Superintelligence 1 (72.9M) | Delta | Notable Larger & Peer Models Beaten |
| :--- | :---: | :---: | :---: | :--- |
| **GSM8K** (`pass@1`) | **27.07%** *(357/1319)* | 18.95% | **+8.12 pp** | `LLaMA-1 13B` (17.8%), `Gemma 1 2B` (17.7%), `MobileLLM-R1 140M` (16.3%), `GPT-3 175B` (15.6%), `Llama-2 7B` (14.6%), `LaMDA 137B` (14.3%), `Qwen1.5 0.5B` (12.2%), `LLaMA-1 7B` (11.0%), `SmolLM2 360M` (7.4%), `Falcon 7B` (6.8%), `TinyLlama 1.1B` (1.4%), `Gemma 3 270M` (1.4%), `SmolLM2 135M` (1.4%) |
| **MATH-500** (`pass@1`) | **6.60%** *(33/500)* | 4.00% | **+2.60 pp** | `GPT-3 175B` (5.2%), `MobileLLM-R1 140M Base` (4.6%), `Llama-2 13B` (3.9%), `LLaMA-1 13B` (3.9%), `LLaMA-1 7B` (2.9%), `Llama-2 7B` (2.5%), `PaLM 8B` (1.5%) |
| **ARC-Challenge** (`acc_norm`) | **27.39%** *(`23.98%` `acc`)* | 27.30% | **+0.09 pp** | `BLOOM 1.7B` (26.9%), `Pythia 1B` (26.5%), `BLOOM 1.1B` (25.7%), `Pythia 410M` (24.3%), `BLOOM 560M` (24.1%), `OPT-350M` (23.9%) |
| **SciQ** (`acc`) | **81.90%** *(`76.60%` `acc_norm`)* | 79.40% | **+2.50 pp** | `OPT-125M` (75.1%), `OPT-350M` (74.8%), `Pythia 160M` (74.1%), `Pythia 70M` (60.1%), `GPT-Neo 125M` (55.0%) |
| **ARC-Easy** (`acc`) | **52.82%** *(`47.73%` `acc_norm`)* | 47.52% | **+5.30 pp** | `OPT-350M` (44.0%), `GPT-2 124M` (43.8%), `Pythia 160M` (43.5%), `OPT-125M` (43.5%), `GPT-Neo 125M` (38.5%) |
| **WinoGrande** (`acc`) | **53.35%** | 50.91% | **+2.44 pp** | `BLOOM 560M` (50.4%), `OPT-125M` (50.3%), `GPT-Neo 125M` (49.1%), `GPT-2 124M` (48.5%) |
| **HellaSwag** (`acc_norm`) | **36.43%** *(`31.96%` `acc`)* | 31.79% | **+4.64 pp** | `OPT-125M` (31.3%), `GPT-2 124M` (31.1%), `Pythia 160M` (30.2%), `Pythia 70M` (27.3%) |
| **PIQA** (`acc_norm`) | **62.08%** *(`61.59%` `acc`)* | 57.73% | **+4.35 pp** | `Pythia 70M` (53.2%) |

### MATH-500 Subject Breakdown

| Subject | Correct / Total | Greedy `pass@1` |
| :--- | :---: | :---: |
| Algebra | 16 / 124 | 12.90% |
| Prealgebra | 6 / 82 | 7.32% |
| Counting & Probability | 2 / 38 | 5.26% |
| Geometry | 2 / 41 | 4.88% |
| Intermediate Algebra | 4 / 97 | 4.12% |
| Number Theory | 2 / 62 | 3.23% |
| Precalculus | 1 / 56 | 1.79% |

### Failure Modes (Released Checkpoint)

| Benchmark | Empty | Unparsed | Truncated (`>= 768` tok) | Repetition Loop |
| :--- | :---: | :---: | :---: | :---: |
| **GSM8K** (`1,319`) | 0 (0.00%) | 5 (0.38%) | 5 (0.38%) | 138 (10.46%) |
| **MATH-500** (`500`) | 0 (0.00%) | 29 (5.80%) | 29 (5.80%) | 134 (26.80%) |

### Checkpoint Selection (Honest Comparison)

We publish **`grpo/best` (step 200)** because it achieved the highest `GSM8K` and `MATH-500` accuracy. Later GRPO and post-hoc polish runs reduced repetition loops but degraded math accuracy and are **not** shipped:

| Checkpoint | Shipped | GSM8K `pass@1` | GSM8K Rep Loop | MATH-500 `pass@1` | MATH-500 Rep Loop |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`grpo/best` (step 200)** | **Yes** | **27.07%** (357/1319) | 10.46% | **6.60%** (33/500) | 26.80% |
| `grpo/latest` (step 600) | No | 24.49% (323/1319) | 7.43% | 4.60% (23/500) | 12.00% |
| `polish` gentle (80 steps, `lr=3e-6`, `kl=0.30`) | No | 21.08% (278/1319) | 4.02% | n/a | n/a |
| `polish` aggressive (240 steps, `lr=1.2e-5`, `kl=0.08`) | No | 18.27% (241/1319) | 4.70% | n/a | n/a |

*Full raw JSON (including standard errors for every `lm-eval` task, subject breakdown, failure buckets, and checkpoint comparisons) is published in [`benchmarks/v1.0.0_results.json`](benchmarks/v1.0.0_results.json).*

### Reproduce Benchmarks & Exact Prompt Template

1. **Multiple-choice log-likelihood tasks (`lm-eval`, 0-shot):**

```bash
pip install lm-eval accelerate
lm_eval --model hf \
  --model_args pretrained=plasmova/Superintelligence-2,trust_remote_code=True,dtype=bfloat16 \
  --tasks arc_easy,arc_challenge,hellaswag,piqa,winogrande,sciq \
  --batch_size 64
```

2. **Generative math reasoning (`GSM8K` `test` 1,319 rows & `MATH-500` `test` 500 rows, 0-shot):**

Exact rendered chat template fed to `plasmova/Superintelligence-2`:

```text
<|system|>
Reasoning effort: medium<|end|>
<|user|>
{question_or_problem}

Put your final answer inside \boxed{}.<|end|>
<|assistant|>
```

Decoding and scoring (`extract_answer` in `grpo.py` parses the last `\boxed{...}` with `####` fallback and numeric/fraction normalization; responses without a valid parsed answer count as `0` / failed format):
- **`pass@1`**: greedy (`do_sample=False`, `max_new_tokens=768`)

```bash
python -c "
import re, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from grpo import extract_answer

def has_rep_loop(text):
    return bool(re.search(r'(.{12,80}?)\1{3,}', text))

tok = AutoTokenizer.from_pretrained('plasmova/Superintelligence-2', trust_remote_code=True)
tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained('plasmova/Superintelligence-2', trust_remote_code=True, dtype=torch.bfloat16, device_map='auto').eval()
ds = load_dataset('openai/gsm8k', 'main', split='test')
hit = empty = unparsed = truncated = rep_loop = 0
for i in range(0, len(ds), 32):
    batch = ds[i:i+32]
    prompts = [tok.apply_chat_template([{'role':'system','content':'Reasoning effort: medium'},{'role':'user','content':q.strip()+'\n\nPut your final answer inside \\\\boxed{}.'}], tokenize=False, add_generation_prompt=True) for q in batch['question']]
    enc = tok(prompts, return_tensors='pt', padding=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=768, do_sample=False, eos_token_id=[32007, 32000], pad_token_id=tok.pad_token_id)
    for seq, gold in zip(out[:, enc.input_ids.shape[1]:], batch['answer']):
        txt = tok.decode(seq, skip_special_tokens=True)
        pred = extract_answer(txt)
        empty += int(len(txt.strip()) == 0)
        unparsed += int(pred is None)
        truncated += int(seq.shape[0] >= 768 and pred is None)
        rep_loop += int(has_rep_loop(txt))
        hit += int(pred is not None and pred == extract_answer(gold))
n = len(ds)
print(f'[GSM8K] pass@1: {hit}/{n} ({100*hit/n:.2f}%) | empty: {empty} ({100*empty/n:.2f}%) | unparsed: {unparsed} ({100*unparsed/n:.2f}%) | truncated: {truncated} ({100*truncated/n:.2f}%) | rep_loop: {rep_loop} ({100*rep_loop/n:.2f}%)')
"
```

## Architecture

- 151.6M parameter deep-and-thin decoder-only transformer (28 layers, `d_model` 640, 10Q/2KV 5:1 GQA, 4096 context)
- Block Attention Residuals (Block AttnRes across 7 depth blocks) replacing fixed residual addition with learned depth-wise softmax attention
- Sandwich RMSNorm (pre- and post-sublayer), SwiGLU (`d_ff` 1920), and tied embeddings
- Dual-base shared RoPE (theta 10k local / 100k global)
- Grouped-query attention with QK normalization, Value Residual connections, and head-specific Gated Attention
- Hybrid sliding-window (1024) and global attention (every 4th layer, including final layer) with fused intra-document FlexAttention masking
- Native KV-cache support for fast generation and RL rollouts
- Final logit soft-capping (30.0)
- NorMuon (neuron-wise normalized) with Polar Switch (PS2-55) orthogonalization and Cautious Weight Decay + fused AdamW, `1-sqrt` WSD schedule, and native multi-GPU DDP (`torchrun`) support across all stages

## Training Pipeline

1. **Pretraining**: 50B tokens (`190,734` steps) across a 70/30 two-phase curriculum (2048 context in Phase 1, 4096 context in Phase 2) of general, educational, math, code, and reasoning data with intra-document attention and boundary loss masking. Final validation: `val_loss 3.4330`, `ppl 30.97`, `acc 0.3799`.
2. **Supervised Fine-Tuning**: `4,000` steps of Adaptive Thinking + multi-source effort-bucketed CoT, multi-turn chat, and strict output-constraint hygiene distillation (OpenMathInstruct-2, MetaMathQA, GSM8K, Hendrycks MATH, OpenMathReasoning, OpenCodeReasoning, Llama-Nemotron Science, SciQ, AI2 ARC, plus Llama-Nemotron Chat and SmolTalk2) supporting native `<think>...</think>` reasoning effort levels (`none`, `low`, `medium`, `high`). Best checkpoint at step `3,000` (`val_loss 0.6570`, `val_acc 82.90%`, `GSM8K 26.56%`).
3. **On-Policy Teacher Distillation (optional, disabled for `v1.0.0`)**: implemented in `opd.py` with `opd_teacher_model` defaulted to `None` in `config.py`. Cross-tokenizer reverse-KL distillation with `Qwen/Qwen3-8B` and `opd_kl_coef=0.0` collapsed formatting in testing (`26.56% -> 0.00%` GSM8K at step 100), so `v1.0.0` bypassed OPD and went straight from `sft/best.pt` to GRPO.
4. **Reasoning RL**: `600` steps of budget-aware SAPO (Soft Adaptive Policy Optimization) + CISPO + Dr. GRPO + DAPO initialized directly from `sft/best.pt`, with disjoint train-tail validation keeping official `test` splits untouched. `checkpoints/grpo/best.pt` (step `200`) is shipped as `v1.0.0`.

## Reasoning Effort Levels

Control reasoning depth at inference time via the system prompt:

- `Reasoning effort: none` (direct final answer with empty `<think></think>`)
- `Reasoning effort: low` (concise reasoning)
- `Reasoning effort: medium` (balanced step-by-step reasoning)
- `Reasoning effort: high` (deep multi-step reasoning)

## Project Structure

| File | Purpose |
|---|---|
| `main.py` | Entry point and automatic stage orchestration |
| `config.py` | Model, optimizer, effort-budget, and training configuration |
| `tokenizer.py` | Phi-3 tokenizer loader with local `data/` caching |
| `data.py` | Streaming data mixture, local caching, prefetching, and validation loader |
| `model.py` | Transformer architecture with Block AttnRes, FlexAttention, and KV cache |
| `train.py` | Single-GPU / DDP pretraining, NorMuon Polar Switch + CWD, `1-sqrt` WSD, eval, and sampling |
| `sft.py` | Single-GPU / DDP Adaptive Thinking effort-bucketed CoT and multi-turn chat SFT with length-sorted batching |
| `opd.py` | Single-GPU / DDP Reverse-KL on-policy distillation (optional, disabled by default) |
| `grpo.py` | Single-GPU / DDP budget-aware SAPO + CISPO + Dr. GRPO + DAPO reasoning post-training |
| `polish.py` | Experimental KL-anchored chat/hygiene polish (not shipped in `v1.0.0`) |
| `checkpoints.py` | Checkpoint saving, loading, and stage tracking |
| `export.py` | Hugging Face export |

## Quickstart

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "plasmova/Superintelligence-2"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device_map="auto",
)

messages = [
    {"role": "system", "content": "Reasoning effort: medium"},
    {"role": "user", "content": "A store sells notebooks for $3 each and pens for $1.50 each. If Maya buys 4 notebooks and 6 pens, how much does she spend in total?"},
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False, repetition_penalty=1.12)
print(tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=False))
```

## Training From Scratch

Clone the repository:

```bash
git clone https://github.com/CyberTofue/Superintelligence-2.git
cd Superintelligence-2
python -m pip install torch datasets transformers safetensors
```

Optional: set `HF_TOKEN` for higher Hugging Face Hub rate limits and faster dataset downloads.

Run on a single GPU or multi-GPU DDP:

```bash
python main.py
torchrun --nproc_per_node=8 main.py
```

## Export

```bash
python export.py
```

Exports the latest completed checkpoint in Hugging Face format (including a modern `chat_template.jinja` supporting `developer`/`system` roles, structured content arrays, and `reasoning_effort` / `enable_thinking`), ready for inference and `trust_remote_code` loading.

## Limitations & Dataset Licenses

- **151.6M parameter scope:** Superintelligence 2 (`v1.0.0`) is a compact research model focused on math and science reasoning. It can still enter repetition loops under greedy decoding (`10.46%` on `GSM8K`, `26.80%` on `MATH-500`) and can confuse conversational role perspective (for example, answering `"Who am I?"` with its own name). Pair arithmetic with an external calculator tool and use `repetition_penalty=1.12` for chat.
- **Code/weights vs. upstream dataset licenses:** This repository and exported weights are released under **Apache-2.0**. Training scripts stream public third-party datasets with their own upstream licenses (for example, `allenai/sciq` is CC-BY-NC-3.0); users retraining for commercial use should review upstream dataset terms.
