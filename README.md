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
  Superintelligence 2 (<code>v1.1.0</code>) is a <strong>151.6M-parameter</strong> frontier reasoning language model trained on <strong>50B tokens</strong> with a <strong>4K context window</strong>. Trained on <strong>40x to 120x fewer tokens</strong> than modern 2024-2026 edge models (2T to 6T tokens), it outperforms <code>Gemma 3 270M</code>, <code>MobileLLM-R1 140M</code>, <code>MobileLLM-R1.5 140M</code>, <code>SmolLM2 360M</code>, <code>SmolLM2 135M</code>, <code>OpenELM 450M</code>, <code>Qwen1.5 0.5B</code>, <code>TinyLlama 1.1B</code>, and <code>Gemma 1 2B</code> across 0-shot math, science, and commonsense benchmarks, reaching <strong>25.02%</strong> greedy <code>pass@1</code> (<strong>29.19%</strong> <code>maj@8</code>, <strong>48.14%</strong> <code>pass@8</code>) on <code>GSM8K</code> and <strong>8.20%</strong> greedy <code>pass@1</code> (<strong>8.80%</strong> <code>maj@8</code>, <strong>20.60%</strong> <code>pass@8</code>) on <code>MATH-500</code>.
</p>

## Benchmarks

Superintelligence 2 (`v1.1.0`, published checkpoint `checkpoints/grpo_r2/best.pt`, `151.59M` parameters, `50B` pretraining tokens) beats `Superintelligence 1` (`v1.1.0`) on every single benchmark below and outperforms modern 2024-2026 sub-1B and sub-2B open models under standard 0-shot evaluation.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-gsm8k-dark.png?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-gsm8k.png?v=3" />
    <img src="assets/bench-gsm8k.png?v=3" alt="Math Reasoning GSM8K Benchmark" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-science-dark.png?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-science.png?v=3" />
    <img src="assets/bench-science.png?v=3" alt="Hard Science and Competition Math Benchmarks" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-general-dark.png?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-general.png?v=3" />
    <img src="assets/bench-general.png?v=3" alt="General Knowledge and Commonsense Benchmarks" width="100%" />
  </picture>
</p>

| Benchmark | Superintelligence 2 (`v1.1.0`, 151.6M · 50B) | Superintelligence 1 (`v1.1.0`, 72.9M · 20B) | Delta | Modern Sub-2B Open Models Beaten (0-shot unless noted) |
| :--- | :---: | :---: | :---: | :--- |
| **GSM8K** | **25.02%** *(29.19% maj@8 · 48.14% pass@8)* | 18.95% *(23.58% maj@8)* | **+6.07 pp** | `Gemma 1 2B` (17.7%, 2T tok), `MobileLLM-R1 140M Base` (16.3%, 4.2T tok), `Qwen1.5 0.5B` (12.2%, 2.4T tok), `MobileLLM-R1.5 140M` (8.3%, 4.2T tok + KD), `SmolLM2 360M Instruct` (7.4%, 5-shot, 4T tok), `SmolLM2 360M Base` (3.2%, 5-shot), `MobileLLM-R1 140M` (3.0%, 4.2T tok), `SmolLM2 135M` (1.8%, 2T tok), `TinyLlama 1.1B` (1.4%, 3T tok), `Gemma 3 270M` (1.4%, 6T tok) |
| **MATH-500** | **8.20%** *(8.80% maj@8 · 20.60% pass@8)* | 4.00% *(7.20% maj@8)* | **+4.20 pp** | `MobileLLM-R1 140M` (7.4%, 4.2T tok), `Gemma 3 270M` (6.8%, 6T tok), `MobileLLM-R1 140M Base` (4.6%, 4.2T tok), `Qwen1.5 0.5B` (3.1%, 2.4T tok) |
| **ARC-Challenge** (`acc_norm`) | **28.07%** *(`24.66%` `acc`)* | 27.30% | **+0.77 pp** | `MobileLLM 125M` (27.7%, 1T tok), `OpenELM 450M` (27.6%, 3x size, 1.8T tok), `OpenELM 270M` (26.5%, 1.8T tok), `Pythia 410M` (24.3%, 300B tok) |
| **SciQ** (`acc`) | **83.40%** *(`78.20%` `acc_norm`)* | 79.40% | **+4.00 pp** | `Pythia 410M` (82.2%, 2.7x size, 300B tok), `Pythia 160M` (74.1%, 300B tok), `Pythia 70M` (60.1%, 300B tok) |
| **ARC-Easy** (`acc`) | **53.58%** *(`48.36%` `acc_norm`)* | 47.52% | **+6.06 pp** | `TinyLlama 1.1B` (53.2%, 7.3x size, 3T tok), `Pythia 410M` (52.0%, 300B tok), `Pythia 1B` (50.2%, 6.6x size), `OpenELM 450M-Instruct` (50.0%, 1.8T tok), `OpenELM 450M` (48.1%), `MobileLLM-R1 140M` (47.3%, 4.2T tok), `OpenELM 270M-Instruct` (46.7%), `MobileLLM 125M` (45.5%, 1T tok), `SmolLM2 135M` (43.9%, 2T tok) |
| **WinoGrande** (`acc`) | **53.91%** | 50.91% | **+3.00 pp** | `Pythia 1B` (53.3%, 6.6x size), `OpenELM 270M-Instruct` (52.7%, 1.8T tok), `SmolLM2 360M` (52.5%, 2.4x size, 4T tok), `Gemma 3 270M-IT` (52.3%, 1.8x size, 6T tok), `Gemma 3 270M` (52.0%), `SmolLM2 135M` (51.3%, 2T tok), `MobileLLM-R1 140M` (51.0%, 4.2T tok), `MobileLLM 125M` (50.4%, 1T tok) |
| **HellaSwag** (`acc_norm`) | **36.45%** *(`31.82%` `acc`)* | 31.79% | **+4.66 pp** | `MobileLLM 125M` (36.4%, 1T tok), `Pythia 160M` (30.2%, 300B tok), `Pythia 70M` (27.3%, 300B tok) |
| **PIQA** (`acc_norm`) | **61.92%** *(`61.59%` `acc`)* | 57.73% | **+4.19 pp** | `Pythia 160M` (61.4%, 300B tok), `Pythia 70M` (53.2%, 300B tok) |

### MATH-500 Subject Breakdown

| Subject | Correct / Total | Greedy `pass@1` |
| :--- | :---: | :---: |
| Counting & Probability | 5 / 38 | 13.16% |
| Algebra | 15 / 124 | 12.10% |
| Number Theory | 6 / 62 | 9.68% |
| Prealgebra | 7 / 82 | 8.54% |
| Intermediate Algebra | 5 / 97 | 5.15% |
| Precalculus | 2 / 56 | 3.57% |
| Geometry | 1 / 41 | 2.44% |

### Failure Modes (`v1.1.0`)

| Benchmark | Empty | Unparsed | Truncated (`>= 768` tok) | Repetition Loop |
| :--- | :---: | :---: | :---: | :---: |
| **GSM8K** (`1,319`) | 0 (0.00%) | 10 (0.76%) | 7 (0.53%) | 68 (5.16%) |
| **MATH-500** (`500`) | 0 (0.00%) | 8 (1.60%) | 8 (1.60%) | 54 (10.80%) |

*Full raw JSON (including standard errors for every `lm-eval` task, `maj@8` / `pass@8`, subject breakdown, and failure buckets) is published in [`benchmarks/v1.1.0_results.json`](benchmarks/v1.1.0_results.json).*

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
- **`maj@8` / `pass@8`**: 8 samples (`do_sample=True`, `temperature=0.6`, `top_p=0.95`, `max_new_tokens=768`), majority vote over parsed non-empty answers

```bash
python -c "
import re, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from grpo import extract_answer

def has_rep_loop(text):
    return bool(re.search(r'(.{12,80}?)\1{3,}', text, re.DOTALL))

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
        unparsed += int(len(txt.strip()) > 0 and pred is None)
        truncated += int(seq.shape[0] >= 768 and int(seq[-1]) not in (32007, 32000))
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
- NorMuon (neuron-wise normalized) with Polar Switch (PS2-55) orthogonalization and Cautious Weight Decay + fused AdamW, `1-sqrt` WSD schedule, and native multi-GPU DDP (`torchrun`) support across all core stages

## Training Pipeline

1. **Pretraining**: 50B tokens (`190,734` steps) across a 70/30 two-phase curriculum (2048 context in Phase 1, 4096 context in Phase 2) of general, educational, math, code, and reasoning data with intra-document attention and boundary loss masking (`val_loss 3.4330`, `ppl 30.97`, `acc 0.3799`).
2. **Supervised Fine-Tuning**: `4,000` steps of Adaptive Thinking + multi-source effort-bucketed CoT, multi-turn chat, and strict output-constraint hygiene distillation (OpenMathInstruct-2, MetaMathQA, GSM8K, Hendrycks MATH, OpenMathReasoning, OpenCodeReasoning, Llama-Nemotron Science, SciQ, AI2 ARC, plus Llama-Nemotron Chat and SmolTalk2) supporting native `<think>...</think>` reasoning effort levels (`none`, `low`, `medium`, `high`).
3. **Reasoning RL (Round 1)**: budget-aware SAPO (Soft Adaptive Policy Optimization) + CISPO + Dr. GRPO + DAPO initialized from `sft/best.pt`, producing `v1.0.0` (`checkpoints/grpo/best.pt`).
4. **v1.1.0 On-Policy Anchored Polish + Round 2 Anti-Loop RLVR**: on-policy verified-solution & forward-KL math anchoring combined with multi-effort dialogue/role grounding (`polish.py`), followed by per-sequence SAPO RLVR (`grpo_r2.py`, `kl_coef=0.03`) across math, science, and verifiable multi-turn instruction tasks with explicit repetition-loop penalties. Reduces greedy repetition loops by `51-60%`, lifts `MATH-500` (`6.60% -> 8.20%`), `SciQ` (`81.90% -> 83.40%`), `ARC-Easy` (`52.82% -> 53.58%`), `ARC-Challenge` (`27.39% -> 28.07%`), and `WinoGrande` (`53.35% -> 53.91%`), and fixes speaker-role tracking and multi-turn arithmetic carry-over.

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
| `polish.py` | `v1.1.0` on-policy math-anchored multi-turn chat and speaker-role grounding |
| `grpo_r2.py` | `v1.1.0` Round 2 anti-loop SAPO RLVR across math, science, and verifiable multi-turn tasks |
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

## Serving

### llama.cpp

Pre-quantized GGUF weights (`F16`, `Q8_0`, `Q4_K_M`) are available at [plasmova/Superintelligence-2-GGUF](https://huggingface.co/plasmova/Superintelligence-2-GGUF). Because Superintelligence 2 uses a custom architecture (`ReasoningLMForCausalLM` with `BlockAttnRes`), run them with the [`superintelligence`](https://github.com/CyberTofue/llama.cpp/tree/superintelligence) branch of `llama.cpp`:

```bash
git clone -b superintelligence https://github.com/CyberTofue/llama.cpp.git
cd llama.cpp
cmake -B build && cmake --build build --config Release -j
./build/bin/llama-cli -hf plasmova/Superintelligence-2-GGUF:Q8_0 -sys "Reasoning effort: medium"
```

For an OpenAI-compatible API and web UI:

```bash
./build/bin/llama-server -hf plasmova/Superintelligence-2-GGUF:Q8_0 --port 8080 -c 4096
```

## Export

```bash
python export.py
```

Exports the latest completed checkpoint in Hugging Face format (including `chat_template.jinja` supporting `developer`/`system` roles, structured content arrays, and `reasoning_effort` / `enable_thinking`), ready for inference and `trust_remote_code` loading.

## Limitations & Dataset Licenses

- **151.6M parameter scope:** Superintelligence 2 (`v1.1.0`) is a compact research model optimized for math and science reasoning at sub-200M scale. It is not an open-ended general-purpose conversationalist or world-knowledge encyclopedia, and can still enter repetition loops under greedy decoding (`5.16%` on `GSM8K`, `10.80%` on `MATH-500`). Pair arithmetic with an external calculator tool and use `repetition_penalty=1.12` for chat.
- **Code/weights vs. upstream dataset licenses:** This repository and exported weights are released under **Apache-2.0**. Training scripts stream public third-party datasets with their own upstream licenses (for example, `allenai/sciq` is CC-BY-NC-3.0); users retraining for commercial use should review upstream dataset terms.
