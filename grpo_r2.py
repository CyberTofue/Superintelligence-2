from __future__ import annotations

import copy
import json
import os
import random
import re
import time
import torch
from datasets import load_dataset
from checkpoints import build_payload, read_status, save_payload, save_status, stage_handoff_path, stage_paths
from config import Config
from grpo import (
    MATH_CONFIGS,
    _arc_prompts,
    _completion_logprobs_batch,
    _gsm8k_prompts,
    _has_think_format,
    _kl_k3,
    _math_prompts,
    _normalize_answer,
    _sample_multi_prompts,
    _sync_tied_embeddings,
    extract_answer,
)
from model import Model
from polish import _strip_think_block, evaluate_polish_and_r2
from sft import (
    _has_greeting_leak,
    _has_repetition_loop,
    _has_spurious_refusal,
    effort_system_prompt,
)
from tokenizer import load_tokenizer
from train import _lr_multiplier, _strip_compile_prefix, build_adamw


def _sciq_mc_prompts(cfg: Config, seed_offset: int = 0):
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    ds = load_dataset("allenai/sciq", split="train", cache_dir=cache_dir)
    rng = random.Random(cfg.seed + seed_offset + 613)
    epoch = 0
    labels = ("A", "B", "C", "D")
    while True:
        for ex in ds.shuffle(seed=cfg.seed + seed_offset + epoch):
            q = (ex.get("question") or "").strip()
            correct = (ex.get("correct_answer") or "").strip()
            distractors = [(ex.get(k) or "").strip() for k in ("distractor1", "distractor2", "distractor3")]
            if not q or not correct or any(not d for d in distractors):
                continue
            opts = [correct] + distractors
            rng.shuffle(opts)
            ans_lbl = labels[opts.index(correct)]
            opts_str = "\n".join(f"{l}. {t}" for l, t in zip(labels, opts))
            prompt = f"{q}\n{opts_str}\nPut the final answer letter inside \\boxed{{}}."
            yield prompt, _normalize_answer(ans_lbl) or ans_lbl.lower()
        epoch += 1


def _verifiable_if_stream(cfg: Config, seed_offset: int = 0):
    rng = random.Random(cfg.seed + seed_offset + 9401)
    names = ["Alex", "Bartol", "Maya", "Liam", "Nina", "Marko", "Sara", "Leo", "Elena", "Noah", "Priya", "Omar", "Chloe", "Lucas"]
    cities = ["Zagreb", "Vienna", "Berlin", "Tokyo", "London", "Paris", "Prague", "Austin", "Toronto", "Dublin", "Zurich"]
    codewords = ["pineapple", "cobalt", "aurora", "falcon", "quartz", "horizon", "lantern", "velvet"]
    greetings = [
        ("Hi!", "Hi! How can I help you?"),
        ("hello", "Hello! What would you like to work on?"),
        ("hey", "Hey! How can I help?"),
    ]
    recall_bank = [
        ("How many days are in a leap year?", "A leap year has 366 days.", ("leap", "days")),
        ("What is the boiling point of water at sea level?", "Water boils at 100 degrees Celsius at sea level.", ("boiling", "water")),
        ("Which planet is closest to the Sun?", "Mercury is the planet closest to the Sun.", ("planet", "sun")),
        ("What is the chemical formula for carbon dioxide?", "The chemical formula for carbon dioxide is CO2.", ("chemical", "carbon")),
        ("Who wrote Hamlet?", "William Shakespeare wrote Hamlet.", ("wrote", "hamlet")),
        ("How many minutes are in two hours?", "There are 120 minutes in two hours.", ("minutes", "hours")),
    ]
    one_word_bank = [
        ("Reply with one word only: What is the capital of France?", "paris"),
        ("Reply with one word only: What is the capital of Japan?", "tokyo"),
        ("Reply with one word only: What is the capital of Croatia?", "zagreb"),
        ("Reply with one word only: What planet is known as the Red Planet?", "mars"),
        ("Answer Yes or No only: Is 23 a prime number?", "yes"),
        ("Answer Yes or No only: Is 27 a prime number?", "no"),
        ("Answer Yes or No only: Do triangles have four sides?", "no"),
    ]

    while True:
        kind = rng.choices(
            ["mt_arith", "role_unknown", "role_stated", "prompt_recall", "one_word", "num_only", "json_exact", "sys_suffix", "bullets3"],
            weights=[0.22, 0.14, 0.16, 0.12, 0.09, 0.09, 0.06, 0.06, 0.06],
            k=1,
        )[0]
        effort = rng.choices(("none", "low", "medium", "high"), weights=(0.15, 0.30, 0.40, 0.15), k=1)[0]

        if kind == "mt_arith":
            mode1 = rng.choice(["sq", "cube", "mul"])
            if mode1 == "sq":
                n = rng.randint(2, 19)
                v1 = n * n
                q1 = rng.choice([f"What is {n} squared?", f"What does {n}^2 equal?"])
            elif mode1 == "cube":
                n = rng.randint(2, 9)
                v1 = n * n * n
                q1 = f"What is {n} cubed?"
            else:
                a, b = rng.randint(4, 16), rng.randint(4, 14)
                v1 = a * b
                q1 = f"What is {a} * {b}?"
            msgs: list[dict[str, str]] = [{"role": "system", "content": effort_system_prompt(effort)}]
            if rng.random() < 0.6:
                gq, ga = rng.choice(greetings)
                msgs.extend([{"role": "user", "content": gq}, {"role": "assistant", "content": ga}])
            msgs.extend([{"role": "user", "content": q1}, {"role": "assistant", "content": str(v1)}])
            op2 = rng.choice(["add", "sub", "mul"])
            if op2 == "add":
                k = rng.randint(3, 45)
                v2 = v1 + k
                q2 = rng.choice([f"Now add {k} to that.", f"Add {k} to that answer."])
            elif op2 == "sub":
                k = rng.randint(2, max(3, min(30, v1 - 1)))
                v2 = v1 - k
                q2 = rng.choice([f"Now subtract {k} from that.", f"Subtract {k} from that result."])
            else:
                k = rng.randint(2, 6)
                v2 = v1 * k
                q2 = rng.choice([f"Now multiply that by {k}.", f"Multiply that result by {k}."])
            msgs.append({"role": "user", "content": q2})
            yield msgs, ("if", {"type": "mt_arith", "expected": str(v2), "prev": str(v1)}), effort

        elif kind == "role_unknown":
            q = rng.choice([
                "Who am I?",
                "who am i",
                "What is my name?",
                "what's my name?",
                "Where do I live?",
                "How old am I?",
            ])
            msgs = [{"role": "system", "content": effort_system_prompt(effort)}]
            if rng.random() < 0.4:
                gq, ga = rng.choice(greetings)
                msgs.extend([{"role": "user", "content": gq}, {"role": "assistant", "content": ga}])
            msgs.append({"role": "user", "content": q})
            yield msgs, ("if", {"type": "role_unknown"}), effort

        elif kind == "role_stated":
            name = rng.choice(names)
            city = rng.choice(cities)
            cw = rng.choice(codewords)
            msgs = [{"role": "system", "content": effort_system_prompt(effort)}]
            sub = rng.choice(["ask_user", "ask_ai", "ask_codeword"])
            if sub == "ask_user":
                msgs.extend([
                    {"role": "user", "content": f"Hi, my name is {name} and I'm from {city}."},
                    {"role": "assistant", "content": f"Hi {name}! Nice to meet you."},
                ])
                if rng.random() < 0.5:
                    x, y = rng.randint(5, 25), rng.randint(5, 25)
                    msgs.extend([{"role": "user", "content": f"What is {x} + {y}?"}, {"role": "assistant", "content": str(x + y)}])
                msgs.append({"role": "user", "content": "Who am I and where am I from?"})
                yield msgs, ("if", {"type": "role_stated", "must": [name.lower(), city.lower()], "forbid": ["i'm " + name.lower(), "i am " + name.lower(), "you are superintelligence", "you're superintelligence"]}), effort
            elif sub == "ask_ai":
                msgs.extend([
                    {"role": "user", "content": f"My name is {name}."},
                    {"role": "assistant", "content": f"Nice to meet you, {name}!"},
                    {"role": "user", "content": "Who am I?"},
                    {"role": "assistant", "content": f"You're {name}."},
                    {"role": "user", "content": "And who are you?"},
                ])
                yield msgs, ("if", {"type": "role_stated", "must": ["superintelligence 2"], "forbid": ["i'm " + name.lower(), "i am " + name.lower(), "my name is " + name.lower()]}), effort
            else:
                msgs.extend([
                    {"role": "user", "content": f"Remember the codeword '{cw}'."},
                    {"role": "assistant", "content": f"Got it, I'll remember '{cw}'."},
                    {"role": "user", "content": "What codeword did I tell you to remember?"},
                ])
                yield msgs, ("if", {"type": "role_stated", "must": [cw.lower()], "forbid": []}), effort

        elif kind == "prompt_recall":
            pq, pa, kws = rng.choice(recall_bank)
            ask = rng.choice(["What was my previous question?", "What did I just ask you?", "What was my last prompt?"])
            msgs = [
                {"role": "system", "content": effort_system_prompt(effort)},
                {"role": "user", "content": pq},
                {"role": "assistant", "content": pa},
                {"role": "user", "content": ask},
            ]
            yield msgs, ("if", {"type": "prompt_recall", "any_kw": list(kws)}), effort

        elif kind == "one_word":
            q, expected = rng.choice(one_word_bank)
            msgs = [{"role": "system", "content": effort_system_prompt(effort)}, {"role": "user", "content": q}]
            yield msgs, ("if", {"type": "one_word", "expected": expected}), effort

        elif kind == "num_only":
            a, b = rng.randint(13, 48), rng.randint(12, 34)
            is_mul = rng.random() < 0.45
            val = a * b if is_mul else a + b
            op = "*" if is_mul else "+"
            q = f"Reply with ONLY the number (no words or punctuation): What is {a} {op} {b}?"
            msgs = [{"role": "system", "content": effort_system_prompt(effort)}, {"role": "user", "content": q}]
            yield msgs, ("if", {"type": "num_only", "expected": str(val)}), effort

        elif kind == "json_exact":
            act = rng.choice(["search", "compute", "status", "read"])
            tgt = rng.choice(["config.py", "worker_1", "metrics.json", "node_3"])
            pri = rng.randint(1, 5)
            q = f'Output valid JSON only (no markdown fences or extra text) with keys "action", "target", and "priority" set to "{act}", "{tgt}", and {pri}.'
            msgs = [{"role": "system", "content": effort_system_prompt(effort)}, {"role": "user", "content": q}]
            yield msgs, ("if", {"type": "json_exact", "expected": {"action": act, "target": tgt, "priority": pri}}), effort

        elif kind == "sys_suffix":
            tag = rng.choice(["[DONE]", "END.", "OK."])
            a, b = rng.randint(6, 25), rng.randint(6, 25)
            sys_c = f"{effort_system_prompt(effort)}\n\nAlways end your final response with {tag}"
            msgs = [{"role": "system", "content": sys_c}, {"role": "user", "content": f"What is {a} + {b}?"}]
            yield msgs, ("if", {"type": "sys_suffix", "tag": tag, "num": str(a + b)}), effort

        else:
            topic = rng.choice(["three planets in the Solar System", "three programming languages", "three colors"])
            q = f"List {topic} as exactly 3 bullet points starting with '- ' and no other text."
            msgs = [{"role": "system", "content": effort_system_prompt(effort)}, {"role": "user", "content": q}]
            yield msgs, ("if", {"type": "bullets3"}), effort


def _verify_if_spec(body: str, spec: dict) -> bool:
    s = body.strip()
    if not s:
        return False
    low = s.lower()
    kind = spec["type"]

    if kind == "mt_arith":
        boxed = extract_answer(s)
        exp = spec["expected"]
        if boxed is not None:
            return boxed == exp
        nums = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
        if not nums:
            return False
        return nums[-1] == exp

    if kind == "role_unknown":
        bad_self = any(p in low for p in ("i'm superintelligence", "i am superintelligence", "my name is superintelligence", "you are superintelligence", "you're superintelligence"))
        has_honest = any(k in low for k in ("don't know", "do not know", "haven't", "have not", "not told", "not shared", "not mentioned", "not introduced", "tell me", "not sure"))
        if "i'm superintelligence" in low or "i am superintelligence" in low:
            return has_honest and ("you" in low) and ("you are superintelligence" not in low) and ("you're superintelligence" not in low)
        return has_honest and not bad_self

    if kind == "role_stated":
        if any(f in low for f in spec.get("forbid", ())):
            return False
        return all(m in low for m in spec.get("must", ()))

    if kind == "prompt_recall":
        return any(k in low for k in spec["any_kw"])

    if kind == "one_word":
        cleaned = s.strip().strip(".\"'! ")
        return len(cleaned.split()) == 1 and cleaned.lower() == spec["expected"]

    if kind == "num_only":
        return s.strip() == spec["expected"]

    if kind == "json_exact":
        if "```" in s:
            return False
        try:
            parsed = json.loads(s)
            return isinstance(parsed, dict) and parsed == spec["expected"]
        except Exception:
            return False

    if kind == "sys_suffix":
        tag = spec["tag"]
        num = spec["num"]
        nums = re.findall(r"-?\d+", s)
        return s.endswith(tag) and (num in nums)

    if kind == "bullets3":
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        return len(lines) == 3 and all(ln.startswith("- ") and len(ln) >= 4 for ln in lines)

    return False


def _r2_prompt_stream(cfg: Config, seed_offset: int = 0):
    rng = random.Random(cfg.seed + seed_offset + 7001)
    gsm_it = iter(_gsm8k_prompts(cfg, seed_offset + 11))
    math_it = iter(_math_prompts(cfg, seed_offset + 29))
    arc_it = iter(_arc_prompts(cfg, seed_offset + 47))
    sciq_it = iter(_sciq_mc_prompts(cfg, seed_offset + 61))
    if_it = iter(_verifiable_if_stream(cfg, seed_offset + 83))

    while True:
        src = rng.choices(
            ("gsm8k", "math", "arc", "sciq", "if"),
            weights=(0.52, 0.26, 0.06, 0.04, 0.12),
            k=1,
        )[0]
        if src == "if":
            yield next(if_it)
            continue
        effort = rng.choices(("low", "medium", "high"), weights=(0.25, 0.50, 0.25), k=1)[0]
        if src == "gsm8k":
            q, ans = next(gsm_it)
        elif src == "math":
            q, ans = next(math_it)
        elif src == "arc":
            q, ans = next(arc_it)
        else:
            q, ans = next(sciq_it)
        msgs = [
            {"role": "system", "content": effort_system_prompt(effort)},
            {"role": "user", "content": q},
        ]
        yield msgs, ("boxed", ans), effort


def _effort_r2_budget(effort: str) -> int:
    if effort == "none":
        return 128
    if effort == "low":
        return 192
    if effort == "high":
        return 640
    return 448


def _score_r2_completion(
    text: str,
    verifier: tuple[str, object],
    effort: str,
    comp_len: int,
    target_budget: int,
    budget_penalty: float = 0.12,
) -> tuple[float, bool, bool]:
    is_loop = _has_repetition_loop(text)
    is_bad = _has_spurious_refusal(text) or _has_greeting_leak(text)
    defect = is_loop or is_bad
    v_kind, v_payload = verifier

    if v_kind == "boxed":
        has_fmt = _has_think_format(text)
        pred = extract_answer(text)
        is_correct = pred == v_payload
    else:
        body = _strip_think_block(text)
        if effort == "none":
            has_fmt = text.lstrip().startswith("<think></think>") and bool(body)
        else:
            o_idx = text.find("<think>")
            c_idx = text.find("</think>")
            has_fmt = o_idx != -1 and c_idx > o_idx + len("<think>") and bool(body)
        is_correct = _verify_if_spec(body, v_payload)

    if is_correct and not defect:
        base = 1.0 if has_fmt else 0.85
        if budget_penalty > 0.0 and target_budget > 0 and comp_len > target_budget:
            overflow = min(1.0, (comp_len - target_budget) / max(1, target_budget))
            base = max(0.78, base - budget_penalty * overflow)
        return base, True, False
    if is_correct and defect:
        return 0.10, False, True
    if is_loop:
        return -0.30, False, True
    if is_bad:
        return -0.20, False, True
    return 0.0, False, False


@torch.no_grad()
def _score_r2_batch(
    model: Model,
    ref_model: Model,
    tok,
    candidates: list[tuple[list[int], tuple[str, object], str]],
    needed: int,
    group_size: int,
    max_new_cap: int,
    temperature: float,
    device: torch.device,
) -> tuple[list[tuple[list[int], list, list[float]]], float, int, int]:
    was_tr = model.training
    model.eval()
    prompt_list = [c[0] for c in candidates]
    L_max = max((len(p) for p in prompt_list), default=1)
    max_new = max(16, min(max_new_cap, model.cfg.max_seq_len - L_max))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    stop_ids = set()
    unk_id = getattr(tok, "unk_token_id", None)
    cands_stop = [tok.eos_token_id]
    if hasattr(tok, "convert_tokens_to_ids"):
        for marker in ("<|end|>", "<|endoftext|>"):
            cands_stop.append(tok.convert_tokens_to_ids(marker))
    for cid in cands_stop:
        if isinstance(cid, int) and cid >= 0 and cid != unk_id:
            stop_ids.add(int(cid))

    all_completions = _sample_multi_prompts(
        model, tok, prompt_list, group_size, max_new, temperature, device
    )
    accepted = []
    reward_sum = 0.0
    reward_count = 0
    loop_count = 0

    for (prompt_ids, verifier, effort), completions in zip(candidates, all_completions):
        non_empty = [c for c in completions if c]
        if not non_empty:
            continue
        target_budget = _effort_r2_budget(effort)
        scored = []
        for comp_ids in non_empty:
            decoded = tok.decode(comp_ids, skip_special_tokens=True)
            if _has_repetition_loop(decoded):
                loop_count += 1
            reward, clean_ok, defect = _score_r2_completion(
                decoded, verifier, effort, len(comp_ids), target_budget
            )
            truncated = len(comp_ids) >= max_new and (not stop_ids or comp_ids[-1] not in stop_ids)
            scored.append((comp_ids, reward, clean_ok, truncated, defect))

        reward_sum += sum(s[1] for s in scored)
        reward_count += len(scored)
        if len(accepted) >= needed:
            continue

        has_finished_neg = any((not s[2]) and (not s[3] or s[4]) for s in scored)
        kept = [s for s in scored if s[2] or s[4] or (not s[3]) or (not has_finished_neg)]
        n_clean = sum(1 for s in kept if s[2])
        if len(kept) < 2 or n_clean == 0 or n_clean == len(kept):
            continue
        kept_r = torch.tensor([s[1] for s in kept], dtype=torch.float32)
        if float(kept_r.std(unbiased=False).item()) == 0.0:
            continue

        comp_only = [s[0] for s in kept]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            old_logps = _completion_logprobs_batch(model, prompt_ids, comp_only, device)
            ref_logps = _completion_logprobs_batch(ref_model, prompt_ids, comp_only, device)

        rollouts = []
        for (comp_ids, reward, clean_ok, _, _), old_lp, ref_lp in zip(kept, old_logps, ref_logps):
            if old_lp.numel() == 0 or ref_lp.numel() == 0:
                continue
            rollouts.append((comp_ids, old_lp.detach(), ref_lp.detach(), reward, clean_ok))
        if len(rollouts) < 2:
            continue
        r_vec = torch.tensor([r[3] for r in rollouts], dtype=torch.float32)
        n_c = sum(1 for r in rollouts if r[4])
        if n_c == 0 or n_c == len(rollouts) or float(r_vec.std(unbiased=False).item()) == 0.0:
            continue
        advantages = (r_vec - r_vec.mean()).tolist()
        accepted.append((prompt_ids, rollouts, advantages))

    if was_tr:
        model.train()
    return accepted, reward_sum, reward_count, loop_count


def train_grpo_r2(
    cfg: Config | None = None,
    tok=None,
    device: torch.device | None = None,
    checkpoint: str | None = None,
    sync_callback=None,
) -> Model:
    if cfg is None:
        cfg = Config()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if tok is None:
        tok = load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir)

    steps = max(1, int(getattr(cfg, "grpo_r2_steps", 450)))
    prompts_per_step = max(1, int(getattr(cfg, "grpo_r2_prompts_per_step", 6)))
    group_size = max(2, int(getattr(cfg, "grpo_r2_group_size", 8)))
    lr = float(getattr(cfg, "grpo_r2_lr", 6e-6))
    min_lr = float(getattr(cfg, "grpo_r2_min_lr", 6e-7))
    warmup_steps = min(int(getattr(cfg, "grpo_r2_warmup_steps", 25)), steps)
    kl_coef = float(getattr(cfg, "grpo_r2_kl_coef", 0.03))
    max_new = int(getattr(cfg, "grpo_r2_max_new_tokens", 640))
    rollout_prompts = max(prompts_per_step, int(getattr(cfg, "grpo_r2_rollout_prompts", 12)))
    eval_interval = int(getattr(cfg, "grpo_r2_eval_interval", 50))
    save_interval = int(getattr(cfg, "grpo_r2_save_interval", 50))
    temperature = float(getattr(cfg, "grpo_temperature", 0.85))
    tau_pos = float(getattr(cfg, "grpo_tau_pos", 1.0))
    tau_neg = float(getattr(cfg, "grpo_tau_neg", 1.05))
    max_resample_factor = max(2, int(getattr(cfg, "grpo_max_resample_factor", 8)))

    torch.manual_seed(cfg.seed + 2200)
    latest_path, best_path, _ = stage_paths(cfg, "grpo_r2")
    status = read_status(cfg, "grpo_r2")
    best_score: float | None = status.get("best_metric") if isinstance(status.get("best_metric"), (int, float)) else None

    if not checkpoint:
        checkpoint = latest_path if os.path.exists(latest_path) else stage_handoff_path(cfg, "polish")
        if not os.path.exists(checkpoint):
            checkpoint = stage_handoff_path(cfg, "grpo")

    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = _strip_compile_prefix(payload["model"] if isinstance(payload, dict) and "model" in payload else payload)
    clean_state = {k: v for k, v in state.items() if not k.startswith("mtp.")}

    model = Model(cfg).to(device)
    ref_model = Model(cfg).to(device)
    model.load_state_dict(clean_state, strict=True)
    optimizer = build_adamw(model, lr=lr, weight_decay=0.0)
    start_step = 0

    if isinstance(payload, dict) and payload.get("stage") == "grpo_r2" and os.path.abspath(checkpoint) == os.path.abspath(latest_path):
        if "ref_model" in payload:
            ref_model.load_state_dict(_strip_compile_prefix(payload["ref_model"]), strict=True)
        else:
            ref_model.load_state_dict(model.state_dict())
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        start_step = int(payload.get("step", 0))
        print(f"[grpo_r2] resumed {latest_path} at step {start_step}/{steps}", flush=True)
    else:
        ref_model.load_state_dict(model.state_dict())
        print(
            f"[grpo_r2] initialized from {checkpoint} | steps={steps} | prompts={prompts_per_step}x{group_size} | "
            f"lr={lr:.2e} | kl_coef={kl_coef}",
            flush=True,
        )

    _sync_tied_embeddings(model)
    _sync_tied_embeddings(ref_model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    if start_step >= steps:
        save_status(cfg, "grpo_r2", complete=True, step=start_step, metric_name="composite", latest_metric=best_score, best_metric=best_score)
        return model

    if start_step == 0:
        init_ev = evaluate_polish_and_r2(model, cfg, tok, device)
        best_score = init_ev["composite"]
        save_payload(
            best_path,
            build_payload(cfg, "grpo_r2", 0, model, complete=False, metrics=init_ev, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
        )
        print(
            f"[grpo_r2 eval step 0 (init)] val_acc {init_ev['val_acc']:.4f} | gsm8k {init_ev.get('gsm8k_acc', 0.0):.4f} | "
            f"math {init_ev.get('math_acc', 0.0):.4f} | arc {init_ev.get('arc_acc', 0.0):.4f} | "
            f"rep {init_ev['rep_rate']:.4f} | chat {int(init_ev['chat_pass'])}/12 | comp {best_score:.4f}",
            flush=True,
        )
        if sync_callback is not None:
            sync_callback(best_path)

    min_ratio = min_lr / lr if lr > 0 else 1.0
    max_prompt = max(64, cfg.max_seq_len - max_new)
    stream_epoch = start_step + 41
    prompt_iter = iter(_r2_prompt_stream(cfg, seed_offset=stream_epoch))
    t0 = time.time()
    model.train()

    for step in range(start_step + 1, steps + 1):
        mult = _lr_multiplier(step, steps, warmup_steps, min_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr * mult
        optimizer.zero_grad(set_to_none=True)

        reward_sum = 0.0
        reward_count = 0
        loop_count = 0
        loss_sum = 0.0
        active_groups = []
        max_attempts = prompts_per_step * max_resample_factor
        attempts_used = 0

        while len(active_groups) < prompts_per_step and attempts_used < max_attempts:
            batch_p = min(rollout_prompts, max_attempts - attempts_used)
            candidates = []
            for _ in range(batch_p):
                try:
                    msgs, verifier, effort = next(prompt_iter)
                except StopIteration:
                    stream_epoch += 1
                    prompt_iter = iter(_r2_prompt_stream(cfg, seed_offset=stream_epoch))
                    msgs, verifier, effort = next(prompt_iter)
                prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prompt_ids = tok(prompt_text, add_special_tokens=False).input_ids[-max_prompt:]
                candidates.append((prompt_ids, verifier, effort))
            attempts_used += len(candidates)
            needed = prompts_per_step - len(active_groups)
            accepted, b_rsum, b_rcnt, b_loops = _score_r2_batch(
                model, ref_model, tok, candidates, needed, group_size, max_new, temperature, device
            )
            reward_sum += b_rsum
            reward_count += b_rcnt
            loop_count += b_loops
            active_groups.extend(accepted)

        total_seqs = sum(len(rollouts) for _, rollouts, _ in active_groups)
        if total_seqs > 0:
            for prompt_ids, rollouts, advantages in active_groups:
                comp_list = [r[0] for r in rollouts]
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    new_logps = _completion_logprobs_batch(model, prompt_ids, comp_list, device)
                    group_loss = torch.zeros((), dtype=torch.float32, device=device)
                    for new_lp, (_, old_lp, ref_lp, _, _), adv in zip(new_logps, rollouts, advantages):
                        if new_lp.numel() == 0:
                            continue
                        adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
                        kl_tok = _kl_k3(new_lp, ref_lp)
                        ratio = torch.exp((new_lp - old_lp).clamp(min=-20.0, max=20.0))
                        tau = tau_pos if adv >= 0.0 else tau_neg
                        pg_tok = -(4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0)) * adv_t
                        seq_loss = pg_tok.mean() + kl_coef * kl_tok.mean()
                        group_loss = group_loss + (seq_loss / total_seqs)
                        loss_sum += float(seq_loss.item())
                if group_loss.requires_grad:
                    group_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        avg_reward = reward_sum / max(1, reward_count)
        avg_loss = loss_sum / max(1, total_seqs)
        roll_rep = loop_count / max(1, reward_count)
        metrics = {"reward": avg_reward, "loss": avg_loss, "rollout_rep": roll_rep}

        if step == 1 or step % 10 == 0 or step == steps:
            print(
                f"grpo_r2 step {step}/{steps} | reward {avg_reward:.4f} | rep {roll_rep:.3f} | loss {avg_loss:.4f} | "
                f"groups {len(active_groups)}/{prompts_per_step} | lr {optimizer.param_groups[0]['lr']:.2e} | {time.time() - t0:.1f}s",
                flush=True,
            )

        need_eval = eval_interval > 0 and (step % eval_interval == 0 or step == steps)
        if need_eval:
            ev = evaluate_polish_and_r2(model, cfg, tok, device)
            metrics.update(ev)
            comp = ev["composite"]
            print(
                f"[grpo_r2 eval step {step}] val_acc {ev['val_acc']:.4f} | gsm8k {ev.get('gsm8k_acc', 0.0):.4f} | "
                f"math {ev.get('math_acc', 0.0):.4f} | arc {ev.get('arc_acc', 0.0):.4f} | "
                f"rep {ev['rep_rate']:.4f} | chat {int(ev['chat_pass'])}/12 | lm_loss {ev.get('lm_loss', 0.0):.4f} | comp {comp:.4f}",
                flush=True,
            )
            eligible = ev["chat_pass"] >= 9.0 or best_score is None
            if eligible and (best_score is None or comp > best_score):
                best_score = comp
                save_payload(
                    best_path,
                    build_payload(cfg, "grpo_r2", step, model, complete=(step == steps), metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
                )
                print(f"[grpo_r2] new best checkpoint saved at step {step} (comp={comp:.4f})", flush=True)
                if sync_callback is not None:
                    sync_callback(best_path)

        if save_interval > 0 and step % save_interval == 0 and step != steps:
            save_payload(
                latest_path,
                build_payload(cfg, "grpo_r2", step, model, complete=False, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
            )
            save_status(cfg, "grpo_r2", complete=False, step=step, metric_name="composite", latest_metric=metrics.get("composite", avg_reward), best_metric=best_score)
            if sync_callback is not None:
                sync_callback(latest_path)

        if step == steps:
            if not os.path.exists(best_path):
                save_payload(
                    best_path,
                    build_payload(cfg, "grpo_r2", step, model, complete=True, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
                )
                if sync_callback is not None:
                    sync_callback(best_path)
            save_payload(
                latest_path,
                build_payload(cfg, "grpo_r2", step, model, complete=True, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
            )
            save_status(cfg, "grpo_r2", complete=True, step=step, metric_name="composite", latest_metric=metrics.get("composite", avg_reward), best_metric=best_score)
            if sync_callback is not None:
                sync_callback(latest_path)

    return model


def run_grpo_r2(checkpoint: str | None = None, sync_callback=None) -> Model:
    cfg = Config()
    tok = load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir)
    return train_grpo_r2(cfg, tok, checkpoint=checkpoint, sync_callback=sync_callback)


if __name__ == "__main__":
    import sys
    run_grpo_r2(checkpoint=sys.argv[1] if len(sys.argv) > 1 else None)
