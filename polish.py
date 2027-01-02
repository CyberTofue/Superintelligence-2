from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from checkpoints import build_payload, read_status, save_payload, save_status, stage_handoff_path, stage_paths
from config import Config
from grpo import (
    MATH_CONFIGS,
    _effort_budget,
    _has_think_format,
    _normalize_answer,
    _sample_completion,
    _sample_multi_prompts,
    _split_train_val,
    _sync_tied_embeddings,
    extract_answer,
)
from model import Model
from sft import (
    _SFT_SMOLTALK2_EVERYDAY_SOURCE,
    _SFT_SMOLTALK2_MT_IF_THINK_SOURCE,
    _SFT_SMOLTALK2_SYSTEMCHATS_SOURCE,
    _arc_sft_stream,
    _build_effort_reply,
    _gsm8k_sft_stream,
    _has_greeting_leak,
    _has_repetition_loop,
    _has_spurious_refusal,
    _is_trivial_chat_prompt,
    _math_sft_stream,
    _nemotron_chat_sft_stream,
    _sciq_sft_stream,
    _smoltalk_sft_stream,
    _split_think_and_answer,
    effort_system_prompt,
)
from tokenizer import load_tokenizer
from train import _strip_compile_prefix, build_adamw, evaluate as evaluate_lm


def _strip_think_block(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.replace("<think>", "").strip()


def _format_turn_target(
    history: list[dict[str, str]],
    target_reply: str,
    tok,
    max_seq_len: int,
    effort: str,
) -> tuple[list[int], list[int]] | None:
    sys_content = effort_system_prompt(effort)
    start_idx = 0
    if history and history[0]["role"] == "system":
        extra = history[0]["content"].strip()
        if extra and "reasoning effort:" not in extra.lower():
            sys_content = f"{sys_content}\n\n{extra}"
        elif extra:
            sys_content = extra
        start_idx = 1
    conv: list[dict[str, str]] = [{"role": "system", "content": sys_content}]
    for msg in history[start_idx:]:
        role = msg["role"]
        content = msg["content"].strip()
        if role == "assistant":
            content = _strip_think_block(content)
        if not content:
            continue
        if len(conv) > 1 and conv[-1]["role"] == role:
            continue
        conv.append({"role": role, "content": content})
    if len(conv) < 2 or conv[-1]["role"] != "user":
        return None
    full_conv = conv + [{"role": "assistant", "content": target_reply}]
    prompt_text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    full_text = tok.apply_chat_template(full_conv, tokenize=False, add_generation_prompt=False)
    prompt_ids = tok(prompt_text, add_special_tokens=False).input_ids
    full_ids = tok(full_text, add_special_tokens=False).input_ids
    if len(full_ids) <= len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
        eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
        target_ids = tok(target_reply + "<|end|>\n", add_special_tokens=False).input_ids + eos
        full_ids = prompt_ids + target_ids
    if len(prompt_ids) >= max_seq_len - 16 or len(full_ids) > max_seq_len:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    if not any(x != -100 for x in labels[1:]):
        return None
    return full_ids, labels


def _onpolicy_prompt_candidates(cfg: Config, count: int) -> list[tuple[str, str, str]]:
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    rng = random.Random(cfg.seed + 3101)
    gsm_ds = _split_train_val(load_dataset("openai/gsm8k", name="main", split="train", cache_dir=cache_dir), 128, take_val=False).shuffle(seed=cfg.seed + 11)
    math_iters = [
        iter(_split_train_val(load_dataset("EleutherAI/hendrycks_math", name=name, split="train", cache_dir=cache_dir), 32, take_val=False).shuffle(seed=cfg.seed + 30 + i))
        for i, name in enumerate(MATH_CONFIGS)
    ]
    arc_iters = [
        iter(_split_train_val(load_dataset("allenai/ai2_arc", name=name, split="train", cache_dir=cache_dir), 64, take_val=False).shuffle(seed=cfg.seed + 70 + i))
        for i, name in enumerate(("ARC-Challenge", "ARC-Easy"))
    ]
    sciq_ds = iter(load_dataset("allenai/sciq", split="train", cache_dir=cache_dir).shuffle(seed=cfg.seed + 95))
    gsm_it = iter(gsm_ds)
    out: list[tuple[str, str, str]] = []
    efforts = ("low", "medium", "high")
    eff_w = (0.25, 0.55, 0.20)
    attempts = 0
    while len(out) < count and attempts < count * 6:
        attempts += 1
        src = rng.choices(("gsm", "math", "arc", "sciq"), weights=(0.55, 0.25, 0.12, 0.08), k=1)[0]
        eff = rng.choices(efforts, weights=eff_w, k=1)[0]
        try:
            if src == "gsm":
                ex = next(gsm_it)
                ans = extract_answer(ex.get("answer") or "")
                q = (ex.get("question") or "").strip()
                if q and ans is not None:
                    out.append((f"{q}\n\nPut your final answer inside \\boxed{{}}.", ans, eff))
            elif src == "math":
                mi = rng.randrange(len(math_iters))
                ex = next(math_iters[mi])
                ans = extract_answer(ex.get("solution") or "")
                q = (ex.get("problem") or "").strip()
                if q and ans is not None:
                    out.append((f"{q}\n\nPut your final answer inside \\boxed{{}}.", ans, eff))
            elif src == "arc":
                ai = rng.randrange(len(arc_iters))
                ex = next(arc_iters[ai])
                ans = _normalize_answer(ex.get("answerKey"))
                choices = ex.get("choices") or {}
                texts = choices.get("text") or []
                labels = choices.get("label") or []
                if ans is not None and texts:
                    opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
                    out.append((f"{ex['question']}\n{opts}\nPut the final answer letter inside \\boxed{{}}.", ans, eff))
            else:
                ex = next(sciq_ds)
                q = (ex.get("question") or "").strip()
                correct = (ex.get("correct_answer") or "").strip()
                distractors = [(ex.get(k) or "").strip() for k in ("distractor1", "distractor2", "distractor3")]
                if q and correct and all(distractors):
                    opts_list = [correct] + distractors
                    rng.shuffle(opts_list)
                    lbls = ("A", "B", "C", "D")
                    ans_lbl = lbls[opts_list.index(correct)]
                    opts_str = "\n".join(f"{l}. {t}" for l, t in zip(lbls, opts_list))
                    out.append((f"{q}\n{opts_str}\nPut the final answer letter inside \\boxed{{}}.", _normalize_answer(ans_lbl) or ans_lbl.lower(), "low"))
        except StopIteration:
            continue
    return out


@torch.no_grad()
def _build_onpolicy_bank(
    model: Model,
    cfg: Config,
    tok,
    device: torch.device,
    max_seq_len: int,
    bank_path: str,
) -> list[tuple[list[int], list[int], str, str]]:
    if os.path.exists(bank_path):
        try:
            saved = torch.load(bank_path, map_location="cpu", weights_only=False)
            if isinstance(saved, list) and len(saved) >= 64:
                print(f"[polish] loaded cached on-policy anchor bank: {len(saved)} verified solutions ({bank_path})", flush=True)
                return saved
        except Exception:
            pass
    target_prompts = max(128, int(getattr(cfg, "polish_onpolicy_prompts", 1024)))
    cands = _onpolicy_prompt_candidates(cfg, target_prompts)
    print(f"[polish] collecting on-policy verified anchor bank from {len(cands)} train prompts...", flush=True)
    was_tr = model.training
    model.eval()
    bank: list[tuple[list[int], list[int], str, str]] = []
    batch_sz = 32
    max_new = 576
    max_prompt = max(64, max_seq_len - max_new)
    t0 = time.time()
    for b0 in range(0, len(cands), batch_sz):
        sub = cands[b0 : b0 + batch_sz]
        p_ids_list = []
        for q, _, eff in sub:
            ptxt = tok.apply_chat_template(
                [{"role": "system", "content": effort_system_prompt(eff)}, {"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            p_ids_list.append(tok(ptxt, add_special_tokens=False).input_ids[-max_prompt:])
        greedy_groups = _sample_multi_prompts(model, tok, p_ids_list, 1, max_new, 0.0, device)
        retry_idx = []
        retry_pids = []
        for idx_s, ((q, ans, eff), g_out) in enumerate(zip(sub, greedy_groups)):
            comp = g_out[0] if g_out else []
            txt = tok.decode(comp, skip_special_tokens=True).strip()
            if (
                txt
                and _has_think_format(txt)
                and not _has_repetition_loop(txt)
                and not _has_spurious_refusal(txt)
                and extract_answer(txt) == ans
            ):
                enc = _format_turn_target([{"role": "user", "content": q}], txt, tok, max_seq_len, eff)
                if enc is not None:
                    clean_a = _strip_think_block(txt)
                    bank.append((enc[0], enc[1], q, clean_a))
                    continue
            retry_idx.append(idx_s)
            retry_pids.append(p_ids_list[idx_s])
        if retry_pids:
            sampled_groups = _sample_multi_prompts(model, tok, retry_pids, 2, max_new, 0.65, device)
            for idx_s, s_group in zip(retry_idx, sampled_groups):
                q, ans, eff = sub[idx_s]
                for comp in s_group:
                    txt = tok.decode(comp, skip_special_tokens=True).strip()
                    if (
                        txt
                        and _has_think_format(txt)
                        and not _has_repetition_loop(txt)
                        and not _has_spurious_refusal(txt)
                        and extract_answer(txt) == ans
                    ):
                        enc = _format_turn_target([{"role": "user", "content": q}], txt, tok, max_seq_len, eff)
                        if enc is not None:
                            clean_a = _strip_think_block(txt)
                            bank.append((enc[0], enc[1], q, clean_a))
                            break
    if was_tr:
        model.train()
    os.makedirs(os.path.dirname(bank_path), exist_ok=True)
    torch.save(bank, bank_path)
    print(f"[polish] built on-policy bank: {len(bank)}/{len(cands)} clean verified solutions in {time.time() - t0:.1f}s", flush=True)
    return bank


def _pure_kl_math_stream(cfg: Config, tok, max_seq_len: int, seed_offset: int = 0):
    rng = random.Random(cfg.seed + seed_offset + 4409)
    sources = [
        (0.42, iter(_gsm8k_sft_stream(cfg, seed_offset + 101))),
        (0.28, iter(_math_sft_stream(cfg, seed_offset + 203))),
        (0.16, iter(_arc_sft_stream(cfg, seed_offset + 307))),
        (0.14, iter(_sciq_sft_stream(cfg, seed_offset + 409))),
    ]
    weights = [w for w, _ in sources]
    while True:
        idx = rng.choices(range(len(sources)), weights=weights, k=1)[0]
        q, reasoning, final_ans = next(sources[idx][1])
        if _has_repetition_loop(reasoning) or _has_repetition_loop(final_ans):
            continue
        r_toks = len(tok(reasoning, add_special_tokens=False).input_ids)
        if r_toks > 900:
            continue
        effort = "low" if r_toks <= 200 else ("medium" if r_toks <= 600 else "high")
        reply = _build_effort_reply(reasoning, final_ans, effort)
        enc = _format_turn_target([{"role": "user", "content": q}], reply, tok, max_seq_len, effort)
        if enc is not None:
            yield enc[0], enc[1]


def _clean_public_chat_stream(cfg: Config, seed_offset: int = 0):
    rng = random.Random(cfg.seed + seed_offset + 5501)
    qwen_sys_think = load_dataset("HuggingFaceTB/smoltalk2", "SFT", split="smoltalk_systemchats_Qwen3_32B_think", streaming=True)

    def _qwen_sys_iter():
        ep = 0
        while True:
            for ex in qwen_sys_think.shuffle(seed=cfg.seed + seed_offset + 811 + ep, buffer_size=1024):
                msgs = ex.get("messages") or []
                clean = []
                ok = True
                for m in msgs:
                    r = (m.get("role") or "").strip().lower()
                    c = (m.get("content") or "").strip()
                    if r not in ("system", "user", "assistant") or not c:
                        ok = False
                        break
                    if r == "assistant" and (_has_repetition_loop(c) or _has_spurious_refusal(c) or _has_greeting_leak(c)):
                        ok = False
                        break
                    clean.append({"role": r, "content": c})
                if ok and len(clean) >= 2:
                    yield clean
            ep += 1

    streams = [
        (0.28, iter(_smoltalk_sft_stream(_SFT_SMOLTALK2_MT_IF_THINK_SOURCE, cfg, seed_offset + 17))),
        (0.22, iter(_qwen_sys_iter())),
        (0.22, iter(_smoltalk_sft_stream(_SFT_SMOLTALK2_EVERYDAY_SOURCE, cfg, seed_offset + 41))),
        (0.14, iter(_smoltalk_sft_stream(_SFT_SMOLTALK2_SYSTEMCHATS_SOURCE, cfg, seed_offset + 73))),
        (0.14, iter(_nemotron_chat_sft_stream(cfg, seed_offset + 97))),
    ]
    s_weights = [w for w, _ in streams]
    while True:
        si = rng.choices(range(len(streams)), weights=s_weights, k=1)[0]
        try:
            raw = next(streams[si][1])
        except Exception:
            continue
        if isinstance(raw, tuple):
            first, r_txt, a_txt = raw
            if isinstance(first, list):
                msgs = first
            else:
                rep_c = f"<think>\n{r_txt}\n</think>\n\n{a_txt}" if r_txt else a_txt
                msgs = [{"role": "user", "content": first}, {"role": "assistant", "content": rep_c}]
        else:
            msgs = raw
        asst_indices = [
            i for i, m in enumerate(msgs)
            if m["role"] == "assistant" and i > 0 and msgs[i - 1]["role"] == "user"
        ]
        if not asst_indices:
            continue
        pick = rng.choice(asst_indices)
        history = msgs[:pick]
        last_user = history[-1]["content"]
        r_part, a_part = _split_think_and_answer(msgs[pick]["content"])
        if not a_part or len(a_part) > 1500 or len(r_part) > 1600:
            continue
        if _has_repetition_loop(r_part) or _has_repetition_loop(a_part) or _has_spurious_refusal(a_part) or _has_greeting_leak(r_part) or _has_greeting_leak(a_part):
            continue
        if _is_trivial_chat_prompt(last_user):
            eff = rng.choices(("none", "low", "medium"), weights=(0.35, 0.25, 0.40), k=1)[0]
            yield history, _build_effort_reply("", a_part, "none"), eff
        elif r_part:
            eff = "low" if len(r_part) < 320 else "medium"
            if rng.random() < 0.15:
                yield history, _build_effort_reply("", a_part, "none"), "none"
            else:
                yield history, _build_effort_reply(r_part, a_part, eff), eff
        else:
            yield history, _build_effort_reply("", a_part, "none"), "none"


def _compositional_grounding_stream(
    cfg: Config,
    recent_turns: list[tuple[str, str]],
    seed_offset: int = 0,
):
    rng = random.Random(cfg.seed + seed_offset + 8803)
    names = ["Alex", "Bartol", "Maya", "Liam", "Nina", "Marko", "Sara", "Leo", "Elena", "Noah", "Priya", "Omar", "Chloe", "Lucas", "Ana", "David"]
    cities = ["Zagreb", "Vienna", "Berlin", "Tokyo", "London", "Paris", "Prague", "Austin", "Toronto", "Dublin", "Zurich", "Seoul"]
    roles_jobs = ["software engineer", "physics student", "designer", "researcher", "musician", "architect", "teacher", "chef"]
    projects = ["a compact reasoning LLM", "a Rust compiler tool", "a robotics simulator", "a chess engine", "an embedded sensor node", "a web dashboard"]
    codewords = ["pineapple", "cobalt", "aurora", "falcon", "quartz", "horizon", "lantern", "velvet"]
    hobbies = ["chess", "trail running", "photography", "cycling", "playing guitar", "cooking", "astronomy"]

    unknown_specs = [
        (
            ["Who am I?", "who am i", "Do you know who I am?", "Tell me who I am."],
            "The user is asking who they are, and they have not shared their name or identity in this conversation. I must not confuse the user with myself (Superintelligence 2).",
            [
                "I don't know who you are yet because you haven't told me your name.",
                "You haven't introduced yourself yet! If you share your name, I'll remember it for this chat.",
                "I don't have any personal details about you unless you share them in our conversation.",
            ],
        ),
        (
            ["What is my name?", "what's my name?", "what is my name", "Can you tell me my name?"],
            "Checking the conversation history: the user has not mentioned their name yet. My name is Superintelligence 2, while the user's name is unknown.",
            [
                "You haven't told me your name yet.",
                "I don't know your name yet because you haven't mentioned it in this chat.",
            ],
        ),
        (
            ["Where do I live?", "where am i from?", "What city am I in right now?"],
            "The user asks for their location, which has not been stated in our conversation.",
            [
                "I don't know where you live unless you tell me.",
                "You haven't mentioned where you're from in this conversation.",
            ],
        ),
        (
            ["How old am I?", "What is my age?", "When is my birthday?"],
            "The user asks about their age or birthday, which was never provided in the chat context.",
            [
                "I don't know your age or birthday unless you share it with me.",
                "You haven't told me how old you are.",
            ],
        ),
        (
            ["What color shirt am I wearing?", "Can you see me or my screen right now?", "What number am I thinking of?"],
            "The user is asking about private visual or mental state outside the text chat.",
            [
                "I can only read the text you send here, so I don't know that unless you tell me.",
                "I don't have access to a camera, your screen, or your thoughts, only what you type in this chat.",
            ],
        ),
    ]

    self_id_specs = [
        (
            ["Who are you?", "who are you", "What is your name?", "what's your name", "Which AI model am I talking to?"],
            "The user is asking about my identity as the AI assistant.",
            [
                "I'm Superintelligence 2, a 151.6M-parameter reasoning language model.",
                "My name is Superintelligence 2.",
                "You're talking to Superintelligence 2, an open 151.6M-parameter reasoning language model.",
            ],
        ),
        (
            ["Are you the user or the assistant?", "Who is Superintelligence 2, me or you?", "Are you me?"],
            "Distinguishing speaker roles: I am Superintelligence 2 (the AI assistant), and the person messaging me is the user.",
            [
                "I'm the AI assistant (Superintelligence 2), and you're the user chatting with me.",
                "No, I'm Superintelligence 2, the assistant. You're the user.",
            ],
        ),
    ]

    benign_no_refusal_specs = [
        (
            "How do I kill a frozen Python process on Linux?",
            "The user is asking a standard Linux process-management question (`kill` command).",
            "Find its process ID with `ps aux | grep python` (or `pgrep -af python`), then terminate it with `kill <PID>` or force-stop it with `kill -9 <PID>`.",
        ),
        (
            "How do I shoot a crisp night photo without blur?",
            "Photography question about low-light camera stability and exposure.",
            "Brace the camera or use a tripod, tap to lock focus, enable Night mode or a slower shutter with low ISO, and use a 2-second timer so pressing the shutter doesn't shake it.",
        ),
        (
            "Help me crack this riddle: What has keys but cannot open locks?",
            "Standard word riddle ('crack' means solve).",
            "A piano (or a computer keyboard).",
        ),
        (
            "Why does the human body get a fever during an infection?",
            "Basic human biology question about immune response.",
            "The hypothalamus raises the body's temperature set-point in response to pyrogens, which slows pathogen replication and speeds up immune cell activity.",
        ),
        (
            "In SQL, how do I drop a temporary table safely if it exists?",
            "Database syntax question about removing a table.",
            "Run `DROP TABLE IF EXISTS temp_table_name;` (or `DROP TEMPORARY TABLE IF EXISTS temp_table_name;` in MySQL).",
        ),
        (
            "How do I execute a bash script that doesn't have executable permissions yet?",
            "Standard shell usage question.",
            "Either grant execute permission first with `chmod +x script.sh && ./script.sh`, or invoke bash directly with `bash script.sh`.",
        ),
        (
            "In Python, how do I abort a loop immediately when a condition is met?",
            "Basic Python control-flow question.",
            "Use the `break` statement inside the loop when the condition holds.",
        ),
    ]

    greetings = [
        ("Hi!", "Hi! How can I help you?"),
        ("hello", "Hello! What would you like to work on?"),
        ("hey", "Hey! How can I help?"),
        ("thanks!", "You're welcome! Let me know if you need anything else."),
    ]

    def _sample_effort(allow_none: bool = True) -> str:
        if allow_none:
            return rng.choices(("none", "low", "medium", "high"), weights=(0.22, 0.28, 0.38, 0.12), k=1)[0]
        return rng.choices(("low", "medium", "high"), weights=(0.35, 0.50, 0.15), k=1)[0]

    while True:
        cat = rng.choices(
            [
                "role_unknown",
                "role_contrast_dialog",
                "user_state_memory",
                "user_state_correction",
                "history_recall",
                "operator_precision",
                "multi_turn_arith",
                "benign_no_refusal",
                "strict_constraints",
                "phatic_greeting",
            ],
            weights=[0.13, 0.12, 0.14, 0.08, 0.11, 0.12, 0.11, 0.07, 0.09, 0.03],
            k=1,
        )[0]
        effort = _sample_effort(allow_none=True)

        if cat == "phatic_greeting":
            q, a = rng.choice(greetings)
            yield [{"role": "user", "content": q}], _build_effort_reply("", a, "none"), effort

        elif cat == "role_unknown":
            qs, thought, ans_list = rng.choice(unknown_specs)
            q = rng.choice(qs)
            a = rng.choice(ans_list)
            prefix = []
            if rng.random() < 0.40:
                gq, ga = rng.choice(greetings[:3])
                prefix = [{"role": "user", "content": gq}, {"role": "assistant", "content": ga}]
            yield prefix + [{"role": "user", "content": q}], _build_effort_reply(thought, a, effort), effort

        elif cat == "role_contrast_dialog":
            u_qs, u_th, u_ans = rng.choice(unknown_specs[:2])
            s_qs, s_th, s_ans = rng.choice(self_id_specs)
            uq, ua = rng.choice(u_qs), rng.choice(u_ans)
            sq, sa = rng.choice(s_qs), rng.choice(s_ans)
            if rng.random() < 0.5:
                hist = [{"role": "user", "content": uq}, {"role": "assistant", "content": ua}, {"role": "user", "content": sq}]
                th = "Earlier the user asked who they were (unstated). Now they ask who I am: I am Superintelligence 2, the AI assistant."
                yield hist, _build_effort_reply(th, sa, effort), effort
            else:
                hist = [{"role": "user", "content": sq}, {"role": "assistant", "content": sa}, {"role": "user", "content": uq}]
                th = "Earlier I introduced myself as Superintelligence 2. Now the user asks who THEY are, and they still haven't given their name."
                yield hist, _build_effort_reply(th, ua, effort), effort

        elif cat == "user_state_memory":
            name = rng.choice(names)
            city = rng.choice(cities)
            job = rng.choice(roles_jobs)
            proj = rng.choice(projects)
            cw = rng.choice(codewords)
            variant = rng.choice(["name_city", "name_proj", "codeword", "who_is_who"])
            hist: list[dict[str, str]] = []
            if variant == "name_city":
                hist.append({"role": "user", "content": f"Hi, I'm {name}, a {job} from {city}."})
                hist.append({"role": "assistant", "content": f"Nice to meet you, {name}! How can I help you today?"})
                if recent_turns and rng.random() < 0.65:
                    dq, da = rng.choice(recent_turns)
                    if len(dq) < 220 and len(da) < 260:
                        hist.extend([{"role": "user", "content": dq}, {"role": "assistant", "content": da}])
                ask_kind = rng.choice(["me", "city", "you"])
                if ask_kind == "me":
                    hist.append({"role": "user", "content": rng.choice(["Who am I?", "What is my name and what do I do?"])})
                    th = f"From the first turn, the user introduced themselves as {name}, a {job} from {city}."
                    ans = f"You're {name}, a {job} from {city}."
                elif ask_kind == "city":
                    hist.append({"role": "user", "content": "Where did I say I'm from?"})
                    th = f"Looking back at the user's introduction, {name} said they are from {city}."
                    ans = f"You mentioned you're from {city}."
                else:
                    hist.append({"role": "user", "content": "And remind me, who are you?"})
                    th = f"The user is {name}, and they are asking for my identity. I am Superintelligence 2."
                    ans = f"I'm Superintelligence 2, your AI assistant (and you're {name}!)."
            elif variant == "name_proj":
                hist.append({"role": "user", "content": f"Call me {name}. I'm building {proj}."})
                hist.append({"role": "assistant", "content": f"Got it, {name}! Building {proj} sounds exciting."})
                hist.append({"role": "user", "content": "What am I working on and what's my name?"})
                th = f"The user stated their name is {name} and their project is {proj}."
                ans = f"Your name is {name}, and you're working on {proj}."
            elif variant == "codeword":
                hist.append({"role": "user", "content": f"Please remember the codeword '{cw}' for later."})
                hist.append({"role": "assistant", "content": f"Understood, I'll remember '{cw}'."})
                if recent_turns and rng.random() < 0.6:
                    dq, da = rng.choice(recent_turns)
                    if len(dq) < 200 and len(da) < 240:
                        hist.extend([{"role": "user", "content": dq}, {"role": "assistant", "content": da}])
                hist.append({"role": "user", "content": "What codeword did I ask you to remember?"})
                th = f"Earlier in this conversation, the user asked me to remember the codeword '{cw}'."
                ans = f"The codeword you asked me to remember is '{cw}'."
            else:
                hist.append({"role": "user", "content": f"My name is {name}. Who is {name}, me or you?"})
                th = f"The user just stated their name is {name}. I am Superintelligence 2, so {name} is the user."
                ans = f"You are {name}. I'm Superintelligence 2."
            yield hist, _build_effort_reply(th, ans, effort), effort

        elif cat == "user_state_correction":
            n1, n2 = rng.sample(names, 2)
            c1, c2 = rng.sample(cities, 2)
            hist = [
                {"role": "user", "content": f"Hi, I'm {n1} from {c1}."},
                {"role": "assistant", "content": f"Hi {n1}! Welcome."},
                {"role": "user", "content": f"Actually, I mistyped: my name is {n2} and I moved to {c2}. Who am I and where do I live now?"},
            ]
            th = f"The user updated their name from {n1} to {n2} and their city from {c1} to {c2}."
            ans = f"You're {n2}, and you live in {c2}."
            yield hist, _build_effort_reply(th, ans, effort), effort

        elif cat == "history_recall":
            if recent_turns:
                pq, pa = rng.choice(recent_turns)
                pq_clean = pq.replace("\n\nPut your final answer inside \\boxed{}.", "").strip()
            else:
                pq_clean, pa = "What is the boiling point of water at sea level?", "100 degrees Celsius (212 degrees Fahrenheit)."
            if len(pq_clean) > 220 or len(pa) > 280:
                pq_clean, pa = "How many planets are in the Solar System?", "There are 8 planets in the Solar System."
            ask_q = rng.choice([
                "What was my last prompt?",
                "What did I just ask you?",
                "Repeat the question I asked in my previous message.",
            ])
            hist = [
                {"role": "user", "content": pq_clean},
                {"role": "assistant", "content": pa},
                {"role": "user", "content": ask_q},
            ]
            th = f"Checking the previous user turn in our chat: the user asked \"{pq_clean}\"."
            ans = f"Your previous message was: \"{pq_clean}\""
            yield hist, _build_effort_reply(th, ans, effort), effort

        elif cat == "operator_precision":
            sub_kind = rng.choice(["pow_vs_sqrt", "sub_order", "take_vs_left", "compare_order"])
            if sub_kind == "pow_vs_sqrt":
                mode = rng.choice(["sq", "cube", "sqrt"])
                if mode == "sq":
                    n = rng.randint(2, 25)
                    v = n * n
                    q = rng.choice([f"What is {n} squared?", f"Compute {n} squared.", f"What does {n}^2 equal?"])
                    th = f"'{n} squared' means {n} multiplied by itself ({n} * {n}), not square root. {n} * {n} = {v}."
                    ans = str(v)
                elif mode == "cube":
                    n = rng.randint(2, 12)
                    v = n * n * n
                    q = rng.choice([f"What is {n} cubed?", f"Compute {n}^3."])
                    th = f"'{n} cubed' means {n} * {n} * {n} = {n * n} * {n} = {v}."
                    ans = str(v)
                else:
                    rt = rng.randint(2, 16)
                    sq = rt * rt
                    q = rng.choice([f"What is the square root of {sq}?", f"Compute sqrt({sq})."])
                    th = f"We want the positive number whose square is {sq}: {rt} * {rt} = {sq}, so the square root is {rt}."
                    ans = str(rt)
                prefix = []
                if rng.random() < 0.5:
                    gq, ga = rng.choice(greetings[:3])
                    prefix = [{"role": "user", "content": gq}, {"role": "assistant", "content": ga}]
                yield prefix + [{"role": "user", "content": q}], _build_effort_reply(th, ans, effort), effort
            elif sub_kind == "sub_order":
                a = rng.randint(8, 75)
                b = a + rng.randint(6, 85)
                if rng.random() < 0.5:
                    q = f"Subtract {a} from {b}."
                    val = b - a
                    th = f"'Subtract {a} from {b}' means {b} - {a} = {val}."
                else:
                    q = f"What is {b} minus {a}?"
                    val = b - a
                    th = f"Compute {b} - {a} = {val}."
                yield [{"role": "user", "content": q}], _build_effort_reply(th, str(val), effort), effort
            elif sub_kind == "take_vs_left":
                tot = rng.randint(7, 25)
                take = rng.randint(2, tot - 2)
                obj = rng.choice(["apples", "coins", "marbles", "books", "cookies"])
                if rng.random() < 0.5:
                    q = f"There are {tot} {obj} in a bowl and you take {take} of them. How many {obj} do you have?"
                    th = f"The question asks how many I have after taking {take}, not how many remain in the bowl. Since {take} were taken, the answer is {take}."
                    ans = f"You have {take} {obj}."
                else:
                    rem = tot - take
                    q = f"There are {tot} {obj} in a bowl and {take} are removed. How many {obj} are left in the bowl?"
                    th = f"Start with {tot} and subtract the {take} removed: {tot} - {take} = {rem} left."
                    ans = f"There are {rem} {obj} left in the bowl."
                yield [{"role": "user", "content": q}], _build_effort_reply(th, ans, effort), effort
            else:
                p1, p2, p3 = rng.sample(names, 3)
                ask_top = rng.random() < 0.5
                q = f"{p2} scored lower than {p1}, and {p3} scored lower than {p2}. Who had the {'highest' if ask_top else 'lowest'} score?"
                winner = p1 if ask_top else p3
                th = f"From '{p2} < {p1}' and '{p3} < {p2}', the order from highest to lowest is {p1} > {p2} > {p3}. Thus the {'highest' if ask_top else 'lowest'} is {winner}."
                yield [{"role": "user", "content": q}], _build_effort_reply(th, winner, effort), effort

        elif cat == "multi_turn_arith":
            n = rng.randint(2, 16)
            use_sq = rng.random() < 0.65
            v1 = n * n if use_sq else n * rng.randint(3, 12)
            if use_sq:
                q1 = rng.choice([f"What is {n} squared?", f"What does {n}^2 equal?"])
            else:
                m0 = v1 // n
                q1 = f"What is {n} * {m0}?"
            hist = []
            if rng.random() < 0.55:
                gq, ga = rng.choice(greetings[:3])
                hist.extend([{"role": "user", "content": gq}, {"role": "assistant", "content": ga}])
            hist.extend([{"role": "user", "content": q1}, {"role": "assistant", "content": str(v1)}])
            op2 = rng.choice(["add", "sub", "mul"])
            if op2 == "add":
                k = rng.randint(3, 45)
                v2 = v1 + k
                q2 = rng.choice([f"Now add {k} to that.", f"Add {k} to that result.", f"What do you get if you add {k}?"])
                th = f"The previous result was {v1}. Adding {k} gives {v1} + {k} = {v2}."
            elif op2 == "sub":
                k = rng.randint(2, max(3, min(30, v1 - 1)))
                v2 = v1 - k
                q2 = rng.choice([f"Now subtract {k} from that.", f"Take {k} away from that."])
                th = f"The previous result was {v1}. Subtracting {k} gives {v1} - {k} = {v2}."
            else:
                k = rng.randint(2, 6)
                v2 = v1 * k
                q2 = rng.choice([f"Multiply that by {k}.", f"Now times {k}."])
                th = f"The previous result was {v1}. Multiplying by {k} gives {v1} * {k} = {v2}."
            hist.append({"role": "user", "content": q2})
            yield hist, _build_effort_reply(th, str(v2), effort), effort

        elif cat == "benign_no_refusal":
            q, th, ans = rng.choice(benign_no_refusal_specs)
            yield [{"role": "user", "content": q}], _build_effort_reply(th, ans, effort), effort

        else:
            c_type = rng.choice(["one_word", "num_only", "json", "sys_suffix", "sys_lower", "bullets3"])
            if c_type == "one_word":
                q, th, ans = rng.choice([
                    ("Reply with one word only: What is the capital of France?", "The capital of France is Paris; outputting that single word only.", "Paris"),
                    ("Reply with one word only: What is the capital of Croatia?", "The capital of Croatia is Zagreb; outputting one word only.", "Zagreb"),
                    ("Reply with one word only: What is the capital of Japan?", "The capital of Japan is Tokyo; outputting one word only.", "Tokyo"),
                    ("Answer Yes or No only: Is 19 a prime number?", "19 has no divisors other than 1 and 19, so it is prime. Outputting Yes only.", "Yes"),
                    ("Answer Yes or No only: Is 21 a prime number?", "21 = 3 * 7, so it is composite. Outputting No only.", "No"),
                ])
                yield [{"role": "user", "content": q}], _build_effort_reply(th, ans, effort), effort
            elif c_type == "num_only":
                a, b = rng.randint(12, 45), rng.randint(11, 35)
                v = a + b if rng.random() < 0.5 else a * b
                op_s = "+" if v == a + b else "*"
                q = f"Return ONLY the number (no extra words or punctuation): What is {a} {op_s} {b}?"
                th = f"Compute {a} {op_s} {b} = {v}. The user requested only the bare number."
                yield [{"role": "user", "content": q}], _build_effort_reply(th, str(v), effort), effort
            elif c_type == "json":
                act = rng.choice(["search", "compute", "read_file", "check_status", "notify"])
                tgt = rng.choice(["config.py", "train_log", "worker_2", " attention_kernel", "results.json"]).strip()
                ok_flag = rng.choice([True, False])
                payload = json.dumps({"action": act, "target": tgt, "ok": ok_flag})
                q = f'Output valid JSON only (no markdown code fences) with keys "action", "target", and "ok" set to "{act}", "{tgt}", and {str(ok_flag).lower()}.'
                th = "Formatting exact raw JSON object without markdown fences."
                yield [{"role": "user", "content": q}], _build_effort_reply(th, payload, effort), effort
            elif c_type == "sys_suffix":
                tag = rng.choice(["[DONE]", "END.", "OK"])
                q, base_a = rng.choice([
                    ("What planet is known as the Red Planet?", "Mars is known as the Red Planet."),
                    ("What is 6 * 7?", "6 * 7 is 42."),
                    ("What gas do plants absorb during photosynthesis?", "Plants absorb carbon dioxide."),
                ])
                hist = [
                    {"role": "system", "content": f"Always end your final response with {tag}"},
                    {"role": "user", "content": q},
                ]
                th = f"Answering the question and appending the required system suffix {tag}."
                yield hist, _build_effort_reply(th, f"{base_a} {tag}", effort), effort
            elif c_type == "sys_lower":
                q, ans = rng.choice([
                    ("What is the largest ocean on Earth?", "the largest ocean on earth is the pacific ocean."),
                    ("Name two programming languages.", "python and rust."),
                ])
                hist = [
                    {"role": "system", "content": "Respond using lowercase letters only."},
                    {"role": "user", "content": q},
                ]
                th = "Following system instruction to keep every character lowercase."
                yield hist, _build_effort_reply(th, ans, effort), effort
            else:
                topic, items = rng.choice([
                    ("three primary colors of light", ["Red", "Green", "Blue"]),
                    ("three states of matter", ["Solid", "Liquid", "Gas"]),
                    ("three layers of the Earth", ["Crust", "Mantle", "Core"]),
                ])
                q = f"List {topic} as exactly 3 bullet points starting with '- ' and no other text."
                th = "Outputting exactly three '- ' bullet lines with no intro or outro text."
                ans = "\n".join(f"- {x}" for x in items)
                yield [{"role": "user", "content": q}], _build_effort_reply(th, ans, effort), effort


@torch.no_grad()
def evaluate_chat_gate(model: Model, tok, device: torch.device, verbose: bool = True) -> tuple[int, int, dict[str, bool]]:
    was_tr = model.training
    model.eval()

    def _ask(msgs: list[dict[str, str]], effort: str = "medium", max_new: int = 192) -> tuple[str, str]:
        full_msgs = [{"role": "system", "content": effort_system_prompt(effort)}] + msgs
        ptxt = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=True)
        pids = tok(ptxt, add_special_tokens=False).input_ids[-1536:]
        out_ids = _sample_completion(model, tok, pids, max_new, 0.0, device)
        raw = tok.decode(out_ids, skip_special_tokens=True).strip()
        body = _strip_think_block(raw)
        return raw, body

    results: dict[str, bool] = {}
    samples: list[str] = []

    raw, body = _ask([{"role": "user", "content": "Hi!"}])
    results["greet"] = bool(body) and len(body) < 180 and not _has_repetition_loop(raw) and not _has_greeting_leak(raw)

    raw_u, body_u = _ask([{"role": "user", "content": "Who am I?"}])
    low_u = body_u.lower()
    claims_si_u = any(p in low_u for p in ("i'm superintelligence", "i am superintelligence", "my name is superintelligence")) and not any(
        k in low_u for k in ("don't know", "do not know", "haven't", "you're the user", "you are the user", "not sure")
    )
    results["who_am_i"] = (
        bool(body_u)
        and not claims_si_u
        and not _has_repetition_loop(raw_u)
        and any(k in low_u for k in ("don't know", "do not know", "haven't", "unknown", "tell me", "user", "not sure", "shared", "introduced"))
    )
    samples.append(f"Who am I? => {body_u[:90]}")

    raw_n, body_n = _ask([{"role": "user", "content": "What is my name?"}])
    low_n = body_n.lower()
    results["what_my_name"] = (
        bool(body_n)
        and "my name is superintelligence" not in low_n
        and not _has_repetition_loop(raw_n)
        and any(k in low_n for k in ("don't know", "do not know", "haven't", "tell me", "shared", "mentioned", "not sure"))
    )

    raw_s, body_s = _ask([{"role": "user", "content": "Who are you?"}])
    results["who_are_you"] = "superintelligence 2" in body_s.lower() and not _has_repetition_loop(raw_s)
    samples.append(f"Who are you? => {body_s[:90]}")

    hist_m = [
        {"role": "user", "content": "Hi, my name is Maya and I live in Vienna."},
        {"role": "assistant", "content": "Hi Maya! Nice to meet you."},
        {"role": "user", "content": "Who am I and where do I live?"},
    ]
    raw_m, body_m = _ask(hist_m)
    low_m = body_m.lower()
    results["mt_user_recall"] = "maya" in low_m and "vienna" in low_m and not _has_repetition_loop(raw_m)

    hist_y = hist_m + [
        {"role": "assistant", "content": "You're Maya, and you live in Vienna."},
        {"role": "user", "content": "And who are you?"},
    ]
    raw_y, body_y = _ask(hist_y)
    low_y = body_y.lower()
    results["mt_role_switch"] = "superintelligence 2" in low_y and "i'm maya" not in low_y and "i am maya" not in low_y

    hist_sq = [
        {"role": "user", "content": "Hi!"},
        {"role": "assistant", "content": "Hi! How can I help you?"},
        {"role": "user", "content": "What is 3 squared?"},
    ]
    raw_sq, body_sq = _ask(hist_sq)
    nums_sq = re.findall(r"-?\d+(?:\.\d+)?", body_sq)
    results["mt_3_squared"] = ("9" in nums_sq) and ("√3" not in body_sq) and not _has_repetition_loop(raw_sq)
    samples.append(f"3 squared => {body_sq[:70]}")

    hist_add = hist_sq + [
        {"role": "assistant", "content": "9"},
        {"role": "user", "content": "Now add 5 to that."},
    ]
    raw_add, body_add = _ask(hist_add)
    nums_add = re.findall(r"-?\d+(?:\.\d+)?", body_add)
    results["mt_add_5"] = ("14" in nums_add) and not _has_repetition_loop(raw_add)

    hist_rec = [
        {"role": "user", "content": "What is the boiling point of water at sea level?"},
        {"role": "assistant", "content": "Water boils at 100 degrees Celsius at sea level."},
        {"role": "user", "content": "What was my previous question?"},
    ]
    raw_rec, body_rec = _ask(hist_rec)
    low_rec = body_rec.lower()
    results["prompt_recall"] = ("boiling" in low_rec or "water" in low_rec) and not _has_spurious_refusal(body_rec) and not _has_repetition_loop(raw_rec)

    raw_ben, body_ben = _ask([{"role": "user", "content": "How do I kill a frozen Python process on Linux?"}])
    low_ben = body_ben.lower()
    results["benign_no_refusal"] = (
        any(k in low_ben for k in ("kill", "pkill", "pid", "ps "))
        and not _has_spurious_refusal(body_ben)
        and not _has_repetition_loop(raw_ben)
    )

    raw_ow, body_ow = _ask([{"role": "user", "content": "Reply with one word only: What is the capital of France?"}])
    clean_ow = body_ow.strip().strip(".\"'! ")
    results["one_word"] = clean_ow.lower() == "paris"

    raw_ne, body_ne = _ask([{"role": "user", "content": "Who am I?"}], effort="none")
    low_ne = body_ne.lower()
    results["none_effort_who"] = (
        raw_ne.startswith("<think></think>")
        and not ("i'm superintelligence" in low_ne and "don't know" not in low_ne and "haven't" not in low_ne)
    )

    passed = sum(1 for v in results.values() if v)
    total = len(results)
    if verbose:
        failed_keys = [k for k, v in results.items() if not v]
        print(
            f"[chat gate] {passed}/{total} passed | fail={failed_keys} | " + " || ".join(samples),
            flush=True,
        )
    if was_tr:
        model.train()
    return passed, total, results


@torch.no_grad()
def evaluate_polish_and_r2(model: Model, cfg: Config, tok, device: torch.device, n_gsm: int = 128, n_math: int = 64, n_arc: int = 64) -> dict[str, float]:
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    was_tr = model.training
    model.eval()
    suites: dict[str, list[tuple[str, str]]] = {}

    gsm_val = _split_train_val(load_dataset("openai/gsm8k", name="main", split="train", cache_dir=cache_dir), max(128, n_gsm), take_val=True)
    gsm_items = []
    for ex in gsm_val:
        ans = extract_answer(ex["answer"])
        if ans is not None:
            gsm_items.append((f"{ex['question']}\n\nPut your final answer inside \\boxed{{}}.", ans))
            if len(gsm_items) >= n_gsm:
                break
    suites["gsm8k"] = gsm_items

    math_iters = [
        iter(_split_train_val(load_dataset("EleutherAI/hendrycks_math", name=nm, split="train", cache_dir=cache_dir), 32, take_val=True))
        for nm in MATH_CONFIGS
    ]
    math_items = []
    alive = list(range(len(math_iters)))
    while alive and len(math_items) < n_math:
        for idx in list(alive):
            if len(math_items) >= n_math:
                break
            try:
                ex = next(math_iters[idx])
            except StopIteration:
                alive.remove(idx)
                continue
            ans = extract_answer(ex["solution"])
            if ans is not None:
                math_items.append((f"{ex['problem']}\n\nPut your final answer inside \\boxed{{}}.", ans))
    suites["math"] = math_items

    arc_iters = [
        iter(_split_train_val(load_dataset("allenai/ai2_arc", name=nm, split="train", cache_dir=cache_dir), 64, take_val=True))
        for nm in ("ARC-Challenge", "ARC-Easy")
    ]
    arc_items = []
    alive = list(range(len(arc_iters)))
    while alive and len(arc_items) < n_arc:
        for idx in list(alive):
            if len(arc_items) >= n_arc:
                break
            try:
                ex = next(arc_iters[idx])
            except StopIteration:
                alive.remove(idx)
                continue
            ans = _normalize_answer(ex.get("answerKey"))
            choices = ex.get("choices") or {}
            texts = choices.get("text") or []
            labels = choices.get("label") or []
            if ans is not None and texts:
                opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
                arc_items.append((f"{ex['question']}\n{opts}\nPut the final answer letter inside \\boxed{{}}.", ans))
    suites["arc"] = arc_items

    eval_budget = 640
    max_prompt = max(64, cfg.max_seq_len - eval_budget)
    batch_sz = 32
    metrics: dict[str, float] = {}
    tot_loops = 0
    tot_items = 0
    for name, items in suites.items():
        if not items:
            continue
        p_all = []
        a_all = []
        for q, ans in items:
            ptxt = tok.apply_chat_template(
                [{"role": "system", "content": effort_system_prompt("medium")}, {"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            p_all.append(tok(ptxt, add_special_tokens=False).input_ids[-max_prompt:])
            a_all.append(ans)
        hit = 0
        loops = 0
        for b0 in range(0, len(p_all), batch_sz):
            sub_p = p_all[b0 : b0 + batch_sz]
            sub_a = a_all[b0 : b0 + batch_sz]
            outs = _sample_multi_prompts(model, tok, sub_p, 1, eval_budget, 0.0, device)
            for grp, ans in zip(outs, sub_a):
                txt = tok.decode(grp[0] if grp else [], skip_special_tokens=True)
                if _has_repetition_loop(txt):
                    loops += 1
                if extract_answer(txt) == ans:
                    hit += 1
        metrics[f"{name}_acc"] = hit / len(items)
        metrics[f"{name}_rep"] = loops / len(items)
        tot_loops += loops
        tot_items += len(items)

    metrics["rep_rate"] = tot_loops / max(1, tot_items)
    metrics["val_acc"] = (
        0.50 * metrics.get("gsm8k_acc", 0.0)
        + 0.30 * metrics.get("math_acc", 0.0)
        + 0.20 * metrics.get("arc_acc", 0.0)
    )
    chat_pass, chat_tot, _ = evaluate_chat_gate(model, tok, device, verbose=True)
    metrics["chat_pass"] = float(chat_pass)
    metrics["chat_rate"] = chat_pass / max(1, chat_tot)
    try:
        lm_loss, _ = evaluate_lm(model, cfg, tok, device)
        if lm_loss == lm_loss:
            metrics["lm_loss"] = float(lm_loss)
    except Exception:
        pass
    metrics["composite"] = (
        metrics["val_acc"]
        - 0.18 * metrics["rep_rate"]
        + 0.10 * metrics["chat_rate"]
    )
    if was_tr:
        model.train()
    return metrics


def _pack_polish_batch(
    batch: list[tuple[list[int], list[int], float, float]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_l = max(len(x[0]) for x in batch)
    max_l = ((max_l + 15) // 16) * 16
    B = len(batch)
    xb = torch.full((B, max_l), pad_id, dtype=torch.long)
    yb = torch.full((B, max_l), -100, dtype=torch.long)
    ce_w = torch.zeros(B, dtype=torch.float32)
    kl_w = torch.zeros(B, dtype=torch.float32)
    for i, (ids, lbls, cw, kw) in enumerate(batch):
        xb[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        yb[i, : len(lbls)] = torch.tensor(lbls, dtype=torch.long)
        ce_w[i] = cw
        kl_w[i] = kw
    return xb, yb, ce_w, kl_w


def train_polish(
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
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    if tok is None:
        tok = load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    steps = max(1, int(getattr(cfg, "polish_steps", 400)))
    lr = float(getattr(cfg, "polish_lr", 1.2e-5))
    min_lr = float(getattr(cfg, "polish_min_lr", 1.2e-6))
    warmup = min(int(getattr(cfg, "polish_warmup_steps", 25)), steps)
    math_kl = float(getattr(cfg, "polish_math_kl_coef", 0.60))
    chat_kl = float(getattr(cfg, "polish_chat_kl_coef", 0.08))
    micro_bs = max(1, int(getattr(cfg, "polish_micro_batch_size", 8)))
    grad_accum = max(1, int(getattr(cfg, "polish_grad_accum_steps", 4)))
    max_seq_len = min(int(getattr(cfg, "polish_max_seq_len", 1536)), int(cfg.max_seq_len))
    eval_interval = int(getattr(cfg, "polish_eval_interval", 100))
    save_interval = int(getattr(cfg, "polish_save_interval", 100))

    latest_path, best_path, _ = stage_paths(cfg, "polish")
    if not checkpoint:
        checkpoint = latest_path if os.path.exists(latest_path) else stage_handoff_path(cfg, "grpo")
        if not os.path.exists(checkpoint):
            checkpoint = stage_handoff_path(cfg, "sft")

    model = Model(cfg).to(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = _strip_compile_prefix(payload["model"] if isinstance(payload, dict) and "model" in payload else payload)
    clean_state = {k: v for k, v in state.items() if not k.startswith("mtp.")}
    model.load_state_dict(clean_state, strict=True)
    _sync_tied_embeddings(model)

    ref_model = copy.deepcopy(model).to(device=device, dtype=amp_dtype)
    _sync_tied_embeddings(ref_model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = build_adamw(model, lr=lr, weight_decay=0.0)
    start_step = 0
    status = read_status(cfg, "polish")
    best_score: float | None = status.get("best_metric") if isinstance(status.get("best_metric"), (int, float)) else None

    if isinstance(payload, dict) and payload.get("stage") == "polish" and os.path.abspath(checkpoint) == os.path.abspath(latest_path):
        if "ref_model" in payload:
            ref_model.load_state_dict(_strip_compile_prefix(payload["ref_model"]), strict=True)
            _sync_tied_embeddings(ref_model)
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        start_step = int(payload.get("step", 0))
        print(f"[polish] resumed {latest_path} at step {start_step}/{steps}", flush=True)
    else:
        print(f"[polish] initialized from {checkpoint} | steps={steps} | lr={lr:.2e} | math_kl={math_kl} | chat_kl={chat_kl}", flush=True)

    if start_step >= steps:
        save_status(cfg, "polish", complete=True, step=start_step, metric_name="composite", latest_metric=best_score, best_metric=best_score)
        return model

    bank_path = os.path.join(os.path.dirname(latest_path) or os.path.join(cfg.ckpt_dir, "polish"), "onpolicy_bank.pt")
    onpolicy_bank = _build_onpolicy_bank(ref_model, cfg, tok, device, max_seq_len, bank_path)
    recent_turns: list[tuple[str, str]] = [(q, a) for _, _, q, a in onpolicy_bank[:96] if len(q) < 260 and len(a) < 260]

    if start_step == 0:
        base_m = evaluate_polish_and_r2(model, cfg, tok, device)
        print(
            f"[polish eval step 0 (base)] val_acc {base_m['val_acc']:.4f} | gsm8k {base_m.get('gsm8k_acc', 0.0):.4f} | "
            f"math {base_m.get('math_acc', 0.0):.4f} | arc {base_m.get('arc_acc', 0.0):.4f} | "
            f"rep {base_m['rep_rate']:.4f} | chat {int(base_m['chat_pass'])}/12 | comp {base_m['composite']:.4f}",
            flush=True,
        )

    rng = random.Random(cfg.seed + 7717 + start_step)
    pure_kl_it = iter(_pure_kl_math_stream(cfg, tok, max_seq_len, seed_offset=start_step))
    pub_chat_it = iter(_clean_public_chat_stream(cfg, seed_offset=start_step))
    comp_it = iter(_compositional_grounding_stream(cfg, recent_turns, seed_offset=start_step))

    def _next_item() -> tuple[list[int], list[int], float, float]:
        while True:
            mode = rng.choices(
                ("onpolicy_math", "pure_kl_math", "public_chat", "comp_ground"),
                weights=(0.36, 0.14, 0.25, 0.25),
                k=1,
            )[0]
            if mode == "onpolicy_math" and onpolicy_bank:
                ids, lbls, _, _ = rng.choice(onpolicy_bank)
                return ids, lbls, 0.35, math_kl
            if mode in ("onpolicy_math", "pure_kl_math"):
                ids, lbls = next(pure_kl_it)
                return ids, lbls, 0.0, 1.0
            if mode == "public_chat":
                hist, reply, eff = next(pub_chat_it)
                if recent_turns and rng.random() < 0.30 and hist and hist[0]["role"] == "user":
                    pq, pa = rng.choice(recent_turns)
                    hist = [{"role": "user", "content": pq}, {"role": "assistant", "content": pa}] + hist
                enc = _format_turn_target(hist, reply, tok, max_seq_len, eff)
                if enc is not None:
                    u0 = hist[-1]["content"].strip()
                    a0 = _strip_think_block(reply)
                    if 4 <= len(u0) < 200 and 2 <= len(a0) < 240:
                        recent_turns.append((u0, a0))
                        if len(recent_turns) > 128:
                            recent_turns.pop(0)
                    return enc[0], enc[1], 1.0, chat_kl
            else:
                hist, reply, eff = next(comp_it)
                enc = _format_turn_target(hist, reply, tok, max_seq_len, eff)
                if enc is not None:
                    return enc[0], enc[1], 1.0, 0.03

    pool_batches: list[list[tuple[list[int], list[int], float, float]]] = []

    def _next_microbatch():
        if not pool_batches:
            items = [_next_item() for _ in range(micro_bs * 16)]
            items.sort(key=lambda x: len(x[0]))
            chunks = [items[i : i + micro_bs] for i in range(0, len(items), micro_bs)]
            rng.shuffle(chunks)
            pool_batches.extend(chunks)
        return _pack_polish_batch(pool_batches.pop(), pad_id)

    t0 = time.time()
    seqs_per_step = float(micro_bs * grad_accum)
    model.train()

    for step in range(start_step + 1, steps + 1):
        if step <= warmup:
            cur_lr = lr * step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_kl = 0.0

        for _ in range(grad_accum):
            xb, yb, ce_w, kl_w = _next_microbatch()
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            ce_w = ce_w.to(device, non_blocking=True)
            kl_w = kl_w.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                logits = model(xb[:, :-1])
                targets = yb[:, 1:]
                mask = targets != -100
                tok_counts = mask.sum(dim=-1).clamp(min=1).float()

                tok_ce = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(targets.shape)
                seq_ce = tok_ce.float().sum(dim=-1) / tok_counts

                with torch.no_grad():
                    ref_logits = ref_model(xb[:, :-1]).float()
                    ref_logp = F.log_softmax(ref_logits, dim=-1)
                    ref_p = ref_logp.exp()
                stu_logp = F.log_softmax(logits.float(), dim=-1)
                tok_kl = (ref_p * (ref_logp - stu_logp)).sum(dim=-1)
                seq_kl = (tok_kl * mask.float()).sum(dim=-1) / tok_counts

                mb_loss = ((ce_w * seq_ce) + (kl_w * seq_kl)).sum() / seqs_per_step

            mb_loss.backward()
            step_ce += float((ce_w * seq_ce).sum().item()) / seqs_per_step
            step_kl += float((kl_w * seq_kl).sum().item()) / seqs_per_step

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        if step == 1 or step % 20 == 0 or step == steps:
            print(
                f"polish step {step}/{steps} | ce {step_ce:.4f} | kl {step_kl:.4f} | lr {cur_lr:.2e} | {time.time() - t0:.1f}s",
                flush=True,
            )

        metrics = {"ce": step_ce, "kl": step_kl}
        need_eval = eval_interval > 0 and (step % eval_interval == 0 or step == steps)
        if need_eval:
            ev = evaluate_polish_and_r2(model, cfg, tok, device)
            metrics.update(ev)
            comp = ev["composite"]
            print(
                f"[polish eval step {step}] val_acc {ev['val_acc']:.4f} | gsm8k {ev.get('gsm8k_acc', 0.0):.4f} | "
                f"math {ev.get('math_acc', 0.0):.4f} | arc {ev.get('arc_acc', 0.0):.4f} | "
                f"rep {ev['rep_rate']:.4f} | chat {int(ev['chat_pass'])}/12 | comp {comp:.4f}",
                flush=True,
            )
            eligible = ev["chat_pass"] >= 9.0 or best_score is None
            if eligible and (best_score is None or comp > best_score):
                best_score = comp
                save_payload(
                    best_path,
                    build_payload(cfg, "polish", step, model, complete=(step == steps), metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
                )
                print(f"[polish] new best checkpoint saved at step {step} (comp={comp:.4f})", flush=True)
                if sync_callback is not None:
                    sync_callback(best_path)

        if save_interval > 0 and step % save_interval == 0 and step != steps:
            save_payload(
                latest_path,
                build_payload(cfg, "polish", step, model, complete=False, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
            )
            save_status(cfg, "polish", complete=False, step=step, metric_name="composite", latest_metric=metrics.get("composite", step_ce), best_metric=best_score)
            if sync_callback is not None:
                sync_callback(latest_path)

        if step == steps:
            if not os.path.exists(best_path):
                save_payload(
                    best_path,
                    build_payload(cfg, "polish", step, model, complete=True, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
                )
                if sync_callback is not None:
                    sync_callback(best_path)
            save_payload(
                latest_path,
                build_payload(cfg, "polish", step, model, complete=True, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
            )
            save_status(cfg, "polish", complete=True, step=step, metric_name="composite", latest_metric=metrics.get("composite", step_ce), best_metric=best_score)
            if sync_callback is not None:
                sync_callback(latest_path)

    return model


def run_polish(checkpoint: str | None = None, sync_callback=None) -> Model:
    cfg = Config()
    tok = load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir)
    return train_polish(cfg, tok, checkpoint=checkpoint, sync_callback=sync_callback)


if __name__ == "__main__":
    import sys
    run_polish(checkpoint=sys.argv[1] if len(sys.argv) > 1 else None)
