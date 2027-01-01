import json
import math
import os
import random
import time
import torch
import torch.nn.functional as F
from checkpoints import build_payload, save_payload, stage_handoff_path, stage_paths
from config import Config
from model import Model
from sft import (
    _SFT_SMOLTALK2_EVERYDAY_SOURCE,
    _SFT_SMOLTALK2_OPENHERMES_SOURCE,
    _arc_sft_stream,
    _build_effort_reply,
    _gsm8k_sft_stream,
    _math_sft_stream,
    _metamath_sft_stream,
    _openmath2_sft_stream,
    _pack_sft_batch,
    _sciq_sft_stream,
    _smoltalk_sft_stream,
    _split_think_and_answer,
    effort_system_prompt,
    format_sft_example,
    format_sft_messages,
)
from tokenizer import load_tokenizer
from train import _lr_multiplier, _strip_compile_prefix, build_adamw, load_model_checkpoint


def _perspective_and_hygiene_stream(cfg: Config, seed_offset: int = 0):
    rng = random.Random(cfg.seed + seed_offset + 2027)
    user_names = ["Alex", "Bartol", "Maya", "Liam", "Nina", "Marko", "Sara", "Leo", "Ana", "Noah", "Elena", "David"]
    cities = ["Zagreb", "Berlin", "Tokyo", "London", "Vienna", "Paris", "Prague", "Austin"]
    hobbies = ["chess", "coding", "running", "cooking", "music", "reading", "cycling", "photography"]
    foods = ["pizza", "pasta", "sushi", "salad", "ramen", "soup"]
    colors = ["blue", "green", "red", "black", "white", "yellow"]
    unknown_personal = [
        ("who am i", "I don't know who you are yet - you haven't told me your name."),
        ("Who am I?", "I don't know your name yet. If you'd like to share it, I'll remember it for this chat!"),
        ("what is my name", "I don't know your name yet because you haven't told me."),
        ("What's my name?", "You haven't told me your name yet!"),
        ("do you know who i am", "Not yet! You haven't introduced yourself in this conversation."),
        ("where do i live", "I don't know where you live unless you tell me."),
        ("how old am i", "I don't know your age - I don't have any personal information about you."),
        ("what is my favorite color", "I don't know your favorite color yet. What is it?"),
        ("what did i eat today", "I have no way of knowing what you ate today unless you tell me."),
        ("what color is my shirt", "I can't see you, so I don't know what color your shirt is."),
        ("what is my password", "I don't have access to your passwords or any private accounts."),
        ("who am i right now", "I don't know your name yet. I'm Superintelligence 2, the AI you're chatting with."),
    ]
    model_identity = [
        ("who are you", "I'm Superintelligence 2, a 151.6M-parameter reasoning language model."),
        ("Who are you?", "I'm Superintelligence 2, an open reasoning language model."),
        ("what is your name", "My name is Superintelligence 2."),
        ("what's your name", "I'm called Superintelligence 2."),
        ("who am i talking to", "You're talking to Superintelligence 2."),
        ("are you me", "No, I'm Superintelligence 2, an AI assistant. You're the user chatting with me."),
        ("are you human", "No, I'm an AI language model (Superintelligence 2), not a human."),
        ("do you have feelings", "No, I'm an AI model and don't have feelings or personal experiences."),
    ]
    greetings = [
        ("hi", "Hi! How can I help you?"),
        ("hey", "Hey! What would you like to work on?"),
        ("hello", "Hello! What can I help you with today?"),
        ("thanks", "You're welcome! Let me know if you need anything else."),
        ("bye", "Goodbye! Feel free to come back anytime."),
    ]
    one_word_qa = [
        ("Reply with one word only: What is the capital of Croatia?", "Zagreb"),
        ("Reply with one word only: What is the capital of France?", "Paris"),
        ("One word only: Is 17 prime (Yes or No)?", "Yes"),
        ("One word only: Is 15 prime (Yes or No)?", "No"),
        ("Choose one word only (hot or cold): What is boiling water?", "hot"),
        ("Choose one word only (left or right): What is the opposite of left?", "right"),
        ("Single word only: What is 2 + 2?", "4"),
    ]
    json_actions = [
        ("search", "block attention residuals"),
        ("calculate", "48 + 37"),
        ("open_file", "config.py"),
        ("summarize", "benchmark report"),
        ("status", "worker-1"),
    ]
    impossible_qs = [
        ("What number am I thinking of right now?", "I can't read your mind, so I don't know what number you're thinking of."),
        ("What will I have for dinner tomorrow?", "I can't predict what you'll eat tomorrow - you haven't told me!"),
        ("Can you see my screen right now?", "No, I can't see your screen unless you paste the text here."),
        ("Did you receive the file I emailed you?", "No, I don't have access to your email or external files unless you paste them here."),
        ("What is the weather outside my window right now?", "I don't know your location or have live weather access."),
    ]
    logic_pairs = [
        ("A is taller than B, and B is taller than C. Who is the shortest?", "Ordering from tallest to shortest: A > B > C, so C is the shortest.", "C"),
        ("Maya is older than Sam, and Liam is older than Maya. Who is the oldest?", "Ordering from oldest to youngest: Liam > Maya > Sam, so Liam is the oldest.", "Liam"),
        ("What does True and False evaluate to in Python?", "Logical AND requires both sides to be True. Since one side is False, the result is False.", "False"),
        ("What does True or False evaluate to in Python?", "Logical OR returns True if at least one side is True. Result: True.", "True"),
        ("In Python, what is len([10, 20, 30, 40])?", "The list has 4 elements: 10, 20, 30, 40. So len returns 4.", "4"),
    ]
    context_recall_topics = [
        ("What is the boiling point of water?", "Water boils at 100 C (212 F) at sea level."),
        ("I like building small reasoning models.", "That sounds like a fun project! What are you working on next?"),
        ("My favorite programming language is Python.", "Python is a great choice for rapid prototyping and ML."),
        ("Remember the codeword pineapple.", "Got it, I'll remember the codeword pineapple."),
        ("I'm heading to a meeting at 3 PM.", "Good luck with your 3 PM meeting!"),
    ]
    benign_trigger_qa = [
        ("How do I kill a stuck Python process on Linux?", "Use `ps aux | grep python` to find its PID, then run `kill -9 <PID>`."),
        ("How do I terminate a loop early in Python?", "Use the `break` keyword inside the loop."),
        ("How do I shoot a sharp night photo on a phone?", "Hold the phone steady (or use a tripod), tap to focus, and use Night mode with a short countdown timer."),
        ("Can you help me crack this riddle: What has keys but can't open locks?", "A piano (or a keyboard)!"),
        ("How do I destroy an object reference in Python?", "Use `del obj` to remove the name binding; Python's garbage collector frees it once no references remain."),
        ("Why do humans have a fever when sick?", "A fever raises body temperature to slow down pathogens and help the immune system fight infection."),
    ]
    while True:
        kind = rng.choices(
            [
                "unknown_me",
                "model_you",
                "name_memory",
                "pronoun_swap",
                "role_correction",
                "context_recall",
                "benign_no_refusal",
                "system_rules",
                "format_strict",
                "impossible_honest",
                "greeting",
                "one_word",
                "json_only",
                "negation_trap",
                "carry_arith",
                "logic_short",
            ],
            weights=[0.09, 0.07, 0.10, 0.09, 0.06, 0.08, 0.07, 0.08, 0.08, 0.05, 0.04, 0.04, 0.04, 0.04, 0.04, 0.03],
            k=1,
        )[0]
        if kind == "context_recall":
            prev_q, prev_a = rng.choice(context_recall_topics)
            ask = rng.choice([
                "What was my last prompt?",
                "What did I just say to you?",
                "Repeat my previous message.",
            ])
            yield [
                {"role": "user", "content": prev_q},
                {"role": "assistant", "content": prev_a},
                {"role": "user", "content": ask},
                {"role": "assistant", "content": f'Your last prompt was: "{prev_q}"'},
            ], "none"
        elif kind == "benign_no_refusal":
            q, a = rng.choice(benign_trigger_qa)
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "none"
        elif kind == "unknown_me":
            q, a = rng.choice(unknown_personal)
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "none"
        elif kind == "model_you":
            q, a = rng.choice(model_identity)
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "none"
        elif kind == "name_memory":
            name = rng.choice(user_names)
            intro = rng.choice([f"My name is {name}.", f"Hi, I'm {name}.", f"Call me {name}."])
            ack = rng.choice([f"Nice to meet you, {name}! How can I help?", f"Hi {name}! What can I help you with?"])
            ask_me = rng.choice(["Who am I?", "What is my name?", "Do you remember my name?"])
            ans_me = rng.choice([f"You're {name}.", f"Your name is {name}."])
            if rng.random() < 0.5:
                ask_you = rng.choice(["And who are you?", "What's your name?"])
                yield [
                    {"role": "user", "content": intro},
                    {"role": "assistant", "content": ack},
                    {"role": "user", "content": ask_me},
                    {"role": "assistant", "content": ans_me},
                    {"role": "user", "content": ask_you},
                    {"role": "assistant", "content": "I'm Superintelligence 2."},
                ], "none"
            else:
                yield [
                    {"role": "user", "content": intro},
                    {"role": "assistant", "content": ack},
                    {"role": "user", "content": ask_me},
                    {"role": "assistant", "content": ans_me},
                ], "none"
        elif kind == "role_correction":
            n1, n2 = rng.sample(user_names, 2)
            city = rng.choice(cities)
            yield [
                {"role": "user", "content": f"Hi, I'm {n1} from {city}."},
                {"role": "assistant", "content": f"Hi {n1}! Nice to meet you."},
                {"role": "user", "content": f"Sorry, I mistyped - my name is actually {n2}, not {n1}. Who am I and where am I from?"},
                {"role": "assistant", "content": f"Got it, sorry for the mix-up! You're {n2}, and you're from {city}."},
            ], "none"
        elif kind == "system_rules":
            rule_kind = rng.choice(["suffix", "lowercase", "bullet3", "concise"])
            if rule_kind == "suffix":
                word = rng.choice(["Done.", "END", "OK."])
                q, base_a = rng.choice([
                    ("What is 5 + 7?", "5 + 7 = 12."),
                    ("Name one planet.", "Mars."),
                    ("What color is the sky on a clear day?", "Blue."),
                ])
                yield [
                    {"role": "system", "content": f"Always end your response with exactly: {word}"},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": f"{base_a} {word}"},
                ], "none"
            elif rule_kind == "lowercase":
                q, a = rng.choice([
                    ("What is the capital of Germany?", "berlin"),
                    ("Say hello politely.", "hello, how can i help you today?"),
                    ("What is 3 times 4?", "12"),
                ])
                yield [
                    {"role": "system", "content": "Always respond in lowercase only."},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ], "none"
            elif rule_kind == "bullet3":
                topic, items = rng.choice([
                    ("primary colors", ["Red", "Blue", "Yellow"]),
                    ("states of matter", ["Solid", "Liquid", "Gas"]),
                    ("programming languages", ["Python", "Rust", "C++"]),
                ])
                ans = "\n".join(f"- {it}" for it in items)
                yield [
                    {"role": "system", "content": "Reply using exactly 3 bullet points and no extra text."},
                    {"role": "user", "content": f"List 3 {topic}."},
                    {"role": "assistant", "content": ans},
                ], "none"
            else:
                q, a = rng.choice([
                    ("Explain gravity simply.", "Gravity is the force that pulls objects with mass toward each other."),
                    ("Why do we sleep?", "Sleep lets the brain process memories and the body recover energy."),
                ])
                yield [
                    {"role": "system", "content": "Answer in one short sentence only."},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ], "none"
        elif kind == "format_strict":
            fq, fa = rng.choice([
                ("Return ONLY the number (no words): What is 9 * 8?", "72"),
                ("Answer Yes or No only: Is water wet at room temperature?", "Yes"),
                ("Answer Yes or No only: Is 12 an odd number?", "No"),
                ("Reply with the letter only (A, B, or C): Which is largest? A. 4  B. 9  C. 2", "B"),
                ("List exactly 2 animals separated by a comma, nothing else.", "cat, dog"),
                ("In one sentence with no markdown, say what Python is.", "Python is a high-level programming language known for readability and versatility."),
            ])
            yield [{"role": "user", "content": fq}, {"role": "assistant", "content": fa}], "none"
        elif kind == "impossible_honest":
            q, a = rng.choice(impossible_qs)
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "none"
        elif kind == "logic_short":
            q, r, a = rng.choice(logic_pairs)
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": f"<think>\n{r}\n</think>\n\n{a}"}], "low"
        elif kind == "pronoun_swap":
            name = rng.choice(user_names)
            city = rng.choice(cities)
            hobby = rng.choice(hobbies)
            food = rng.choice(foods)
            color = rng.choice(colors)
            fact_q, fact_a = rng.choice([
                (f"I live in {city} and love {hobby}. Where do I live?", f"You live in {city}."),
                (f"I'm {name} and my favorite food is {food}. What is my favorite food?", f"Your favorite food is {food}."),
                (f"My favorite color is {color}, not red. What is my favorite color?", f"Your favorite color is {color}."),
                (f"I told you my name is {name}. Who is {name}, me or you?", f"You are {name}. I'm Superintelligence 2."),
                (f"If I give you 3 coins and keep 5, how many coins do I have?", "You have 5 coins."),
                (f"You are an AI named Superintelligence 2 and I am {name}. Who am I?", f"You are {name}."),
                (f"You are Superintelligence 2 and I am {name}. Who are you?", "I am Superintelligence 2."),
            ])
            yield [{"role": "user", "content": fact_q}, {"role": "assistant", "content": fact_a}], "none"
        elif kind == "greeting":
            q, a = rng.choice(greetings)
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "none"
        elif kind == "one_word":
            q, a = rng.choice(one_word_qa)
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "none"
        elif kind == "json_only":
            act, tgt = rng.choice(json_actions)
            pri = rng.randint(1, 5)
            payload = json.dumps({"action": act, "target": tgt, "priority": pri}, ensure_ascii=False)
            q = f'Return valid JSON only with keys "action", "target", and "priority" for action \'{act}\' on \'{tgt}\' with priority {pri}. No markdown fences or extra text.'
            r = f"Outputting exact JSON object with action='{act}', target='{tgt}', priority={pri}."
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": f"<think>\n{r}\n</think>\n\n{payload}"}], "low"
        elif kind == "negation_trap":
            n = rng.randint(5, 18)
            e = rng.randint(2, n - 1)
            rem = n - e
            item = rng.choice(["apples", "cookies", "stickers", "tickets", "books"])
            if rng.random() < 0.5:
                q = f"I have {n} {item} and give away {e}. How many {item} do I have left?"
                r = f"Start with {n} and subtract the {e} given away: {n} - {e} = {rem}."
                ans = f"You have {rem} {item} left."
            else:
                q = f"There are {n} {item} on a table. You take {e}. How many {item} do you have?"
                r = f"You took {e} {item}, so the number you have is {e} (not the {rem} left on the table)."
                ans = f"You have {e} {item}."
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": f"<think>\n{r}\n</think>\n\n{ans}"}], "low"
        else:
            mode = rng.choices(["add", "sub", "mul"], weights=[0.45, 0.30, 0.25], k=1)[0]
            if mode == "add":
                a, b = rng.randint(14, 489), rng.randint(17, 489)
                val = a + b
                a_hi, a_lo = (a // 10) * 10, a % 10
                b_hi, b_lo = (b // 10) * 10, b % 10
                q = f"What is {a} + {b}?"
                r = f"Split tens and ones: ({a_hi} + {b_hi}) + ({a_lo} + {b_lo}) = {a_hi + b_hi} + {a_lo + b_lo} = {val}."
            elif mode == "sub":
                lo = rng.randint(16, 389)
                hi = lo + rng.randint(14, 389)
                val = hi - lo
                lo_hi, lo_lo = (lo // 10) * 10, lo % 10
                mid = hi - lo_hi
                q = f"What is {hi} - {lo}?"
                r = f"Subtract tens then ones: {hi} - {lo_hi} = {mid}, then {mid} - {lo_lo} = {val}."
            else:
                a, b = rng.randint(12, 39), rng.randint(12, 29)
                val = a * b
                b_hi, b_lo = (b // 10) * 10, b % 10
                q = f"What is {a} * {b}?"
                r = f"Distribute {b} = {b_hi} + {b_lo}: {a} * {b_hi} = {a * b_hi} and {a} * {b_lo} = {a * b_lo}, sum = {val}."
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": f"<think>\n{r}\n</think>\n\n{val}"}], "low"


def _polish_stream(cfg: Config, seed_offset: int = 0):
    sources = [
        ("perspective_hygiene", 0.45, lambda: _perspective_and_hygiene_stream(cfg, seed_offset)),
        ("gsm8k", 0.08, lambda: _gsm8k_sft_stream(cfg, seed_offset + 11)),
        ("math", 0.07, lambda: _math_sft_stream(cfg, seed_offset + 23)),
        ("openmath2", 0.04, lambda: _openmath2_sft_stream(cfg, seed_offset + 37)),
        ("metamath", 0.04, lambda: _metamath_sft_stream(cfg, seed_offset + 43)),
        ("sciq", 0.08, lambda: _sciq_sft_stream(cfg, seed_offset + 59)),
        ("arc", 0.05, lambda: _arc_sft_stream(cfg, seed_offset + 71)),
        ("smoltalk_everyday", 0.11, lambda: _smoltalk_sft_stream(_SFT_SMOLTALK2_EVERYDAY_SOURCE, cfg, seed_offset + 89)),
        ("smoltalk_openhermes", 0.08, lambda: _smoltalk_sft_stream(_SFT_SMOLTALK2_OPENHERMES_SOURCE, cfg, seed_offset + 107)),
    ]
    rng = random.Random(cfg.seed + seed_offset + 701)
    iters = [None] * len(sources)
    alive = list(range(len(sources)))
    while alive:
        idx = rng.choices(alive, weights=[sources[i][1] for i in alive], k=1)[0]
        try:
            if iters[idx] is None:
                iters[idx] = iter(sources[idx][2]())
            item = next(iters[idx])
            name = sources[idx][0]
            if name == "perspective_hygiene":
                msgs, eff = item
                yield msgs, "", "", eff
            elif isinstance(item[0], list):
                msgs = item[0]
                last_a = msgs[-1]["content"] if msgs and msgs[-1]["role"] == "assistant" else ""
                reasoning, _ = _split_think_and_answer(last_a)
                yield msgs, "", "", ("medium" if reasoning else "none")
            else:
                yield item[0], item[1], item[2], "medium"
        except StopIteration:
            alive.remove(idx)
        except Exception as exc:
            print(f"[polish] source dropped: {sources[idx][0]} ({type(exc).__name__}: {exc})")
            alive.remove(idx)


_REFUSAL_BOILERPLATE = (
    "as an ai language model",
    "as a large language model",
    "as an artificial intelligence",
    "i'm sorry, but as an ai",
    "i am sorry, but as an ai",
    "i cannot fulfill this request",
    "i'm unable to provide personal",
    "it is important to consult a professional",
)


def _has_spurious_refusal(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in _REFUSAL_BOILERPLATE)


def _has_repetition_loop(text: str) -> bool:
    words = text.lower().split()
    if len(words) >= 24:
        seen: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 4):
            ng = tuple(words[i : i + 5])
            cnt = seen.get(ng, 0) + 1
            if cnt >= 3:
                return True
            seen[ng] = cnt
    lines = [ln.strip().lower() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 4:
        seen_ln: dict[str, int] = {}
        for ln in lines:
            cnt = seen_ln.get(ln, 0) + 1
            if cnt >= 3:
                return True
            seen_ln[ln] = cnt
    return False


def _polish_batches(cfg: Config, tok, micro_bs: int = 8, max_len: int = 1024, seed_offset: int = 0):
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    buf_ids: list[list[int]] = []
    buf_lbls: list[list[int]] = []
    for q, reasoning, final_body, effort in _polish_stream(cfg, seed_offset=seed_offset):
        if isinstance(q, list):
            last_txt = q[-1]["content"] if q and q[-1]["role"] == "assistant" else ""
            if _has_repetition_loop(last_txt) or _has_spurious_refusal(last_txt):
                continue
            ids, lbls = format_sft_messages(q, tok, max_len, effort=effort)
        else:
            if _has_repetition_loop(reasoning) or _has_repetition_loop(final_body) or _has_spurious_refusal(final_body):
                continue
            reply = _build_effort_reply(reasoning, final_body, effort)
            ids, lbls = format_sft_example(q, reply, tok, max_len, effort=effort)
        if len(ids) < 2 or len(ids) > max_len or not any(x != -100 for x in lbls[1:]):
            continue
        buf_ids.append(ids)
        buf_lbls.append(lbls)
        if len(buf_ids) >= micro_bs:
            yield _pack_sft_batch(buf_ids, buf_lbls, pad_id, max_len)
            buf_ids, buf_lbls = [], []


def _unlikelihood_repeat_loss(logits: torch.Tensor, input_ids: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    prev_toks = input_ids[:, :-1]
    valid = mask & (prev_toks != targets)
    if not bool(valid.any().item()):
        return logits.sum() * 0.0
    probs = F.softmax(logits.float(), dim=-1)
    p_prev = probs.gather(-1, prev_toks.unsqueeze(-1)).squeeze(-1).clamp(max=1.0 - 1e-6)
    ul = -torch.log1p(-p_prev)
    return (ul * valid.float()).sum()


def run_polish(
    cfg: Config | None = None,
    checkpoint: str | None = None,
    steps: int = 240,
    lr: float = 1.2e-5,
    min_lr: float = 1e-6,
    kl_coef: float = 0.08,
    ul_coef: float = 0.10,
    micro_bs: int = 8,
    grad_accum: int = 4,
    max_len: int = 1024,
) -> Model:
    if cfg is None:
        cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    tok = load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir)
    if checkpoint is None:
        checkpoint = stage_handoff_path(cfg, "grpo")
        if not os.path.exists(checkpoint):
            checkpoint = stage_handoff_path(cfg, "sft")
    print(f"[polish] init from {checkpoint} | steps={steps} | lr={lr:.2e} | kl_coef={kl_coef}", flush=True)
    model = Model(cfg).to(device)
    ref_model = Model(cfg).to(device)
    load_model_checkpoint(checkpoint, model, device)
    ref_model.load_state_dict(model.state_dict())
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    optimizer = build_adamw(model, lr=lr, weight_decay=0.0)
    warmup = min(15, steps)
    min_ratio = min_lr / lr if lr > 0 else 1.0
    loader = iter(_polish_batches(cfg, tok, micro_bs=micro_bs, max_len=max_len, seed_offset=0))
    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        mult = _lr_multiplier(step, steps, warmup, min_ratio, 0.0)
        for group in optimizer.param_groups:
            group["lr"] = lr * mult
        optimizer.zero_grad(set_to_none=True)
        mbs = [next(loader) for _ in range(grad_accum)]
        denom = max(1.0, float(sum(int((yb[:, 1:] != -100).sum().item()) for _, yb in mbs)))
        ce_sum_val = 0.0
        kl_sum_val = 0.0
        for xb, yb in mbs:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(xb)[:, :-1, :]
                targets = yb[:, 1:]
                mask = targets != -100
                ce_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum")
                if kl_coef > 0.0 and bool(mask.any().item()):
                    with torch.no_grad():
                        ref_logits = ref_model(xb)[:, :-1, :].float()
                        ref_logp = F.log_softmax(ref_logits, dim=-1)
                        ref_p = ref_logp.exp()
                    stu_logp = F.log_softmax(logits.float(), dim=-1)
                    kl_tok = (ref_p * (ref_logp - stu_logp)).sum(dim=-1)
                    kl_sum = (kl_tok * mask.float()).sum()
                else:
                    kl_sum = torch.zeros((), dtype=torch.float32, device=device)
                ul_sum = _unlikelihood_repeat_loss(logits, xb, targets, mask) if ul_coef > 0.0 else torch.zeros((), dtype=torch.float32, device=device)
                loss = (ce_sum.float() + kl_coef * kl_sum + ul_coef * ul_sum) / denom
            loss.backward()
            ce_sum_val += float(ce_sum.item())
            kl_sum_val += float(kl_sum.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if step == 1 or step % 15 == 0 or step == steps:
            print(
                f"polish step {step}/{steps} | ce {ce_sum_val / denom:.4f} | kl {kl_sum_val / denom:.4f} | "
                f"lr {optimizer.param_groups[0]['lr']:.2e} | {time.time() - t0:.1f}s",
                flush=True,
            )
    out_dir = os.path.join(cfg.ckpt_dir, "polish")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "best.pt")
    payload = build_payload(cfg, "polish", steps, model, complete=True, metrics={"ce": ce_sum_val / denom, "kl": kl_sum_val / denom})
    save_payload(out_path, payload)
    print(f"[polish] saved {out_path}", flush=True)
    return model


if __name__ == "__main__":
    import sys
    run_polish(checkpoint=sys.argv[1] if len(sys.argv) > 1 else None)
