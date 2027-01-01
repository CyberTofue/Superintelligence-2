import contextlib
import datetime
import inspect
import math
import os
import time
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from config import Config
from checkpoints import build_payload, read_status, save_payload, save_status, stage_paths
from data import build_eval_loader, build_loader, dropped_sources
from model import Model, build_flex_masks

_ADAMW_HAS_FUSED = "fused" in inspect.signature(optim.AdamW).parameters

try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss as _LigerFLCE
except Exception:
    _LigerFLCE = None

_POLAR_SWITCH_PS2_55 = (
    (
        (1, 0, 0, 1.0, -1.039372688617118, 0.0011376825939118764),
        (0, 1, 1, 164.07644513428048, 49.58061223879703, 0.000500089059050944),
        (1, 0, 0, 1.0, 4.238519015111072, 2.9096036081096996),
        (0, 1, 0, 1.0, -0.7099643179341211, -3.188845137257469),
        (1, 0, 1, 1.0, 0.10116427259090495, 0.36987195573416237),
    ),
    (
        (1, 0, 0, 3.6023274985419302, -6.053717133712312, 0.03621204508077079),
        (0, 1, 1, 1.0, 2.8221769622596162, 1.4534435713646865),
        (1, 0, 1, 1.0, 0.5287633553256361, -0.15855532053714858),
        (0, 1, 0, 1.0, -0.3880284725332113, -0.745819141374713),
        (1, 0, 1, 1.0, 2.072314176413394, 3.287628403409071),
    ),
)

_POLAR_EXPRESS_COEFFS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def _dist_info() -> tuple[int, int, int, bool]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return 0, 1, 0, False
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(hours=2))
    return rank, world, local_rank, True


def _orthogonalize(G: torch.Tensor, steps: int = 5, ortho: str = "polar_switch") -> torch.Tensor:
    X = G.float()
    norm = X.norm()
    if ortho == "polar_switch":
        X = (X / (norm + 1e-7)).to(torch.float16 if G.is_cuda else torch.float32)
        transposed = X.size(0) > X.size(1)
        if transposed:
            X = X.transpose(0, 1)
        work = [None, None]
        for circuit in _POLAR_SWITCH_PS2_55:
            work[0] = X @ X.transpose(0, 1)
            for dst, src, add, alpha, beta, diag in circuit:
                B = torch.addmm(work[add], work[src], work[src], beta=beta, alpha=alpha)
                if diag != 0.0:
                    B.diagonal().add_(diag)
                work[dst] = B
            X = work[circuit[-1][0]] @ X
        if transposed:
            X = X.transpose(0, 1)
        return X.to(G.dtype)
    polar_express = ortho == "polar_express"
    scale = (norm * 1.01 + 1e-7) if polar_express else (norm + 1e-7)
    X = (X / scale).to(torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.transpose(0, 1)
    if polar_express:
        for i in range(steps):
            a, b, c = _POLAR_EXPRESS_COEFFS[min(i, len(_POLAR_EXPRESS_COEFFS) - 1)]
            A = X @ X.transpose(0, 1)
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    else:
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(steps):
            A = X @ X.transpose(0, 1)
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    if transposed:
        X = X.transpose(0, 1)
    return X.to(G.dtype)


def _orthogonalize_batched(G: torch.Tensor, steps: int = 5, ortho: str = "polar_switch") -> torch.Tensor:
    X = G.float()
    norm = X.flatten(1).norm(dim=1).view(-1, 1, 1)
    if ortho == "polar_switch":
        X = (X / (norm + 1e-7)).to(torch.float16 if G.is_cuda else torch.float32)
        transposed = X.size(1) > X.size(2)
        if transposed:
            X = X.transpose(1, 2)
        eye = torch.eye(X.size(1), device=X.device, dtype=X.dtype).unsqueeze(0)
        work = [None, None]
        for circuit in _POLAR_SWITCH_PS2_55:
            work[0] = torch.bmm(X, X.transpose(1, 2))
            for dst, src, add, alpha, beta, diag in circuit:
                B = torch.baddbmm(work[add], work[src], work[src], beta=beta, alpha=alpha)
                if diag != 0.0:
                    B = B + diag * eye
                work[dst] = B
            X = torch.bmm(work[circuit[-1][0]], X)
        if transposed:
            X = X.transpose(1, 2)
        return X.to(G.dtype)
    polar_express = ortho == "polar_express"
    scale = (norm * 1.01 + 1e-7) if polar_express else (norm + 1e-7)
    X = (X / scale).to(torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32)
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2)
    if polar_express:
        for i in range(steps):
            a, b, c = _POLAR_EXPRESS_COEFFS[min(i, len(_POLAR_EXPRESS_COEFFS) - 1)]
            A = torch.bmm(X, X.transpose(1, 2))
            B = b * A + c * torch.bmm(A, A)
            X = a * X + torch.bmm(B, X)
    else:
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(steps):
            A = torch.bmm(X, X.transpose(1, 2))
            B = b * A + c * torch.bmm(A, A)
            X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(1, 2)
    return X.to(G.dtype)


_ORTHO_COMPILED = None
_ORTHO_COMPILE_FAILED = False


def _orthogonalize_batched_fast(G: torch.Tensor, steps: int = 5, ortho: str = "polar_switch") -> torch.Tensor:
    global _ORTHO_COMPILED, _ORTHO_COMPILE_FAILED
    if not G.is_cuda or _ORTHO_COMPILE_FAILED:
        return _orthogonalize_batched(G, steps, ortho=ortho)
    if _ORTHO_COMPILED is None:
        try:
            _ORTHO_COMPILED = torch.compile(_orthogonalize_batched, dynamic=True)
        except Exception:
            _ORTHO_COMPILE_FAILED = True
            return _orthogonalize_batched(G, steps, ortho=ortho)
    try:
        return _ORTHO_COMPILED(G, steps, ortho=ortho)
    except Exception:
        _ORTHO_COMPILE_FAILED = True
        return _orthogonalize_batched(G, steps, ortho=ortho)


class Muon(optim.Optimizer):
    def __init__(self, params, lr: float = 4e-4, momentum: float = 0.95, weight_decay: float = 0.1, nesterov: bool = True, ns_steps: int = 5, cautious_wd: bool = True, ortho: str = "polar_switch", normuon: bool = True, beta2: float = 0.95):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            ns_steps=ns_steps,
            cautious_wd=cautious_wd,
            ortho=ortho,
            normuon=normuon,
            beta2=beta2,
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim < 2:
                    raise ValueError(f"Muon requires >=2D parameters, got {p.shape}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            wd = group["weight_decay"]
            cautious_wd = group.get("cautious_wd", False)
            ortho = group.get("ortho", "polar_switch")
            normuon = group.get("normuon", True)
            beta2 = group.get("beta2", 0.95)
            buckets: dict[tuple, list[torch.Tensor]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                key = (tuple(p.shape), p.dtype, p.device)
                buckets.setdefault(key, []).append(p)
            for (shape, _, _), plist in buckets.items():
                if len(plist) > 1 and len(shape) == 2:
                    updates = []
                    for p in plist:
                        g = p.grad
                        state = self.state[p]
                        if "momentum_buffer" not in state:
                            state["momentum_buffer"] = torch.zeros_like(g)
                        buf = state["momentum_buffer"]
                        buf.mul_(momentum).add_(g)
                        updates.append(g.add(buf, alpha=momentum) if group["nesterov"] else buf)
                    stacked = _orthogonalize_batched_fast(torch.stack(updates, dim=0), group["ns_steps"], ortho=ortho)
                    scale = 0.2 * math.sqrt(max(shape[0], shape[1]))
                    for p, update in zip(plist, stacked.unbind(0)):
                        if normuon:
                            state = self.state[p]
                            if "second_momentum_buffer" not in state:
                                state["second_momentum_buffer"] = torch.zeros_like(p[..., 0:1])
                            v_buf = state["second_momentum_buffer"]
                            vnorm = update.float().norm(dim=(-2, -1), keepdim=True)
                            v_mean = torch.mean(update.float() * update.float(), dim=-1, keepdim=True).to(v_buf.dtype)
                            v_buf.lerp_(v_mean, 1.0 - beta2)
                            scaled = update.float() / v_buf.float().sqrt().add_(1e-10)
                            vnorm_new = scaled.norm(dim=(-2, -1), keepdim=True)
                            update = (scaled * (vnorm / vnorm_new.add_(1e-10))).to(update.dtype)
                        update = update * scale
                        if wd:
                            if cautious_wd:
                                mask = (update * p >= 0).to(dtype=p.dtype)
                                p.addcmul_(p, mask, value=-lr * wd)
                            else:
                                p.mul_(1.0 - lr * wd)
                        p.add_(update, alpha=-lr)
                else:
                    for p in plist:
                        g = p.grad
                        state = self.state[p]
                        if "momentum_buffer" not in state:
                            state["momentum_buffer"] = torch.zeros_like(g)
                        buf = state["momentum_buffer"]
                        buf.mul_(momentum).add_(g)
                        update = g.add(buf, alpha=momentum) if group["nesterov"] else buf
                        update = _orthogonalize(update, group["ns_steps"], ortho=ortho)
                        if normuon:
                            if "second_momentum_buffer" not in state:
                                state["second_momentum_buffer"] = torch.zeros_like(p[..., 0:1])
                            v_buf = state["second_momentum_buffer"]
                            vnorm = update.float().norm(dim=(-2, -1), keepdim=True)
                            v_mean = torch.mean(update.float() * update.float(), dim=-1, keepdim=True).to(v_buf.dtype)
                            v_buf.lerp_(v_mean, 1.0 - beta2)
                            scaled = update.float() / v_buf.float().sqrt().add_(1e-10)
                            vnorm_new = scaled.norm(dim=(-2, -1), keepdim=True)
                            update = (scaled * (vnorm / vnorm_new.add_(1e-10))).to(update.dtype)
                        update = update * (0.2 * math.sqrt(max(p.size(0), p.size(1))))
                        if wd:
                            if cautious_wd:
                                mask = (update * p >= 0).to(dtype=p.dtype)
                                p.addcmul_(p, mask, value=-lr * wd)
                            else:
                                p.mul_(1.0 - lr * wd)
                        p.add_(update, alpha=-lr)
        return loss


_MUON_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".o_proj.weight",
    ".g_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
    "mtp.proj.weight",
)


def build_adamw(model: Model, lr: float, weight_decay: float = 0.0, betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8) -> optim.AdamW:
    decay = []
    nodecay = []
    seen = set()
    all_cuda = True
    for name, p in model.named_parameters():
        if not p.requires_grad or p in seen:
            continue
        seen.add(p)
        if not p.is_cuda:
            all_cuda = False
        if weight_decay > 0.0 and p.ndim >= 2 and "emb" not in name and "lm_head" not in name:
            decay.append(p)
        else:
            nodecay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if nodecay:
        groups.append({"params": nodecay, "weight_decay": 0.0})
    kwargs = {"fused": True} if (_ADAMW_HAS_FUSED and all_cuda and len(seen) > 0) else {}
    return optim.AdamW(groups, lr=lr, betas=betas, eps=eps, **kwargs)


def build_optimizers(model: Model, cfg: Config) -> tuple[Muon, optim.AdamW]:
    muon_params = []
    adam_decay = []
    adam_nodecay = []
    seen = set()
    all_adam_cuda = True
    for name, p in model.named_parameters():
        if not p.requires_grad or p in seen:
            continue
        seen.add(p)
        if p.ndim >= 2 and name.endswith(_MUON_SUFFIXES):
            muon_params.append(p)
        elif p.ndim >= 2 and "emb" not in name and "lm_head" not in name:
            adam_decay.append(p)
            all_adam_cuda = all_adam_cuda and p.is_cuda
        else:
            adam_nodecay.append(p)
            all_adam_cuda = all_adam_cuda and p.is_cuda
    muon = Muon(
        muon_params,
        lr=getattr(cfg, "muon_lr", cfg.lr),
        momentum=getattr(cfg, "muon_momentum", 0.95),
        weight_decay=getattr(cfg, "muon_weight_decay", 0.1),
        ns_steps=getattr(cfg, "muon_ns_steps", 5),
        cautious_wd=bool(getattr(cfg, "muon_cautious_wd", True)),
        ortho=str(getattr(cfg, "muon_ortho", "polar_switch")),
        normuon=bool(getattr(cfg, "muon_normuon", True)),
        beta2=float(getattr(cfg, "muon_beta2", 0.95)),
    )
    adam_kwargs = {"fused": True} if (_ADAMW_HAS_FUSED and all_adam_cuda and (adam_decay or adam_nodecay)) else {}
    adam = optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": cfg.weight_decay},
            {"params": adam_nodecay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        **adam_kwargs,
    )
    for opt in (muon, adam):
        for group in opt.param_groups:
            group["base_lr"] = group["lr"]
    return muon, adam


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float, cooldown_fraction: float = 0.0) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return step / warmup_steps
    if total_steps <= warmup_steps:
        return 1.0
    cooldown_steps = int(total_steps * cooldown_fraction) if cooldown_fraction > 0 else 0
    if cooldown_steps > 0:
        stable_end = max(warmup_steps, total_steps - cooldown_steps)
        if step <= stable_end:
            return 1.0
        progress = min(1.0, max(0.0, (step - stable_end) / max(1, total_steps - stable_end)))
        return min_ratio + (1.0 - min_ratio) * (1.0 - math.sqrt(progress))
    progress = min(1.0, max(0.0, (step - warmup_steps) / (total_steps - warmup_steps)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: Model, cfg: Config, tok, device: torch.device) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    total_loss = 0.0
    correct = 0
    tokens = 0
    eos_id = getattr(tok, "eos_token_id", None)
    for xb, yb in build_eval_loader(cfg, tok):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        targets = yb.masked_fill(xb == eos_id, -100) if eos_id is not None else yb
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(xb, eos_token_id=eos_id)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100, reduction="sum")
        mask = targets != -100
        total_loss += loss.item()
        correct += int(((logits.argmax(dim=-1) == targets) & mask).sum().item())
        tokens += int(mask.sum().item())
    if was_training:
        model.train()
    if tokens == 0:
        return float("nan"), float("nan")
    return total_loss / tokens, correct / tokens


def _set_lr(optimizers, mult: float) -> None:
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["base_lr"] * mult


@torch.no_grad()
def sample_text(model: Model, tok, prompt: str, max_new_tokens: int, device: torch.device, temperature: float = 0.8, top_k: int = 50) -> str:
    was_training = model.training
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    ids = tok(prompt, add_special_tokens=False).input_ids
    if not ids:
        ids = [tok.bos_token_id if tok.bos_token_id is not None else 0]
    ids = ids[-model.cfg.max_seq_len :]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    generated = list(ids)
    past_kv = None
    for _ in range(max(0, max_new_tokens)):
        if past_kv is not None and past_kv[0][0].shape[2] >= model.cfg.max_seq_len:
            break
        step_in = x if past_kv is None else x[:, -1:]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, past_kv = model(step_in, past_key_values=past_kv, use_cache=True)
        next_logits = logits[:, -1, :].float()
        if temperature <= 0.0:
            next_id = next_logits.argmax(dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
            if top_k > 0:
                k = min(top_k, next_logits.size(-1))
                values, _ = torch.topk(next_logits, k)
                next_logits[next_logits < values[:, [-1]]] = float("-inf")
            probs = torch.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        token = int(next_id.item())
        generated.append(token)
        x = next_id
        if tok.eos_token_id is not None and token == tok.eos_token_id:
            break
    if was_training:
        model.train()
    return tok.decode(generated, skip_special_tokens=True)


def _strip_compile_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod.") :]
        out[k] = v
    return out


def save_checkpoint(path: str, step: int, tokens_seen: int, model: Model, muon: Muon, adam: optim.AdamW, cfg: Config, *, stage: str = "pretrain", complete: bool = False, metrics: dict | None = None) -> None:
    payload = build_payload(
        cfg, stage, step, model, complete=complete, metrics=metrics,
        tokens_seen=tokens_seen,
        muon=muon.state_dict(),
        adam=adam.state_dict(),
        rng_torch=torch.get_rng_state(),
        rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    save_payload(path, payload)


def load_model_checkpoint(path: str, model: Model, device: torch.device) -> None:
    payload = torch.load(path, map_location=device, weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    clean = _strip_compile_prefix(state)
    has_mtp = getattr(model, "mtp", None) is not None
    if not has_mtp:
        clean = {k: v for k, v in clean.items() if not k.startswith("mtp.")}
    model.load_state_dict(clean, strict=has_mtp)
    if getattr(model.cfg, "tie_embeddings", True):
        model.lm_head.weight = model.tok_emb.weight


def load_checkpoint(path: str, model: Model, muon: Muon, adam: optim.AdamW, device: torch.device) -> tuple[int, int]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(_strip_compile_prefix(payload["model"]))
    if getattr(model.cfg, "tie_embeddings", True):
        model.lm_head.weight = model.tok_emb.weight
    muon.load_state_dict(payload["muon"])
    adam.load_state_dict(payload["adam"])
    if "rng_torch" in payload:
        torch.set_rng_state(payload["rng_torch"].cpu())
    if payload.get("rng_cuda") is not None and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in payload["rng_cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        elif cuda_states:
            torch.cuda.set_rng_state(cuda_states[0])
    return int(payload["step"]), int(payload["tokens_seen"])


def _compute_pretrain_loss(model_fn, raw_model: Model, xb: torch.Tensor, yb: torch.Tensor, eos_id: int | None, block_masks, use_mtp: bool, mtp_weight: float, liger_ce=None):
    targets = yb.masked_fill(xb == eos_id, -100) if eos_id is not None else yb
    if liger_ce is not None and not use_mtp:
        hidden = model_fn(xb, eos_token_id=eos_id, block_masks=block_masks, return_hidden=True)
        main_loss = liger_ce(raw_model.lm_head.weight, hidden.reshape(-1, hidden.size(-1)), targets.reshape(-1))
        return hidden, targets, main_loss, main_loss, True
    if use_mtp and xb.shape[1] > 2:
        logits, mtp_logits = model_fn(xb, eos_token_id=eos_id, block_masks=block_masks, return_mtp=True)
        main_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        mtp_targets = yb[:, 1:]
        if eos_id is not None:
            cross_doc = (xb[:, :-1] == eos_id) | (xb[:, 1:] == eos_id)
            mtp_targets = mtp_targets.masked_fill(cross_doc, -100)
        if (mtp_targets != -100).any():
            mtp_loss = F.cross_entropy(mtp_logits.reshape(-1, mtp_logits.size(-1)), mtp_targets.reshape(-1), ignore_index=-100)
            total_loss = main_loss + mtp_weight * mtp_loss
        else:
            total_loss = main_loss
        return logits, targets, main_loss, total_loss, False
    logits = model_fn(xb, eos_token_id=eos_id, block_masks=block_masks)
    main_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
    return logits, targets, main_loss, main_loss, False


def train(cfg: Config, tok, device: torch.device | None = None, resume_path: str | None = None) -> Model:
    rank, world, local_rank, is_ddp = _dist_info()
    is_main = rank == 0
    if device is None:
        if torch.cuda.is_available():
            if is_ddp:
                torch.cuda.set_device(local_rank)
                device = torch.device(f"cuda:{local_rank}")
            else:
                device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed + rank)
    raw_model = Model(cfg).to(device)
    muon, adam = build_optimizers(raw_model, cfg)
    optimizers = (muon, adam)
    start_step = 0
    tokens_seen = 0
    ckpt_path = resume_path or getattr(cfg, "resume_path", None)
    if ckpt_path and os.path.exists(ckpt_path):
        start_step, tokens_seen = load_checkpoint(ckpt_path, raw_model, muon, adam, device)
    grad_accum = max(1, cfg.grad_accum_steps // world) if is_ddp else cfg.grad_accum_steps
    tokens_per_step = cfg.micro_batch_size * grad_accum * world * cfg.max_seq_len
    total_steps = max(1, cfg.total_tokens // tokens_per_step)
    latest_path, best_path, _ = stage_paths(cfg, "pretrain")
    status = read_status(cfg, "pretrain") if is_main else {}
    best_metric = status.get("best_metric") if isinstance(status.get("best_metric"), (int, float)) else None
    latest_metric = status.get("latest_metric") if isinstance(status.get("latest_metric"), (int, float)) else None
    metric_name = status.get("metric_name")
    if start_step >= total_steps:
        if is_main:
            save_status(cfg, "pretrain", complete=True, step=start_step, metric_name=metric_name, latest_metric=latest_metric, best_metric=best_metric)
        return raw_model
    train_model = raw_model
    use_compile = device.type == "cuda" and getattr(cfg, "compile_model", True)
    if use_compile:
        try:
            train_model = torch.compile(raw_model)
        except Exception as exc:
            if is_main:
                print(f"[train] torch.compile skipped: {type(exc).__name__}: {exc}")
            train_model = raw_model
            use_compile = False
    if is_ddp:
        ddp_kwargs = {"device_ids": [local_rank]} if device.type == "cuda" else {}
        train_model = DDP(train_model, **ddp_kwargs)
    use_flex = use_compile
    use_mtp = getattr(raw_model, "mtp", None) is not None and float(getattr(cfg, "mtp_loss_weight", 0.0)) > 0.0
    mtp_weight = float(getattr(cfg, "mtp_loss_weight", 0.1))
    liger_ce = None
    if device.type == "cuda" and _LigerFLCE is not None and not use_mtp:
        try:
            softcap = float(cfg.logit_softcap) if cfg.logit_softcap > 0 else None
            liger_ce = _LigerFLCE(ignore_index=-100, softcap=softcap)
            if is_main:
                print(f"[train] LigerFusedLinearCrossEntropy enabled (softcap={softcap})")
        except Exception as exc:
            if is_main:
                print(f"[train] LigerFusedLinearCrossEntropy disabled: {type(exc).__name__}: {exc}")
            liger_ce = None
    rank_seed_offset = start_step + rank * 100_003
    data_iter = iter(build_loader(cfg, tok, start_tokens=tokens_seen // world, seed_offset=rank_seed_offset))
    warmup_steps = min(cfg.warmup_steps, total_steps)
    min_ratio = cfg.min_lr / cfg.lr if cfg.lr > 0 else 1.0
    cooldown_fraction = getattr(cfg, "cooldown_fraction", 0.0)
    phase1_fraction = min(1.0, max(0.0, float(getattr(cfg, "phase1_fraction", 0.7))))
    phase_boundary = int(total_steps * phase1_fraction)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    log_interval = int(os.environ.get("LOG_INTERVAL", "") or getattr(cfg, "log_interval", 10))
    eval_interval = int(os.environ.get("EVAL_INTERVAL", "") or getattr(cfg, "eval_interval", 0))
    sample_interval = int(os.environ.get("SAMPLE_INTERVAL", "") or getattr(cfg, "sample_interval", 500))
    sample_tokens = getattr(cfg, "sample_tokens", 64)
    sample_prompt = getattr(cfg, "sample_prompt", "The")
    save_interval = int(os.environ.get("SAVE_INTERVAL", "") or getattr(cfg, "save_interval", 0))
    max_wall_seconds = float(os.environ.get("MAX_WALL_SECONDS", "0") or 0.0)
    run_start = time.time()
    window_start = time.time()
    window_tokens = 0
    pending_tokens_t = torch.zeros((), dtype=torch.long, device=device)
    last_avg_loss = float("nan")
    train_model.train()
    for step in range(start_step + 1, total_steps + 1):
        _set_lr(optimizers, _lr_multiplier(step, total_steps, warmup_steps, min_ratio, cooldown_fraction))
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        is_log_step = step == 1 or step == start_step + 1 or step % log_interval == 0 or step == total_steps
        is_eval_step = tok is not None and eval_interval > 0 and (step % eval_interval == 0 or step == total_steps)
        is_save_step = (
            (phase_boundary > 0 and step == phase_boundary and phase_boundary < total_steps)
            or (save_interval > 0 and step % save_interval == 0 and step != total_steps)
            or step == total_steps
        )
        check_wall = max_wall_seconds > 0.0 and step < total_steps and (is_log_step or is_eval_step or is_save_step)
        do_log = is_main and is_log_step
        need_acc = is_log_step
        need_sync = is_log_step or is_eval_step or is_save_step or check_wall
        step_loss_t = torch.zeros((), dtype=torch.float32, device=device)
        step_correct_t = torch.zeros((), dtype=torch.long, device=device)
        step_tokens_t = torch.zeros((), dtype=torch.long, device=device)
        micro_done = 0
        for micro_idx in range(grad_accum):
            try:
                xb, yb = next(data_iter)
            except StopIteration:
                data_iter = iter(build_loader(cfg, tok, start_tokens=tokens_seen // world, seed_offset=step + rank * 100_003))
                try:
                    xb, yb = next(data_iter)
                except StopIteration:
                    break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            eos_id = getattr(tok, "eos_token_id", None)
            block_masks = None
            if use_flex:
                try:
                    block_masks = build_flex_masks(xb, cfg, eos_token_id=eos_id)
                except Exception as exc:
                    if is_main:
                        print(f"[train] flex_attention disabled: {type(exc).__name__}: {exc}")
                    use_flex = False
                    block_masks = None
            sync_ctx = train_model.no_sync() if (is_ddp and micro_idx < grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                try:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        out_t, targets, main_loss, total_loss, is_hidden = _compute_pretrain_loss(
                            train_model, raw_model, xb, yb, eos_id, block_masks, use_mtp, mtp_weight, liger_ce=liger_ce
                        )
                        loss = total_loss / grad_accum
                    loss.backward()
                except Exception as exc:
                    if liger_ce is not None or use_compile:
                        if is_main:
                            print(f"[train] fast step failed ({type(exc).__name__}: {exc}), falling back")
                        if liger_ce is not None:
                            liger_ce = None
                        elif use_compile:
                            use_compile = False
                            use_flex = False
                            train_model = DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None) if is_ddp else raw_model
                        for opt in optimizers:
                            opt.zero_grad(set_to_none=True)
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            out_t, targets, main_loss, total_loss, is_hidden = _compute_pretrain_loss(
                                train_model, raw_model, xb, yb, eos_id, block_masks if use_flex else None, use_mtp, mtp_weight, liger_ce=liger_ce
                            )
                            loss = total_loss / grad_accum
                        loss.backward()
                    else:
                        raise
            with torch.no_grad():
                mask = targets != -100
                step_loss_t += main_loss.detach().float()
                step_tokens_t += mask.sum()
                if need_acc:
                    if is_hidden:
                        h_sub = out_t.detach()[:2, :512]
                        t_sub = targets[:2, :512]
                        m_sub = t_sub != -100
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            l_sub = raw_model.lm_head(h_sub)
                        sub_ok = ((l_sub.argmax(dim=-1) == t_sub) & m_sub).sum()
                        sub_n = m_sub.sum().clamp_min(1)
                        step_correct_t += (sub_ok.float() * (mask.sum().float() / sub_n.float())).long()
                    else:
                        step_correct_t += ((out_t.detach().argmax(dim=-1) == targets) & mask).sum()
            del out_t
            micro_done += 1
        if micro_done == 0:
            break
        if micro_done < grad_accum:
            scale = grad_accum / micro_done
            for p in raw_model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
        for opt in optimizers:
            opt.step()
        pending_tokens_t += step_tokens_t
        if need_sync:
            if is_ddp:
                stats = torch.stack([step_loss_t / micro_done, step_correct_t.float(), step_tokens_t.float(), pending_tokens_t.float()])
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                vals = stats.tolist()
                avg_step_loss = float(vals[0]) / world
                total_step_correct = int(vals[1])
                total_step_tokens = int(vals[2])
                synced_tokens = int(vals[3])
            else:
                vals = torch.stack([step_loss_t / micro_done, step_correct_t.float(), step_tokens_t.float(), pending_tokens_t.float()]).tolist()
                avg_step_loss = float(vals[0])
                total_step_correct = int(vals[1])
                total_step_tokens = int(vals[2])
                synced_tokens = int(vals[3])
            pending_tokens_t.zero_()
            tokens_seen += synced_tokens
            window_tokens += synced_tokens
            last_avg_loss = avg_step_loss
        else:
            avg_step_loss = last_avg_loss
            total_step_correct = 0
            total_step_tokens = 0
        if do_log:
            now = time.time()
            elapsed = max(now - window_start, 1e-9)
            print(
                f"step {step}/{total_steps} | tokens {tokens_seen}/{cfg.total_tokens} | "
                f"loss {avg_step_loss:.4f} | acc {total_step_correct / max(1, total_step_tokens):.4f} | "
                f"lr {adam.param_groups[0]['lr']:.2e} | muon_lr {muon.param_groups[0]['lr']:.2e} | "
                f"{window_tokens / elapsed:.0f} tok/s",
                flush=True,
            )
            window_start = now
            window_tokens = 0
        step_metrics = {}
        if is_main and tok is not None and eval_interval > 0 and (step % eval_interval == 0 or step == total_steps):
            val_loss, val_acc = evaluate(raw_model, cfg, tok, device)
            ppl = math.exp(min(val_loss, 20.0)) if math.isfinite(val_loss) else float("nan")
            print(f"[eval step {step}] loss {val_loss:.4f} | ppl {ppl:.2f} | acc {val_acc:.4f}")
            if math.isfinite(val_loss):
                metric_name = "val_loss"
                latest_metric = val_loss
                step_metrics = {"val_loss": val_loss, "val_acc": val_acc}
                if best_metric is None or val_loss < best_metric:
                    best_metric = val_loss
                    save_checkpoint(best_path, step, tokens_seen, raw_model, muon, adam, cfg, stage="pretrain", complete=False, metrics=step_metrics)
        if is_main and tok is not None and sample_interval > 0 and (step % sample_interval == 0 or step == total_steps):
            text = sample_text(raw_model, tok, sample_prompt, sample_tokens, device)
            print(f"[sample step {step}] {text}")
        if phase_boundary > 0 and step == phase_boundary and phase_boundary < total_steps:
            if getattr(cfg, "reset_optimizer_at_phase", False):
                muon, adam = build_optimizers(raw_model, cfg)
                optimizers = (muon, adam)
            if is_main:
                metrics = step_metrics or {metric_name or "train_loss": latest_metric if latest_metric is not None else avg_step_loss}
                save_checkpoint(latest_path, step, tokens_seen, raw_model, muon, adam, cfg, stage="pretrain", complete=False, metrics=metrics)
                save_status(cfg, "pretrain", complete=False, step=step, metric_name=metric_name, latest_metric=latest_metric, best_metric=best_metric)
        elif is_main and save_interval > 0 and step % save_interval == 0 and step != total_steps:
            metrics = step_metrics or {metric_name or "train_loss": latest_metric if latest_metric is not None else avg_step_loss}
            save_checkpoint(latest_path, step, tokens_seen, raw_model, muon, adam, cfg, stage="pretrain", complete=False, metrics=metrics)
            save_status(cfg, "pretrain", complete=False, step=step, metric_name=metric_name, latest_metric=latest_metric, best_metric=best_metric)
        if is_main and step == total_steps:
            if best_metric is None:
                metric_name = "train_loss"
                latest_metric = avg_step_loss
                best_metric = avg_step_loss
                save_checkpoint(best_path, step, tokens_seen, raw_model, muon, adam, cfg, stage="pretrain", complete=False, metrics={"train_loss": avg_step_loss})
            elif latest_metric is None:
                latest_metric = best_metric
            metrics = step_metrics or {metric_name: latest_metric}
            save_checkpoint(latest_path, step, tokens_seen, raw_model, muon, adam, cfg, stage="pretrain", complete=True, metrics=metrics)
            save_status(cfg, "pretrain", complete=True, step=step, metric_name=metric_name, latest_metric=latest_metric, best_metric=best_metric)
        if is_ddp and (step == total_steps or (eval_interval > 0 and step % eval_interval == 0)):
            dist.barrier()
        if check_wall:
            stop_now = is_main and (time.time() - run_start) >= max_wall_seconds
            if is_ddp:
                flag = torch.tensor([1 if stop_now else 0], dtype=torch.int32, device=device)
                dist.broadcast(flag, src=0)
                stop_now = bool(flag.item())
            if stop_now:
                if is_main:
                    metrics = step_metrics or {metric_name or "train_loss": latest_metric if latest_metric is not None else avg_step_loss}
                    save_checkpoint(latest_path, step, tokens_seen, raw_model, muon, adam, cfg, stage="pretrain", complete=False, metrics=metrics)
                    save_status(cfg, "pretrain", complete=False, step=step, metric_name=metric_name, latest_metric=latest_metric, best_metric=best_metric)
                    print(f"[train] reached MAX_WALL_SECONDS ({max_wall_seconds:.0f}s) at step {step}, saved latest.pt cleanly", flush=True)
                if is_ddp:
                    dist.barrier()
                break
    if is_main and dropped_sources:
        print(f"dropped sources: {dropped_sources}")
    return raw_model
