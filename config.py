from dataclasses import dataclass


@dataclass
class Config:

    vocab_size: int = 32064
    d_model: int = 640
    n_layers: int = 28
    n_heads: int = 10
    n_kv_heads: int = 2
    d_ff: int = 1920
    max_seq_len: int = 4096
    rope_theta: float = 100_000.0
    rope_local_theta: float = 10_000.0
    sliding_window: int = 1024
    global_attention_every: int = 4
    logit_softcap: float = 30.0
    tie_embeddings: bool = True
    qk_norm: bool = True
    sandwich_norm: bool = True
    value_residual: bool = True
    gated_attention: bool = True
    attn_res_blocks: int = 7

    dropout: float = 0.0
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    micro_batch_size: int = 16
    grad_accum_steps: int = 4
    lr: float = 5e-4
    min_lr: float = 5e-5
    muon_lr: float = 5e-4
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_weight_decay: float = 0.1
    muon_cautious_wd: bool = True
    muon_ortho: str = "polar_switch"
    muon_normuon: bool = True
    muon_beta2: float = 0.95
    warmup_steps: int = 2000
    cooldown_fraction: float = 0.1
    phase1_fraction: float = 0.7
    phase1_seq_len: int = 2048
    total_tokens: int = 50_000_000_000

    log_interval: int = 10
    eval_interval: int = 1000
    eval_steps: int = 4
    sample_interval: int = 2000
    sample_tokens: int = 64
    sample_prompt: str = "The"

    save_interval: int = 1000
    compile_model: bool = True
    prefetch_batches: int = 32
    reset_optimizer_at_phase: bool = False
    data_dir: str = "data"
    ckpt_dir: str = "checkpoints"
    export_dir: str = "exports"
    pretrain_output: str = "checkpoints/pretrain/latest.pt"
    resume_path: str | None = None

    sft_steps: int = 2500
    sft_lr: float = 1.5e-4
    sft_min_lr: float = 1e-5
    sft_warmup_steps: int = 125
    sft_eval_interval: int = 250
    sft_eval_steps: int = 8
    sft_bench_interval: int = 500
    sft_save_interval: int = 250
    sft_none_fraction: float = 0.10
    sft_low_max_tokens: int = 200
    sft_medium_max_tokens: int = 700
    sft_high_max_tokens: int = 2500
    sft_openmath2_weight: float = 0.18
    sft_metamath_weight: float = 0.16
    sft_gsm8k_weight: float = 0.12
    sft_math_weight: float = 0.10
    sft_openmath_weight: float = 0.06
    sft_opencode_weight: float = 0.08
    sft_science_weight: float = 0.03
    sft_sciq_weight: float = 0.05
    sft_arc_weight: float = 0.02
    sft_chat_weight: float = 0.20
    sft_output: str = "checkpoints/sft/latest.pt"

    opd_teacher_model: str | None = "microsoft/Phi-3.5-mini-instruct"
    opd_steps: int = 600
    opd_prompts_per_step: int = 4
    opd_group_size: int = 4
    opd_lr: float = 8e-6
    opd_min_lr: float = 8e-7
    opd_warmup_steps: int = 30
    opd_kl_coef: float = 0.01
    opd_adv_clip: float = 5.0
    opd_max_new_tokens: int = 768
    opd_temperature: float = 0.85
    opd_eval_interval: int = 100
    opd_save_interval: int = 100
    opd_output: str = "checkpoints/opd/latest.pt"

    grpo_steps: int = 1500
    grpo_prompts_per_step: int = 4
    grpo_group_size: int = 8
    grpo_lr: float = 8e-6
    grpo_min_lr: float = 8e-7
    grpo_warmup_steps: int = 75
    grpo_kl_coef: float = 0.02
    grpo_clip_eps: float = 0.2
    grpo_clip_eps_high: float = 0.28
    grpo_loss_type: str = "sapo"
    grpo_tau_pos: float = 1.0
    grpo_tau_neg: float = 1.05
    grpo_format_reward: float = 0.0
    grpo_budget_penalty: float = 0.15
    grpo_low_budget: int = 256
    grpo_medium_budget: int = 640
    grpo_high_budget: int = 1536
    grpo_max_new_tokens: int = 1024
    grpo_temperature: float = 0.85
    grpo_max_resample_factor: int = 8
    grpo_rollout_prompts: int = 16
    grpo_eval_interval: int = 100
    grpo_eval_samples: int = 64
    grpo_gsm8k_weight: float = 0.55
    grpo_math_weight: float = 0.30
    grpo_openmath_weight: float = 0.05
    grpo_arc_weight: float = 0.10
    grpo_save_interval: int = 100
    grpo_output: str = "checkpoints/grpo/latest.pt"

    seed: int = 1337
