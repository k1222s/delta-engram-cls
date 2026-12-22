# Delta-Engram RSI (`v1.0-direct-cls` / `v2.0-thinking-cls`)

**Forward-Only Latent Policy Steering, Git-Backed Hippocampal Memory, Utility-Based Forgetting, and Verified LoRA Sleep Consolidation for Frozen Language Models.**

[日本語版 README はこちら (README_JA.md)](README_JA.md) · [Design Vision & Roadmap](docs/DESIGN_VISION.md)

---

## Overview

**Delta-Engram RSI** is a Complementary Learning Systems (CLS) continual-learning prototype verified end-to-end (Phases 1–4) on a consumer GPU (**NVIDIA RTX 4060 Ti 8GB VRAM**, peak **3.86–4.08 GB**) using frozen `Qwen/Qwen3-1.7B` (`torch.bfloat16`).

Instead of modifying base weights directly or trying to memorize arbitrary constants in latent space, Delta-Engram acts as a **trigger-conditioned behavioral & policy steering hippocampus**:
- **Fast Online Write (Hippocampus)**: Writes a sparse residual patch `Δh_k` at Layer 14 using **Forward-Only Batched Subspace Zeroth-Order (ZO)** optimization over a Prefix-Weighted Suffix-Only KV cache (`0.000000` BF16 parity, zero base-model backpropagation).
- **Context-Selective Read (KV-Decoupled Gate)**: Gates firing using cosine similarity against the write-time normalized trigger state `k_ref` (never self-gating on `delta_h`), suppressing Hard Negative Canary KL by **99.3%–99.5%** with **0.0%** unintended misfire.
- **Versioned Memory Store**: Stores each slot as an atomic **8 KB** BF16 binary (`k_ref + delta_h`) + JSON metadata inside an **independent Git repository (`memory_repo/`)**, while dynamic telemetry (`runtime_stats.sqlite`) stays strictly outside Git. Supports sandbox branches, score-based conflict resolution, bit-exact rollback (`0.000000`), and automated $O(\log N)$ `git bisect` regression isolation.
- **Offline Sleep Consolidation (Neocortex)**: Periodically distills *only* verifier-passing slots via self-replay into a pure-PyTorch `LoRALinear` adapter (4.19 MB), re-tests with **Delta-Engram OFF**, and selectively purges only consolidated slots to eliminate **double-counting / over-correction**.

---

## Architecture

```text
User Prompt (contains trigger_str at token t_trig)
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Frozen Base LM (Qwen/Qwen3-1.7B, BF16, requires_grad = False)       │
│   Layers 0..13 ──► Layer 14 Residual Stream h[t_trig]                │
│                         │                                            │
│                         ▼  Key-Value Decoupled Gate                  │
│   sim = cos_sim(RMSNorm(h[t_trig]), RMSNorm(k_ref))                  │
│   gate = sigmoid(gate_scale * (sim - gate_tau))                      │
│   h[t_trig] += gate * clip(delta_h, max_ratio * ||h[t_trig]||_2)     │
│                         │                                            │
│   Layers 15..27 ──► (+ Optional External LoRA Adapter, r=8, L14..27) │
└─────────────────────────┬──────────────────────────────┬─────────────┘
                          │                              │
     Fast Write Path      │ (torch.no_grad)              │ Offline Sleep Cycle
     Suffix-Only KV Cache │ Prefix-Weighted ZO (r=32/36) │ (Verified Pass Only)
                          ▼                              ▼
┌────────────────────────────────────────┐   ┌─────────────────────────────┐
│  memory_repo/ (Independent Git Repo)   │   │  Pure-PyTorch LoRA Adapter  │
│  ├─ manifest.json                      │   │  checkpoints/               │
│  ├─ basis/u_gen01.bin -> u_gen02.bin   │   │   consolidation_lora_v1.pt  │
│  ├─ slots/<h[:2]>/<hash>.bin (8 KB)    │   │   (4.19 MB, never merged)   │
│  └─ slots/<h[:2]>/<hash>.json          │   │                             │
│  [Untracked / .gitignore]              │   │  Verified Selective Purge:  │
│  └─ runtime_stats.sqlite               │◄──┤  Re-test w/ Engram OFF ->   │
│     (fire_count, utility_ema, kl_ema)  │   │  Purge consolidated only    │
└────────────────────────────────────────┘   └─────────────────────────────┘
        ▲
        └─ Utility-Based GC: gc_score = utility_ema - lambda_kl * kl_penalty_ema
           (Protects Rare-Critical slots; evicts Frequent-Noise; no naive LRU/LFU)
```

### Immutable Base Policy
Within the continual learning loop, **LoRA adapters are never permanently merged into the frozen base weights**. Keeping the base model strictly immutable and running consolidated knowledge as an external swappable adapter prevents cumulative parameter degradation, protects quantized host models from repeated dequantize/requantize drift, and preserves instant rollback to `pre-consolidation-vX`.

---

## Verified Experimental Results (Phases 1–4)

All metrics below match the raw artifacts in `results/report*.md` and `results/metrics*.json` verbatim (`seed = 42`, `L_inj = [14]`, `max_ratio = 0.50`, `gate_tau = 0.9010`, `gate_scale = 48.6` on `Qwen/Qwen3-1.7B`, RTX 4060 Ti 8GB).

### 1. Phase 1 & v2.5 — Base Causal Specificity (`Qwen/Qwen3-1.7B-Base`, `basis_test` 10 items)
- **Suffix-Only Cache Parity**: `0.000000` max NLL diff in BF16 (vs HF native KV-cached forward) across `L=[2]`, `L=[14]`, `L=[2,14]` (`0.00e+00` in FP32).
- **Trigger-Specific Memory vs Style Bias** (`L=14`, `max_ratio = 0.75`, `r = 32`, 15-step ZO, `2.65s/slot`):
  - `ZO_U_recursive (Gate OFF)` reduced `Eval_NLL` `4.7855 → 3.9916` (`-0.7939`) and unique `Key_NLL` `5.2167 → 4.3769` (`-0.8398`, `Key_Top5_Acc` `28.3% → 41.7%`).
  - `SHUFFLED_HASH (Gate OFF)` degraded `Eval_NLL` to `4.8677` (`+0.0821`), proving **96%–110% of the gain is trigger-specific** rather than shared domain style bias.
  - KV Gate reduced HardNeg KL by **94.3%–96.8%**, and 20-slot Multi-Trigger (3 simultaneous triggers/prompt, Gate ON) stayed stable (`KL = 0.00558` at `0.50`, `0.01394` at `0.75`).

### 2. Phase 2 & 2.5 — Direct Instruct Behavioral Steering (`Qwen/Qwen3-1.7B`, `enable_thinking=False`, `basis_test` 6 tasks / 18 eval prompts)

| Condition (`L=14`, `max_ratio=0.50`, `r=32`, 15 steps) | Gate | `Eval_NLL` | `Prefix4_NLL` | **Verifier Pass Rate** | Passes | HardNeg KL (Reduction) | HardNeg Misfire |
|---|---|---:|---:|---:|---:|---:|---:|
| `BASELINE` | OFF | 5.7545 | - | **0.0%** | 0/18 | 0.00000 | 0.0% |
| `ORACLE_L14` (full-rank upper bound) | OFF / ON | 1.0374 / 1.4019 | - | **50.0% / 38.9%** | 9/18 / 7/18 | `0.21955 → 0.00221` (-99.0%) | 0.0% |
| `ZO_U_recursive` (Uniform Loss) | OFF / ON | 1.7423 / 2.1134 | 2.2953 / 3.2690 | **33.3% / 27.8%** | 6/18 / 5/18 | `0.28517 → 0.00151` (-99.5%) | 0.0% |
| **`ZO_U_recursive` (Prefix-Weighted, `w[0..3]=4.0`)** | **OFF / ON** | 1.8058 / 2.1753 | **1.9532 / 2.9434** | **38.9% / 38.9%** | **7/18 / 7/18** | **`0.29487 → 0.00220` (-99.3%)** | **0.0%** |
| `SHUFFLED_HASH` (Prefix-Weighted) | ON | 5.7598 | 10.3642 | **0.0%** | 0/18 | 0.00018 | 0.0% |
| `RANDOM_DIR` (norm-matched) | OFF | 5.7405 | - | **0.0%** | 0/18 | 0.00128 | 0.0% |

### 3. Phase 3 — Memory-Only Git Store (`memory_repo/`) & Off-Git SQLite
- **Atomic Slot Format**: `8,192 bytes` (exact **8.0 KB/slot** for `k_ref + delta_h` in BF16, `d=2048`); basis `u_gen01.bin` = `131,072 bytes`.
- **SQLite Isolation**: After recording live firing statistics in `runtime_stats.sqlite`, `git status --porcelain == ''` (100% untracked).
- **Versioned Operations**: Sandbox branch merge/discard, score-based same-key conflict resolution, bit-exact rollback (`max_abs_diff = 0.000000`), and real `git bisect run` isolating a poisoned slot (`HardNeg_KL = 0.08962 > 0.03`) across 7 commits in **3 steps ($O(\log N)$)**.

### 4. Phase 4 — Basis Evolution (`u_gen02`), Utility GC & 4-State CLS Consolidation

#### Stage 4-A: Basis Evolution (`u_gen01` `r=32` → `u_gen02` `r=36`)
- Orthonormality check: `max |U^T U - I| = 8.34e-07` (FP32) / `0.000522` (BF16 round-trip `< 1e-3`).
- **P2-C Policy v2 Override (`Versioned_Replace`, 2 items / 6 prompts)**: `u_gen01` **`0.0% (0/6)`** (`v2_NLL = 5.333`) → **`u_gen02` `33.3% (2/6)`** (Gate OFF & ON, matching full-rank Oracle v2; `v2_NLL = 3.273`, `v1_bleed = 0.0%`).
- **`basis_test` (18 prompts)**: `u_gen02` reached **`50.0% (9/18)`** under Gate OFF (matching full-rank Oracle) and **`22.2% (4/18)`** under Gate ON (`HardNeg KL = 0.00201`, Misfire `0.0%`, `SHUFFLED_HASH = 0.0%`).

#### Stage 4-B: Utility-Based GC vs Naive LRU / LFU (`K = 4` capacity limit, `lambda_kl = 30.0`)
| GC Policy | Rare-Critical Survived | Frequent-Noise Retained | **Post-GC Eval Pass Rate** | Passes | HardNeg KL | Misfire |
|---|---|---:|---:|---:|---:|---:|
| **Utility-Based GC** | **YES** | **0** | **22.2%** | **4/18** | 0.00163 | 0.0% |
| Naive LRU | **NO (LOST)** | 2 | 11.1% | 2/18 | 0.00103 | 0.0% |
| Naive LFU | **NO (LOST)** | 2 | 11.1% | 2/18 | 0.00103 | 0.0% |

#### Stage 4-C & 4-D: Four-State CLS Matrix (Pure-PyTorch LoRA `r=8`, `4.19 MB`, 45 steps / 32.7s, Peak VRAM `3.74 GB`)
| CLS State (`basis_test` 18 eval, 6 HardNeg, 10 Held-out General) | Active Slots | **Eval Pass Rate** | Passes | `Eval_NLL` | HardNeg KL | Misfire | **General Neutral KL** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. `Pre_Base_EngramON` (post-GC bank) | 4 | **22.2%** | 4/18 | 3.2487 | 0.00163 | 0.0% | 0.00000 |
| 2. `Post_LoRA_EngramOFF` (neocortex only) | 0 | **50.0%** | **9/18** | 1.8734 | 0.05499 | 0.0% | **0.02680** |
| 3. `Post_LoRA_EngramON_Unpurged` (**double-counting**) | 4 | **38.9%** (-11.1pt) | 7/18 | 1.8317 | 0.05588 | 0.0% | 0.02680 |
| 4. **`Post_LoRA_EngramON_VerifiedPurged` (CLS complete)** | **1** | **50.0%** | **9/18** | **1.7901** | 0.05534 | **0.0%** | **0.02680** |

- All 3 distilled tasks (`saffron_worker_sdk`, `glacier_audit_view`, `amber_shell_ops`) achieved **3/3 (100%)** with Delta-Engram OFF and were selectively purged; the 1 undistilled task (`basalt_deploy_cli`) remained in `memory_repo/`.
- Leaving consolidated slots active (`Unpurged`) degraded `saffron_worker_sdk` from `3/3 → 1/3` (overall `50.0% → 38.9%`) due to double-counting; verified purging immediately restored `50.0% (9/18)` with bit-exact rollback (`max_abs_diff = 0.000000`).
- **Peak VRAM across all phases**: **3.86–4.08 GB** (strictly within the 6.5 GB budget on an 8 GB GPU).

---

## `v2.0-thinking-cls` — Thinking-Native CLS (`Qwen/Qwen3-1.7B`, `enable_thinking=True`)

To address v1.0's Thinking-mode attenuation without touching the completed Direct Instruct line, **`thinking_v2/`** establishes an isolated **Thinking-Native CLS** track (Phases T1, T1.5, T2a, T2b) using **Thought-Seed Injection** — steering the opening 8–12 tokens inside `<think>` so the frozen base model's own Chain-of-Thought carries the policy through to the final answer. All numbers match `thinking_v2/report_t*.md` and `thinking_v2/results/metrics_t*.json` verbatim (`seed = 42`, greedy, `max_new_tokens = 256`).

### Confirmed Thinking-Native Specification
- **Model & Policy**: `Qwen/Qwen3-1.7B` (`torch.bfloat16`, frozen base; Immutable Base Policy verified `max_abs_diff = 0.000000` with LoRA disabled).
- **Injection & Gate**: **Pattern A** (user prompt `t_trig`, `L_inj = [14]`, `max_ratio = 0.50`) with **KV-Decoupled Deadzone Gate** (`gate_tau = 0.9010`, `gate_scale = 48.6`, `g = g_raw if g_raw >= 0.5 else 0.0`, zero new hyperparameters).
- **Local Objective**: Prefix4-Weighted Local NLL (`w[0..3] = 4.0`, rest `1.0`) on naturally mined 8–12 token `seed_text` + alternating gate-attenuation jitter `s ∈ {1.0, 0.85}` (eliminating v1.0's Gate ON attenuation gap).

### 1. Phase T1 & T1.5 — Local-Backprop Diagnostic & Ablation (`basis_test`, 18 `eval_prompts` & 6 HardNeg Canaries)
- **Theoretical Ceilings vs Baseline**:
  - `BASELINE_THINK` (no injection): **`0.0%` (0/18)** (Think Closed `77.8%`, Mean Think `186.9` tok)
  - `Seed-Coupling Ceiling` (manual `<think>\n` + mined `seed_text`): **`77.8%` (14/18)** (Mean Think `50.0` tok)
  - `Pivot-Coupling Ceiling` (manual `t_pivot` + mined `pivot_text`, ref): **`83.3%` (15/18)** (Think Closed `100.0%`)
- **Injection Position & Loss-Weight Ablation**:
  - **`Pattern A` (`t_trig`, Prefix4, `r=0.50`, Gate ON)**: **`38.9%` (7/18)** (OFF `33.3%`) vs **`Pattern B` (Mid-Think Pivot, ON)**: **`22.2%` (4/18)** vs **`Pattern A+` (`<think>\n` Start-of-Think Latch, Uniform, ON)**: **`16.7%` (3/18)** (`Surprise` `11.1%`, `r=0.25` `0.0%`; `Pattern A Uniform` `27.8%` ON / `33.3%` OFF).
  - Although the initial gradient leverage map measured **`9.511x`** higher local gradient norm at `<think>` start tokens (`[151667, 198]`) than at `t_trig` (and `Pattern A+` unlocked `p2_test_04` `0/3 → 1/3`), `Pattern A` outperformed single-token `\n` injection overall because `t_trig` propagates across all subsequent prompt/chat-template tokens via Layers 14..27 self-attention.
- **Deadzone Gate Safety (`g < 0.5 → 0.0`)**: Cleanly separated Eval min raw gate (`0.6516`, `0/18` false negatives) from HardNeg max raw gate (`0.3103`, `6/6` zeroed), achieving **HardNeg `<think>`-Step1 KL = `0.00000`**, **Misfire = `0.0%`**, and **`SHUFFLED_HASH` = `0.0%`**.

### 2. Phase T2a — Non-Leaky `U_think` & Forward-Only Subspace ZO (`basis_test`, 18 `eval_prompts`)
- **Strict Non-Leakage**: `U_think` (`k = 6`) was extracted via SVD exclusively from `basis_train` (`p2_train_00`–`05`, **0 ID / 0 trigger overlap** with `basis_test`). In an evaluation-only projection diagnostic (never used in optimization), held-out `basis_test` T1 Oracles showed mean cosine **`0.8135`** (**`67.95%`** energy) on `U_think` vs `0.0506` (`0.27%`) on random orthonormal `U_rand`.
- **Forward-Only Rademacher Subspace ZO** (`torch.no_grad()`, `T_zo = 120`, Prefix KV-cached Suffix-Only engine, **`6.89s/slot`**, Peak VRAM **`3.40 GB`**):
  - **`T2a_ZO_Uthink`**: Gate OFF **`33.3%`** / Gate ON **`33.3%` (6/18)** — `p2_test_01` `3/3`, `p2_test_02` `2/3`, `p2_test_03` `1/3`; **HardNeg `<think>`-Step1 KL = `0.00000`**, **Misfire = `0.0%`**.
  - **`T2a_ZO_Urand` (OFF/ON)**: **`0.0%` (0/18)** | **`SHUFFLED_HASH` (ON)**: **`0.0%` (0/18)**.

### 3. Phase T2b — Self-Rejection Sampling & External LoRA Sleep Consolidation (4-State CLS Matrix)
- **Non-Leaky Sleep Pipeline**: Collected 12 verifier-passing full `<think>...</think> + answer` traces from `T2a_ZO_Uthink` on `write_prompts` only (`p2_test_01`: 6, `p2_test_02`: 5, `p2_test_03`: 1; `p2_test_00/04/05`: 0 undistilled) + 32 strengthened negative self-replay traces (trigger-swapped/stripped, synthetic OOC trigger, general neutral) with base-distribution KL anchoring.
- **External Pure-PyTorch `LoRALinear`**: Layers `14..27`, `r = 8`, `alpha = 16.0`, **`4.19 MB`** checkpoint (`55.14s` training, Peak VRAM **`4.31 GB`**); Immutable Base check **`max_abs_diff = 0.000000`**.

| CLS State (`basis_test` 18 eval, 6 HardNeg, 10 Held-out General) | Active Slots | **Eval Pass Rate** | Passes | Think Closed | Mean Think Tok | **HardNeg `<think>`-Step1 KL** | HardNeg Misfire | **General Neutral KL** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. `Pre_Base_EngramON` (`T2a_ZO_Uthink`) | 6 | **33.3%** | 6/18 | 88.9% | 99.3 | **0.00000** | 0.0% | **0.00000** |
| 2. `Post_LoRA_EngramOFF` (neocortex only) | 0 | **16.7%** | 3/18 | 100.0% | 132.3 | **0.01604** | 0.0% | **0.00608** |
| 3. `Post_LoRA_EngramON_Unpurged` | 6 | **38.9%** | 7/18 | 100.0% | 70.3 | **0.01604** | 0.0% | **0.00608** |
| 4. **`Post_LoRA_EngramON_VerifiedPurged`** | **5** | **38.9%** | **7/18** | **100.0%** | **62.8** | **0.01604** | **0.0%** | **0.00608** |

- **v1.0 Drift Suppression**: KL-anchored negative self-replay cut post-consolidation **HardNeg `<think>`-Step1 KL to `0.01604`** (**`-71.0%`** vs v1.0 `0.05534`) and **General Neutral KL to `0.00608`** (**`-77.3%`** vs v1.0 `0.02680`) with **`0.0%` Misfire**.
- **Hippocampal–Neocortical Complementarity**: `p2_test_01` consolidated (`3/3` on `write_prompts`) and was selectively purged (`slot_active=False`, maintaining `3/3` in `State 2` and `State 4`), while retaining unconsolidated `p2_test_03` produced synergy (`1/3 → 3/3` in `State 4`), lifting overall accuracy to **`38.9%` (7/18, matching full 2048-D Backprop Oracle)** at **`100.0%` Think Closed**.

### Honest Limitations (`v2.0-thinking-cls`)
1. **Partial Standalone LoRA Consolidation under Strong KL Anchoring**: Under strong KL-anchored negative self-replay, only 1 of 3 sampled tasks (`p2_test_01`) consolidated to standalone LoRA (`State 2: 16.7%`), while `p2_test_03` exhibited hippocampal-neocortical synergy (`1/3 → 3/3` in `State 4`) and `p2_test_02` remained reliant on its retained slot.
2. **Thinking-Mode Double-Counting Behavior**: Unlike v1.0 Direct Instruct, double-counting accuracy regression (`State 3` vs `State 4`) did not manifest in pass rate under Thinking mode (both `38.9%`), though selective purge reduced active slot count (`6 → 5`) and shortened thinking length (`70.3 → 62.8` tok).
3. **Subspace Coverage & 1.7B Capacity**: `p2_test_00/04/05` remained `0/3` under `k = 6` `basis_train` ZO and 1.7B capacity, motivating larger/evolving `U_think` bases (`k = 16+`) in future ports.

---

## Honest Limitations & Negative Results

1. **Unsuitable for Arbitrary Constant / Entity Memorization**: Low-rank single-token residual patches steer structural templates and behavioral policies well, but cannot reliably dial arbitrary 4-digit constants or identifiers in `r = 16–32` (Phase 1 / v2.5). Exact factual lookup belongs in external text memory / RAG; Delta-Engram should be used strictly for behavioral and policy steering.
2. **Thinking / CoT Mode Attenuation & Sticky Latch Failure**: Under `enable_thinking=True`, policies trained for direct Instruct responses decayed sharply (`27.8% → 5.6% / 11.1%`) across 60–80 token `<think>...</think>` chains. Re-injecting or deferring the `t_trig`-trained `delta_h` directly onto `</think>` (`token_id = 151668`) yielded **zero improvement** (`Latch_Deferred = 0.0%`, `Latch_ReInject = 11.1%` vs `Latch_OFF = 11.1%`) because a key-value patch optimized at `t_trig` is nearly orthogonal to the direct readout subspace at `</think>`.
3. **`u_gen02` Gate Attenuation Gap on `basis_test`**: While `u_gen02` lifted Gate OFF pass rate to `50.0% (9/18)` and unlocked P2-C v2 override (`0.0% → 33.3%`), Gate ON pass rate on `basis_test` dropped to `22.2% (4/18)` (even though `Prefix4_NLL` improved `2.943 → 2.472`), indicating that gate-aware ZO optimization (`use_gate=True` during search) or slightly higher `eval` gate headroom is needed when expanding basis rank.
4. **Post-LoRA `HardNeg_KL` Elevation**: Sleep consolidation raised `HardNeg_KL` from `0.00163` (Delta-Engram gated) to `0.05499` (LoRA) — still resulting in **0.0% unintended policy misfire** and low `General_Neutral_KL = 0.02680`, but showing that LoRA weights generalize slightly more broadly around trigger tokens than an explicit `k_ref` cosine gate. Increasing out-of-context negative self-replay weight or KL regularization during consolidation is recommended.

---

## Roadmap (Next — Quantized MoE Host)

1. **Completed (`v2.0-thinking-cls`)**: Always-on Thinking-Native CLS verified end-to-end in `thinking_v2/` (Phases T1–T2b: Thought-Seed Injection, Deadzone Gate, non-leaky `U_think` Forward-Only ZO, and KL-anchored external LoRA consolidation).
2. **Phase 5 — `Qwen4-35B-A3B` (`llama.cpp`) Port**: Port the verified Thinking-Native CLS architecture to a quantized MoE host (`IQ3`/`Q4` with RAM-resident Delta-Engram bank), adding prefix KV reuse inside `llama.cpp`, expanding `U_think` (`k = 6 → 16+`), and re-calibrating `gate_tau` / `max_ratio` against quantization noise with `SHUFFLED_HASH` controls.

---

## Quick Start & Reproduction

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install PyTorch matching your CUDA version (example: CUDA 12.8)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. CPU-Only Unit Tests & Pre-Release Audit (No GPU / No Model Download Required)
```bash
python scripts/audit_release.py --run-tests
python test_phase4_units.py
python tests/test_cpu_release.py
```

### 3. Reproducing GPU Experiments (`Qwen/Qwen3-1.7B-Base` & `Qwen/Qwen3-1.7B`)
```bash
# Phase 1: Base PoC v2 & High-Norm Causal Verification (v2.5)
python test_parity.py
python run_experiments.py
python run_experiments_v2_5.py

# Phase 2 & 3: Instruct Behavioral Steering + Independent memory_repo/ Git Store
python run_phase2_3.py --phase2-only
python run_phase3.py

# Phase 2.5: Prefix-Weighted Loss, </think> Sticky Latch & P2-C Residual Diagnosis
python run_phase2_5.py

# Phase 4: Basis Evolution (u_gen02), Utility GC & Verified LoRA Consolidation
python phase4_git_ops.py init
python run_phase4.py --stage 4a && python phase4_git_ops.py commit_4a
python run_phase4.py --stage 4b && python phase4_git_ops.py commit_4b
python run_phase4.py --stage 4c_4d && python phase4_git_ops.py commit_4d

# v2.0 Thinking-Native CLS (Phases T1 -> T1.5 -> T2a -> T2b, Peak VRAM <= 4.31 GB)
python thinking_v2/run_t1_0.py
python thinking_v2/run_t1_1.py
python thinking_v2/scripts/run_phase_t15.py
python thinking_v2/scripts/run_phase_t2a.py
python thinking_v2/scripts/run_phase_t2b.py
```

*(Note: Per release hygiene policy in `.gitignore` and `scripts/audit_release.py`, binary `.pt` tensors and `checkpoints/` weights — including the 4.19 MB `thinking_consolidation_lora_v1.pt` — are excluded from Git and deterministically reproducible via the scripts above.)*

---

## Repository Layout
- `model_hook.py`, `suffix_cache.py`, `zo_optimizer.py`: Core KV-decoupled Delta-Engram hook, bit-exact Suffix-Only KV cache, and Forward-Only Subspace ZO.
- `memory_store.py`, `bisect_check.py`: Independent Git memory repository (`memory_repo/`), 8KB BF16 slot serializer, off-Git SQLite runtime stats, and automated `git bisect`.
- `basis_manager.py`, `gc_manager.py`, `lora_consolidator.py`: Orthogonal basis evolution (`u_gen02`), Utility-Based GC, and pure-PyTorch `LoRALinear` sleep consolidation.
- `dataset_gen.py`, `dataset_p2.py`, `dataset.json`, `dataset_p2.json`: Synthetic Base & Instruct behavioral steering benchmarks with deterministic verifiers.
- `results/report*.md`, `results/metrics*.json`: Full experimental logs and raw JSON metrics across v1.0 Phases 1–4.
- `thinking_v2/`: Isolated Thinking-Native CLS (`v2.0-thinking-cls`) implementation (`thinking_utils.py`, `suffix_cache.py`, `run_t1_0.py`, `run_t1_1.py`, `scripts/run_phase_t15.py`, `scripts/run_phase_t2a.py`, `scripts/run_phase_t2b.py`), reports (`report_t1.md`, `report_t15.md`, `report_t2a.md`, `report_t2b.md`), raw metrics (`results/metrics_t*.json`), and text artifacts (`artifacts/t1_0_seeds.json`, `artifacts/t2a_train_seeds.json`, `artifacts/t2b_replay_dataset.json`).
- `scripts/audit_release.py`, `tests/test_cpu_release.py`, `test_phase4_units.py`: Release hygiene audit and CPU unit tests.

## License
MIT License — see [LICENSE](LICENSE).
