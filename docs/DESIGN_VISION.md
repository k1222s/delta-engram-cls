# Delta-Engram RSI: Design Vision & Roadmap

## 1. Core Concept
Delta-Engram RSI implements a Complementary Learning Systems (CLS) dual-memory architecture on top of a **permanently frozen base Causal LM (neocortex)**:

- **Hippocampus (`Delta-Engram`)**: Sparse, trigger-conditioned latent residual patches `(key_id, k_ref, delta_h)` injected into an intermediate residual stream (`L_inj = 14`), written via **Forward-Only Batched Subspace Zeroth-Order (ZO)** optimization without backpropagating through the base model.
- **Neocortical Adapter (`LoRA` Consolidation)**: Verified hippocampal policies are periodically distilled offline via self-replay into an external lightweight LoRA adapter, followed by **verification-gated selective purging** of consolidated slots to prevent double-counting / over-correction.
- **Immutable Base Policy**: Within the continual learning loop, LoRA adapters are **never permanently merged** into base weights. Keeping the base model immutable avoids cumulative weight drift, quantization degradation, and irreversible collapse, while enabling exact rollback.

### Reference Environment
- **PoC Validation Rig**: Windows / NVIDIA RTX 4060 Ti (8GB VRAM) / 32GB RAM (`Qwen/Qwen3-1.7B-Base` & `Qwen/Qwen3-1.7B`, BF16 frozen; Peak VRAM `3.86–4.08 GB` across all phases).
- **Long-Term Target Host**: Quantized MoE (`Qwen4-35B-A3B` via `llama.cpp` / CPU-offloaded host with RAM-resident sparse Delta-Engram bank).

---

## 2. Established Architectural Principles (Verified in v1.0)
1. **Role Redefinition — Behavioral / Policy Steering over Arbitrary Memorization**:
   - Single-token residual patching is poorly suited for memorizing arbitrary random numerals or entity strings (better handled by external text memory / RAG).
   - It excels at **trigger-conditioned behavioral and policy steering** (e.g., switching output format to YAML/Markdown tables, enforcing `async def` + `await`, adding `--dry-run`, or safe shell headers).
2. **Key-Value Decoupled Gating**:
   - Each slot stores `(key_id, k_ref, delta_h, metadata)` where `k_ref` is the RMSNorm'd trigger hidden state at write time.
   - **Prohibited**: Self-gating via `cos_sim(h_t, delta_h)` (the corrective vector `delta_h` is often orthogonal or opposing to `h_t`, causing the gate to close precisely when needed).
   - **Adopted**: Context-similarity gating `sigmoid(gate_scale * (cos_sim(rms_norm(h_t), rms_norm(k_ref)) - gate_tau))` with per-layer calibration. On `Qwen3-1.7B` Layer 14, this cuts Hard Negative Canary KL by **99.3%–99.5%** with **0.0%** unintended policy misfire.
3. **Prefix-Weighted Forward-Only Subspace ZO & Recursive Basis Evolution**:
   - Using a Suffix-Only prefix KV cache engine (`0.000000` BF16 parity against HF native KV-cached forward), antithetic coordinate-subspace ZO evaluates `2r` candidates in micro-batches under `torch.no_grad()`.
   - Weighting the first 4 continuation tokens (`w = 4.0`, remaining `1.0`) prevents "first-token escape" (`The ...` / `To ...`) and lifts Direct Instruct `Gate ON` pass rate from `27.8%` to `38.9%`.
   - When new policies fall outside `span(u_gen01)`, orthogonal residual SVD extension (`u_gen01 -> u_gen02`, `r = 32 -> 36`) restores forward-only write capability (`0.0% -> 33.3%` on P2-C override tasks).
   - Note: Position-0 attention-sink tokens (`||h[0]|| ≈ 14,000` in Qwen3) must be excluded when constructing `U_act_pca`.
4. **Strict Verification Gate (Anti-Collapse)**:
   - Unverified model outputs are never committed. Only slots passing deterministic external verifiers and Hard Negative KL bounds enter `memory_repo/` or LoRA sleep consolidation.
5. **Memory-Only Git Store + Off-Git SQLite Separation**:
   - Code and memory live in separate Git repositories. Each slot is stored as an atomic 8KB BF16 binary (`slots/<hash[:2]>/<hash>.bin`) + JSON metadata (prohibiting monolithic `.pt`/`.safetensors` blobs in Git).
   - Dynamic inference telemetry (`runtime_stats.sqlite`: `fire_count`, `last_fired_at`, `utility_ema`, `kl_penalty_ema`) is strictly `.gitignore`d so inference never dirties Git history.
   - Enables sandbox branches, score-based conflict resolution, exact binary rollback (`max_abs_diff = 0.000000`), and automated $O(\log N)$ regression isolation via `git bisect run`.
6. **Utility-Based Forgetting (GC) & Verified Consolidation Purge**:
   - Naive LRU/LFU eviction is prohibited because it discards rare-critical safety policies while retaining frequent low-utility noise.
   - `gc_score = utility_ema - lambda_kl * kl_penalty_ema` protects rare-critical slots.
   - After offline LoRA sleep consolidation, each slot is re-tested with **Delta-Engram OFF**; only verified consolidated slots are purged from `memory_repo/` (preventing both premature deletion and post-consolidation double-counting degradation).

---

## 3. Roadmap Beyond `v1.0-direct-cls`

### v2 Line — Thinking-Native Steering
- Phase 2/2.5 showed that `t_trig`-optimized patches decay across long `<think>...</think>` chains and cannot simply be copied verbatim onto `</think>` (`Latch_Deferred = 0.0%`).
- Next research tracks:
  1. **Thought-Seed Injection**: Optimizing patches to emit an explicit policy cue at the start of `<think>` so downstream CoT self-conditions on the policy.
  2. **Dedicated Boundary Steering**: Optimizing a separate readout-aligned delta specifically at the `</think>` boundary token rather than reusing the `t_trig` key-value patch.

### Phase 5 — Quantized MoE Host Port (`Qwen4-35B-A3B` / `llama.cpp`)
- Port the verified CLS architecture to a quantized MoE host (`IQ3`/`Q4` with CPU offload + RAM-resident sparse Delta-Engram bank).
- Re-calibrate layer selection (mid-layer shared residual stream), `gate_tau`, and `max_ratio` against quantization noise using `SHUFFLED_HASH` controls and Hard Negative KL monitoring.
- Implement prefix KV state reuse inside `llama.cpp` for fast batched forward-only ZO.

---

## 4. Literature Reference Axes
- **GRACE** (Hartvigsen et al., 2023): Discrete KV adapters in frozen layers with similarity-based deferral.
- **WISE** (Wang et al., 2024): Separation of pretrained memory and side memory with sharded editing.
- **DeltaNet / Titans** (Schlag et al.; Yang et al.; Behrouz et al.): Delta-rule updates and surprise-gated memory management.
- **ROME / MEMIT**: Three-axis evaluation of efficacy, paraphrase generalization, and specificity.
- **CAST** (Lee et al., 2024): Conditional activation steering in residual space.
