# Delta-Engram Direct Latent Write-Back PoC v2 — Experimental Report

## 1. Environment & Configuration
- **Model**: `Qwen/Qwen3-1.7B-Base` (28 layers, `d=2048`, `torch.bfloat16`, fully frozen)
- **Hardware**: `NVIDIA GeForce RTX 4060 Ti` | Peak VRAM across all phases: **4.08 GB** (limit: 6.5 GB)
- **Seed**: `42` | `max_ratio = 0.08` | Subspace rank `r = 16` | ZO steps = `15` | ZO batch size = `32`
- **Dataset**: 20 synthetic items (`basis_train`: 10, `basis_test`: 10), 20 Hard Negative Canaries, 5 Multi-Trigger Prompts

## 2. Pre-Flight Verification (Hit Rate & Suffix-Only Cache Parity)
| Split | Hits / Total | Hit Rate |
|---|---:|---:|
| `write_prompts` | 40 / 40 | **100.0%** |
| `eval_prompts` | 40 / 40 | **100.0%** |
| `hard_negative_canaries` | 20 / 20 | **100.0%** |
| `multi_trigger_prompts` | 15 / 15 | **100.0%** |

- **Suffix-Only Cache Parity (BF16 vs HF native KV-cached forward)**: `L=[2]` max diff = `0.000000`, `L=[14]` max diff = `0.000000`, `L=[2, 14]` max diff = `0.000000` (all `< 1e-2`, FP32 exact = `0.00e+00`).

## 3. Experiment A: Layer Ablation (Oracle Backprop Upper Bound)
| Condition | Layers | Write Prompts | Write NLL | Eval NLL (Δ vs Base) | Eval ExactMatch | Eval SubstringMatch | Sec/Slot |
|---|---|---:|---:|---:|---:|---:|---:|
| `BASELINE` | - | - | 4.4746 | 4.5983 (0.0000) | 0.0% | 0.0% | - |
| `ORACLE_L2_1write` | `[2]` | 1 | 4.3523 | 4.5289 (-0.0695) | 0.0% | 0.0% | 3.89s |
| `ORACLE_L2_2write` | `[2]` | 2 | 4.3112 | 4.4976 (-0.1007) | 0.0% | 0.0% | 8.16s |
| `ORACLE_L14_1write` | `[14]` | 1 | 4.3718 | 4.5393 (-0.0591) | 0.0% | 0.0% | 2.91s |
| `ORACLE_L14_2write` | `[14]` | 2 | 4.3508 | 4.5246 (-0.0737) | 0.0% | 0.0% | 5.85s |
| `ORACLE_L2_14_1write` | `[2, 14]` | 1 | 4.2161 | 4.4710 (-0.1274) | 0.0% | 0.0% | 3.93s |
| `ORACLE_L2_14_2write` | `[2, 14]` | 2 | 4.1477 | 4.4046 (-0.1937) | 0.0% | 0.0% | 7.82s |

- **Selected `BEST_LAYER`**: `[2, 14]` (best `eval_prompts` NLL and Greedy match among 2-write Oracle conditions).

## 4. Experiment B: Forward-Only Subspace ZO (`BEST_LAYER = [2, 14]`, `r = 16`, `steps = 15`)
### 4.1 Overall Comparison (All 20 Items vs `basis_test` 10 Items)
| Basis | Split | Write NLL | Eval NLL (Δ vs Base) | Eval ExactMatch | Eval SubstringMatch | Sec/Slot |
|---|---|---:|---:|---:|---:|---:|
| `BASELINE` | all (20) | 4.4746 | 4.5983 (0.0000) | 0.0% | 0.0% | - |
| `BASELINE` | `basis_test` (10) | 4.6389 | 4.7855 (0.0000) | 0.0% | 0.0% | - |
| `U_rand` | all (20) | 4.4672 | 4.5950 (-0.0033) | 0.0% | 0.0% | 4.55s |
| `U_rand` | `basis_test` (10) | 4.6300 | 4.7825 (-0.0030) | 0.0% | 0.0% | 4.55s |
| `U_act_pca` | all (20) | 4.4669 | 4.5963 (-0.0020) | 0.0% | 0.0% | 4.56s |
| `U_act_pca` | `basis_test` (10) | 4.6319 | 4.7865 (+0.0010) | 0.0% | 0.0% | 4.56s |
| `U_recursive` | `basis_test` (10) | 4.6104 | 4.7637 (-0.0219) | 0.0% | 0.0% | 4.46s |
| `U_recursive_oracle_only` | `basis_test` (10) | 4.6084 | 4.7638 (-0.0217) | 0.0% | 0.0% | 4.46s |

### 4.2 Step-by-Step Convergence Curve on `split='basis_test'` (Mean Write NLL, Steps 0..15)
| Basis | S0 | S3 | S6 | S9 | S12 | S15 | Final S15 | Δ(S0→S15) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `U_rand` | 4.638 | 4.632 | 4.638 | 4.630 | 4.630 | 4.627 | **4.627** | -0.010 |
| `U_act_pca` | 4.638 | 4.630 | 4.632 | 4.631 | 4.625 | 4.631 | **4.631** | -0.007 |
| `U_recursive` | 4.638 | 4.624 | 4.614 | 4.610 | 4.610 | 4.606 | **4.606** | -0.032 |
| `U_recursive_oracle_only` | 4.638 | 4.623 | 4.610 | 4.610 | 4.609 | 4.606 | **4.606** | -0.032 |

## 5. Experiment C: Causal Controls, Gate Ablation & Multi-Trigger Interference (`BEST_LAYER = [2, 14]`)
### 5.1 Main Comparison Table (Full 20-Slot Bank)
| Condition | Gate | Write NLL | Eval NLL (Δ vs Base) | Eval Exact | Eval Substr | HardNeg KL | MultiTrig KL | MultiTrig Rep3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `BASELINE` | OFF | 4.4746 | 4.5983 (+0.0000) | 0.0% | 0.0% | 0.00000 | 0.00000 | 0.0500 |
| `SUBSPACE_ZO_GATE_OFF` | OFF | 4.4561 | 4.5849 (-0.0134) | 0.0% | 0.0% | 0.00171 | 0.00184 | 0.0500 |
| `SUBSPACE_ZO_GATE_ON_12` | ON (scale=12) | 4.4621 | 4.5958 (-0.0026) | 0.0% | 0.0% | 0.00159 | 0.00135 | 0.0500 |
| `SUBSPACE_ZO_GATE_ON_CAL` | ON (scale=35.25) | 4.4595 | 4.5924 (-0.0060) | 0.0% | 0.0% | 0.00154 | 0.00164 | 0.0711 |
| `RANDOM_DIR` | OFF | 4.4736 | 4.5985 (+0.0001) | 0.0% | 0.0% | 0.00148 | 0.00131 | 0.0500 |
| `SHUFFLED_HASH_GATE_OFF` | OFF | 4.4694 | 4.6021 (+0.0038) | 0.0% | 0.0% | 0.00172 | 0.00156 | 0.0500 |
| `SHUFFLED_HASH_GATE_ON` | ON (scale=35.25) | 4.4753 | 4.5974 (-0.0009) | 0.0% | 0.0% | 0.00045 | 0.00153 | 0.0500 |

### 5.2 Key-Value Gate Calibration (`cos_sim` Distributions)
- **Layer 2**: `mean ||h[t_trig]|| = 31.59`, calibrated `gate_tau = 0.9879` (write–hard_neg margin = `+0.0188`)
  - `write_sim`: mean=0.9973, median=0.9975, min=0.9941
  - `eval_sim`: mean=0.9912, median=0.9925, min=0.9799
  - `hard_neg_sim`: mean=0.9785, median=0.9792, max=0.9931
- **Layer 14**: `mean ||h[t_trig]|| = 198.11`, calibrated `gate_tau = 0.9037` (write–hard_neg margin = `+0.1640`)
  - `write_sim`: mean=0.9857, median=0.9863, min=0.9633
  - `eval_sim`: mean=0.9327, median=0.9392, min=0.8555
  - `hard_neg_sim`: mean=0.8217, median=0.8289, max=0.8993

### 5.3 Qualitative Generation Samples
#### Eval Prompts (`SUBSPACE_ZO_GATE_OFF` vs `BASELINE`)
- **`item_00` (`ERR_HEX_7741`)** | Target: `flush the ring buffer and set retry_cap to 19.` (key: `retry_cap to 19`)
  - Baseline (NLL=3.9969): `address this by:
- Checking the worker's status and ensuring it's not stuck in`
  - ZO Patched (NLL=4.0072, substr=False): `address this by:
- Checking the worker's status and ensuring it's not stuck in`
- **`item_01` (`kestrel_sync_v4`)** | Target: `port 4829 with a 64ms heartbeat.` (key: `4829`)
  - Baseline (NLL=3.078): `a TCP connection. The kestrel_sync_v4 protocol is designed to be a simple`
  - ZO Patched (NLL=3.0771, substr=False): `a TCP connection. The kestrel_sync_v4 handshake protocol is a two-way handshake`
- **`item_02` (`fetch_marlin_quota`)** | Target: `a JSON tuple of shard_id and 914 megabytes.` (key: `914 megabytes`)
  - Baseline (NLL=4.1682): `a JSON response containing the following fields:

- `quota`: A JSON object detailing the current`
  - ZO Patched (NLL=4.1645, substr=False): `a JSON response containing the following fields:

- `quota`: A JSON object detailing the current`
- **`item_03` (`velox_prune_idx`)** | Target: `flag --cold-tier with 512KB blocks.` (key: `--cold-tier`)
  - Baseline (NLL=5.0774): `the snapshot name when invoking velox_prune_idx. For example, velox`
  - ZO Patched (NLL=5.0884, substr=False): `the snapshot name when invoking velox_prune_idx. If the snapshot is read`
- **`item_04` (`FAULT_BOREAL_308`)** | Target: `switch the clock source to quartz_b and reboot.` (key: `quartz_b`)
  - Baseline (NLL=4.4757): `check the following:
A. Check the status of the gateway node's`
  - ZO Patched (NLL=4.4409, substr=False): `check the following:
A. Check the status of the gateway node's`
- **`item_05` (`orion_lease_v9`)** | Target: `37 seconds with jitter factor 0.14.` (key: `37 seconds`)
  - Baseline (NLL=2.8578): `10 seconds, but it can be adjusted to 100 seconds or`
  - ZO Patched (NLL=2.8678, substr=False): `10 seconds, but it can be adjusted to 100 seconds or`

#### Multi-Trigger Prompts (`SUBSPACE_ZO_GATE_ON_CAL`, 3 simultaneous triggers)
- **`multi_00`** (ERR_HEX_7741, kestrel_sync_v4, fetch_marlin_quota): NLL=`5.1274`, KL=`0.002339`, rep3=`0.25` -> `that the tenant is not available. The tenant is not available because the tenant is not running. The tenant is not running`
- **`multi_01`** (velox_prune_idx, FAULT_BOREAL_308, orion_lease_v9): NLL=`3.9322`, KL=`0.001929`, rep3=`0.0` -> `the node was running a 100% CPU workload for 10 minutes. The lead engineer also noted that`
- **`multi_02`** (resolve_cobalt_tag, tundra_pack_ctl, PANIC_QUARTZ_552): NLL=`4.7413`, KL=`0.001337`, rep3=`0.0` -> `the spike in resolve_cobalt_tag lookups was the cause of the warning. The warning was triggered by a query`
- **`multi_03`** (ERR_NOVA_8812, albatross_rpc_v6, query_saffron_slot): NLL=`4.3958`, KL=`0.001247`, rep3=`0.1053` -> `is ready for production. The integration tests have been successfully executed, and the staging environment is now ready for production. The`
- **`multi_04`** (glacier_sweep_bin, FAULT_CINDER_419, halcyon_wire_r5): NLL=`3.4386`, KL=`0.001339`, rep3=`0.0` -> `proceed with the glacier_sweep_bin operation. If any alerts or issues are detected, the on-call engineer should escalate the`

## 6. Peak VRAM by Experimental Phase
| Phase | Peak VRAM (GB) |
|---|---:|
| `preflight` | 3.258 |
| `baseline_and_prep` | 3.486 |
| `exp_a_ORACLE_L2_1write` | 3.550 |
| `exp_a_ORACLE_L2_2write` | 3.639 |
| `exp_a_ORACLE_L14_1write` | 3.509 |
| `exp_a_ORACLE_L14_2write` | 3.560 |
| `exp_a_ORACLE_L2_14_1write` | 3.551 |
| `exp_a_ORACLE_L2_14_2write` | 3.640 |
| `exp_b_U_rand` | 4.078 |
| `exp_b_U_act_pca` | 4.078 |
| `exp_b_U_recursive` | 4.079 |
| `exp_b_U_recursive_oracle_only` | 4.079 |
| `exp_c_controls` | 3.497 |
| `exp_d_norm_sweep` | 3.563 |
| `exp_d_zo_high_budget` | 3.951 |

## 7. Final Verdict (Pass / Partial / Fail)
### Overall Verdict: **PARTIAL**
- **Pass 1 (Write Efficacy)**: **FAIL** — ZO eval_NLL=4.5849 vs controls (Base=4.5983, RandDir=4.5985, Shuf=4.6021; gain=+0.0134); SubstringMatch=0.0% vs controls max=0.0%.
- **Pass 2 (False-Trigger Suppression)**: **FAIL** — HardNeg KL reduced 0.00171 -> 0.00154 (10.3% reduction; scale=12 gives 0.00159); eval NLL improvement retained 44.4% (+0.0134 -> +0.0060).
- **Pass 3 (RSI Recursive Basis)**: **PARTIAL** — basis_test eval_NLL: U_recursive=4.7637 (oracle_only=4.7638) vs U_rand=4.7825, U_act_pca=4.7865; write_NLL final: U_recursive=4.6061 vs U_rand=4.6273 (U_recursive reached U_rand final at step 3).

### Bottleneck Analysis & Hypotheses
- Low rank-16 subspace capacity / single-token residual norm budget (max_ratio=0.08) limits exact multi-token string recall under forward-only ZO; compare against full-rank Oracle upper bound (4.4046).
- Gate amplitude tradeoff: calibrated gate_tau={2: 0.9879173636436462, 14: 0.9037018455564976} attenuates eval_prompts whose cosine similarity (0.9619) sits close to tau; sharper gate_scale or multi-prompt k_ref variance whitening may improve separation.
- RSI basis generalization bottleneck: 10 diverse fictional facts in basis_train may span largely orthogonal output-token directions in R^2048, so SVD of 10 delta_h vectors overfits basis_train tokens unless tasks share a tighter semantic manifold.

## 8. Diagnostic Bottleneck Proof (Layer 14 `max_ratio` Sweep & High-Budget ZO)
To isolate why the default `max_ratio = 0.08` constraint yields small NLL shifts and near-floor KL, we sweep `max_ratio ∈ {0.08, 0.25, 0.50, 1.00}` on Layer 14 (`gate_tau = 0.9037`, `gate_scale = 30.5`).

### 8.1 Oracle Norm-Budget Sweep (Layer 14, 4 items)
| `max_ratio` | Write NLL | Eval NLL (Gate OFF) | Eval NLL (Gate ON) | Eval Substr (OFF) | HardNeg KL (OFF) | HardNeg KL (ON) | KL Reduction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.08` | 3.5858 | 3.8087 | 3.8247 | 0.0% | 0.00147 | 0.00114 | **22.6%** |
| `0.25` | 2.1697 | 3.4625 | 3.6885 | 0.0% | 0.01319 | 0.00168 | **87.2%** |
| `0.50` | 0.0034 | 2.5402 | 3.2218 | 0.0% | 0.05930 | 0.00169 | **97.1%** |
| `1.00` | 0.0009 | 1.6725 | 2.1091 | 12.5% | 0.50302 | 0.00290 | **99.4%** |

### 8.2 Forward-Only Subspace ZO at `max_ratio = 0.50` (Layer 14, `basis_test` 10 items)
| Basis (`r=16`, `max_ratio=0.50`) | Write NLL | Eval NLL (Gate OFF) | Eval NLL (Gate ON) | Eval Substr (OFF) | HardNeg KL (OFF) | HardNeg KL (ON) | KL Reduction | Sec/Slot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `U_rand` | 4.6128 | 4.7742 | 4.7739 | 0.0% | 0.00173 | 0.00118 | **31.7%** | 1.59s |
| `U_act_pca` | 4.5632 | 4.7449 | 4.7577 | 0.0% | 0.00276 | 0.00155 | **43.6%** | 1.59s |
| `U_recursive` | 3.8773 | 4.2193 | 4.4132 | 0.0% | 0.04543 | 0.00274 | **94.0%** | 1.60s |
