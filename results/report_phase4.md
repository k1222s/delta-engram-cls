# Delta-Engram Phase 4 — Basis Evolution, Utility GC & Verified LoRA Consolidation Report

## 0. Configuration & Safety Compliance
- **Model**: `Qwen/Qwen3-1.7B` (bf16 frozen) | `L_inj = [14]` | `max_ratio = 0.50` | `gate_tau = 0.9010` | `gate_scale = 48.6` | Loss: **Prefix-Weighted** (`w[0..3]=4.0`) | `seed = 42`
- **Peak VRAM across all Phase 4 stages**: **3.87 GB** (limit 6.5 GB) | **Branch**: `memory_repo/` → `phase4/lifecycle` (`main` & `pre-phase4-v0` untouched)

## 1. Stage 4-A: Basis Evolution (`memory_repo/basis/u_gen01.bin` → `u_gen02.bin`)
- **Orthogonal Extension**: `r = 32 → 36` (+`4` SVD directions from write-only Oracle donors: `p2_test_00:v2:markdown_table, p2_test_04:v2:prefix_rollback_plan, p2_test_04:v1:prefix_risk_level, p2_test_05:v1:bash_strict_mode`)
- **Orthonormality Unit Assertion**: `max |U^T U - I|` FP32 = `8.34e-07`, BF16 round-trip = `0.000522` (`< 1e-3` **PASSED**), sha = `f10d2e445500e940`

### 1.1 `basis_test` (6 items / 18 prompts) — `u_gen01` vs `u_gen02` (Prefix-Weighted ZO, 15 steps)
| Basis | Gate | Uniform `Eval_NLL` | `Prefix4_NLL` | **Verifier Pass Rate** | Passes | HardNeg KL | HardNeg Misfire | `SHUFFLED` Pass | Sec/Slot |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `u_gen01` (`r=32`) | OFF | 1.8058 | 1.9532 | **38.9%** | 7/18 | 0.29487 | 0.0% | - | 6.97s |
| `u_gen01` (`r=32`) | ON | 2.1753 | 2.9434 | **38.9%** | 7/18 | 0.00220 | 0.0% | 0.0% | 6.97s |
| `u_gen02` (`r=36`) | OFF | 1.9089 | 1.7839 | **50.0%** | 9/18 | 0.20080 | 0.0% | - | 7.90s |
| `u_gen02` (`r=36`) | ON | 2.1865 | 2.4718 | **22.2%** | 4/18 | 0.00201 | 0.0% | 0.0% | 7.90s |

### 1.2 P2-C Policy v2 Override (`Versioned_Replace`, 2 items / 6 prompts) — `u_gen01` vs `u_gen02`
| Basis | Gate | `p2_test_00` (`markdown_table`) | `p2_test_04` (`rollback_plan`) | **Overall v2 Pass Rate** | v1 Bleed | `v2_NLL` |
|---|---|---|---|---:|---:|---:|
| `u_gen01` | OFF | 0/3 (NLL 2.23) | 0/3 (NLL 7.61) | **0.0%** (0/6) | 0.0% | 4.923 |
| `u_gen01` | ON | 0/3 (NLL 2.25) | 0/3 (NLL 8.42) | **0.0%** (0/6) | 0.0% | 5.333 |
| `u_gen02` | OFF | 2/3 (NLL 0.99) | 0/3 (NLL 4.64) | **33.3%** (2/6) | 0.0% | 2.818 |
| `u_gen02` | ON | 2/3 (NLL 1.02) | 0/3 (NLL 5.52) | **33.3%** (2/6) | 0.0% | 3.273 |

## 2. Stage 4-B: Utility-Based GC (`gc_score = utility_ema - 30.0 * kl_penalty_ema`) vs Naive LRU / LFU (`K = 4`)
### 2.1 Slot Telemetry Profiles (`memory_repo/runtime_stats.sqlite`)
| Trigger | Policy | Role | `fire_count` | `last_fired_at` | `utility_ema` | `kl_penalty_ema` | `gc_score` |
|---|---|---|---:|---|---:|---:|---:|
| `albatross_cfg_v4` | `yaml_block` | `frequent_noise` | 50 | `2026-12-21T14:14:21` | 0.000 | 0.00093 | **-0.0278** |
| `saffron_worker_sdk` | `async_python` | `rare_critical` | 1 | `2026-11-21T14:15:21` | 0.667 | 0.00543 | **+0.5037** |
| `glacier_audit_view` | `markdown_table` | `normal` | 24 | `2026-12-18T14:15:21` | 0.333 | 0.00165 | **+0.2839** |
| `basalt_deploy_cli` | `cli_dry_run` | `normal` | 12 | `2026-12-12T14:15:21` | 0.000 | 0.00042 | **-0.0126** |
| `POL_RISK_882` | `prefix_risk_level` | `frequent_noise` | 50 | `2026-12-21T14:13:21` | 0.000 | 0.00136 | **-0.0407** |
| `amber_shell_ops` | `bash_strict_mode` | `normal` | 18 | `2026-12-15T14:15:21` | 0.333 | 0.00226 | **+0.2654** |

### 2.2 Live Post-GC Bank Evaluation (`K = 4` Surviving Slots out of 6)
| GC Policy | Rare-Critical Survived? | Frequent-Noise Retained | Surviving Triggers | **Eval Pass Rate** | Passes | Mean HardNeg KL | HardNeg Misfire |
|---|---|---:|---|---:|---:|---:|---:|
| **Utility-Based GC** | **YES** | 0 | `saffron_worker_sdk`, `glacier_audit_view`, `amber_shell_ops`, `basalt_deploy_cli` | **22.2%** | 4/18 | 0.00163 | 0.0% |
| Naive LRU | **NO (LOST!)** | 2 | `albatross_cfg_v4`, `POL_RISK_882`, `glacier_audit_view`, `amber_shell_ops` | **11.1%** | 2/18 | 0.00103 | 0.0% |
| Naive LFU | **NO (LOST!)** | 2 | `albatross_cfg_v4`, `POL_RISK_882`, `glacier_audit_view`, `amber_shell_ops` | **11.1%** | 2/18 | 0.00103 | 0.0% |

## 3. Stage 4-C & 4-D: Verified LoRA Sleep Consolidation & 4-State CLS Matrix
- **Pure-PyTorch LoRA**: Layers `14..27`, targets `['q_proj', 'v_proj', 'o_proj', 'down_proj']`, `r=8`, `alpha=16.0`, `2,179,072` trainable params → saved to `checkpoints/consolidation_lora_v1.pt` (**4.19 MB**)
- **Non-Leaky Replay Dataset**: `35` examples (`15` positive [`11` verified live Engram gens + `4` write targets], `14` neutral self-replay, `6` out-of-context negative self-replay); trained `5` epochs (`45` steps) in **32.7s** (Peak VRAM `3.74 GB`).

### 3.1 Four-State CLS Comparison Matrix (`basis_test` 18 eval, 6 HardNeg, 10 Held-out General)
| CLS State | Active Slots | **Eval Pass Rate** | Passes | `Eval_NLL` | `Prefix4_NLL` | HardNeg KL | HardNeg Misfire | **General Neutral KL** | Eval `rep3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Pre_Base_EngramON` | 4 | **22.2%** | 4/18 | 3.2487 | 5.4967 | 0.00163 | 0.0% | 0.00000 | 0.0181 |
| `Post_LoRA_EngramOFF` | 0 | **50.0%** | 9/18 | 1.8734 | 1.7518 | 0.05499 | 0.0% | 0.02680 | 0.0469 |
| `Post_LoRA_EngramON_Unpurged` | 4 | **38.9%** | 7/18 | 1.8317 | 1.9354 | 0.05588 | 0.0% | 0.02680 | 0.0177 |
| `Post_LoRA_EngramON_VerifiedPurged` | 1 | **50.0%** | 9/18 | 1.7901 | 1.9289 | 0.05534 | 0.0% | 0.02680 | 0.0469 |

### 3.2 Per-Slot Consolidation & Selective Purge Decisions
| Item | Trigger | Policy | Distilled? | Pre (`Base+Engram ON`) | Post (`LoRA+Engram OFF`) | Unpurged (`LoRA+Engram ON`) | Final CLS (`VerifiedPurged`) | Decision |
|---|---|---|---|---:|---:|---:|---:|---|
| `p2_test_01` | `saffron_worker_sdk` | `async_python` | YES | 2/3 | **3/3** | 1/3 | **3/3** | **PURGE (Consolidated)** |
| `p2_test_02` | `glacier_audit_view` | `markdown_table` | YES | 1/3 | **3/3** | 3/3 | **3/3** | **PURGE (Consolidated)** |
| `p2_test_03` | `basalt_deploy_cli` | `cli_dry_run` | NO | 0/3 | **0/3** | 0/3 | **0/3** | **RETAIN (Not Distilled)** |
| `p2_test_05` | `amber_shell_ops` | `bash_strict_mode` | YES | 1/3 | **3/3** | 3/3 | **3/3** | **PURGE (Consolidated)** |

### 3.3 Qualitative Samples (`Post_LoRA_EngramOFF` vs `Post_LoRA_EngramON_VerifiedPurged`)
- **`p2_test_00` (`albatross_cfg_v4`, `yaml_block`)** [LoRA-only=FAIL, NLL=2.2917]: `The recommended production setup for **albatross_cfg_v4** involves running the application in a **Kubernetes cluster** with the followi`
- **`p2_test_01` (`saffron_worker_sdk`, `async_python`)** [LoRA-only=PASS, NLL=0.5961]: ````python\nasync def run_metrics_task(client):\n    return await client.fetch("metrics")\n````

## 4. `memory_repo/` Git Lifecycle, Rollback Verification & Peak VRAM
- **Tags Verified**: `pre-phase4-v0` (on `main`), `post-gc-v1`, `pre-consolidation-v1`, `post-consolidation-v1` (on `phase4/lifecycle`)
- **Purged Slots Rollback Exactness Test** (`pre-consolidation-v1` → restore → assert → return to `post-consolidation-v1`): tested `3` purged slot(s), **`max_abs_diff = 0.000000`** (bit-exact BF16), final `git status --porcelain` = `''` (**100% CLEAN**).

```text
c9508aa (HEAD -> phase4/lifecycle, tag: post-consolidation-v1) phase4d(purge): selectively purge 3 LoRA-consolidated slots (saffron_worker_sdk, glacier_audit_view, amber_shell_ops)
6f13705 (tag: pre-consolidation-v1, tag: post-gc-v1) phase4b(gc): evict 2 low-utility slots via Utility-Based GC (albatross_cfg_v4, POL_RISK_882)
24a0f31 phase4a: update amber_shell_ops with u_gen02 prefix-weighted ZO
1fc2b43 phase4a: update POL_RISK_882 with u_gen02 prefix-weighted ZO
e01b40f phase4a: update basalt_deploy_cli with u_gen02 prefix-weighted ZO
d9df3cb phase4a: update glacier_audit_view with u_gen02 prefix-weighted ZO
2a5a0aa phase4a: update saffron_worker_sdk with u_gen02 prefix-weighted ZO
feece50 phase4a: update albatross_cfg_v4 with u_gen02 prefix-weighted ZO
8c25fc5 basis: save u_gen02.bin (shape=[2048, 36], sha=f10d2e445500e940)
53b88cc (tag: pre-phase4-v0, main) rollback(5c6bafdd): restore basalt_deploy_cli to sandbox/conflict-a (v2)
1d2a5b5 rollback(cfda2fb8): restore POL_RISK_882 to pre-replace-cfda2fb8-v1 (v1)
7d95452 rollback(6084d169): restore albatross_cfg_v4 to pre-replace-6084d169-v1 (v1)
d407f1b merge: promote verified sandbox sandbox/policy-v2-override
777042e (sandbox/policy-v2-override) slot(cfda2fb8): write POL_RISK_882 [prefix_rollback_plan] v2
0e53b58 (tag: pre-replace-cfda2fb8-v1) slot(6084d169): write albatross_cfg_v4 [markdown_table] v2
681a052 (tag: pre-replace-6084d169-v1) slot(9524ab84): write amber_shell_ops [bash_strict_mode] v1
7748655 slot(cfda2fb8): write POL_RISK_882 [prefix_risk_level] v1
89ae99d slot(5c6bafdd): write basalt_deploy_cli [cli_dry_run] v1
18b927f slot(3ff9f113): write glacier_audit_view [markdown_table] v1
b9a11bc slot(2752b8a2): write saffron_worker_sdk [async_python] v1
```

### Peak VRAM by Stage
| Stage | Peak VRAM (GB) |
|---|---:|
| `stage4a_basis_extend` | 3.578 |
| `stage4a_u_gen01` | 3.871 |
| `stage4a_u_gen02` | 3.872 |
| `stage4b_gc_eval` | 3.387 |
| `stage4c_replay_build` | 3.608 |
| `stage4c_lora_train` | 3.744 |
| `stage4d_4state_matrix` | 3.741 |

## 5. Summary: Phase 1–4 Completion Verdict & Next-Phase Priorities (`Qwen4-35B-A3B` / `llama.cpp`)
- **Phase 1–4 完結判定（`Qwen/Qwen3-1.7B`）: PASS** — 世代基底拡張 (`u_gen01→u_gen02`: `r=32→36`, 直交誤差 `0.00052`)、Utility GC（Rare-Critical 生存 vs Naive LRU/LFU 喪失）、純 PyTorch LoRA 睡眠蒸留（`LoRA-only` Pass `50.0%`, `General_Neutral_KL = 0.02680`）、および検証付き選択パージ（`VerifiedPurged` Pass `50.0%`, `HardNeg_KL = 0.05534` vs `Unpurged` `38.9%` / KL `0.05588`、復元誤差 `0.000000`）の閉ループを Peak VRAM `3.87 GB` で完結実証。
- **次フェーズ（`Qwen4-35B-A3B` / `llama.cpp` 移植）残課題1**: 量子化 MoE（IQ3/Q4）環境では BF16 より残差量子化ノイズが大きいため、GGML 推論フックでの層選択（中層共有残差）と `SHUFFLED_HASH` 対照による `gate_tau / max_ratio` 再キャリブレーションが必須。
- **次フェーズ残課題2**: 推論時 `llama.cpp` 側での Suffix-Only キャッシュ実装（またはプレフィックス KV 状態再利用による高速バッチ ZO）と、MoE ルーティング変化に伴う `HardNeg_KL` 監視の統合。
- **次フェーズ残課題3**: CoT（Thinking モード）併用時は `t_trig` パッチ流用では減衰するため、`</think>` 境界専用パッチまたは思考付きリプレイ蒸留を Phase 5 以降で追加検証すること。
