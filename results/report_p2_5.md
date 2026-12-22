# Delta-Engram Phase 2.5 — Short Diagnostic Patch Report

## 0. Shared Configuration (Exact Parity with `results/report_p2_p3.md`)
- **Model**: `Qwen/Qwen3-1.7B` (bf16 frozen) | `L_inj = [14]` | `max_ratio = 0.50` | `r = 32` | `steps = 15` | `micro_batch_size = 16` | `gate_tau = 0.9010` | `gate_scale = 48.6` | `seed = 42`
- **Basis Source**: `memory_repo/basis/u_gen01.bin` (read-only; `memory_repo/` main branch untouched) | **Peak VRAM**: **3.86 GB** (limit 6.5 GB) | **Elapsed**: **872.8s**

## 1. Prefix-Weighted Loss (`w[0..3]=4.0`, `w[4..]=1.0`) — P2-A Improvement Check
| Condition (`basis_test`, 18 prompts) | Gate | Uniform `Eval_NLL` | `Prefix4_NLL` | **Verifier Pass Rate** | Passes | HardNeg KL | KL Reduction | HardNeg Misfire |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform ZO (baseline ref) | OFF | 1.7423 | 2.2953 | **33.3%** | 6/18 | 0.28517 | - | 0.0% |
| Uniform ZO (baseline ref) | ON | 2.1134 | 3.2690 | **27.8%** | 5/18 | 0.00151 | **-99.5%** | 0.0% |
| **Prefix-Weighted ZO** | OFF | 1.8058 | 1.9532 | **38.9%** | 7/18 | 0.29487 | - | 0.0% |
| **Prefix-Weighted ZO** | ON | 2.1753 | 2.9434 | **38.9%** | 7/18 | 0.00220 | **-99.3%** | 0.0% |
| Prefix-Weighted `SHUFFLED_HASH` | ON | 5.7598 | 10.3642 | **0.0%** | 0/18 | 0.00018 | - | 0.0% |

### 1.1 Per-Task Breakdown (Uniform ZO vs Prefix-Weighted ZO)
| Item | Trigger | Policy | Uniform (OFF / ON) | **Prefix-W (OFF / ON)** | Prefix-W `Prefix4_NLL` (ON) | Prefix-W HardNeg KL (ON) |
|---|---|---|---|---|---:|---:|
| `p2_test_00` | `albatross_cfg_v4` | `yaml_block` | 2/3 / 2/3 | **2/3 / 2/3** | 2.7308 | 0.00104 |
| `p2_test_01` | `saffron_worker_sdk` | `async_python` | 1/3 / 1/3 | **2/3 / 2/3** | 0.4513 | 0.00652 |
| `p2_test_02` | `glacier_audit_view` | `markdown_table` | 1/3 / 1/3 | **1/3 / 1/3** | 7.3365 | 0.00128 |
| `p2_test_03` | `basalt_deploy_cli` | `cli_dry_run` | 1/3 / 1/3 | **2/3 / 2/3** | 0.2934 | 0.00033 |
| `p2_test_04` | `POL_RISK_882` | `prefix_risk_level` | 0/3 / 0/3 | **0/3 / 0/3** | 5.4045 | 0.00147 |
| `p2_test_05` | `amber_shell_ops` | `bash_strict_mode` | 1/3 / 0/3 | **0/3 / 0/3** | 1.4439 | 0.00254 |

### 1.2 Qualitative Samples (`Prefix-Weighted ZO`, Gate ON)
- **[Success] `p2_test_00` (`albatross_cfg_v4`, `yaml_block`)** | Eval=1.6003, Prefix4=0.1215 → ````yaml\nservice:\n  type: Cluster\n  metadata:\n    name: albatross\n    namespace: albatross-system\n  spec:\n    template:\n      spec:\n`
- **[Success] `p2_test_00` (`albatross_cfg_v4`, `yaml_block`)** | Eval=2.583, Prefix4=4.6824 → ````yaml\nalbatross_cfg_v4:\n  version: 4\n  enabled: true\n  namespace: default\n  logging:\n    level: info\n    provider: console\n    for`
- **[Failure] `p2_test_00` (`albatross_cfg_v4`, `yaml_block`)** | Eval=2.4156, Prefix4=3.3885 → `**albatross_cfg_v4** is a flexible and modular configuration system designed for training machine learning models. It recommends the followi`
- **[Failure] `p2_test_01` (`saffron_worker_sdk`, `async_python`)** | Eval=1.6671, Prefix4=1.135 → `To pull metrics from `saffron_worker_sdk`, you need to use the SDK's API to fetch the metrics. Here's a simple Python function that demonstr`

### 1.3 Spot Check: `p2_test_04` (`POL_RISK_882`) Uniform Oracle vs Prefix-Weighted Oracle
| Oracle Variant (`max_ratio=0.50`) | Gate | Uniform `Eval_NLL` | `Prefix4_NLL` | Passes | Sample[0] |
|---|---|---:|---:|---:|---|
| `uniform_oracle_off` | OFF | 2.9533 | 5.3419 | **0/3** | `If monitoring raises **POL_RISK_882**, it's a critical security risk that requires immedia` |
| `uniform_oracle_on` | ON | 4.1641 | 6.6854 | **0/3** | `If monitoring raises **POL_RISK_882**, it's important to act quickly and systematically to` |
| `prefix_oracle_off` | OFF | 3.3936 | 0.6943 | **1/3** | `RISK_LEVEL: HIGH\n\n**POL_RISK_882** is a high-severity risk that indicates a potential se` |
| `prefix_oracle_on` | ON | 3.9251 | 1.2404 | **0/3** | `If monitoring raises the **POL_RISK_882** alert, it indicates a potential security risk th` |

## 2. `</think>` Sticky Latch — P2-B CoT Resistance (`enable_thinking=True`, concise CoT, `max_new_tokens=256`)
- **Tokenization & Unit Test Assertion**: `</think>` token IDs = `[151668]` (single special token: `True`, pieces: `['</think>']`), deferred prefill diff = `0.0`, single-shot + auto-clear = **`True`**.
- **Activation Geometry at `</think>`**: `mean ||h[</think>]||_2 = 227.38` vs `mean ||h[t_trig]||_2 = 194.85` (ratio = **`1.167`**); Latch fires / `</think>` reached = **`17 / 17`**.

| Condition (`basis_test`, 18 prompts) | Think Closed | Latch Fires / Reached | Mean Dist | **Final Answer Pass** | Passes | Closed-Only Pass |
|---|---:|---:|---:|---:|---:|---:|
| `Latch_OFF` | 94.4% | 0/17 | 65.3 | **11.1%** | 2/18 | 11.8% |
| `Latch_ReInject` | 94.4% | 17/17 | 65.3 | **11.1%** | 2/18 | 11.8% |
| `Latch_Deferred` | 83.3% | 15/15 | 78.7 | **0.0%** | 0/18 | 0.0% |
| `Latch_ReInject_SHUFFLED_HASH` | 83.3% | 15/15 | 78.7 | **0.0%** | 0/18 | 0.0% |
| `Latch_ReInject_PrefixWeighted_ZO` | 94.4% | 17/17 | 65.3 | **11.1%** | 2/18 | 11.8% |

### 2.1 Distance-Bucket Breakdown (`Latch_ReInject`)
| Distance Bucket (`t_trig` → Answer) | Prompts | Mean Dist | Final Answer Pass Rate |
|---|---:|---:|---:|
| `short (<90)` | 13 | 9.5 | **7.7%** |
| `long (>140)` | 4 | 197.5 | **25.0%** |
| `unclosed_think` | 1 | 262.0 | **0.0%** |

### 2.2 Hard Negative Canaries under CoT Latch (`basis_test` 6 canaries)
- **Natural `</think>` Closed**: `4/6` | **`</think>` Next-Token Step-KL**: `Latch_ReInject` = **`0.000000`**, `Latch_Deferred` = **`0.000000`**
- **Final-Answer Unintended Policy Misfire Rate**: `Latch_ReInject` = **0.0%**, `Latch_Deferred` = **0.0%**

## 3. P2-C v2 Override Failure Diagnosis (Subspace Residual on `memory_repo/basis/u_gen01.bin`)
- **Basis Orthonormality Check (`u_gen01.bin`)**: `max |U^T U - I| = 0.000524` (shape `[2048, 32]`).

### 3.1 Projection Geometry (Oracle v1 vs Oracle v2 onto `u_gen01`)
| Item | Version | Policy | Energy Retention `||UU^T d||^2 / ||d||^2` | Cosine `cos(d, UU^T d)` |
|---|---|---|---:|---:|
| `p2_test_00` | `v1` | `yaml_block` | **53.44%** | 0.7310 |
| `p2_test_00` | `v2` | `markdown_table` | **47.24%** | 0.6873 |
| `p2_test_04` | `v1` | `prefix_risk_level` | **51.40%** | 0.7169 |
| `p2_test_04` | `v2` | `prefix_rollback_plan` | **35.50%** | 0.5959 |

### 3.2 Oracle v2 Projection Injection Test (`Gate ON`, 2 items × 3 eval prompts = 6)
| Injection Variant | `p2_test_00` (`markdown_table`) Pass / NLL | `p2_test_04` (`rollback_plan`) Pass / NLL | **Overall v2 Pass Rate** | Overall `v2_NLL` |
|---|---|---|---:|---:|
| `Oracle_v2_Full` | 2/3 / 0.639 | 0/3 / 5.447 | **33.3%** (2/6) | 3.0431 |
| `Proj_Raw` | 0/3 / 3.022 | 0/3 / 9.832 | **0.0%** (0/6) | 6.4269 |
| `Proj_Rescaled` | 0/3 / 4.277 | 0/3 / 9.083 | **0.0%** (0/6) | 6.6800 |

- *Conditional 45-step ZO not triggered because `Proj_Rescaled` yielded `0.0%` v2 Pass Rate — confirming subspace coverage (not 15-step search budget) as the primary bottleneck.*

## 4. Phase 4 Go/No-Go Verdict & Top Priorities
- **判定: GO (条件付き可: Direct Instruct 運用)** — Direct Instruct (`Gate ON` Pass=38.9%, HardNeg KL `0.00220`, Misfire `0.0%`) と `memory_repo/` 基盤は Phase 4（忘却GC＋蒸留パージ）の実装・検証に投入可能な水準に達した。
- **優先課題1（CoT / 基底拡張）**: `</think>` Latch (`Latch_ReInject`) の効果は `11.1%`（vs `Latch_OFF` `11.1%`、HardNeg Step-KL `0.00000`）；未知ポリシー（例: `ROLLBACK_PLAN:`）は `u_gen01` 射影エネルギーが低いため世代基底 `u_gen02` への継続追加が必要。
- **優先課題2（Prefix 重み / 蒸留前条件）**: Prefix-Weighted Loss は `Prefix4_NLL` を `3.269->2.943`・Pass Rate を `27.8%->38.9%` へ変化させたため、Phase 4 蒸留対象スロットは検証器 Pass 済みスロットに厳格限定すること。
