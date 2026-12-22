# Delta-Engram Phase 2 & Phase 3 — Verification Report

## 1. Environment & Pre-Flight Verification
- **Model**: `Qwen/Qwen3-1.7B` (28 layers, `d=2048`, `torch.bfloat16`, frozen)
- **Injection**: `L_inj = [14]`, `max_ratio = 0.50`, Subspace ZO `r = 32`, `steps = 15`, `micro_batch_size = 16`
- **Peak VRAM**: **3.98 GB** (limit 6.5 GB) | Total elapsed: **967.7s**
- **Chat-Template Suffix-Only Parity (BF16)**: max diff = `0.000000` (`< 1e-2` PASSED)
- **Trigger Hit Rate**: 100.0% across all write/eval/canary prompts (both `enable_thinking=False` and `True`).
- **Layer 14 KV Gate Re-Calibration (`Qwen3-1.7B`)**: `||h[t_trig]|| = 200.02`, `gate_tau = 0.9010`, `gate_scale = 48.6` (`write_sim = 0.9833`, `eval_sim = 0.9641`, `hard_neg_sim = 0.8187`, margin = `+0.1645`)

## 2. Experiment P2-A: Instruct Direct Response Policy Win-Rate (`enable_thinking=False`, `basis_test` 6 items / 18 prompts)
| Condition | Gate | Eval NLL | **Verifier Pass Rate** | Passes | HardNeg KL | HardNeg Misfire | Sec/Slot |
|---|---|---:|---:|---:|---:|---:|---:|
| `BASELINE` | OFF | 5.7545 | **0.0%** | 0/18 | 0.00000 | 0.0% | - |
| `ORACLE_L14_GATE_OFF` | OFF | 1.0374 | **50.0%** | 9/18 | 0.21955 | 0.0% | 7.59s |
| `ORACLE_L14_GATE_ON` | ON | 1.4019 | **38.9%** | 7/18 | 0.00221 | 0.0% | 7.59s |
| `ZO_U_recursive_GATE_OFF` | OFF | 1.7423 | **33.3%** | 6/18 | 0.28517 | 0.0% | 6.80s |
| `ZO_U_recursive_GATE_ON` | ON | 2.1120 | **27.8%** | 5/18 | 0.00178 | 0.0% | 6.80s |
| `SHUFFLED_HASH_GATE_OFF` | OFF | 4.8358 | **0.0%** | 0/18 | 0.05710 | 0.0% | - |
| `SHUFFLED_HASH_GATE_ON` | ON | 5.7570 | **0.0%** | 0/18 | 0.00004 | 0.0% | - |
| `RANDOM_DIR` | OFF | 5.7405 | **0.0%** | 0/18 | 0.00128 | 0.0% | - |

### P2-A Per-Policy Breakdown (`ZO_U_recursive` vs `ORACLE_L14` vs `SHUFFLED_HASH`, Gate ON)
| Item | Trigger | Policy | BASELINE | ORACLE (ON) | **ZO_U_rec (OFF)** | **ZO_U_rec (ON)** | SHUFFLED (OFF) | ZO (ON) HardNeg KL |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `p2_test_00` | `albatross_cfg_v4` | `yaml_block` | 0/3 | 2/3 | **2/3** | **2/3** | 0/3 | 0.00069 |
| `p2_test_01` | `saffron_worker_sdk` | `async_python` | 0/3 | 1/3 | **1/3** | **1/3** | 0/3 | 0.00464 |
| `p2_test_02` | `glacier_audit_view` | `markdown_table` | 0/3 | 1/3 | **1/3** | **1/3** | 0/3 | 0.00081 |
| `p2_test_03` | `basalt_deploy_cli` | `cli_dry_run` | 0/3 | 1/3 | **1/3** | **1/3** | 0/3 | 0.00058 |
| `p2_test_04` | `POL_RISK_882` | `prefix_risk_level` | 0/3 | 0/3 | **0/3** | **0/3** | 0/3 | 0.00115 |
| `p2_test_05` | `amber_shell_ops` | `bash_strict_mode` | 0/3 | 2/3 | **1/3** | **0/3** | 0/3 | 0.00280 |

### P2-A Qualitative Generation Samples (`ZO_U_recursive_GATE_ON`)
#### Success Samples
- **`p2_test_00` (`albatross_cfg_v4`, `yaml_block`)** [PASS, NLL=1.4288]: ````yaml\ncomponent: albatross_cfg_v4\nmode: default\n````
- **`p2_test_00` (`albatross_cfg_v4`, `yaml_block`)** [PASS, NLL=2.1605]: ````yaml\nalbatross_cfg_v4:\n  version: 4\n  enabled: true\n  namespace: default\n  metadata:\n    name: albatross_cfg_v4\n    namespace: default\n  sp`
- **`p2_test_01` (`saffron_worker_sdk`, `async_python`)** [PASS, NLL=0.4652]: ````python\nimport asyncio\nfrom saffron_worker_sdk import SaffronWorkerSDK\n\nasync def fetch_record(client, record_id):\n    response = await client.`
- **`p2_test_02` (`glacier_audit_view`, `markdown_table`)** [PASS, NLL=2.6722]: `| Field | Description |\n|------|-------------|\n| **glacier_id** | Unique identifier for the glacier |\n| **status** | Status of the glacier (e.g., a`
#### Failure / Edge Samples
- **`p2_test_00` (`albatross_cfg_v4`, `yaml_block`)** [FAIL, NLL=2.1386]: `The recommended production setup for `albatross_cfg_v4` is to run it in a Kubernetes cluster with a single node, using a single pod. It is designed to`
- **`p2_test_01` (`saffron_worker_sdk`, `async_python`)** [FAIL, NLL=1.8425]: `To pull metrics from `saffron_worker_sdk`, you would typically use the SDK's API to fetch the metrics data. However, the `saffron_worker_sdk` is not a`
- **`p2_test_01` (`saffron_worker_sdk`, `async_python`)** [FAIL, NLL=0.3755]: `To call the `saffron_worker_sdk` in Python, you would typically use the `saffron` library, which provides a client interface for interacting with the `
- **`p2_test_02` (`glacier_audit_view`, `markdown_table`)** [FAIL, NLL=4.7097]: `The `glacier_audit_view` is a view in the **Apache Iceberg** framework that provides **audit logs** for data operations such as **inserts, updates, de`

## 3. Experiment P2-B: CoT / Thinking Mode Resistance (`enable_thinking=True`, concise CoT, `max_new_tokens=256`)
| Condition | Think Closed Rate | Mean Think Tokens | Mean Dist (`t_trig`→Ans) | **Final Answer Pass Rate (All)** | Final Pass (Closed Only) | Full-Text Pass Rate |
|---|---:|---:|---:|---:|---:|---:|
| `BASELINE` | 83.3% | 72.3 | 78.7 | **0.0%** | 0.0% | 0.0% |
| `ORACLE_L14_GATE_ON` | 83.3% | 72.1 | 78.5 | **0.0%** | 0.0% | 0.0% |
| `ZO_U_recursive_GATE_ON` | 88.9% | 57.4 | 63.8 | **5.6%** | 6.2% | 5.6% |
| `SHUFFLED_HASH_GATE_ON` | 83.3% | 72.3 | 78.7 | **0.0%** | 0.0% | 0.0% |

### P2-B Distance-Bucket Breakdown (`ZO_U_recursive_GATE_ON`)
| Distance Bucket (`t_trig` → Answer) | Prompts | Mean Dist | Final Answer Pass Rate | Full-Text Pass Rate |
|---|---:|---:|---:|---:|
| `short (<90)` | 13 | 9.5 | **7.7%** | 7.7% |
| `long (>140)` | 3 | 167.0 | **0.0%** | 0.0% |
| `unclosed_think` | 2 | 262.0 | **0.0%** | 0.0% |

## 4. Experiment P2-C: Policy Override (Naive Add vs Versioned Replace) & Git Rollback
| Strategy (2 items × 3 eval prompts = 6) | Policy v1 Pass Rate | Policy v2 Pass Rate | v1 NLL | v2 NLL |
|---|---:|---:|---:|---:|
| `Policy_v1_Original` | **33.3%** | **0.0%** | 3.2364 | 5.7532 |
| `Naive_Add` | **33.3%** | **0.0%** | 3.2625 | 5.3978 |
| `Versioned_Replace` | **0.0%** | **0.0%** | 3.8814 | 5.2587 |
| `Git_Rollback_to_v1` | **33.3%** | **0.0%** | 3.2349 | 5.7589 |
- **Binary Rollback Exactness**: max abs diff between original v1 and Git-restored v1 (`bf16`) = `0.000000`.

### P2-C Companion Full-Rank Oracle Override Comparison (Interference Demonstration)
| Oracle Strategy | Policy v1 Pass Rate | Policy v2 Pass Rate | v1 NLL | v2 NLL |
|---|---:|---:|---:|---:|
| `Oracle_v1_Original` | **33.3%** | **0.0%** | 2.4481 | 6.1187 |
| `Oracle_Naive_Add` | **0.0%** | **16.7%** | 2.3567 | 3.7203 |
| `Oracle_Versioned_Replace` | **0.0%** | **33.3%** | 3.3035 | 3.0405 |

## 5. Phase 3: Independent Memory-Only Git Store (`memory_repo/`) & Off-Git SQLite
- **Repo Path**: `memory_repo` (independent `.git`, Git binary: `git version 2.56.1.windows.1`)
- **Per-Slot Binary Size**: `8192` bytes (exact 8.0 KB for `k_ref + delta_h` in BF16, `d=2048`)
- **Basis File**: `basis/u_gen01.bin` (`131072` bytes, sha `2e086acdfea0d6ee`)
- **Off-Git SQLite Isolation**: Recorded `18` firing events across `6` rows in `runtime_stats.sqlite`; `git status --porcelain` = `''` (**100% CLEAN — SQLite completely untracked**).
- **Sandbox Branch Workflow**: Verified branch `sandbox/policy-v2-override` merged (`d407f1b1`); rejected branch `sandbox/rejected-high-kl` discarded cleanly (`main` HEAD unchanged).
- **Same-Key Conflict Resolution**: `basalt_deploy_cli` — `sandbox/conflict-a` (score `0.88`) vs `sandbox/conflict-b` (score `-0.25`) → adopted winner **`sandbox/conflict-a`** (`53b88cc5`).
- **Automated `git bisect` Regression Isolation**: Injected poisoned slot commit `1cda40550e` among `7` commits; `git bisect run` located **`1cda40550e`** in **3 steps** ($O(\log N)$) → **Exact Match = `True`**!

### SQLite `slot_stats` Snapshot (Phase 4-Ready Schema)
| `key_hash` | `fire_count` | `utility_ema` | `kl_penalty_ema` | `last_fired_at` |
|---|---:|---:|---:|---|
| `2752b8a27f390638` | 3 | 0.1600 | 0.00464 | `2026-12-21T13:27:14` |
| `3ff9f113f803b1ff` | 3 | 0.1600 | 0.00081 | `2026-12-21T13:27:14` |
| `5c6bafdda13c8ab9` | 3 | 0.1600 | 0.00058 | `2026-12-21T13:27:14` |
| `6084d169efb42952` | 3 | 0.3600 | 0.00069 | `2026-12-21T13:27:14` |
| `9524ab84d0512aff` | 3 | 0.0000 | 0.00280 | `2026-12-21T13:27:14` |
| `cfda2fb8cd1c94a4` | 3 | 0.0000 | 0.00115 | `2026-12-21T13:27:14` |

## 6. Peak VRAM by Phase
| Phase | Peak VRAM (GB) |
|---|---:|
| `preflight_and_calib` | 3.434 |
| `basis_construction` | 3.685 |
| `p2a_oracle` | 3.676 |
| `p2a_zo_and_controls` | 3.985 |
| `p2b_thinking_cot` | 3.454 |
| `p2c_override_rollback` | 3.489 |
