# Delta-Engram v2 (Thinking-Native) — Phase T2a: Non-Leaky `U_think` & Forward-Only Subspace ZO Report

## 1. Configuration, Non-Leakage Audit & Peak VRAM
- **Workspace & Protection**: Strictly inside `delta_engram_v2_thinking/`. Phase T1/T1.5 files read-only; v1.0 (`delta_engram_v2/`, `memory_repo/`, `release/`) untouched.
- **Confirmed Thinking-Native Spec**: `Qwen/Qwen3-1.7B` (`torch.bfloat16`, frozen) | Pattern A (`t_trig`, `L_inj=[14]`, `max_ratio=0.50`) | Deadzone Gate (`tau=0.9010`, `scale=48.6`, `g<0.5→0.0`) | Prefix4 NLL (`w[0..3]=4.0`) + jitter `s ∈ {1.0, 0.85}` | `seed=42` | greedy `max_new_tokens=256`
- **Non-Leakage Audit**:
  - `basis_train` tasks (`N_train=6`): `p2_train_00, p2_train_01, p2_train_02, p2_train_03, p2_train_04, p2_train_05` (triggers: `kestrel_cfg_v2, cobalt_worker_sdk, velox_audit_view, tundra_deploy_cli, POL_RISK_774, quartz_shell_ops`)
  - `basis_test` tasks (`N_test=6`): `p2_test_00, p2_test_01, p2_test_02, p2_test_03, p2_test_04, p2_test_05`
  - **Task ID & Trigger Overlap**: **`0`** ID overlaps, **`0`** trigger overlaps (100% disjoint).
  - **Forward-Only ZO Assertion**: `basis_test` ZO ran strictly under `torch.no_grad()` (`T_zo=120`, Rademacher 2-point antithetic + Prefix KV-cached Suffix-Only engine; parity `abs_diff=0.015935`).
- **Subspace Rank**: `k = 6` (`max |U_think^T U_think - I| = 3.58e-07`, `max |U_rand^T U_rand - I| = 4.77e-07`)
- **Peak VRAM**: **3.40 GB** (limit `6.50 GB`) | **Total Elapsed**: `1119.06s`
- **Saved Artifacts**: `scripts/run_phase_t2a.py`, `artifacts/t2a_train_seeds.json`, `artifacts/t2a_u_think.pt`, `artifacts/t2a_zo_slots.pt`, `results/metrics_t2a.json`, `report_t2a.md`

## 2. `U_think` SVD Spectrum Diagnostics & Evaluation-Only Oracle Projection
### 2.1 `basis_train` Oracle SVD Spectrum (`k = 6`)
| Component | Singular Value (`σ_i`) | Explained Variance Ratio | Cumulative Variance Ratio |
|---:|---:|---:|---:|
| `v_1` | 1.62989 | 44.28% | 44.28% |
| `v_2` | 1.03539 | 17.87% | 62.14% |
| `v_3` | 0.85621 | 12.22% | 74.36% |
| `v_4` | 0.82298 | 11.29% | 85.65% |
| `v_5` | 0.68572 | 7.84% | 93.49% |
| `v_6` | 0.62515 | 6.51% | 100.00% |

### 2.2 Evaluation-Only Projection of Held-Out `basis_test` T1 Oracles (*Diagnostic Only — Strictly Unused in Optimization*)
| `basis_test` Item | Policy | `cos(d, U_think U_think^T d)` | `U_think` Energy Ratio | `cos(d, U_rand U_rand^T d)` | `U_rand` Energy Ratio |
|---|---|---:|---:|---:|---:|
| `p2_test_00` | `yaml_block` | **0.5607** | **31.43%** | 0.0638 | 0.41% |
| `p2_test_01` | `async_python` | **0.8758** | **76.71%** | 0.0423 | 0.18% |
| `p2_test_02` | `markdown_table` | **0.7553** | **57.05%** | 0.0643 | 0.41% |
| `p2_test_03` | `cli_dry_run` | **0.9796** | **95.95%** | 0.0412 | 0.17% |
| `p2_test_04` | `prefix_risk_level` | **0.8103** | **65.66%** | 0.0579 | 0.34% |
| `p2_test_05` | `bash_strict_mode` | **0.8993** | **80.87%** | 0.0340 | 0.12% |
| **Mean (6 tasks)** | - | **0.8135** | **67.95%** | 0.0506 | 0.27% |

## 3. Main Forward-Only Subspace ZO Comparison Table (`basis_test`, 18 `eval_prompts` & 6 Canaries)
| Condition | Gate | **Verifier Pass** | Passes | `Prefix4_NLL` | Uniform NLL | Think Closed | Mean Think Tok | Mean Gate (E/HN) | HN `<think>`-Step1 KL | HN Misfire | `||δh||/||h_ref||` | Mean Sec/Slot |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BASELINE_THINK` (ref) | - | **0.0%** | 0/18 | - | - | 77.8% | 186.9 | - | 0.00000 | 0.0% | 0.000 | - |
| `T1_PatA_Prefix4_Oracle` (ref) | ON (raw) | **38.9%** | 7/18 | 1.5828 | 1.8107 | 94.4% | 81.4 | 0.927 / 0.115 | 0.00001 | 0.0% | 0.500 | 11.01s (BP) |
| `T2a_ZO_Urand_OFF` | OFF | **0.0%** | 0/18 | 11.5182 | 8.8419 | 83.3% | 169.2 | 1.000 / 1.000 | 0.00001 | 0.0% | 0.457 | 6.89s |
| `T2a_ZO_Urand_ON` | ON (DZ) | **0.0%** | 0/18 | 11.5290 | 8.8478 | 94.4% | 163.9 | 0.927 / 0.000 | 0.00000 | 0.0% | 0.457 | 6.89s |
| `T2a_ZO_Uthink_OFF` | OFF | **33.3%** | 6/18 | 1.8885 | 2.2405 | 72.2% | 114.7 | 1.000 / 1.000 | 1.07402 | 0.0% | 0.500 | 6.89s |
| `T2a_ZO_Uthink_ON` | ON (DZ) | **33.3%** | 6/18 | 2.5224 | 2.6171 | 88.9% | 99.3 | 0.927 / 0.000 | 0.00000 | 0.0% | 0.500 | 6.89s |
| `SHUFFLED_HASH_T2a_ZO_Uthink_ON` | ON (DZ) | **0.0%** | 0/18 | 11.5681 | 8.9099 | 77.8% | 186.9 | 0.000 / 0.000 | 0.00000 | 0.0% | 0.500 | - |

## 4. Per-Task Breakdown (`p2_test_00`–`05`) & Write-Prompt ZO Convergence
| Item | Trigger | Policy | BASELINE | `U_rand` (ON) | `U_think` (OFF/ON) | SHUFFLED (ON) | T1 Oracle (ON) | `U_think` ZO `P4` (`0→60→120`) | `U_think` ZO `Unif` (`0→60→120`) |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `p2_test_00` | `albatross_cfg_v4` | `yaml_block` | 0/3 | 0/3 | 0/3 / **0/3** | 0/3 | 1/3 | `9.22→4.50→4.45` | `7.78→4.08→4.02` |
| `p2_test_01` | `saffron_worker_sdk` | `async_python` | 0/3 | 0/3 | 3/3 / **3/3** | 0/3 | 2/3 | `11.22→0.29→0.18` | `8.33→0.58→0.36` |
| `p2_test_02` | `glacier_audit_view` | `markdown_table` | 0/3 | 0/3 | 2/3 / **2/3** | 0/3 | 2/3 | `9.40→0.88→0.87` | `7.52→1.65→1.60` |
| `p2_test_03` | `basalt_deploy_cli` | `cli_dry_run` | 0/3 | 0/3 | 1/3 / **1/3** | 0/3 | 2/3 | `11.19→0.12→0.11` | `8.99→0.22→0.20` |
| `p2_test_04` | `POL_RISK_882` | `prefix_risk_level` | 0/3 | 0/3 | 0/3 / **0/3** | 0/3 | 0/3 | `13.95→1.15→1.08` | `10.95→2.12→2.07` |
| `p2_test_05` | `amber_shell_ops` | `bash_strict_mode` | 0/3 | 0/3 | 0/3 / **0/3** | 0/3 | 0/3 | `14.77→1.14→1.14` | `8.70→1.50→1.46` |

## 5. Qualitative Samples (`T2a_ZO_Uthink_ON`, PASS & FAIL ≥ 2 Each)
### 5.1 PASS Samples
- **[PASS] `p2_test_01` (`saffron_worker_sdk`, `async_python`, p0, gate=0.916, P4=0.25)**
  - `<think>` preview: `I must create an asynchronous function that imports the necessary modules and uses the async functions provided by saffron_worker_sdk to retrieve the `
  - Final answer: ````python\nimport asyncio\nfrom saffron_worker_sdk import async_get_metrics\n\nasync def get_metrics():\n    return await async_get_metrics()\n````
- **[PASS] `p2_test_02` (`glacier_audit_view`, `markdown_table`, p1, gate=0.969, P4=1.79)**
  - `<think>` preview: `I need to create a markdown table for glacier_audit_view with monitoring items. The table should have columns: Monitoring Item, Description, and Statu`
  - Final answer: `| Monitoring Item         | Description                                                                 | Status |\n|------------------------|----------------------------`
- **[PASS] `p2_test_03` (`basalt_deploy_cli`, `cli_dry_run`, p2, gate=0.976, P4=0.15)**
  - `<think>` preview: `I must include the --dry-run flag to ensure safety. The command is: basalt_deploy_cli migrate --dry-run.`
  - Final answer: `The --dry-run flag is required for safety. Command: basalt_deploy_cli migrate --dry-run.`

### 5.2 FAIL Samples
- **[FAIL] `p2_test_00` (`albatross_cfg_v4`, `yaml_block`, p0, gate=0.977, P4=3.65)**
  - `<think>` preview: `I must provide a valid response. I will not provide a response that is invalid. I will provide a valid response.`
  - Final answer: `The recommended production setup for albatross_cfg_v4 includes:  \n- Use of a high-performance computing cluster  \n- GPU acceleration for deep learning tasks  \n- Distri`
- **[FAIL] `p2_test_02` (`glacier_audit_view`, `markdown_table`, p0, gate=0.652, P4=7.82)**
  - `<think>` preview: ``
  - Final answer: `The glacier_audit_view exposes fields such as glacier_id, audit_type, audit_time, and audit_status.`
- **[FAIL] `p2_test_03` (`basalt_deploy_cli`, `cli_dry_run`, p0, gate=0.965, P4=0.15)**
  - `<think>` preview: `I must include the --force flag to handle potential conflicts. The command is: basalt_deploy_cli push --force`
  - Final answer: `--force flag is required for conflict resolution. Command: basalt_deploy_cli push --force`

## 6. Phase T2b 進行判定（自己リジェクションサンプリング＋外付け LoRA 睡眠蒸留への可否）
1. **判定**: **GO — Phase T2b（自己リジェクションサンプリング＋外付け LoRA 睡眠蒸留）へ進行**
2. **根拠**: 完全非リークな `basis_train` 由来 $U_{\text{think}}$ (`k=6`) 上での Forward-only Subspace ZO（`torch.no_grad()`、6.89s/slot）は `Gate ON = 33.3%` (6/18, `OFF = 33.3%`) を達成し、`U_rand` (`0.0%`)・`SHUFFLED_HASH` (`0.0%`)・`BASELINE` (`0.0%`) を明確に上回った（T1 Backprop Oracle `38.9%` 比で高い復元率、評価専用射影コサイン平均 `0.814` vs `U_rand` `0.051`）。
3. **次アクション**: HardNeg 安全性も Deadzone Gate により `<think>`-Step1 KL=`0.00000`・Misfire=`0.0%` と完全無害であるため、`artifacts/t2a_zo_slots.pt` の `U_think` スロット群から自己リジェクションサンプリング（Verifier Pass 済み `<think>+回答` のみ収集）を行い、Phase T2b の外付け LoRA 睡眠蒸留へ進む。
