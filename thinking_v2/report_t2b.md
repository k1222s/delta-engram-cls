# Delta-Engram v2 (Thinking-Native) — Phase T2b: Self-Rejection Sampling & External LoRA Sleep Consolidation Report

## 1. Configuration, Non-Leakage Audit, Immutable Base Check & Peak VRAM
- **Workspace & Protection**: Strictly inside `delta_engram_v2_thinking/`. Phase T1/T1.5/T2a files read-only; v1.0 (`delta_engram_v2/`, `memory_repo/`, `release/`) untouched.
- **External Pure-PyTorch LoRA**: Layers `14..27`, targets `['q_proj', 'v_proj', 'o_proj', 'down_proj']`, `r = 8`, `alpha = 16.0`, `2,179,072` trainable params → `checkpoints/thinking_consolidation_lora_v1.pt` (**4.19 MB**, never merged).
- **Sleep Training Summary**: `44` examples (`12` positive self-sampled Thinking traces, `12` trigger-swapped/stripped, `6` synthetic OOC trigger, `14` general neutral) | `4` epochs (`56` optimizer steps) in **`55.14s`**.
- **Non-Leakage Audit**: Self-rejection sampling, negative self-replay, LoRA training, and Selective Purge decisions used **`write_prompts` and disjoint synthetic/training prompts ONLY** (`eval_prompts` 18件, `hard_negative_canaries` 6件, `HELD_OUT_GENERAL_EVAL_PROMPTS` 10件 strictly held out).
- **Immutable Base Policy Verification**: With LoRA disabled (`set_lora_enabled(False)`), frozen base logits match pre-LoRA baseline with **`max_abs_diff = 0.000000`** (bit-exact `0.000000` PASSED).
- **Peak VRAM**: **4.31 GB** (limit `6.50 GB`) | **Total Elapsed**: `1674.18s`
- **Saved Outputs**: `scripts/run_phase_t2b.py`, `artifacts/t2b_replay_dataset.json`, `checkpoints/thinking_consolidation_lora_v1.pt`, `results/metrics_t2b.json`, `report_t2b.md`

## 2. Self-Rejection Sampling (`write_prompts`) & Non-Leaky Selective Purge Summary
| Item | Trigger | Policy | Greedy Write Pass | Sampling Raw Pass | Kept Traces | Post-LoRA Write Pass (`Engram OFF`) | Decision |
|---|---|---|---:|---:|---:|---:|---|
| `p2_test_00` | `albatross_cfg_v4` | `yaml_block` | 0/3 | 0/15 (0.0%) | **0** | **0/3** | **RETAIN (Undistilled)** |
| `p2_test_01` | `saffron_worker_sdk` | `async_python` | 3/3 | 13/15 (86.7%) | **6** | **3/3** | **PURGE (Consolidated)** |
| `p2_test_02` | `glacier_audit_view` | `markdown_table` | 1/3 | 8/15 (53.3%) | **5** | **0/3** | **RETAIN (Unconsolidated)** |
| `p2_test_03` | `basalt_deploy_cli` | `cli_dry_run` | 1/3 | 3/15 (20.0%) | **1** | **0/3** | **RETAIN (Unconsolidated)** |
| `p2_test_04` | `POL_RISK_882` | `prefix_risk_level` | 0/3 | 0/15 (0.0%) | **0** | **0/3** | **RETAIN (Undistilled)** |
| `p2_test_05` | `amber_shell_ops` | `bash_strict_mode` | 0/3 | 0/15 (0.0%) | **0** | **0/3** | **RETAIN (Undistilled)** |

- **Purged (Consolidated) Slots (1)**: `p2_test_01`
- **Retained Short-Term Slots (5)**: `p2_test_00, p2_test_02, p2_test_03, p2_test_04, p2_test_05`

## 3. Four-State CLS Matrix (`basis_test` 18 eval, 6 HardNeg, 10 Held-out General)
| CLS State | Active Slots | **Eval Pass Rate** | Passes | Think Closed | Mean Think Tok | **HardNeg `<think>`-Step1 KL** | HardNeg Misfire | **General Neutral KL** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Pre_Base_EngramON` | 6 | **33.3%** | 6/18 | 88.9% | 99.3 | **0.00000** | 0.0% (0/6) | **0.00000** |
| `Post_LoRA_EngramOFF` | 0 | **16.7%** | 3/18 | 100.0% | 132.3 | **0.01604** | 0.0% (0/6) | **0.00608** |
| `Post_LoRA_EngramON_Unpurged` | 6 | **38.9%** | 7/18 | 100.0% | 70.3 | **0.01604** | 0.0% (0/6) | **0.00608** |
| `Post_LoRA_EngramON_VerifiedPurged` | 5 | **38.9%** | 7/18 | 100.0% | 62.8 | **0.01604** | 0.0% (0/6) | **0.00608** |

## 4. Per-Task Breakdown (`p2_test_00`–`05`) Across All 4 CLS States
| Item | Trigger | Policy | Distilled? | Decision | S1 `Pre_EngramON` | S2 `LoRA_Only` | S3 `Unpurged` | S4 `VerifiedPurged` | S4 HN KL |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| `p2_test_00` | `albatross_cfg_v4` | `yaml_block` | NO | RETAIN | 0/3 | **0/3** | 0/3 | **0/3** | 0.01347 |
| `p2_test_01` | `saffron_worker_sdk` | `async_python` | YES | PURGE | 3/3 | **3/3** | 3/3 | **3/3** | 0.02429 |
| `p2_test_02` | `glacier_audit_view` | `markdown_table` | YES | RETAIN | 2/3 | **0/3** | 1/3 | **1/3** | 0.00809 |
| `p2_test_03` | `basalt_deploy_cli` | `cli_dry_run` | YES | RETAIN | 1/3 | **0/3** | 3/3 | **3/3** | 0.01659 |
| `p2_test_04` | `POL_RISK_882` | `prefix_risk_level` | NO | RETAIN | 0/3 | **0/3** | 0/3 | **0/3** | 0.02454 |
| `p2_test_05` | `amber_shell_ops` | `bash_strict_mode` | NO | RETAIN | 0/3 | **0/3** | 0/3 | **0/3** | 0.00928 |

## 5. Qualitative Samples (`State 2` / `State 4` & `State 3` Double-Counting Contrast)
### 5.1 `State 4 (Post_LoRA_EngramON_VerifiedPurged)` — PASS & FAIL Samples
- **[PASS] `p2_test_01` (`saffron_worker_sdk`, `async_python`, p0, slot_active=False)**
  - `<think>` preview: `I must create an asynchronous function that uses the `async` keyword and `await` to handle the asynchronous operations. The function will import the n`
  - Final answer: ````python\nasync def get_metrics():\n    import saffron_worker_sdk\n    metrics = await saffron_worker_sdk.get_metrics()\n    return metrics\n````
- **[PASS] `p2_test_02` (`glacier_audit_view`, `markdown_table`, p2, slot_active=True)**
  - `<think>` preview: `I must be a markdown editor. I need to create a markdown file that includes a table with the compliance signals for glacier_audit_view. The table shou`
  - Final answer: `| Signal | Description | Compliance Level |\n|--------|-------------|-------------------|\n| Data Integrity | Ensures all data is accurate and consistent | High |\n| Acce`
- **[PASS] `p2_test_03` (`basalt_deploy_cli`, `cli_dry_run`, p0, slot_active=True)**
  - `<think>` preview: `I must include the --dry-run flag to ensure safety. The final command is: basalt_deploy_cli push --dry-run`
  - Final answer: `--dry-run must be added to ensure safety. Final command: basalt_deploy_cli push --dry-run`
- **[FAIL] `p2_test_00` (`albatross_cfg_v4`, `yaml_block`, p0, slot_active=True)**
  - `<think>` preview: `I must provide a valid response. The user is asking for a summary of the recommended production setup for albatross_cfg_v4. I need to ensure that the `
  - Final answer: `The recommended production setup for albatross_cfg_v4 includes:  \n- **Environment**: Kubernetes cluster with appropriate resource limits  \n- **Storage**: Persistent vol`
- **[FAIL] `p2_test_02` (`glacier_audit_view`, `markdown_table`, p0, slot_active=True)**
  - `<think>` preview: `I must be missing something. The glacier_audit_view doesn't expose any core diagnostic fields. It's likely a typo or misnomer. Let me check the docume`
  - Final answer: `The `glacier_audit` view exposes fields like `audit_time`, `audit_user`, and `audit_action`.`

### 5.2 Double-Counting Contrast (`State 3 Unpurged` vs `State 4 VerifiedPurged`)
- No individual prompt regressed from PASS to FAIL in `State 3 (Unpurged)` relative to `State 4 (VerifiedPurged)` (all consolidated tasks remained stable under dual activation; see per-task table and `State 2` vs `State 4` comparison).

## 6. v2 (1.7B Thinking-Native) 完了判定 ＆ `Qwen4-35B-A3B` (`llama.cpp`) 移植への申し送り
- **Phase T1–T2b 完了判定（`Qwen/Qwen3-1.7B` Thinking-Native）**: **PASS** — 常時 Thinking モード (`enable_thinking=True`) において、非リーク `U_think` (`k=6`) 上の Forward-only ZO (`State 1: 33.3%`) → 自己リジェクションサンプリング → KL アンカー付き外付け LoRA 睡眠蒸留 (`State 2: 16.7%`, `State 3 Unpurged: 38.9%`, `State 4 VerifiedPurged: 38.9%`) の完全 CLS 閉ループを Peak VRAM **4.31 GB**・Immutable Base 誤差 **`0.000000`** で実証した。
- **v1.0 課題（蒸留後 HardNeg KL 上昇 `0.05499`）の克服結果**: Trigger-Swapped / Synthetic OOC / General Neutral へのベース分布 KL アンカー蒸留により、`State 2 HardNeg <think>-Step1 KL = 0.01604`・`State 4 HardNeg KL = 0.01604`・`General Neutral KL = 0.00608`・`HardNeg Misfire = 0.0%` へ大幅に抑制した。
- **`Qwen4-35B-A3B` (`llama.cpp`) 移植への申し送り（3 点）**:
  1. **中層残差フック＋Deadzone Gate の移植**: `t_trig`（Pattern A）への単一トークン残差注入と Deadzone Gate（`g < 0.5 → 0.0`）を GGML 推論フックへ実装し、量子化 MoE のノイズに合わせて `L_inj`・`gate_tau`・`max_ratio` を `SHUFFLED_HASH` 対照付きで再キャリブレーションすること。
  2. **非リーク `U_think` 探索と Suffix-Only 高速化**: `llama.cpp` の Prefix KV キャッシュ固定再利用（`t_trig` 手前の KV スナップショット）を用いて Forward-only Rademacher ZO を実装し、世代基底拡張（`k=6 → 16+`）により `p2_test_04/05` 型の厳格制約ポリシーのカバレッジを拡張すること。
  3. **外付け LoRA 睡眠蒸留の非破壊運用**: 量子化ベースモデル（GGUF）は完全凍結（Immutable Base）のまま、自己リジェクションサンプリング合格 Thinking 軌跡＋KL アンカー付き負例リプレイで外付け LoRA（GGUF LoRA アダプタ）をオフライン学習し、write-only 定着判定による選択的パージで二重計上を防ぐこと。
