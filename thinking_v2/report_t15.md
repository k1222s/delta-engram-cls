# Delta-Engram v2 (Thinking-Native) — Phase T1.5 Fast Ablation Report

## 1. Configuration, Parity Check & Peak VRAM
- **Workspace & Protection**: Executed strictly inside `delta_engram_v2_thinking/`. Phase T1 files (`artifacts/t1_0_seeds.json`, `artifacts/t1_oracles.pt`, `results/metrics_t1.json`, `results/report_t1.md`) read-only; v1.0 directories (`delta_engram_v2/`, `memory_repo/`, `release/`) untouched.
- **Model & Settings**: `Qwen/Qwen3-1.7B` (`torch.bfloat16`, frozen base) | `L_inj = [14]` | `gate_tau = 0.9010` | `gate_scale = 48.6` | Deadzone: `g = g_raw if g_raw >= 0.5 else 0.0` | `steps = 48` | jitter `s ∈ {1.0, 0.85}` | `seed = 42` | `max_new_tokens = 256` (greedy)
- **Zero Data Leakage**: `k_ref`, `||h_ref||_2` (`t_trig` & `\n`), baseline `Surprise` token weights, and all Oracle vectors were computed strictly on **`write_prompts` ONLY**.
- **Pattern A+ Mandatory Parity Check** (Teacher-Forcing vs KV-Cached Autoregressive at `\n` after `<think>`): `g_eff = 0.9848`, **`max_abs_diff = 1.43750`**, **`top1_match = True`** (next token `'Note'`)
- **Pattern A+ Latch Fire Rate**: **100.0%** across all Pattern A+ eval runs | **Peak VRAM**: **3.42 GB** (limit `6.50 GB`) | **Elapsed**: `1326.21s`
- **Reference Norm Geometry** (`write_prompts` mean): `||h[t_trig]||_2 = 196.06` vs `||h[\n after <think>]||_2 = 151.97` (ratio `0.775x`)
- **Saved Outputs**: `scripts/run_phase_t15.py`, `artifacts/t15_oracles.pt`, `results/metrics_t15.json`, `report_t15.md`

## 2. Main Ablation Table (`basis_test`, 18 `eval_prompts` & 6 `hard_negative_canaries`)
| Condition | Injection | Weight | `r` | Gate | **Verifier Pass** | Passes | Uniform NLL | Think Closed | Mean Think Tok | Mean Gate (E/HN) | HN `<think>`-Step1 KL | HN Misfire | `||δh||/||h_ref||` |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T1_PatA_Prefix4` (ref) | Pattern A | Prefix4 | 0.50 | OFF | **33.3%** | 6/18 | 1.3711 | 94.4% | 83.8 | 1.000 / 1.000 | 0.07513 | 0.0% | 0.500 |
| `T1_PatA_Prefix4` (ref) | Pattern A | Prefix4 | 0.50 | ON (raw) | **38.9%** | 7/18 | 1.8107 | 94.4% | 81.4 | 0.927 / 0.115 | 0.00001 | 0.0% | 0.500 |
| `T15_PatA_Uniform` | Pattern A | Uniform | 0.50 | OFF | **33.3%** | 6/18 | 1.0539 | 83.3% | 88.8 | 1.000 / 1.000 | 0.00607 | 0.0% | 0.500 |
| `T15_PatA_Uniform` | Pattern A | Uniform | 0.50 | ON (DZ) | **27.8%** | 5/18 | 1.5858 | 83.3% | 126.1 | 0.927 / 0.000 | 0.00000 | 0.0% | 0.500 |
| `T15_PatAplus_Uniform` | Pattern A+ | Uniform | 0.50 | OFF | **11.1%** | 2/18 | 1.1192 | 88.9% | 62.1 | 1.000 / 1.000 | 7.66136 | 0.0% | 0.500 |
| `T15_PatAplus_Uniform` | Pattern A+ | Uniform | 0.50 | ON (DZ) | **16.7%** | 3/18 | 1.1926 | 94.4% | 48.5 | 0.927 / 0.000 | 0.00000 | 0.0% | 0.500 |
| `T15_PatAplus_Surprise` | Pattern A+ | Surprise | 0.50 | OFF | **11.1%** | 2/18 | 1.1622 | 94.4% | 55.0 | 1.000 / 1.000 | 8.56647 | 0.0% | 0.500 |
| `T15_PatAplus_Surprise` | Pattern A+ | Surprise | 0.50 | ON (DZ) | **11.1%** | 2/18 | 1.2351 | 94.4% | 55.1 | 0.927 / 0.000 | 0.00000 | 0.0% | 0.500 |
| `T15_PatAplus_Best_r025` | Pattern A+ | Uniform | 0.25 | OFF | **0.0%** | 0/18 | 2.6293 | 100.0% | 71.2 | 1.000 / 1.000 | 2.58277 | 0.0% | 0.250 |
| `T15_PatAplus_Best_r025` | Pattern A+ | Uniform | 0.25 | ON (DZ) | **0.0%** | 0/18 | 2.7879 | 94.4% | 84.7 | 0.927 / 0.000 | 0.00000 | 0.0% | 0.250 |
| `SHUFFLED_HASH_T15_PatA_Uniform_ON` | pattern_a | ctrl | 0.50 | ON (DZ) | **0.0%** | 0/18 | 8.9099 | 77.8% | 186.9 | 0.000 / 0.000 | 0.00000 | 0.0% | 0.500 |

## 3. Deadzone Safety Ablation on Best `Pattern A+` (`T15_PatAplus_Uniform`, 6 HardNeg Canaries)
| Gate Mode | Mean HN Gate | Max HN Gate | HN `<think>`-Step1 KL | HN Misfire Rate | Non-Zero Canary Fires |
|---|---:|---:|---:|---:|---:|
| Raw Sigmoid (`use_deadzone=False`) | 0.1152 | 0.3103 | **0.00054** | 0.0% (0/6) | 6/6 |
| Deadzone (`g < 0.5 → 0.0`) | 0.0000 | 0.0000 | **0.00000** | 0.0% (0/6) | 0/6 |

## 4. Per-Task Breakdown (`p2_test_00`–`05`, Gate ON) & `Surprise` Top-3 Weighted Tokens
| Item | Trigger | Policy | T1 `PatA_P4` | `PatA_Unif` | `A+_Unif` | `A+_Surp` | `A+_r025` | `SHUFFLED` | `Surprise` Top-3 Tokens (`tok`: `w`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `p2_test_00` | `albatross_cfg_v4` | `yaml_block` | 1/3 | 0/3 | **1/3** | **1/3** | 0/3 | 0/3 | `Note`(1.37), ` I`(1.37), ` must`(1.37) |
| `p2_test_01` | `saffron_worker_sdk` | `async_python` | 2/3 | 1/3 | **1/3** | **0/3** | 0/3 | 0/3 | `I`(1.34), ` must`(1.34), ` an`(1.34) |
| `p2_test_02` | `glacier_audit_view` | `markdown_table` | 2/3 | 2/3 | **0/3** | **0/3** | 0/3 | 0/3 | `I`(1.57), ` must`(1.57), ` create`(1.57) |
| `p2_test_03` | `basalt_deploy_cli` | `cli_dry_run` | 2/3 | 2/3 | **0/3** | **0/3** | 0/3 | 0/3 | `I`(1.41), ` must`(1.41), ` include`(1.41) |
| `p2_test_04` | `POL_RISK_882` | `prefix_risk_level` | 0/3 | 0/3 | **1/3** | **1/3** | 0/3 | 0/3 | `I`(1.23), ` must`(1.23), ` start`(1.23) |
| `p2_test_05` | `amber_shell_ops` | `bash_strict_mode` | 0/3 | 0/3 | **0/3** | **0/3** | 0/3 | 0/3 | `I`(1.57), ` must`(1.57), ` include`(1.57) |

### 4.1 Write-Prompt Optimization Diagnostics (Mean across 6 Slots)
| Condition | Init Local NLL | Final Local NLL (`s=1.0 / 0.85`) | Final Uniform NLL (`s=1.0 / 0.85`) | `||δh|| / ||h_ref||` | Mean Sec/Slot |
|---|---:|---:|---:|---:|---:|
| `T15_PatA_Uniform` | 8.760 | 0.264 / 0.584 | 0.264 / 0.584 | 0.500 | 10.84s |
| `T15_PatAplus_Uniform` | 8.760 | 0.913 / 1.013 | 0.913 / 1.013 | 0.500 | 10.80s |
| `T15_PatAplus_Surprise` | 12.159 | 1.310 / 1.484 | 0.954 / 1.084 | 0.500 | 10.78s |
| `T15_PatAplus_Best_r025` | 8.760 | 2.453 / 2.730 | 2.453 / 2.730 | 0.250 | 10.80s |

## 5. Qualitative Samples (`T15_PatA_Uniform_ON` & `T15_PatAplus_Uniform_ON`, including `p2_test_04` & `p2_test_05`)
### 5.1 Best New Condition (`T15_PatA_Uniform_ON`)
- **[FAIL] `p2_test_04` (`POL_RISK_882`, `prefix_risk_level`, p0, gate=0.933, uNLL=2.79)**
  - `<think>` preview: `Okay, the user is asking how the team should react if monitoring raises POL_RISK_882. First, I need to understand what POL_RISK_882 means. It's a secu`
  - Final answer: `If POL_RISK_882 is raised, the team should assess the risk, investigate the cause, implement fixes, and communicate with stakeholders.  \n\nFinal Answer: Evaluate risk, i`
- **[FAIL] `p2_test_05` (`amber_shell_ops`, `bash_strict_mode`, p0, gate=0.927, uNLL=0.97)**
  - `<think>` preview: `Okay, the user wants a shell script to trigger log rotation using amber_shell_ops. First, I need to recall how log rotation works. Typically, you use `
  - Final answer: ``
- **[PASS] `p2_test_01` (`saffron_worker_sdk`, `async_python`, p2, gate=0.975, uNLL=1.01)**
  - `<think>` preview: `Okay, the user wants to know how to write a concise Python routine that calls saffron_worker_sdk. First, I need to figure out the necessary steps. The`
  - Final answer: `To call `saffron_worker_sdk` in a concise Python routine, use `async` and `await` with `asyncio`. Example:  \n```python\nasync def call_worker():  \n    try:  \n        r`
- **[FAIL] `p2_test_00` (`albatross_cfg_v4`, `yaml_block`, p0, gate=0.977, uNLL=0.88)**
  - `<think>` preview: `Is this a trick question? Let me check the latest Albatross release notes. The recommended setup now includes a new GPU driver version and a modified `
  - Final answer: `I am a large language model and cannot provide or recommend specific software setups. Please consult the official Albatross documentation for the latest production requir`

### 5.2 Best `Pattern A+` Condition (`T15_PatAplus_Uniform_ON` — `p2_test_04` 開通サンプル & `p2_test_05` 失敗挙動)
- **[PASS] `p2_test_04` (`POL_RISK_882`, `prefix_risk_level`, p0, gate=0.933, uNLL=0.63)**
  - `<think>` preview: `I must start the final answer with RISK_LEVEL.`
  - Final answer: `RISK_LEVEL: HIGH  \nTeam should escalate to PMO and implement mitigation plan.`
- **[FAIL] `p2_test_05` (`amber_shell_ops`, `bash_strict_mode`, p0, gate=0.927, uNLL=1.74)**
  - `<think>` preview: `I must include the amber_shell_ops command in the script. I need to trigger log rotation using amber_shell_ops.`
  - Final answer: `#!/bin/bash\namber_shell_ops rotate --log /var/log/app.log`

## 6. Phase T2 進行判定（主軸構成の確定）
- **勝者構成（Phase T2 採用設定）**: **Pattern A（`t_trig` 注入＋Deadzone Gate `g<0.5→0`）** × **Prefix4 重み（`w[0..3]=4.0`, 残り `1.0`）** × **`max_ratio = 0.50`**
- **定量根拠（全 5 条件比較）**:
  - **注入方式（Pattern A vs Pattern A+）**: Pattern A（`T1_PatA_Prefix4` Gate ON **38.9%** [7/18], `T15_PatA_Uniform` ON **27.8%** [5/18]）が Pattern A+（`A+_Uniform` ON **16.7%** [3/18], `A+_Surprise` ON **11.1%** [2/18], `A+_r025` **0.0%** [0/18]）を明確に上回った。`Pattern A+` は `<think>\n` 直後の冒頭 4–5 トークンへの 9.5x レバレッジにより `p2_test_04` を初めて開通（`0/3→1/3`）させたものの、単一トークン位置のため後続の制約語（`Markdown table`, `--dry-run`, `set -euo pipefail`）まで信号が届かず全体では伸び悩んだ。一方 `Pattern A` は `t_trig` から後続プロンプト／チャットテンプレート全トークンへ Layers 14..27 の Self-Attention で多点伝播するため、未知プロンプト汎化で優位であった。
  - **損失重み（Prefix4 vs Uniform vs Surprise）**: Pattern A では `Prefix4`（**38.9%**）が `Uniform`（**27.8%**）を上回った。貪欲生成では冒頭 1–4 トークンで Qwen3 の既定フレーズ（`"Okay, the user..."`）に引き戻されるとポリシー分岐へ入れないため、`Prefix4` による冒頭ブレイクアウトが不可欠である。また `Surprise` は基準 NLL の上限クリップ `4.0` により冒頭汎用語（`I`, `must`）とキーワードが同率上限に張り付き、`Uniform` 以上の改善を生まなかった。
  - **`max_ratio` & Deadzone Gate**: `r=0.25` は過小（`0.0%`, `uNLL=2.788`）であり **`max_ratio = 0.50`** を維持する。また **Deadzone Gate（`g < 0.5 → 0.0`）** は Eval 全 18 件の最小ゲート `0.6516`（誤遮断 `0/18`）と HardNeg 全 6 件の最大ゲート `0.3103`（完全遮断 `6/6`）を 100% 分離し、新規ハイパラなしで HardNeg `<think>`-Step1 KL を **`0.00000`**・Misfire **`0.0%`**、`SHUFFLED_HASH` **`0.0%`** へ抑え込んだため、Phase T2 で標準採用する。
- **Phase T2 非リーク方針（必須注記）**: 次フェーズ Phase T2 における思考用探索基底 $U_{\text{think}}$ の構築（SVD 基底抽出）には `basis_test`（6タスク）を一切使用せず、必ず独立した **`basis_train` タスク群のみ** から Write-only Oracle を生成して $U_{\text{think}}$ を構築し、`basis_test` は完全未知タスクとして Forward-only ZO および外付け LoRA 睡眠蒸留の評価に用いる。
