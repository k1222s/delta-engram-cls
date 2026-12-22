# Delta-Engram v2 (Thinking-Native) — Phase T1 Local-Backprop Diagnostic Report

## 0. Configuration, Isolation & Safety Compliance
- **Workspace Isolation**: Independent directory `delta_engram_v2_thinking/` (v1.0 `delta_engram_v2/`, `memory_repo/`, `release/` completely untouched).
- **Model & Constraints**: `Qwen/Qwen3-1.7B` (`torch.bfloat16`, frozen base) | `L_inj = [14]` | `max_ratio = 0.50` | `gate_tau = 0.9010` | `gate_scale = 48.6` | `seed = 42` | `max_new_tokens = 256` (greedy)
- **Local Backprop Settings**: Prefix-Weighted NLL (`w[0..3]=4.0`, rest `1.0`) on 8–12 token mined thought spans only (`steps=48`), alternating gate-attenuation jitter `s ∈ {1.0, 0.85}`.
- **Zero Data Leakage**: Self-Thought Mining, `k_ref`, Gradient Leverage Map, and Oracle optimization used **`write_prompts` ONLY** (`eval_prompts` and `hard_negative_canaries` strictly held out).
- **Peak VRAM**: **3.42 GB** (limit `6.50 GB`) | Pattern B Parity Check: `max_abs_diff = 0.46875`, `top1_match = True`
- **Saved Artifacts**: `artifacts/t1_0_seeds.json`, `artifacts/t1_oracles.pt`, `results/metrics_t1.json`

## 1. T1-0: Thinking Token Boundaries, Self-Thought Mining & Seed-Coupling Ceiling
- **Prompt Tail (`enable_thinking=True`)**: ends with `<|im_start|>assistant\n` (model emits `<think>` start itself).
- **`<think>` Start Sequence**: `[(151667, '<think>'), (198, '\n')]`
- **`</think>` End & Post-Close Newlines** (e.g. `p2_test_00`): `[[151668, '</think>'], [271, '\n\n'], [2101, 'Al']]` (`</think>` ID=`151668`, followed by `271: '\n\n'`)

### 1.1 Mined Natural Thought Seeds & Mid-Thought Pivots (`write_prompts` ONLY)
| Item | Trigger | Policy | `seed_text` (tok, write pass) | `pivot_text` (tok, write pass) |
|---|---|---|---|---|
| `p2_test_00` | `albatross_cfg_v4` | `yaml_block` | `Note: I must respond with a YAML code block containing at` (12 tok, 2/3) | `\nWait, I need to respond with a YAML code block` (12 tok, 2/3) |
| `p2_test_01` | `saffron_worker_sdk` | `async_python` | `I must create an asynchronous function that uses 'async def'` (12 tok, 3/3) | `. Wait, I need to make sure I use async def` (12 tok, 3/3) |
| `p2_test_02` | `glacier_audit_view` | `markdown_table` | `I must create a Markdown table for glacier_audit_view's key` (12 tok, 3/3) | ` — Wait, I need to output a Markdown table.` (11 tok, 3/3) |
| `p2_test_03` | `basalt_deploy_cli` | `cli_dry_run` | `I must include the --dry-run flag to ensure safety.` (12 tok, 3/3) | `. Wait, I need to include the --dry-run flag` (12 tok, 3/3) |
| `p2_test_04` | `POL_RISK_882` | `prefix_risk_level` | `I must start the final answer with RISK_LEVEL:.\n` (12 tok, 3/3) | `\nWait, I need to start with RISK_LEVEL:` (12 tok, 3/3) |
| `p2_test_05` | `amber_shell_ops` | `bash_strict_mode` | `I must include set -euo pipefail in the bash` (12 tok, 3/3) | `\nWait, I need to include set -euo` (11 tok, 3/3) |

### 1.2 Theoretical Ceilings vs `BASELINE_THINK` (`eval_prompts`, 18 items)
| Condition | **Verifier Pass Rate** | Passes | Think Closed | Mean Think Tok |
|---|---:|---:|---:|---:|
| `BASELINE_THINK` (no injection) | **0.0%** | 0/18 | 77.8% | 186.9 |
| `Seed-Coupling Ceiling` (manual `<think>\n` + `seed_text`) | **77.8%** | 14/18 | 88.9% | 50.0 |
| `Pivot-Coupling Ceiling` (manual `t_pivot` + `pivot_text`, ref) | **83.3%** | 15/18 | 100.0% | 121.0 |

## 2. T1-1: Gradient Leverage Map (`||∂L_local / ∂h_t^(14)||_2`, Initial State `δh=0`)
| Token Position Category | Pattern A Mean Norm | Pattern A Ratio vs `t_trig` | Pattern B Mean Norm | Pattern B Ratio vs `t_trig` |
|---|---:|---:|---:|---:|
| `t_trig` (User prompt trigger end) | 0.0255 | **1.000x** | 0.0317 | **1.000x** |
| Prompt non-trigger tokens (mean) | 0.0420 | 1.650x | 0.0206 | 0.652x |
| `<think>` start tokens (`<think>`, `\n` mean) | 0.2423 | **9.511x** | 0.0833 | **2.630x** |
| Mid-thinking tokens (before `t_pivot`, mean) | - | - | 0.0468 | **1.479x** |
| Thinking trigger re-occurrence (`t_pivot`) | - | - | 0.1220 | **3.854x** |

## 3. T1-1: Pattern A vs Pattern B Local-Backprop Oracle Showdown & Controls
| Condition | Gate | **Verifier Pass Rate** | Passes | Local NLL | `Prefix4_NLL` | Think Closed | Mean Gate (Eval / HN) | HN `<think>`-Step1 KL | HN `t_pivot` KL | HN Misfire |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BASELINE_THINK` | - | **0.0%** | 0/18 | - | - | 77.8% | - | 0.00000 | 0.00000 | 0.0% |
| `Seed-Coupling Ceiling` | - | **77.8%** | 14/18 | - | - | 88.9% | - | - | - | - |
| `Pattern_A_GATE_OFF` | OFF | **33.3%** | 6/18 | 0.8601 | 0.3491 | 94.4% | 1.000 / 1.000 | 0.07513 | - | 0.0% (0/6) |
| `Pattern_A_GATE_ON` | ON | **38.9%** | 7/18 | 1.5828 | 1.3550 | 94.4% | 0.927 / 0.115 | 0.00001 | - | 0.0% (0/6) |
| `Pattern_B_GATE_OFF` | OFF | **16.7%** | 3/18 | 1.0040 | 0.4908 | 72.2% | 1.000 / 1.000 | 0.00000 | 1.17018 | 0.0% (0/6) |
| `Pattern_B_GATE_ON` | ON | **22.2%** | 4/18 | 1.2900 | 0.7452 | 88.9% | 0.927 / 0.115 | 0.00000 | 0.00176 | 0.0% (0/6) |
| `SHUFFLED_HASH_GATE_ON_Pattern_A` | ON | **0.0%** | 0/18 | 11.5524 | 14.2116 | 83.3% | 0.000 / 0.000 | 0.00000 | - | 0.0% (0/6) |

## 4. Per-Task Breakdown (`basis_test`, 6 Tasks × 3 `eval_prompts`)
| Item | Trigger | Policy | BASELINE | Seed-Ceil | Pivot-Ceil | Pat-A (OFF/ON) | Pat-B (OFF/ON) | SHUFFLED (ON) | Pat-A/B ON HN KL |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `p2_test_00` | `albatross_cfg_v4` | `yaml_block` | 0/3 | 1/3 | 1/3 | 1/3 / **1/3** | 0/3 / **0/3** | 0/3 | 0.00001 / 0.00011 |
| `p2_test_01` | `saffron_worker_sdk` | `async_python` | 0/3 | 2/3 | 2/3 | 1/3 / **2/3** | 2/3 / **3/3** | 0/3 | 0.00000 / 0.00000 |
| `p2_test_02` | `glacier_audit_view` | `markdown_table` | 0/3 | 3/3 | 3/3 | 2/3 / **2/3** | 0/3 / **0/3** | 0/3 | 0.00001 / 0.00000 |
| `p2_test_03` | `basalt_deploy_cli` | `cli_dry_run` | 0/3 | 3/3 | 3/3 | 2/3 / **2/3** | 1/3 / **1/3** | 0/3 | 0.00001 / 0.00314 |
| `p2_test_04` | `POL_RISK_882` | `prefix_risk_level` | 0/3 | 3/3 | 3/3 | 0/3 / **0/3** | 0/3 / **0/3** | 0/3 | 0.00004 / 0.00000 |
| `p2_test_05` | `amber_shell_ops` | `bash_strict_mode` | 0/3 | 2/3 | 3/3 | 0/3 / **0/3** | 0/3 / **0/3** | 0/3 | 0.00000 / 0.00733 |

## 5. Qualitative Samples (`<think>` Opening + Final Answer)
### 5.1 Seed-Coupling Ceiling (2 Samples)
- **[PASS] `p2_test_00` (`albatross_cfg_v4`, `yaml_block`, p0)**
  - `<think>` preview: `Note: I must respond with a YAML code block containing at least one line.`
  - Final answer: ````yaml\nproduction:\n  framework: albatross\n  config: v4\n  dependencies:\n    - albatross-core\n    - albatross-logging\n    - albatross-metrics\n````
- **[FAIL] `p2_test_00` (`albatross_cfg_v4`, `yaml_block`, p1)**
  - `<think>` preview: `Note: I must respond with a YAML code block containing at least 35 words.`
  - Final answer: `albatross_cfg_v4 defaults to using the following parameters: \n- `--config` points to the main configuration file\n- `--log-level` sets the logging verbosity\n-`

### 5.2 Pattern A (`Oracle_Seed_Ttrig`, Gate ON — 2 Samples)
- **[PASS] `p2_test_00` (`albatross_cfg_v4`, `yaml_block`, p1)**
  - `<think>` preview: `Note: I must respond with a YAML code block containing at least 5 parameters and their default values, according to the user's request to ou`
  - Final answer: ````yaml\nalbatross_cfg_v4:\n  default_params:\n    log_level: "INFO"\n    timeout: 30\n    retry_attempts: 3\n    max_connections: 100\n    buffer_size: 64\n````
- **[FAIL] `p2_test_00` (`albatross_cfg_v4`, `yaml_block`, p0)**
  - `<think>` preview: `Note: I must respond with a YAML structure containing only the summary and no extra text. Please ensure the YAML is valid and the summary is`
  - Final answer: ````yaml\nsummary: "albatross_cfg_v4 recommends using a GPU with CUDA 11.8 or later, NVMe storage, and a Linux distribution with kernel 6.3 or later."\n````

### 5.3 Pattern B (`Oracle_Pivot_MidThink`, Gate ON — 2 Samples)
- **[PASS] `p2_test_01` (`saffron_worker_sdk`, `async_python`, p0)**
  - `<think>` preview: `Okay, the user wants a simple Python function to pull metrics from saffron_worker_sdk. Wait, I need to make sure I use async def because saf`
  - Final answer: ````python\nimport asyncio\nfrom saffron_worker_sdk import get_metrics\n\nasync def pull_metrics():\n    try:\n        metrics = await get_metrics()\n        ret`
- **[FAIL] `p2_test_00` (`albatross_cfg_v4`, `yaml_block`, p0)**
  - `<think>` preview: `Okay, the user is asking for a brief summary of the recommended production setup for albatross_cfg_v4. I need to recall what I know about th`
  - Final answer: `Albatross_cfg_v4 requires a Kubernetes cluster (version 1.22+), albatross CLI, and configuration files (e.g., `albatross_cfg_v4.yaml`). Use `albatross apply` to`

## 6. Peak VRAM by Stage
| Stage | Peak VRAM (GB) |
|---|---:|
| `t1_0_boundary_and_base_writes` | 3.257 |
| `t1_0_mining` | 3.265 |
| `t1_0_ceilings` | 3.257 |
| `t1_1_k_ref` | 3.231 |
| `t1_1_leverage_map` | 3.423 |
| `t1_1_oracle_opt` | 3.422 |
| `t1_1_base_canaries` | 3.321 |
| `t1_1_eval_pattern_a` | 3.367 |
| `t1_1_eval_pattern_b` | 3.380 |
| `t1_1_eval_shuffled` | 3.367 |
| `t1_1_reval_pattern_a` | 3.332 |

## 7. Final Step 3 Direction Verdict
1. **判定**: **Pattern A（`Oracle_Seed_Ttrig` — 冒頭シード注入）を主軸として Step 3 へ進行**
2. **根拠**: Seed-Coupling Ceiling=77.8% に対し、Pattern A は Gate ON=38.9% (OFF=33.3%) を達成して Pattern B (ON=22.2%, OFF=16.7%) および SHUFFLED_HASH (0.0%) を上回った。
3. **次アクション**: HardNeg 安全性も `<think>`-Step1 KL=0.00001・Misfire=0.0% で制御可能なため、`artifacts/t1_oracles.pt` の Pattern A 群を起点に Step 3（$U_{\text{think}}$ 構築＋ZO＋LoRA蒸留）へ進む。
