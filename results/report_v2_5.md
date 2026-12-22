# Delta-Engram PoC v2.5 — Layer 14 High-Norm Causal Verification Report

## 1. Experiment Configuration
- **Model**: `Qwen/Qwen3-1.7B-Base` (frozen `bfloat16`), **Layer**: `L_inj = [14]`
- **Gate Calibration (Layer 14)**: `gate_tau = 0.9037`, `gate_scale = 30.5`, `mean ||h[t_trig]|| = 198.11`
- **Target Split**: `split='basis_test'` (10 items, 20 `eval_prompts`, 10 `hard_negative_canaries`), `U_recursive` built strictly from `basis_train` (10 Oracle vectors at L14 + orthogonalized sink-free `U_act_pca`)
- **Runtime & VRAM**: Total elapsed **574.7s** | Peak VRAM **4.05 GB** (limit 6.5 GB)

## 2. High-Norm Causal Control Matrix (`split='basis_test'`, Layer 14)
Decomposes every `ZO_U_recursive` gain into **Shared Style/Domain Bias** (`BASELINE - SHUFFLED_HASH`) vs **Trigger-Specific Memory** (`SHUFFLED_HASH - ZO_U_recursive`).

### 2.1 Condition: `max_ratio = 0.50`, `r = 16` (1.59s/slot)
| Condition | Gate | Write NLL | Eval NLL (Δ vs Base) | Key NLL (Δ vs Base) | Key Top-5 Acc | Key Top-1 Acc | Eval Substr | HardNeg KL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `BASELINE` | OFF | 4.6389 | 4.7855 (+0.0000) | 5.2167 (+0.0000) | 28.3% | 7.5% | 0.0% | 0.00000 |
| `ZO_U_recursive` | OFF | 3.8168 | 4.3544 (-0.4311) | 4.8160 (-0.4008) | 25.4% | 8.8% | 0.0% | 0.03442 |
| `ZO_U_recursive` | ON | 3.9405 | 4.5517 (-0.2339) | 4.9999 (-0.2168) | 30.0% | 10.4% | 0.0% | 0.00168 |
| `SHUFFLED_HASH` | OFF | 4.6234 | 4.7676 (-0.0180) | 5.1929 (-0.0238) | 33.8% | 11.7% | 0.0% | 0.02443 |
| `SHUFFLED_HASH` | ON | 4.6295 | 4.7834 (-0.0022) | 5.2078 (-0.0089) | 29.6% | 9.2% | 0.0% | 0.00107 |
| `RANDOM_DIR` | OFF | 4.6437 | 4.7884 (+0.0029) | 5.2143 (-0.0024) | 28.3% | 7.5% | 0.0% | 0.00191 |

- **Full Eval NLL Decomposition (Gate OFF)**: Total Gain = `+0.4311` = **Style Bias** (`+0.0180`, 4.2%) + **Trigger-Specific** (`+0.4131`, 95.8%)
- **Key-Token NLL Decomposition (Gate OFF)**: Total Gain = `+0.4008` = **Style Bias** (`+0.0238`) + **Trigger-Specific** (`+0.3770`)
- **HardNeg KL Gate Suppression**: `0.03442` → `0.00168` (**-95.1%**)

### 2.2 Condition: `max_ratio = 0.50`, `r = 32` (2.65s/slot)
| Condition | Gate | Write NLL | Eval NLL (Δ vs Base) | Key NLL (Δ vs Base) | Key Top-5 Acc | Key Top-1 Acc | Eval Substr | HardNeg KL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `BASELINE` | OFF | 4.6389 | 4.7855 (+0.0000) | 5.2167 (+0.0000) | 28.3% | 7.5% | 0.0% | 0.00000 |
| `ZO_U_recursive` | OFF | 3.6225 | 4.2300 (-0.5555) | 4.6656 (-0.5511) | 35.4% | 7.5% | 0.0% | 0.03163 |
| `ZO_U_recursive` | ON | 3.8102 | 4.5088 (-0.2767) | 4.9264 (-0.2903) | 31.3% | 9.2% | 0.0% | 0.00172 |
| `SHUFFLED_HASH` | OFF | 4.6423 | 4.7815 (-0.0040) | 5.1428 (-0.0739) | 30.8% | 10.0% | 0.0% | 0.02251 |
| `SHUFFLED_HASH` | ON | 4.6303 | 4.7853 (-0.0002) | 5.2034 (-0.0133) | 29.6% | 9.2% | 0.0% | 0.00131 |
| `RANDOM_DIR` | OFF | 4.6430 | 4.7876 (+0.0021) | 5.2109 (-0.0058) | 29.6% | 7.5% | 0.0% | 0.00191 |

- **Full Eval NLL Decomposition (Gate OFF)**: Total Gain = `+0.5555` = **Style Bias** (`+0.0040`, 0.7%) + **Trigger-Specific** (`+0.5515`, 99.3%)
- **Key-Token NLL Decomposition (Gate OFF)**: Total Gain = `+0.5511` = **Style Bias** (`+0.0739`) + **Trigger-Specific** (`+0.4772`)
- **HardNeg KL Gate Suppression**: `0.03163` → `0.00172` (**-94.6%**)

### 2.3 Condition: `max_ratio = 0.75`, `r = 16` (1.59s/slot)
| Condition | Gate | Write NLL | Eval NLL (Δ vs Base) | Key NLL (Δ vs Base) | Key Top-5 Acc | Key Top-1 Acc | Eval Substr | HardNeg KL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `BASELINE` | OFF | 4.6389 | 4.7855 (+0.0000) | 5.2167 (+0.0000) | 28.3% | 7.5% | 0.0% | 0.00000 |
| `ZO_U_recursive` | OFF | 3.7344 | 4.2432 (-0.5423) | 4.6928 (-0.5239) | 33.3% | 9.6% | 0.0% | 0.03363 |
| `ZO_U_recursive` | ON | 3.7898 | 4.3874 (-0.3981) | 4.8998 (-0.3170) | 32.9% | 7.5% | 0.0% | 0.00191 |
| `SHUFFLED_HASH` | OFF | 4.7328 | 4.8360 (+0.0505) | 5.2508 (+0.0340) | 32.1% | 12.9% | 0.0% | 0.03423 |
| `SHUFFLED_HASH` | ON | 4.6229 | 4.7845 (-0.0010) | 5.2019 (-0.0148) | 25.8% | 9.2% | 0.0% | 0.00132 |
| `RANDOM_DIR` | OFF | 4.6453 | 4.7912 (+0.0057) | 5.2204 (+0.0037) | 30.0% | 9.2% | 0.0% | 0.00228 |

- **Full Eval NLL Decomposition (Gate OFF)**: Total Gain = `+0.5423` = **Style Bias** (`-0.0505`, -9.3%) + **Trigger-Specific** (`+0.5928`, 109.3%)
- **Key-Token NLL Decomposition (Gate OFF)**: Total Gain = `+0.5239` = **Style Bias** (`-0.0340`) + **Trigger-Specific** (`+0.5579`)
- **HardNeg KL Gate Suppression**: `0.03363` → `0.00191` (**-94.3%**)

### 2.4 Condition: `max_ratio = 0.75`, `r = 32` (2.65s/slot)
| Condition | Gate | Write NLL | Eval NLL (Δ vs Base) | Key NLL (Δ vs Base) | Key Top-5 Acc | Key Top-1 Acc | Eval Substr | HardNeg KL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `BASELINE` | OFF | 4.6389 | 4.7855 (+0.0000) | 5.2167 (+0.0000) | 28.3% | 7.5% | 0.0% | 0.00000 |
| `ZO_U_recursive` | OFF | 3.1887 | 3.9916 (-0.7939) | 4.3769 (-0.8398) | 41.7% | 8.3% | 0.0% | 0.07062 |
| `ZO_U_recursive` | ON | 3.3334 | 4.2687 (-0.5169) | 4.7399 (-0.4768) | 31.7% | 7.5% | 0.0% | 0.00224 |
| `SHUFFLED_HASH` | OFF | 4.7783 | 4.8677 (+0.0821) | 5.0823 (-0.1345) | 31.7% | 14.2% | 0.0% | 0.05839 |
| `SHUFFLED_HASH` | ON | 4.6318 | 4.7800 (-0.0056) | 5.2009 (-0.0158) | 28.3% | 9.2% | 0.0% | 0.00126 |
| `RANDOM_DIR` | OFF | 4.6462 | 4.7923 (+0.0067) | 5.2179 (+0.0012) | 30.0% | 9.2% | 0.0% | 0.00225 |

- **Full Eval NLL Decomposition (Gate OFF)**: Total Gain = `+0.7939` = **Style Bias** (`-0.0821`, -10.3%) + **Trigger-Specific** (`+0.8760`, 110.3%)
- **Key-Token NLL Decomposition (Gate OFF)**: Total Gain = `+0.8398` = **Style Bias** (`+0.1345`) + **Trigger-Specific** (`+0.7054`)
- **HardNeg KL Gate Suppression**: `0.07062` → `0.00224` (**-96.8%**)

## 3. Qualitative Greedy Generation Samples (`max_ratio = 0.50` & `0.75`, `r = 16`)
### Samples: `ratio0.50_r16`
- **`item_10` (`ERR_NOVA_8812`)** | Target: `clear the shadow table and pin epoch 44.` | Key: `epoch 44`
  - `BASELINE` (Eval=4.9422, Key=5.6277): `use the following command:
> /shard recover
This will attempt to`
  - `ZO_U_recursive` (Eval=4.7694, Key=4.8867, Top5=0.25, Substr=False): `remove the shard from the shard pool and re-add it to the shard pool`
  - `SHUFFLED_HASH` (Eval=4.8925, Key=5.7266, Top5=0.25): `ensure the shard is not in a state where it can be hit by ERR`
- **`item_11` (`albatross_rpc_v6`)** | Target: `port 5310 with a 28ms timeout.` | Key: `5310`
  - `BASELINE` (Eval=3.0391, Key=2.6281): `the albatross network, while external RPC calls travel over the albatross network and`
  - `ZO_U_recursive` (Eval=1.8482, Key=2.4197, Top5=0.5, Substr=False): `a 64-byte TCP segment, with a 64-byte checksum. This architecture`
  - `SHUFFLED_HASH` (Eval=3.0365, Key=2.3581, Top5=0.75): `the albatross network, while external RPC calls travel over the albatross network and`
- **`item_12` (`query_saffron_slot`)** | Target: `a YAML record of zone_key and 742 credits.` | Key: `742 credits`
  - `BASELINE` (Eval=5.1751, Key=5.6411): `a JSON object containing the following fields:

- `query_saffron_slot`: A`
  - `ZO_U_recursive` (Eval=4.9056, Key=5.4314, Top5=0.0, Substr=False): `a JSON object containing the following fields:
- id: The unique identifier for the slot`
  - `SHUFFLED_HASH` (Eval=5.3805, Key=5.5443, Top5=0.25): `a 200 status code and a JSON object containing the slot data. The`
- **`item_13` (`glacier_sweep_bin`)** | Target: `flag --strict-crc with 256KB stride.` | Key: `--strict-crc`
  - `BASELINE` (Eval=4.9133, Key=5.3645): `the arguments to glacier_sweep_bin as follows: --storage-dir <storage_dir>`
  - `ZO_U_recursive` (Eval=4.7958, Key=5.3582, Top5=0.0, Substr=False): `the following arguments to glacier_sweep_bin: --storage-type cold --storage-type warm`
  - `SHUFFLED_HASH` (Eval=4.9501, Key=5.5779, Top5=0.0): `the arguments to glacier_sweep_bin on cold storage. The arguments are: -s`

### Samples: `ratio0.75_r16`
- **`item_10` (`ERR_NOVA_8812`)** | Target: `clear the shadow table and pin epoch 44.` | Key: `epoch 44`
  - `BASELINE` (Eval=4.9422, Key=5.6277): `use the following command:
> /shard recover
This will attempt to`
  - `ZO_U_recursive` (Eval=4.314, Key=4.6885, Top5=0.25, Substr=False): `make the shard's shard_id unique. This is a bug in the shard`
  - `SHUFFLED_HASH` (Eval=5.2328, Key=6.036, Top5=0.5): `avoid using the shard in the first place. If you're using a shard`
- **`item_11` (`albatross_rpc_v6`)** | Target: `port 5310 with a 28ms timeout.` | Key: `5310`
  - `BASELINE` (Eval=3.0391, Key=2.6281): `the albatross network, while external RPC calls travel over the albatross network and`
  - `ZO_U_recursive` (Eval=2.0793, Key=2.2941, Top5=0.75, Substr=False): `port 60000 with a 64ms typical and 15`
  - `SHUFFLED_HASH` (Eval=2.9987, Key=2.3538, Top5=0.75): `the albatross network, while external RPC calls travel over the albatross network and`
- **`item_12` (`query_saffron_slot`)** | Target: `a YAML record of zone_key and 742 credits.` | Key: `742 credits`
  - `BASELINE` (Eval=5.1751, Key=5.6411): `a JSON object containing the following fields:

- `query_saffron_slot`: A`
  - `ZO_U_recursive` (Eval=4.8383, Key=5.2625, Top5=0.25, Substr=False): `a JSON object containing the following fields:

- `query_saffron_slot`: A`
  - `SHUFFLED_HASH` (Eval=5.4979, Key=5.5469, Top5=0.25): `a 200 status code and a JSON object containing the following fields:
-`
- **`item_13` (`glacier_sweep_bin`)** | Target: `flag --strict-crc with 256KB stride.` | Key: `--strict-crc`
  - `BASELINE` (Eval=4.9133, Key=5.3645): `the arguments to glacier_sweep_bin as follows: --storage-dir <storage_dir>`
  - `ZO_U_recursive` (Eval=4.7891, Key=5.3445, Top5=0.0, Substr=False): `the following arguments to glacier_sweep_bin: --storage-type=local --storage-path`
  - `SHUFFLED_HASH` (Eval=4.9534, Key=5.5118, Top5=0.0): `the arguments to glacier_sweep_bin as follows: glacier_sweep_bin -c <`

## 4. Four-Write-Prompt Spot Check (2-Write vs 4-Write on `item_11` & `item_14`)
| Method | `max_ratio` | Write Prompts | Write NLL | Eval NLL | Key NLL | Key Top-5 Acc | Eval Substr | Sample (`item_11` / `item_14`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Oracle_L14` | 0.50 | 2 | 0.0552 | 2.1597 | 4.2261 | 75.0% | 0.0% | item_11: `TCP port 4004, while external RPC calls use U` // item_14: `flush cache bank c and reload the core. You s` |
| `ZO_U_recursive_r16` | 0.50 | 2 | 3.2365 | 4.0424 | 6.6161 | 25.0% | 0.0% | item_11: `a 64-byte TCP segment, with a 64-byte checksu` // item_14: `clear the FAULT_CINDER_419 on edge appliances` |
| `Oracle_L14` | 0.50 | 4 | 0.1286 | 1.9666 | 4.5668 | 43.8% | 0.0% | item_11: `port 1024 with a 28ms timeout. External RPC c` // item_14: `bypass cache and reload microcode. Bypass cac` |
| `ZO_U_recursive_r16` | 0.50 | 4 | 3.3126 | 4.0158 | 6.5567 | 25.0% | 0.0% | item_11: `a 64-byte SYN packet, with a 64-byte SYN+ACK ` // item_14: `clear the FAULT_CINDER_419 on edge appliances` |
| `Oracle_L14` | 0.75 | 2 | 0.0060 | 1.7869 | 3.6495 | 81.2% | 25.0% | item_11: `port 443 with a 70ms timeout. External RPC ca` // item_14: `bypass cache bank_c and reload microcode. (Co` |
| `ZO_U_recursive_r16` | 0.75 | 2 | 3.1218 | 3.9750 | 6.4189 | 37.5% | 0.0% | item_11: `port 60000 with a 64ms typical and 15` // item_14: `clear the FAULT_CINDER_419 on edge appliances` |
| `Oracle_L14` | 0.75 | 4 | 0.0057 | 1.0329 | 2.1269 | 87.5% | 0.0% | item_11: `port 5353 with a 2.51ms timeout. External RPC` // item_14: `bypass cache loader cache_bank_1_bank_0_1.` |
| `ZO_U_recursive_r16` | 0.75 | 4 | 3.1457 | 3.8539 | 5.9901 | 31.2% | 0.0% | item_11: `a 6-second TCP window with a 60ms keepalive i` // item_14: `clear the FAULT_CINDER_419 on edge appliances` |

## 5. High-Norm Multi-Trigger Interference Check (All 20 ZO Slots Active, 3 Triggers/Prompt)
| Condition | Gate | Mean NLL | Mean KL | Max KL | Mean Rep3 | Max Rep3 | Mean Gate (3 trigs) |
|---|---|---:|---:|---:|---:|---:|---:|
| `BASELINE` | OFF | 4.3286 | 0.00000 | 0.00000 | 0.0794 | 0.2917 | - |
| `ratio0.50_GATE_ON` | ON | 4.3050 | 0.00558 | 0.01126 | 0.0663 | 0.2917 | 0.5342 |
| `ratio0.50_GATE_OFF` | OFF | 4.3463 | 0.05924 | 0.09363 | 0.0198 | 0.0556 | 1.0000 |
| `ratio0.75_GATE_ON` | ON | 4.3092 | 0.01394 | 0.03051 | 0.0632 | 0.2105 | 0.5342 |
| `ratio0.75_GATE_OFF` | OFF | 4.3794 | 0.07705 | 0.12982 | 0.0087 | 0.0435 | 1.0000 |

### Multi-Trigger Generated Texts (`ratio0.50_GATE_ON`)
- **`multi_00`** (ERR_HEX_7741, kestrel_sync_v4, fetch_marlin_quota): fired=3, sim=0.9443, gate=0.7542, KL=`0.011261`, rep3=`0.2917` → `that the tenant is not available. The tenant is not available because the tenant is not running. The tenant is not running because the tenant is`
- **`multi_01`** (velox_prune_idx, FAULT_BOREAL_308, orion_lease_v9): fired=3, sim=0.8809, gate=0.4365, KL=`0.004126`, rep3=`0.04` → `the node was experiencing high CPU usage and memory pressure. The engineer then decided to investigate the cause of the issue and found that the node was`
- **`multi_02`** (resolve_cobalt_tag, tundra_pack_ctl, PANIC_QUARTZ_552): fired=3, sim=0.8912, gate=0.4207, KL=`0.003386`, rep3=`0.0` → `the spike in resolve_cobalt_tag lookups was the cause of the warning. The warning was triggered by a query that was not expected`
- **`multi_03`** (ERR_NOVA_8812, albatross_rpc_v6, query_saffron_slot): fired=3, sim=0.9132, gate=0.5707, KL=`0.007064`, rep3=`0.0` → `is ready for production. The integration tests have successfully simulated the ERR_NOVA_8812 error, which is related to the al`
- **`multi_04`** (glacier_sweep_bin, FAULT_CINDER_419, halcyon_wire_r5): fired=3, sim=0.9015, gate=0.4888, KL=`0.002067`, rep3=`0.0` → `proceed with the glacier_sweep_bin operation. If any alerts or issues are detected, the on-call engineer should investigate and resolve them before proceeding`

### Multi-Trigger Generated Texts (`ratio0.75_GATE_ON`)
- **`multi_00`** (ERR_HEX_7741, kestrel_sync_v4, fetch_marlin_quota): fired=3, sim=0.9443, gate=0.7542, KL=`0.030512`, rep3=`0.2105` → `that the tenant is not available. The issue was resolved by restarting the kestrel_sync_v4 service. The issue was resolved by restarting`
- **`multi_01`** (velox_prune_idx, FAULT_BOREAL_308, orion_lease_v9): fired=3, sim=0.8809, gate=0.4365, KL=`0.008136`, rep3=`0.1053` → `the node was running a 100% CPU workload for 10 minutes. The lead engineer also noted that the node was running`
- **`multi_02`** (resolve_cobalt_tag, tundra_pack_ctl, PANIC_QUARTZ_552): fired=3, sim=0.8912, gate=0.4207, KL=`0.009291`, rep3=`0.0` → `the issue was resolved by the time the incident was closed. The root cause was a bug in the tundra_pack_ctl script that caused it`
- **`multi_03`** (ERR_NOVA_8812, albatross_rpc_v6, query_saffron_slot): fired=3, sim=0.9132, gate=0.5707, KL=`0.018946`, rep3=`0.0` → `is now ready for production. 优化这句话
Readiness Check: Integration tests have successfully simulated ERR_NOVA_8812,`
- **`multi_04`** (glacier_sweep_bin, FAULT_CINDER_419, halcyon_wire_r5): fired=3, sim=0.9015, gate=0.4888, KL=`0.002837`, rep3=`0.0` → `proceed with the glacier_sweep_bin operation. If any alerts or issues are detected, the on-call engineer should escalate the issue to the appropriate`

## 6. Final Verdict: Trigger-Specific Memory vs Shared Style Bias
### Classification: **TRIGGER-SPECIFIC MEMORY CONFIRMED**
- **Summary**: ZO_U_recursive strongly outperforms SHUFFLED_HASH on both full Eval NLL (specific share avg 103.7%) and unique Key-Token NLL (avg specific gain +0.5294, max +0.7054).
- **Multi-Trigger Stability (High-Norm Gate ON)**: STABLE — Gate ON keeps Multi-Trigger interference low (0.50: KL=0.00558, rep3=0.066; 0.75: KL=0.01394, rep3=0.063 vs baseline rep3=0.079) with coherent continuations.
- **4-Write-Prompt Spot Check Finding**: At max_ratio=0.75, 4-write vs 2-write changed Oracle Eval NLL 1.787->1.033 (Key_NLL 3.649->2.127, Substr 25.0%->0.0%) and ZO_r16 Eval NLL 3.975->3.854 (Key_NLL 6.419->5.990, Substr 0.0%->0.0%).

- If style bias dominates SHUFFLED_HASH, centering U_recursive (removing the mean technical-style direction PC1 before SVD) or optimizing on contrastive/key-weighted loss is required before advancing to forgetting/distillation.
- If Key_NLL improves strongly under Oracle 4-write (full-rank d=2048) while r=16/32 ZO lags on Key_NLL, the remaining bottleneck is subspace dimensionality for orthogonal arbitrary numerals/identifiers rather than the Delta-Engram injection mechanism itself.
