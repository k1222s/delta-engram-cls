# Delta-Engram RSI (`v1.0-direct-cls` / `v2.0-thinking-cls`)

**凍結言語モデルに対する Forward-Only 潜在ポリシーステアリング・記憶専用 Git ストア・効用ベース忘却・検証付き LoRA 睡眠蒸留の CLS 2層記憶実装。**

[English README](README.md) · [設計ビジョン＆ロードマップ (docs/DESIGN_VISION.md)](docs/DESIGN_VISION.md)

---

## 概要

**Delta-Engram RSI** は、凍結したベースモデル（新皮質）の重みを直接書き換えることなく、民生 GPU（**NVIDIA RTX 4060 Ti 8GB VRAM**、実測ピーク **3.86–4.08 GB**）上で Phase 1〜4 の CLS（相補学習系）2層記憶ライフサイクルを完結実証した実験実装です（検証モデル: `Qwen/Qwen3-1.7B-Base` / `Qwen/Qwen3-1.7B`, BF16 凍結）。

Delta-Engram の役割を「任意定数の丸暗記」ではなく **「トリガー条件付きの行動・フォーマット・回避ポリシー誘導（Behavioral / Policy Steering）」** に位置づけています：
- **高速オンライン書き込み（海馬）**: Suffix-Only プレフィックス KV キャッシュ（BF16 誤差 `0.000000`）＋ Prefix-Weighted Loss を用いた **Forward-Only Batched Subspace ZO** により、ベースモデルへの逆伝播なしで Layer 14 の潜在差分 `Δh_k` を書き込みます。
- **文脈選択的読み出し（KV 分離ゲート）**: 書き込み時の正規化隠れ状態 `k_ref` とのコサイン類似度で開閉し（`delta_h` による自己ゲーティングは禁止）、文脈外トリガー（Hard Negative Canary）での KL 悪化を **99.3%–99.5%** 削減・誤爆率 **0.0%** を達成しました。
- **記憶専用 Git リポジトリ＋Git外 SQLite**: 1スロットを **8 KB** の極小 BF16 バイナリ（`k_ref + delta_h`）＋JSON メタデータに分割して独立リポジトリ `memory_repo/` で管理し、動的統計 `runtime_stats.sqlite` は Git 追跡外へ完全分離。サンドボックスブランチ運用・検証スコア衝突解決・ビット完全一致ロールバック（`0.000000`）・自動 `git bisect`（$O(\log N)$）による劣化スロット特定を実装しています。
- **オフライン睡眠蒸留＆検証付き選択パージ（新皮質）**: 外部検証器を通過したスロットのみを自己リプレイで純 PyTorch `LoRALinear`（4.19 MB）へ蒸留し、**Delta-Engram OFF** で再検証して定着済みスロットのみをパージすることで、**二重計上（過補正）による劣化**を防止します。

---

## アーキテクチャ

```text
ユーザー入力（トークン位置 t_trig に固有トリガー trigger_str を含む）
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│  完全凍結ベースモデル (Qwen/Qwen3-1.7B, BF16, requires_grad = False) │
│   Layers 0..13 ──► Layer 14 残差ストリーム h[t_trig]                 │
│                         │                                            │
│                         ▼  Key-Value 分離ゲート                      │
│   sim = cos_sim(RMSNorm(h[t_trig]), RMSNorm(k_ref))                  │
│   gate = sigmoid(gate_scale * (sim - gate_tau))                      │
│   h[t_trig] += gate * clip(delta_h, max_ratio * ||h[t_trig]||_2)     │
│                         │                                            │
│   Layers 15..27 ──► (+ 外付け LoRA アダプタ, r=8, L14..27, 非マージ) │
└─────────────────────────┬──────────────────────────────┬─────────────┘
                          │                              │
     高速 Write Path      │ (torch.no_grad)              │ オフライン睡眠蒸留
     Suffix-Only KV Cache │ Prefix-Weighted ZO (r=32/36) │ (検証器合格スロット限定)
                          ▼                              ▼
┌────────────────────────────────────────┐   ┌─────────────────────────────┐
│  memory_repo/ (独立・記憶専用 Git)     │   │  純 PyTorch LoRA アダプタ   │
│  ├─ manifest.json                      │   │  checkpoints/               │
│  ├─ basis/u_gen01.bin -> u_gen02.bin   │   │   consolidation_lora_v1.pt  │
│  ├─ slots/<h[:2]>/<hash>.bin (8 KB)    │   │   (4.19 MB・本体非マージ)   │
│  └─ slots/<h[:2]>/<hash>.json          │   │                             │
│  [Git追跡外 / .gitignore]              │   │  検証付き選択パージ:        │
│  └─ runtime_stats.sqlite               │◄──┤  Engram OFF で再検証 ──►    │
│     (fire_count, utility_ema, kl_ema)  │   │  定着済みのみパージ         │
└────────────────────────────────────────┘   └─────────────────────────────┘
        ▲
        └─ 効用ベース GC: gc_score = utility_ema - lambda_kl * kl_penalty_ema
           （希少高効用スロットを保護し高頻度ノイズを駆除；単純 LRU/LFU 禁止）
```

### Immutable Base Policy（不変ベース原則）
継続学習ループ内では、**蒸留した LoRA アダプタをベースモデルの重みへ直接マージしません**。ベースモデルを完全に不変に保ち外付けアダプタとして運用することで、反復マージによる劣化蓄積や量子化ドリフトを防ぎ、`pre-consolidation-vX` タグからの確実なロールバック性を維持します。

---

## Phase 1–4 実測結果（`results/report*.md` / `metrics*.json` 厳密一致）

検証環境: RTX 4060 Ti (8GB VRAM), `seed = 42`, `L_inj = [14]`, `max_ratio = 0.50`, `gate_tau = 0.9010`, `gate_scale = 48.6`（`Qwen/Qwen3-1.7B`）。全フェーズの Peak VRAM は **3.86–4.08 GB**（上限 6.5 GB 以内）。

### 1. Phase 1 & v2.5 — 基礎機構・因果特異性（`Qwen/Qwen3-1.7B-Base`, `basis_test` 10件）
- **Suffix-Only キャッシュ整合性**: BF16（HF 標準 KV キャッシュ順伝播比）で `L=[2], [14], [2,14]` すべて最大差 **`0.000000`**（FP32 フル順伝播比 `0.00e+00`）。
- **固有記憶 vs 共通文体バイアス**（`L=14`, `max_ratio=0.75`, `r=32`, 15 step ZO, `2.65s/slot`）:
  - `ZO_U_recursive (Gate OFF)`: `Eval_NLL` `4.7855 → 3.9916`（`-0.7939`）、固有語 `Key_NLL` `5.2167 → 4.3769`（`-0.8398`, `Key_Top5_Acc` `28.3% → 41.7%`）。
  - `SHUFFLED_HASH (Gate OFF)`: `4.8677`（`+0.0821` 悪化）。改善分の **96%–110% がトリガー固有の信号**であることを確認。
  - HardNeg KL 削減 **-94.3%〜-96.8%**、全20スロット同時有効の Multi-Trigger（3トリガー同時発火, Gate ON）も破綻なし（`KL = 0.00558 / 0.01394`）。

### 2. Phase 2 & 2.5 — Direct Instruct 行動ステアリング（`Qwen/Qwen3-1.7B`, `enable_thinking=False`, `basis_test` 6件 / 18 Eval）

| 条件 (`L=14`, `max_ratio=0.50`, `r=32`, 15 steps) | Gate | `Eval_NLL` | `Prefix4_NLL` | **Verifier Pass Rate** | 合格数 | HardNeg KL (削減率) | HardNeg 誤爆率 |
|---|---|---:|---:|---:|---:|---:|---:|
| `BASELINE` | OFF | 5.7545 | - | **0.0%** | 0/18 | 0.00000 | 0.0% |
| `ORACLE_L14`（フルランク上限） | OFF / ON | 1.0374 / 1.4019 | - | **50.0% / 38.9%** | 9/18 / 7/18 | `0.21955 → 0.00221` (-99.0%) | 0.0% |
| `ZO_U_recursive`（均一損失） | OFF / ON | 1.7423 / 2.1134 | 2.2953 / 3.2690 | **33.3% / 27.8%** | 6/18 / 5/18 | `0.28517 → 0.00151` (-99.5%) | 0.0% |
| **`ZO_U_recursive`（Prefix加重 `w[0..3]=4.0`）** | **OFF / ON** | 1.8058 / 2.1753 | **1.9532 / 2.9434** | **38.9% / 38.9%** | **7/18 / 7/18** | **`0.29487 → 0.00220` (-99.3%)** | **0.0%** |
| `SHUFFLED_HASH`（Prefix加重） | ON | 5.7598 | 10.3642 | **0.0%** | 0/18 | 0.00018 | 0.0% |
| `RANDOM_DIR`（同ノルム） | OFF | 5.7405 | - | **0.0%** | 0/18 | 0.00128 | 0.0% |

### 3. Phase 3 — 記憶専用 Git ストア（`memory_repo/`）＆ SQLite 分離
- **極小スロット形式**: `8,192 bytes`（厳密 **8.0 KB / スロット**, `k_ref + delta_h` BF16, `d=2048`）、基底 `u_gen01.bin`（`131,072 bytes`）。
- **SQLite 非追跡**: `runtime_stats.sqlite` への発火記録後も `git status --porcelain == ''`（完全クリーン）。
- **運用・自動特定**: サンドボックスマージ／破棄、検証スコア衝突解決、BF16 ビット完全復元（`max_abs_diff = 0.000000`）、および 7 コミット列から劣化スロット（`HardNeg_KL = 0.08962 > 0.03`）を **3 ステップ（$O(\log N)$）** で特定する実 `git bisect run` を実証。

### 4. Phase 4 — 世代基底更新（`u_gen02`）・効用 GC・検証付き LoRA 睡眠蒸留

#### Stage 4-A: 基底拡張（`u_gen01` `r=32` → `u_gen02` `r=36`）
- 直交性アサート: `max |U^T U - I|` FP32 `8.34e-07` / BF16 ラウンドトリップ **`0.000522 < 1e-3`**。
- **P2-C v2 上書き（`Versioned_Replace`, 2件 / 6 Eval）**: `u_gen01` **`0.0% (0/6)`**（`v2_NLL = 5.333`）→ **`u_gen02` `33.3% (2/6)`**（Gate OFF/ON とも Oracle v2 同率、`v2_NLL = 3.273`, `v1_bleed = 0.0%`）。
- **`basis_test`（18 Eval）**: `u_gen02` は Gate OFF で **`50.0% (9/18)`**（Oracle 同率）に到達、Gate ON は **`22.2% (4/18)`**（`HardNeg KL = 0.00201`, Misfire `0.0%`, `SHUFFLED_HASH = 0.0%`）。

#### Stage 4-B: Utility-Based GC vs Naive LRU / LFU（容量上限 `K = 4`, `lambda_kl = 30.0`）
| GC 手法 | Rare-Critical 生存 | Frequent-Noise 残存 | **GC後 Eval Pass Rate** | 合格数 | HardNeg KL | Misfire |
|---|---|---:|---:|---:|---:|---:|
| **Utility-Based GC** | **YES（保護）** | **0** | **22.2%** | **4/18** | 0.00163 | 0.0% |
| Naive LRU | **NO（喪失）** | 2 | 11.1% | 2/18 | 0.00103 | 0.0% |
| Naive LFU | **NO（喪失）** | 2 | 11.1% | 2/18 | 0.00103 | 0.0% |

#### Stage 4-C & 4-D: 4状態 CLS 比較マトリクス（純 PyTorch LoRA `r=8`, `4.19 MB`, 45 step / 32.7s, Peak VRAM `3.74 GB`）
| CLS 状態（`basis_test` 18 Eval, 6 HardNeg, 10 Held-out 一般文） | Active Slots | **Eval Pass Rate** | 合格数 | `Eval_NLL` | HardNeg KL | Misfire | **General Neutral KL** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. `Pre_Base_EngramON`（蒸留前） | 4 | **22.2%** | 4/18 | 3.2487 | 0.00163 | 0.0% | 0.00000 |
| 2. `Post_LoRA_EngramOFF`（新皮質 LoRA 単体） | 0 | **50.0%** | **9/18** | 1.8734 | 0.05499 | 0.0% | **0.02680** |
| 3. `Post_LoRA_EngramON_Unpurged`（**二重計上**） | 4 | **38.9%** (-11.1pt) | 7/18 | 1.8317 | 0.05588 | 0.0% | 0.02680 |
| 4. **`Post_LoRA_EngramON_VerifiedPurged`（CLS完成）** | **1** | **50.0%** | **9/18** | **1.7901** | 0.05534 | **0.0%** | **0.02680** |

- 蒸留対象 3タスク（`saffron_worker_sdk`, `glacier_audit_view`, `amber_shell_ops`）はすべて `LoRA単体` で **3/3（100%）** 定着し選択パージされ、未蒸留 1タスク（`basalt_deploy_cli`）のみ海馬に残存。
- パージせずに海馬を残した `Unpurged` では二重計上により `saffron_worker_sdk` が `3/3 → 1/3` へ劣化（全体 `50.0% → 38.9%`）したが、検証パージにより **`50.0% (9/18)`・最良 `Eval_NLL = 1.7901`** へ回復し、`pre-consolidation-v1` からのバイナリ復元誤差も **`0.000000`** でした。

---

## `v2.0-thinking-cls` — 常時 Thinking 対応 CLS（`Qwen/Qwen3-1.7B`, `enable_thinking=True`）

v1.0 の Direct Instruct 完成版を一切改変せず、独立ライン **`thinking_v2/`** にて常時 Thinking モード向けの **Thought-Seed 注入**（`<think>` 冒頭 8–12 トークンを誘導し、凍結モデル自身の思考チェーンで最終回答まで運ばせる方式）による Phase T1・T1.5・T2a・T2b の CLS 閉ループを完結実証しました。以下は `thinking_v2/report_t*.md` および `thinking_v2/results/metrics_t*.json` と完全一致します（`seed = 42`, greedy, `max_new_tokens = 256`）。

### 確定仕様
- **モデル・原則**: `Qwen/Qwen3-1.7B`（`torch.bfloat16` 完全凍結、Immutable Base Policy：LoRA 無効化時の凍結ベース誤差 **`max_abs_diff = 0.000000`**）。
- **注入・ゲート**: **Pattern A**（入力プロンプト `t_trig`, `L_inj = [14]`, `max_ratio = 0.50`）＋ **KV 分離 Deadzone Gate**（`gate_tau = 0.9010`, `gate_scale = 48.6`, `g = g_raw if g_raw >= 0.5 else 0.0`、新規ハイパラなし）。
- **局所目的関数**: モデル自身から採取した 8–12 トークン `seed_text` に対する **Prefix4-Weighted Local NLL**（`w[0..3]=4.0`, 残り `1.0`）＋ **ゲート減衰ジッタ `s ∈ {1.0, 0.85}`**（v1.0 の Gate ON 減衰ギャップを解消）。

### 1. Phase T1 & T1.5 — 局所逆伝播診断 ＆ アブレーション（`basis_test` 18 Eval / 6 HardNeg Canary）
- **理論上限 vs ベースライン**:
  - `BASELINE_THINK`（注入なし）: **`0.0%` (0/18)**（Closed `77.8%`, 平均思考長 `186.9` tok）
  - `Seed-Coupling Ceiling`（`<think>\n` 直後に `seed_text` 手動プリフィル）: **`77.8%` (14/18)**（平均思考長 `50.0` tok）
  - `Pivot-Coupling Ceiling`（`t_pivot` 直後に `pivot_text` 手動プリフィル、参考）: **`83.3%` (15/18)**（Closed `100.0%`）
- **注入位置 ＆ 損失重みアブレーション**:
  - **`Pattern A`（`t_trig`, Prefix4, `r=0.50`, Gate ON）**: **`38.9%` (7/18)**（OFF `33.3%`）が、**`Pattern B`（思考中ピボット, ON）** **`22.2%` (4/18)** および **`Pattern A+`（`<think>\n` 単発ラッチ, Uniform, ON）** **`16.7%` (3/18)**（`Surprise` `11.1%`, `r=0.25` `0.0%`、`Pattern A Uniform` `27.8%` ON / `33.3%` OFF）を上回った。
  - 初期勾配ノルム急所マップでは `<think>` 開始トークン（`[151667, 198]`）が `t_trig` 比 **`9.511x`** の局所レバレッジを示した（`Pattern A+` は `p2_test_04` を `0/3 → 1/3` へ初開通）が、全体汎化では後続プロンプト／テンプレート全体へ Layers 14..27 の Self-Attention で多点 KV 伝播できる `Pattern A` が優位であった。
- **Deadzone Gate 安全性（`g < 0.5 → 0.0`）**: Eval 全 18 件の最小生ゲート（`0.6516`、誤遮断 `0/18`）と HardNeg 全 6 件の最大生ゲート（`0.3103`、完全遮断 `6/6`）を完全分離し、**HardNeg `<think>`-Step1 KL = `0.00000`**・**誤爆率 `0.0%`**・**`SHUFFLED_HASH = 0.0%`** を達成。

### 2. Phase T2a — 完全非リーク `U_think` 構築 ＆ Forward-Only Subspace ZO（`basis_test` 18 Eval）
- **非リーク設計**: `basis_test` と ID・トリガー重複 **0 件**の独立 `basis_train`（6タスク）のみから `U_think`（`k = 6`）を SVD 構築。評価専用の非学習射影診断では、`basis_test` の T1 Oracle に対し平均コサイン **`0.8135`**（再構成エネルギー **`67.95%`**）を達成（対照 `U_rand`: `0.0506` / `0.27%`）。
- **Forward-Only Rademacher Subspace ZO**（`torch.no_grad()`, `T_zo = 120`, Prefix KV キャッシュ再利用, **`6.89s/slot`**, Peak VRAM **`3.40 GB`**）:
  - **`T2a_ZO_Uthink`**: Gate OFF **`33.3%`** / Gate ON **`33.3%` (6/18)**（`p2_test_01`: `3/3`, `p2_test_02`: `2/3`, `p2_test_03`: `1/3`）、**HardNeg `<think>`-Step1 KL = `0.00000`**・**誤爆率 `0.0%`**。
  - **`T2a_ZO_Urand`（OFF/ON）**: **`0.0%` (0/18)** ｜ **`SHUFFLED_HASH`（ON）**: **`0.0%` (0/18)**。

### 3. Phase T2b — 自己リジェクションサンプリング ＆ 外付け LoRA 睡眠蒸留（4 状態 CLS マトリクス）
- **非リーク睡眠パイプライン**: `T2a_ZO_Uthink` の `write_prompts` 上で決定論的 Verifier 合格フル Thinking 軌跡 12 件（`p2_test_01`: 6, `p2_test_02`: 5, `p2_test_03`: 1; `p2_test_00/04/05`: 0 未蒸留）を採取し、強化 Negative Self-Replay 32 件（Trigger-Swapped/Stripped, 合成 OOC Trigger, 学習用一般文）へのベース分布 KL アンカーと混合学習。
- **外付け純 PyTorch `LoRALinear`**: Layers `14..27`, `r = 8`, `alpha = 16.0`, **`4.19 MB`**（学習 `55.14s`, Peak VRAM **`4.31 GB`**）、Immutable Base 誤差 **`max_abs_diff = 0.000000`**。

| CLS 状態（`basis_test` 18 Eval, 6 HardNeg, 10 Held-out 一般文） | Active Slots | **Eval Pass Rate** | 合格数 | Think Closed | 平均思考長 | **HardNeg `<think>`-Step1 KL** | HardNeg 誤爆率 | **General Neutral KL** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. `Pre_Base_EngramON`（`T2a_ZO_Uthink`） | 6 | **33.3%** | 6/18 | 88.9% | 99.3 | **0.00000** | 0.0% | **0.00000** |
| 2. `Post_LoRA_EngramOFF`（新皮質 LoRA 単体） | 0 | **16.7%** | 3/18 | 100.0% | 132.3 | **0.01604** | 0.0% | **0.00608** |
| 3. `Post_LoRA_EngramON_Unpurged` | 6 | **38.9%** | 7/18 | 100.0% | 70.3 | **0.01604** | 0.0% | **0.00608** |
| 4. **`Post_LoRA_EngramON_VerifiedPurged`** | **5** | **38.9%** | **7/18** | **100.0%** | **62.8** | **0.01604** | **0.0%** | **0.00608** |

- **v1.0 課題（蒸留後 KL 上昇）の克服**: KL アンカー付き負例リプレイにより、蒸留後 **HardNeg `<think>`-Step1 KL = `0.01604`**（v1.0 `0.05534` 比 **`-71.0%`**）・**General Neutral KL = `0.00608`**（v1.0 `0.02680` 比 **`-77.3%`**）・**誤爆率 `0.0%`** へ大幅抑制。
- **海馬×新皮質の相補動作**: `p2_test_01` は `write_prompts` 3/3 定着により選択パージされスロットなし（`State 2` / `State 4`）で `3/3` を維持、未定着で残留した `p2_test_03` は LoRA×残留スロットの相乗で `1/3 → 3/3` へ向上し、全体 **`38.9%` (7/18、フルランク Backprop Oracle 同等)**・**Think Closed `100.0%`** を達成。

### 誠実な限界（`v2.0-thinking-cls`）
1. **強い KL アンカー下での LoRA 単体定着数**: 強い KL 正則化負例リプレイ下では、採取 3 タスクのうち LoRA 単体で完全定着したのは 1 タスク（`p2_test_01`、`State 2: 16.7%`）にとどまった一方、`p2_test_03` では海馬×新皮質の相乗効果（`State 4` で `1/3 → 3/3`）が観測された。
2. **Thinking モードにおける二重計上挙動**: v1.0 Direct Instruct と異なり、Thinking モードでは `State 3 (Unpurged)` での Pass Rate 劣化は顕在化しなかった（`State 3` / `State 4` とも `38.9%`）。ただし選択パージによりアクティブスロット削減（`6 → 5`）と思考長短縮（`70.3 → 62.8` tok）が確認された。
3. **`k=6` 基底カバレッジと 1.7B 容量**: `p2_test_00/04/05` は `basis_train` 由来 `k=6` 基底および 1.7B モデル容量の制約を受け `0/3` に留まっており、次フェーズでの基底拡張（`k=16+`）が課題。

---

## 限界とネガティブ結果（Honest Limitations）

1. **任意定数・固有名詞の丸暗記には不向き**: 単一トークン残差注入は構造テンプレートや行動ポリシーの誘導には強い一方、任意の4桁数値や固有識別子の厳密記憶には `r=16–32` の低ランク容量が不足します（Phase 1 / v2.5）。事実データの厳密保持はテキスト記憶／RAG に任せ、Delta-Engram は行動ステアリング専任とする分業が前提です。
2. **Thinking / CoT モードでの減衰と `</think>` Sticky Latch の無効性**: `enable_thinking=True` で 60–80 トークンの思考チェーンを挟むと最終回答の Pass Rate が大きく減衰しました（`27.8% → 5.6% / 11.1%`）。また `t_trig` 位置で最適化した `delta_h` を `</think>` トークン（`151668`）へそのまま再注入／遅延注入する Sticky Latch は**効果ゼロ**（`Latch_Deferred = 0.0%`, `Latch_ReInject = 11.1%` == `Latch_OFF = 11.1%`）でした。
3. **`u_gen02` での Gate OFF (`50.0%`) vs Gate ON (`22.2%`) 減衰ギャップ**: `u_gen02` は Gate OFF で Oracle 同率の `50.0%`、P2-C v2 上書きで `33.3%` を達成した一方、`basis_test` の Gate ON では `22.2%` まで低下しました（`Prefix4_NLL` は改善）。基底拡張時はゲート込みでの ZO 探索（`use_gate=True`）やゲート余裕度の再調整が課題です。
4. **LoRA 蒸留後の `HardNeg_KL` 増加**: 睡眠蒸留により `HardNeg_KL` が `0.00163 → 0.05499` へ上昇しました（ポリシー誤爆は `0.0%`、`General_Neutral_KL = 0.02680` で実害はなし）。明示的な `k_ref` ゲートに比べ LoRA 重みはトリガー周辺へやや広く汎化するため、ネガティブ自己リプレイの強化や KL 正則化が今後の改善点です。

---

## ロードマップ（次期 — 量子化 MoE 移植）

1. **完了 (`v2.0-thinking-cls`)**: 常時 Thinking 対応 CLS を独立ディレクトリ `thinking_v2/` にて完結実証（Phase T1–T2b：Thought-Seed 注入・Deadzone Gate・非リーク `U_think` Forward-Only ZO・KL アンカー付き外付け LoRA 睡眠蒸留）。
2. **Phase 5（`Qwen4-35B-A3B` / `llama.cpp` 移植）**: 量子化 MoE ホスト（CPU オフロード＋RAM 常駐 Delta-Engram）へ移植し、`llama.cpp` でのプレフィックス KV 再利用・`U_think` 基底拡張（`k=6 → 16+`）・量子化ノイズ下での `SHUFFLED_HASH` 対照再キャリブレーションを実施予定。

---

## クイックスタート＆再現手順

```bash
# 1. 環境構築
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 2. 公開前監査 ＆ CPU 軽量ユニットテスト（GPU・モデル不要）
python scripts/audit_release.py --run-tests
python test_phase4_units.py
python tests/test_cpu_release.py

# 3. GPU 実験の再現（RTX 4060 Ti 8GB / Peak VRAM <= 4.08 GB）
python test_parity.py
python run_experiments.py
python run_experiments_v2_5.py
python run_phase2_3.py --phase2-only
python run_phase3.py
python run_phase2_5.py
python phase4_git_ops.py init
python run_phase4.py --stage 4a && python phase4_git_ops.py commit_4a
python run_phase4.py --stage 4b && python phase4_git_ops.py commit_4b
python run_phase4.py --stage 4c_4d && python phase4_git_ops.py commit_4d

# 4. v2.0 Thinking-Native CLS の再現（Phase T1 -> T1.5 -> T2a -> T2b / Peak VRAM <= 4.31 GB）
python thinking_v2/run_t1_0.py
python thinking_v2/run_t1_1.py
python thinking_v2/scripts/run_phase_t15.py
python thinking_v2/scripts/run_phase_t2a.py
python thinking_v2/scripts/run_phase_t2b.py
```

### リポジトリ構成（`thinking_v2/` 追加分）
- `thinking_v2/`: Thinking-Native CLS（`v2.0-thinking-cls`）の独立一式（`thinking_utils.py`, `suffix_cache.py`, `run_t1_0.py`, `run_t1_1.py`, `scripts/run_phase_t15.py`, `scripts/run_phase_t2a.py`, `scripts/run_phase_t2b.py`）、実験レポート（`report_t1.md`, `report_t15.md`, `report_t2a.md`, `report_t2b.md`）、生メトリクス（`results/metrics_t*.json`）、テキスト成果物（`artifacts/t1_0_seeds.json`, `artifacts/t2a_train_seeds.json`, `artifacts/t2b_replay_dataset.json`）。
- ※ 公開衛生ルール（`.gitignore` / `scripts/audit_release.py` の 2 MB 上限・バイナリ除外方針）に従い、`.pt` テンソルおよび `checkpoints/thinking_consolidation_lora_v1.pt`（4.19 MB）は Git 追跡から除外しています（上記スクリプトで決定論的に再現可能）。

## ライセンス
MIT License（[LICENSE](LICENSE) を参照）。
