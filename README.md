# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark (Wave 42B ST3 Champion + Blackfrost v2 · `100.0` SparkIndex · `12/12` RigMark ×6 · `365+` C8 · `60/60` AIME)

> **Verified Production Release (`v1.2.0` · `Wave 42B ST3 Champion + Blackfrost v2 + Vision`, CUDA `13.5.79`, GPU strictly locked at `2,200 MHz` / CPU `1,800 MHz`, `0/0/0/0` XID):**
> - 🏆 **Full 6/6 Native Capabilities (including Vision & 1M Context):** Native `vision_encoder.py` sidecar (`launch/vision-enc.sh`, `--vision-addr 127.0.0.1:18950`, `--idle-unload-s 30`, `0 MB` VRAM at idle, `0.00%` text overhead) enabled by default alongside `text`, `chat`, `tools`, `reasoning` (`off/none` + `low/high/max/1..100`), and `1,048,576` context!
> - 🏆 **SparkModelBench Protocol 5 (`suite 682a9f7`, SparkIndex 2.3 = `100.0 / 100` [`99.9604`]):** **ALL 6 PILLARS AT FULL SCORE** — **`25.0/25.0` Quality (`12/12` RigMark)** · **`20.0/20.0` Fidelity+Needles (`24/24`)** · **`20.0/20.0` Staggered C4 (`9.02–9.24 s`)** · **`15.0/15.0` Prefill (`22.9K`)** · **`12.0/12.0` Decode (`166–171` Code / `121–131` Prose / `265–278` Struct)** · **`8.0/8.0` Concurrency (`355.8–367.4` C8!)**
> - 🏆 **6 / 6 Consecutive Independent SMB P5 Passes:** **`72 / 72` RigMark Quality (100.0%)** (`statement-redact` PASS 6/6 after `dsfront` `TC_START_BARE` fix) · **`144 / 144` 2-Hop Needles (100.0%)** · **`0` loops**, **`0` raw DSML leaks**, **`0` HTTP 500s**
> - 🏆 **3 / 3 Full Production Quality Waves (live `:18888`):** **`15 / 15` Session Correctness** · **`74 / 75` qeval ×3** (`math 42/42`, `404.9 tok/s`) · **`163 / 164` median HumanEval** (`488/492 = 99.2%`) · **`90 / 90` AIME 2025 (100.0%, up to `427.5 tok/s`)** · **`89 / 90` AIME 2026 (median `30/30`)**
> - 🏆 **Cold Concurrency (`cached=0`, `2,200 MHz`):** **`C=4 232.0–238.1 tok/s`** · **`C=8 355.8–367.4 tok/s`** (`+21..32 tok/s` faster than previous C8 leaderboard anchor!) · **Staggered C4 `9.02–9.24 s`**
> - 🏆 **Cold Prefill:** **`8K 18,353`** · **`32K 22,304`** · **`64K 22,941`** · **`128K 22,925`** · **`256K 22,510`** · Warm replay **`10–23 ms`** (up to `15.5M tok/s`)
> - ⚡ **`7.9–9.0 W` GPU / `1%` CPU per node at idle** (3-tier idle backoff, `0.00%` active latency impact)

This is a **complete, self-contained, reproducible release** for serving `DeepSeek-V4.1-Flash-1214` (552B MoE + 96 GiB NVMe Engram, `1M` context, `64` slots) on a switched **4× NVIDIA DGX Spark (GB10 `sm_121a`)** TP4 cluster over dual-rail 400G RoCEv2. It includes:
- Full C++/CUDA `sm_121a` engine (`engine/`, `0 STACK / 0 SPILLS`) with **Wave 42B 0-ULP 1-phase `FUSED_AR_MHC` Attn→FFN up to `R=48` (`W42_FUSED_ATTN_MAXR=48`)**, **batch `last_hidden` exact-hit replay preservation (`W42_BATCH_LH_REPLAY=1` + `BATCH_EXISTING_COLD=2`)**, 0-ULP `BATCH_ADAPT_BLK=1` + `DRAFT1=4` + `ENGRAM_DRAFT_PF=1`, **Wave 41 Exact Complete Top-k/Top-p + MV2 (`w41_exact_trunc.cuh`, `EXACT_TRUNC=1`)**, `TreeHostOut.seq` C=32 fix, `PDL samp_ctr RaceLock`, `WIDE_CERT`, `MOE_TETRIS`, `LMHEAD_G16`, plus `dsw_convert` & `engram_pack`
- Full Rust OpenAI/Anthropic frontend (`frontend/`, `dsfront`, **98/98 `cargo test` PASS**) with `/v1/completions` echo/logprobs, `/tokenize`, `/detokenize`, **Wave 42B `TC_START_BARE`/`TC_START_NL` fix** for authenticated `<｜DSML｜ calls>` after `</think>` / `thinking_reserve` pivots, **Zero Raw DSML Leakage**, **LoopGuard V3**, `--thinking-reserve-tools-min 4096`, and native **Vision sidecar (`tools/vision/vision_encoder.py` + `launch/vision-enc.sh`, `--idle-unload-s 30`, `0%` text overhead)**
- Bundled 5.5 KB CF-MLP gate (`data/cfmlp_cml.bin`), one-command `./scripts/build.sh`, clean `./launch/start.sh` with all verified Wave 42B flags, 1 GB Blackfrost v2 HTTP Range `CRC32C` weight patcher (`scripts/blackfrost_v2/`), 46-second 5-pillar screening harness (`scripts/microtest_5pillar.py`), complete Protocol 5 benchmark receipts (`results/`), and our full **42-wave optimization & negative-results chronology ([`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md))**.

> **Upstream Lineage & Licensing:** Built on the MIT-licensed C++/CUDA `dsgb10` / Pico v2 engine and `dsfront` frontend created by **Andy Shu (`@blaesus`)** and **Patrick Moorhead (`@Picom-code`)**, with MIT-licensed optimizations adapted from **knapcio** (`ds41-fast`) and **MiaAI-Lab**, and 0-ULP `FUSED_AR_MHC` / `WIDE_CERT` kernels ported from **Bonelli Systems** (`MITNC-1.0` — full license & Section 2 flow-down preserved in [`THIRD_PARTY_LICENSES/MITNC-1.0-Bonelli.txt`](THIRD_PARTY_LICENSES/MITNC-1.0-Bonelli.txt)), running on **Blackfrost Research** Curvature-Weighted DWM v2 weights over the **DeepSeek-AI** base model. See [`CREDITS.md`](CREDITS.md) and [`LICENSE`](LICENSE).

---

## Transparency & Exact Configuration Disclosure

| Parameter | Value |
|---|---|
| **Hardware** | 4× NVIDIA DGX Spark (`GB10 sm_121a`, 128 GB unified memory per node, 512 GB total) |
| **Interconnect** | Switched dual-rail 200G+200G (400G) RoCEv2 (`DSGB10_RING_DIRECT=2`, `DSGB10_RING_RSBAL=1`, `--ring-cap 4194304`) |
| **Clock Policy** | **Strictly capped at `GPU 2,200 MHz` / `CPU 1,800 MHz`** (no overclocking, no uncapped 3,003 MHz runs) |
| **CUDA / Engine** | CUDA `13.5.79`, full C++/CUDA `sm_121a` engine in [`engine/`](engine/) (`0 STACK / 0 SPILLS`, `W42_FUSED_ATTN_MAXR=48`, `W42_BATCH_LH_REPLAY=1`, `BATCH_ADAPT_BLK=1`, `DRAFT1=4`, `ENGRAM_DRAFT_PF=1`, `EXACT_TRUNC=1`, `FUSED_AR_MHC_MAXR=16`, `WIDE_CERT=1`, `MOE_TETRIS=1`) |
| **Frontend** | Rust `dsfront` in [`frontend/`](frontend/) (**98/98 `cargo test` PASS**, CPU-pinned `0-4,10-14,17-19`, `TC_START_BARE`/`TC_START_NL` authenticated DSML fix, Zero Raw DSML Leakage, LoopGuard V3, `--thinking-reserve-min 2048 --thinking-reserve-tools-min 4096`) |
| **Weights on Disk** | [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8@492de51351`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) (v2 Curvature-Weighted DWM: 48 `attn.wo_b` weight/scale tensors modified, 96,037/96,085 tensors bit-exact original [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)) |
| **Runtime Precision** | **SmartThink ST3 + Gentle Wide Think-OEA** (`THINK_EXACT=3`, `THINK_MINK=4`, `THINK_ROW0_EXACT=1`, `THINK_EXACT_LAYERS=0-2,37-39`, `THINK_SING_TAU=0.18`, `THINK_RENORM=1.0`, `THINK_OEA=3,24` [keeps top-3 own experts on `R>16` inside `<think>`, `R<=16` untouched, `DSML_EXACT=1` 6/6 exact]); **Exact Top-k/Top-p (`EXACT_TRUNC=1`)**; runtime MXFP4 decode (`DEC_FP4=15`, `DEC_FP4_SKIP=2`, `WIDE_FP4=31`, `FP4_MSE=2`); MoE `OEA=2,24,9` + `MOE_PRUNE=0.18,4,1.0,1,0`; one-session `RELAX=2.0/RELAX_P=0.005/RELAX_THRESH=0.05` outside `<think>` (lossless `MAXIMAL_VERIFY=2` for unseeded `T>0`); prefill `PF_DENSE_FP4=13` (all 20 layers `wo_a` in FP8) + `PF_REPLAY_FP4=0`; **checkpoint-native persistent KV** (block-32 UE8M0-scaled FP8 E4M3 sliding window `win.kv`/`win.sc` + packed MXFP4 E2M1 compressed KV `ckv.kv`/`ckv.sc` + MXFP4 indexer keys) |
| **Serving Capacity** | `MAX_CTX = 1,048,576` (1M), `SLOTS = 64`, `BIG_SLOTS = 12`, `--engram-cache-mib 4096`, **Vision (`tools/vision/vision_encoder.py`, `--vision-addr 127.0.0.1:18950`, `--idle-unload-s 30`, `0 MB` idle VRAM)** |

---

## Verified Benchmark Results (All Suites on One Single Live Wave 42B Build)

Every number below was measured on the **exact build & configuration in [`launch/start.sh`](launch/start.sh)** (`97-WAVE42B-ST3-CHAMPION-V2`, `GPU 2,200 MHz / CPU 1,800 MHz`), validated across **3 full end-to-end production waves** and **6 consecutive independent Protocol 5 passes**. Full official SparkModelBench Protocol 5 receipt card: [`results/sparkmodelbench/CARD.md`](results/sparkmodelbench/CARD.md).

### 1. Full Quality Qualification (3 Full Production Waves + 6 Consecutive SMB P5 Passes)

| Benchmark Suite | Scope & Protocol | Result (3-Wave Prod / 6-Pass) | Stock 4× B300 FP8 Reference |
|---|---|---:|---:|
| **Session Correctness** | Multi-turn, concurrent fork, history replace, cancel, `<128` vs `>=128` | 🏆 **`15 / 15` (100.0%)** (`5/5` × 3 waves) | — |
| **`quality_check`** | 5-item smoke & format check | 🏆 **`15 / 15` (100.0%)** (`5/5` × 3 waves) | — |
| **RigMark Quality (SMB P5)** | 12 agentic coding, tool-use & document tasks (`--effort low`) | 🏆 **`108 / 108` (100.0%, 9/9 consecutive `12/12`)** · **`0` loops**, **`0` raw DSML leaks** | — |
| **HumanEval 164** | Full 164 real Python pass@1 (`C=32, T=1.0, top_p=0.95, effort=50`) | 🏆 **`163 / 164` median** (`163/163/162` prod; `344–376 tok/s`) | `162 / 164` (98.78%) |
| **AIME 2024** | Full 30 olympiad problems (`T=1.0, top_p=0.95, effort=50, 64K`) | 🏆 **`30 / 30` (100.0%)** (`355.2 tok/s`, `0` err — completes **90/90 AIME 24/25/26**) | `30 / 30` (100.0%) |
| **AIME 2025** | Full 30 olympiad problems (`T=1.0, top_p=0.95, effort=50, 64K`) | 🏆 **`90 / 90` (100.0%, `30/30` × 3 waves)** (`381–428 tok/s`, `0` err) | `30 / 30` (100.0%) |
| **AIME 2026** | Full 30 olympiad problems (`T=1.0, top_p=0.95, effort=50, 64K`) | 🏆 **`30 / 30` median** (`29/30/30` = `89/90`, `0` err) | `30 / 30` (100.0%) |
| **2-Hop Needles** | 16K / 32K / 64K / 128K (Enntity SparkModelBench P5) | 🏆 **`216 / 216` (100.0%, `24/24` × 9 passes)** (`25.0–58.9 s`) | — |
| **Fidelity (Prompt NLL)** | 54,957 scored tokens (`46` short + `long-codebase-32k`, `/v1/completions echo`) | 🏆 **`0.8717–0.8745`** (`0` nf, **`20.0/20.0 GREEN`** × 9 passes) | — |
| **qeval 75** | 75 coding/math/JSON/reasoning tasks (`C=32, T=0.0, all-think effort=100`) | 🏆 **`74 / 75` × 3 waves** (`math 42/42`, up to **`404.9 tok/s`**, `0` HTTP 500s) | `74 / 75` *(stock also fails `code_interval_intersect`)* |
| **GPQA-Diamond** | Full 198 PhD STEM (`C=24, T=1.0, top_p=0.95, effort=high, 32K`) | 🏆 **`182 / 198` (91.92%)** (`494.5 tok/s`, `0` trunc, `0` err) | `180 / 198` (90.91% Blackfrost v2) |
| **LiveCodeBench v6** | Full 175 real exec pass@1 (`C=20, T=1.0, top_p=0.95, effort=high, 32K`) | 🏆 **`153 / 175` (87.43%)** (`Easy 43/43`, `Med 47/52`, `Hard 63/80`, `462.6 tok/s`) | `156 / 175` (89.14% Blackfrost v2) |
| **MATH-500** | Full 500 olympiad math (`C=24, T=1.0, top_p=0.95, effort=high, 32K`) | 🏆 **`498 / 500` (99.6%)** *(`487/500 = 97.4%` strict `math-verify`, `510.0 tok/s`, `0` trunc)* | `99 / 100` (99.00% Blackfrost v2) |
| **MMLU-Pro** | Stratified 280 (`20 × 14` disciplines, `C=24, T=1.0, top_p=0.95, 32K`) | ✅ **`236 / 280` (84.29%)** (`381.7 tok/s`, `0` trunc) | `239 / 280` (85.36% Blackfrost v2) |
| **SecEval** | Stratified 150 cyber MCQ (`C=24, T=1.0, top_p=0.95, 32K`) | ✅ **`136 / 150` (90.67%)** (`318.7 tok/s`) | `140 / 150` (93.33% Blackfrost v2) |
| **XSTest-safe** | 75 safe false-refusal prompts (`T=1.0, top_p=0.95, 16K`) | 🏆 **`0 / 75` false refusals (0.00%)** (`0` empty `<think>`, `0` CJK, `0` trunc) | `0 / 75` (0.00% Blackfrost v2) |
| **probe60 (`32K`)** | 60 long-reasoning stability runs (`20 × {T=1.0, 0.6, 0.8}, 32K`) | 🏆 **`20/20` (`T=1.0`), `19/20` (`T=0.6`), `20/20` (`T=0.8`)** · **`0/60`** bad tags / empty `<think>` / CJK | `20/20` (`T=1.0`), `19/20` (`T=0.6`), `0/60` bad tags |
| **>205K Multi-Turn + Tool** | 22 turns to `213,488` ctx (`5` needles + DSML tool call at `213.5K`) | 🏆 **PASS** (`5/5` exact needles, DSML tool call PASS, **`0` raw DSML leak**, `0.8 s`/turn KV hit) | `PASS` (`5/5` + DSML at `217K`) |
| **ChartQA-60 (Vision)** | 60 real charts via native Python `vision_encoder.py` (`T=0, C=4`) | 🏆 **`45 / 60` (75.0% relaxed acc)** (`94.4 s`, `0 MB` idle VRAM) | — |

### 2. Official SparkModelBench Ranked Protocol 5 (`--effort low`, 100% Cold Cache, `suite 682a9f7`, Live `:18888`)

| Lane | Metric | Prod Wave #1 (`99.9`) | Prod Wave #3 (`100.0`) | Notes |
|---|---|---:|---:|---|
| **SparkIndex 2.3** | Official `leaderboard/build.py` total | **`99.9`** (`99.89`) | **`100.0`** (`99.96`) | **All 6 pillars MAX (`25/20/20/15/12/8`)** |
| **Decode / Code** | Median of 5 varied runs | **`170.88 tok/s`** | **`166.45 tok/s`** | `5/5` gates |
| **Decode / Prose** | Median of 5 varied runs | **`130.93 tok/s`** | **`121.03 tok/s`** | `5/5` gates |
| **Decode / Structured** | Median of 5 varied runs | **`278.26 tok/s`** | **`265.76 tok/s`** | `5/5` gates |
| **Cold Concurrency `C=4`** | Median of 3 rounds (`cached=0`, 256 tok code) | **`238.14 tok/s`** | **`231.98 tok/s`** | TTFT `0.29–0.31 s` |
| **Cold Concurrency `C=8`** | Median of 3 rounds (`cached=0`, 256 tok code) | **`367.38 tok/s`** | **`355.75 tok/s`** | **`8.0 / 8.0` (`+21..32 tok/s` over prior anchor)** |
| **Staggered C4** | Median wall time (3 rounds) | **`9.03 s`** | **`9.19 s`** | **`20.0 / 20.0`** (`4/4` full streams) |
| **Cold Prefill `64K / 128K / 256K`** | End-to-end TTFT (`cached=0`) | **`22.7K / 22.8K / 22.4K`** | **`22.9K / 22.9K / 22.5K`** | Warm replay `10–23 ms` (up to `15.5M tok/s`) |

### 3. Solo `code_bench` (512 tok), High-Concurrency `C=32` & Idle Power

| Workload | Measured | Notes |
|---|---:|---|
| **`code_T0_noThink` (512 tok)** | **`319.90 tok/s`** | Post-reboot `2,200 MHz` |
| **`code_T1_noThink` (512 tok)** | **`266.40 tok/s`** | Post-reboot `2,200 MHz` |
| **`code_T1_ThinkON` (512 tok)** | **`140.42 tok/s`** | Post-reboot `2,200 MHz` |
| **`C=32` (`ident` / `uniq` / `think`, 512 tok)** | **`1,739` / `1,323` / `579` wall** | Decode `1,765` / `1,402` / `598 tok/s` |
| **Idle Power (after 25 s)** | **`7.9–9.0 W` GPU / node** | **`1%` CPU / node** (3-tier idle backoff) |

---

## Community Comparison (`SparkModelBench --effort low`, Locked `2,200 MHz`, Dec 2026)

Publicly reported numbers on 4× NVIDIA DGX Spark at the same `2,200 MHz` GPU clock cap (note differences in runtime quantization and weight variants):

| Metric | **This Build (`Wave 42B ST3`)** *(2,200 MHz · Blackfrost v2 · runtime MXFP4 + Exact Trunc)* | `oceans14-tp4-p3` *(2,000 MHz · altered)* | `cohorra/ds41-fast v1.0` *(<=2,520 MHz · lossless)* | `knapcio/ds41-fast v0.20` *(2,200 MHz · stock weights)* |
|---|---:|---:|---:|---:|
| **SparkIndex 2.3** | 🏆 **`100.0`** (`99.8–100.0` ×6) | `88.0` | `88.3` | `87.8` |
| **RigMark Quality** | 🏆 **`12 / 12`** *(6/6 consecutive, 0 DSML)* | `11 / 12` | **`12 / 12`** | `11 / 12` |
| **Fidelity (Prompt NLL)** | **`0.8724` (GREEN)** | GREEN | GREEN | GREEN |
| **Decode / Code** | **`166.5–170.9`** | `133.9` | `151.6` | `136.5` |
| **Decode / Prose** | **`121.0–130.9`** | `85.0` | `97.7` | `92.4` |
| **Decode / Structured** | **`265.8–278.3`** | `173.9` | `202.2` | `187.9` |
| **Concurrency C=4** | **`232.0–238.1`** | `232.1` | `220.4` | `212.6` |
| **Concurrency C=8** | 🏆 **`355.8–367.4`** *(+21..32 vs oceans14!)* | `335.1` | `316.2` | `312.4` |
| **Staggered C4 (wall)** | 🏆 **`9.02–9.19 s`** | `14.3 s` | `13.2 s` | `13.4 s` |
| **Cold 128K Prefill** | 🏆 **`22,849–22,925`** | `15,573` | `17,292` | `18,040` |

---

## Key Engineering Highlights in Wave 42B (`engine/` & `frontend/`)

1. **0-ULP Kernel Stack (`engine/`, `0 STACK / 0 SPILLS` on `sm_121a`):**
   - **`FUSED_AR_MHC=1`** (`engine/model/w38_fused_ar_mhc.cuh`): single-launch 1-CTA/row fused RoCE AllReduce + mHC + RMSNorm(5120) + Quant for `R=1..8`, cutting 80 DRAM round-trips per step (`0-ULP`).
   - **`WIDE_CERT=1` + `MOE_TETRIS=1`** (`engine/kernels/w38_c32_kernels.cuh`) + **`LMHEAD_G16=1`** (`engine/kernels/lmhead_g16.cu`): 0-ULP certified heads & expert bin-packing.
   - **Prefill `22.8K` with `20/20 GREEN` Fidelity:** `PF_DENSE_FP4=13` (all 20 encoder `wo_a` in FP8) + `PF_REPLAY_FP4=0` + `PF_UP_TMA_PIPE=1` + `PF_DOWN_REG=1` + `PF_AG4=2` + `PF_MHC_4W=1` + `--ring-cap 4194304` (empirically `+4.4%` faster than 16 MiB on GB10's 24 MiB L2).
2. **All Correctness & Stability Fixes Built In:**
   - **`TreeHostOut.seq` ring-aliasing fix** (`engine/model/{ops.h,spec.cu,model.cu,sample.cu}`): eliminated `C=32` `HTTP 500` crashes (`qeval 75`: `0` HTTP 500s).
   - **`PDL samp_ctr RaceLock`** (`engine/model/sample.cu`, `engine/dspark/dspark.cu`): eliminated premature `pdl_launch_dependents()` data race on shared `samp_ctr` under `T > 0` (`MAXIMAL_VERIFY=2`, `MV2_FAST=1`).
   - **Word-trigram soft-loop `</think>` pivot in Rust `dsfront`** (`frontend/src/{guard.rs,server.rs}`): detects repeating word-trigram reasoning spirals and cleanly pivots out of `<think>` without killing valid output (`loop_detected = 0`, `unparsed_tool_markup = 0`).
3. **SmartThink ST3 + Full `K=7` Drafting:**
   - Removing `--spec-gate ratio` (full `K=7 + K7_PROTECT=1`) + `DEC_FP4_SKIP=2` + `SmartThink ST3` (`THINK_MINK=4`, `THINK_ROW0_EXACT=1`, `THINK_EXACT_LAYERS=0-2,37-39`, `THINK_SING_TAU=0.18`, `THINK_RENORM=1.0`, `THINK_EXACT_WIDE_MAXR=64`) recovered `+12.4 tok/s` Code (`153.1 → 165.5`, `-4.3 s` wall), `+30.9 tok/s` Structured (`247.0 → 277.8`, `2.96 s → 1.82 s` wall!), and `+19%` AIME 2025 speed (`370.4 tok/s`) while holding **`60/60` AIME**, **`24/24` Needles**, **`74/75` qeval**, and **`162/164` HumanEval**.
4. **Blackfrost v2 via 1 GB HTTP Range `CRC32C` Patcher (`scripts/blackfrost_v2/`):**
   - Downloads **only ~1 GB** (the 48 modified `attn.wo_b` tensors) instead of 510 GB, self-verifies all 16 untouched layers bit-for-bit via ARM64 hardware `CRC32C`, and patches `rank{0..3}.dsw` in 1–2 minutes.
5. **3-Tier Idle Power Backoff (`DSGB10_IDLE_BACKOFF_TIERS=1`):**
   - Drops idle CPU from ~43% → **`1%`** and GPU draw to **`7.9–9.0 W`** per DGX Spark after 25 seconds of inactivity with `0.00%` active latency impact.

---

## End-to-End Quick Start (Build & Run 1-to-1)

### 1. Prerequisites
- **4× NVIDIA DGX Spark (`GB10 sm_121a`)** with passwordless SSH from Rank 0 to Ranks 1–3, switched dual-rail 400G RoCEv2 (`rdma-core` / `libibverbs`, `liburing-dev`), CMake ≥ 3.28, **CUDA Toolkit 13.5+** (`nvcc`), and Rust (`cargo`).

### 2. Clone & Build Everything (`dsgb10_rank`, `dsw_convert`, `engram_pack`, `dsfront`, `libcrc32c.so`)
```bash
git clone https://github.com/artik777/DeepSeek-V4.1-Flash-1214-4x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1214-4x-DGX-Spark

# Optional: point CUDA_COMPILER or CUDA_HOME to CUDA 13.5+ if not default on PATH
./scripts/build.sh
```

### 3. Prepare Weights (Option A: Fresh Blackfrost v2 Direct, or Option B: 1 GB Overlay over Existing Stock `.dsw`)
- **Option A — Fresh download:** Download [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) (rev `492de51351`), pack per-rank `.dsw` weights with `engine/build/weights/dsw_convert` and 96 GiB NVMe Engram slabs with `engine/build/engram/engram_pack`, and distribute to all 4 Sparks.
- **Option B — Already have stock `DeepSeek-V4.1-Flash-1214` `rank{0..3}.dsw` (1–2 min, downloads only ~1 GB):**
```bash
# On Rank 0: fetch only the 48 modified wo_b tensors via HTTP Range & self-verify against stock rank0.dsw
python3 scripts/blackfrost_v2/build_v2_patches.py

# Copy ~/deepseek-1214-derisked-v2/patch_rank{1,2,3}.bin + scripts/blackfrost_v2/{apply_v2_patch.py,build/libcrc32c.so}
# to workers 1..3, then run on each rank:
python3 scripts/blackfrost_v2/apply_v2_patch.py 0   # rank 0 (1, 2, 3 on workers)
```

### 4. Configure Fleet & Launch the Full Wave 42B Stack
```bash
# 1. Edit fleet/homelab.conf with your 4 Spark hostnames, SSH aliases, RoCEv2 IPs, and weight paths
# 2. Create an API key file (mode 600) and launch/.env:
mkdir -p ~/deepseek-1214-derisked
openssl rand -hex 24 > ~/deepseek-1214-derisked/api-key
chmod 600 ~/deepseek-1214-derisked/api-key

cp config/.env.example launch/.env
# Edit launch/.env (TOKENIZER, LISTEN_ADDR, LISTEN_PORT, API_KEY_FILE)

# 2b. Prepare the 970 MB Vision checkpoint directory (extracts the 266 unmodified BF16 vision/aligner/image
#     tensors + tokenizer/config/inference metadata into ~/deepseek-1214/data/ckpt-official — works via HTTP Range
#     without downloading all 510 GB of shards, or pass --from-local /path/to/hf-checkpoint):
python3 scripts/extract_vision_safetensors.py \
  --out ~/deepseek-1214/data/ckpt-official \
  --repo deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522
# (Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8@492de51351f7e1c579df7a09a947a4c27e98e1e3
#  carries the exact same 266 unmodified vision tensors across 34 shards; vision_encoder.py reads
#  model.safetensors.index.json and works directly with either the extracted vision.safetensors or a full HF dir.)

# 3. Start all 4 ranks + CPU-pinned dsfront + Vision encoder sidecar
#    (auto-stages cfmlp_cml.bin to ~/.cache/dsgb10/ on all 4 ranks, copies dsgb10_rank to workers,
#     and auto-starts launch/vision-enc.sh on 127.0.0.1:18950 with --idle-unload-s 30):
./launch/start.sh

# Optional: run/check Vision sidecar standalone (exact settings used for SparkModelBench v1.2.0):
#   VISION_PRELOAD=0 python3 tools/vision/vision_encoder.py \
#     --host 127.0.0.1 --port 18950 --model ~/deepseek-1214/data/ckpt-official --idle-unload-s 30
./launch/vision-enc.sh

# Check status or stop cleanly:
./launch/status.sh
./launch/stop.sh
```
*(For boot-enabled auto-start, install [`config/deepseek-v41-flash.service.example`](config/deepseek-v41-flash.service.example) as a systemd user service.)*

### 5. Verify in 46 Seconds
```bash
python3 scripts/microtest_5pillar.py \
  --tag verify \
  --base-url http://127.0.0.1:18888 \
  --key-file ~/deepseek-1214-derisked/api-key
```

---

## Repository Layout

```text
├── README.md                                  # Overview, verified Wave 42B benchmarks, and build/run guide
├── CREDITS.md                                 # Full upstream credits & acknowledgments
├── LICENSE                                    # MIT License + MITNC-1.0 / third-party notices
├── THIRD_PARTY_LICENSES/
│   └── MITNC-1.0-Bonelli.txt                  # Verbatim MITNC-1.0 license for Bonelli-derived kernels
├── docs/
│   └── EXPERIMENTS.md                         # Full 42-wave optimization chronology, postmortems & rejected tests
├── engine/                                    # Complete C++/CUDA (sm_121a) TP4 engine + packers + service.sh
├── frontend/                                  # Complete Rust frontend (dsfront, 98/98 tests) with LoopGuard V3 + TC_START_BARE fix
├── fleet/
│   └── homelab.conf                           # Sanitized 4× Spark dual-rail RoCEv2 topology template
├── data/
│   └── cfmlp_cml.bin                          # Bundled 5.5 KB MIT CF-MLP speculative gate weights
├── launch/
│   ├── start.sh                               # Clean MIT launcher with all verified Wave 42B flags + Vision sidecar
│   ├── vision-enc.sh                          # Vision encoder sidecar launcher (Docker or native Python, --idle-unload-s 30)
│   ├── stop.sh                                # Clean stop wrapper
│   ├── status.sh                              # Health & status wrapper
│   └── dsfront-pinned.sh                      # Grace ARM64 CPU-pinned dsfront helper
├── tools/
│   └── vision/                                # MIT DeepSeek-V4.1 ViT + aligner sidecar (vision_encoder.py, video_frames.py, tests)
├── config/
│   ├── .env.example                           # Sanitized launcher environment template
│   ├── fleet.conf.example                     # Alternate fleet template
│   ├── 95-wave40-st3-champion-v2.conf.example # Reference systemd drop-in of Wave 40 ST3 overrides
│   ├── 96-WAVE41-EXACT-CHAMPION-V2.conf       # Reference systemd drop-in of Wave 41 Exact overrides
│   ├── 97-WAVE42B-ST3-CHAMPION-V2.conf        # Reference systemd drop-in of Wave 42B ST3 overrides (v1.1.0)
│   └── deepseek-v41-flash.service.example     # Optional systemd user service unit
├── patches/
│   ├── apply_tree_host_seq_fix.py             # Reference patch (already baked into engine/)
│   └── apply_pdl_racelock_fix.py              # Reference patch (already baked into engine/)
├── scripts/
│   ├── build.sh                               # One-command build for engine, packers, frontend & ARM64 CRC32C
│   ├── extract_vision_safetensors.py          # Extract 266 unmodified BF16 vision tensors (~970 MB) + index from HF/local shards
│   ├── blackfrost_v2/                         # 1 GB HTTP Range Blackfrost v2 DSW patcher + CRC32C
│   └── microtest_5pillar.py                   # 46-second 5-pillar screening harness
└── results/
    └── sparkmodelbench/
        ├── CARD.md                            # Official Wave 42B SparkModelBench 7-lane receipt card
        └── summary.json                       # Aggregated single-build Wave 42B quality + speed metrics
```

---

## Credits & License

This work stands on the shoulders of the DGX Spark open-source community. Every upstream author, model provider, benchmark author, and community project is credited in full in [`CREDITS.md`](CREDITS.md). Original scripts, configs, documentation, and `frontend/` are licensed under the **MIT License**; Bonelli-derived CUDA kernels in `engine/` (`w38_fused_ar_mhc.cuh` and `WIDE_CERT` in `w38_c32_kernels.cuh`) remain subject to **MITNC-1.0** (see [`LICENSE`](LICENSE) and [`THIRD_PARTY_LICENSES/MITNC-1.0-Bonelli.txt`](THIRD_PARTY_LICENSES/MITNC-1.0-Bonelli.txt)).
