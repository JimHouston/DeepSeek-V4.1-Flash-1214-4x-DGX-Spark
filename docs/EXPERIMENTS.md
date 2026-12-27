# Engineering Chronology & Experiment Log (Waves 1–40)

This document records the empirical optimization history behind our `Wave 40 ST3 Champion + Blackfrost v2` production release on **4× NVIDIA DGX Spark (`GB10 sm_121a`, TP4 dual-rail 400G RoCEv2, strictly locked at GPU `2,200 MHz` / CPU `1,800 MHz`)**.

Every promotion decision was governed by a strict **fail-fast quality gate**: any kernel or flag that broke 0-ULP invariance where required, regressed `RigMark Quality` below `11/12`, caused `loop_detected` or DSML markup leaks, dropped `AIME 25/26` below `60/60`, broke `2-Hop Needles` (`24/24`), pushed Prompt NLL out of `20/20 GREEN`, or caused a single NVRM XID was rejected—regardless of raw tok/s gain.

---

## 1. Chronological Wave Progression (Dec 17–26, 2026)

| Phase / Wave | Date | Key Engineering Changes | Verified Impact |
|---|---|---|---|
| **Baseline** | Dec 15–16 | Upstream MIT `dsgb10` / Pico v2 (`sm_121a`), stock FP8 weights, 1M context | ~14–16K 128K prefill · ~85 Prose · ~43% idle CPU |
| **Waves 2–6 (C1, Prefill & Compaction)** | Dec 17 | Compact 48B `RowCandCompact` (11–70× smaller RoCE payloads); fused solo `markov_solo_cf_kernel` (`STACK:0`); `MOE_UP_SH_EARLY` + 7/7 PDL-ordered routers; end-to-end Prefill PDL across attn/index/comp/mhc; 2-CTA/SM MoE Up/Down + `FUSED_AR_512` (`STACK:0`); 4-CTA/SM 0-conflict `ldsm4` W2 | Major C1/C8 jump + ~19–20K prefill unlocked |
| **Waves 8–11 (Occupancy, Memory & 16K Chunking)** | Dec 17 | In-register 32B `HeadCtaPart`; `WQB_MT2` / `WOB_MT2` / `MOE_UP_R8_SH4` / `MOE_DOWN_R8_2CTA` (`0-ULP`); `ATTN_HOIST_EMPTY` + `ATTN_COMBINE_FAST`; **`PF_SCRATCH_ALIAS=1` + `topk_share=1` (`-1.72 GiB` unified prefill arena, unlocking `PREFILL_ROWS=16384`)**; `PF_IDX_BSCAN` + 1-pass index compaction | Saved ~2.6 GiB/Spark; enabled 16K prefill chunks with `14 GiB` free RAM |
| **Waves 12–15 (Wide64 C32/C64 & Exception Compaction)** | Dec 17–18 | `DSGB10_UNIT_MUL` (`-1.2 GiB/Spark`, fixed 64-slot mixed context); **`MOE_COMPACT_EXC=1` (`-3.835 GiB/Spark`, 123 MiB vs 3.96 GiB raw scales, 0-ULP GPU-verified)**; `WIDE_COST_HI`, `WIDE_FP4_ATTN_PIPE`, `QA_SMALL_MAXM=640`, `WIDE_YMOE_BF16`; fixed silent `WQB_MT2=3` drop; DSpark W6 fused `wqa+wkv` & `markov_pkt1` | Reclaimed >5 GiB/Spark; unlocked stable C32/C64 serving |
| **Waves 16–20 (Zero-Spill Sweep & `knapcio` / `MiaAI` Ports)** | Dec 18–20 | Full `STACK:0` zero-spill sweep in `common.cuh`, `gemv16`, `gemv_fp4`, `moe.cu`; ported `AG_WIDE_COPY=1` + `ROUTER_REDUX=1` (`knapcio/ds41-fast`, `+160 PF`, `+26 C32`, `+3.8 C1 Code`, 0-ULP); `ATTN_ELIDE=127`, `KV_L2_PREFETCH=1`, `PDL_ATTN_OPT`, `PF_L2SYNC=1`, `FUSED_BULK_NOSPILL=1` | Cold 128K Prefill `20,909 → 21,105 tok/s`; C4/C8/C32 records (all 0-ULP) |
| **Waves 21–23b (Fused LPT MoE & Hot-Kernel Spill Elimination)** | Dec 20–21 | Persistent 96-CTA `MOE_FUSED_LPT=1` (`R=2..8`); `PDL_POST_K=1`; `ATTN_E2M1X8=1` + `EVICT_FIRST` L2 hints; 0-spill (`STACK:0`) across all 6 hot GEMV/MoE/Attn kernels | Zero register spills across decode & prefill hot paths |
| **Waves 27–28e (CUDA 13.5.79 & Exact Reasoning)** | Dec 22 | Upgraded toolchain to CUDA `13.5.79`; fixed `moe.cu` `sess_first` bug; full 5-wave ablation proving `60/60` AIME 25/26 | **`60/60` AIME 25/26**, `164/164` HE (under `T=0`), strong Code ThinkON |
| **Wave 33A (4-Stage TMA Prefill Pipe)** | Dec 22–23 | `PF_UP_TMA_PIPE=1`, `PF_AG4=2`, `PF_MHC_4W=1`, `K7_PROTECT=1`; promoted strict **`EXACT 6/6` inside `<think>`** | Cold 128K Prefill crossed **`22.5K+` (`23.5K` in FP4-heavy prefill before FP8 fidelity lock)**; GPQA-Diamond `181/198` |
| **Wave 34B–34E (Register-Stationary W2, Idle Power & `/v1/completions`)** | Dec 23 | `PF_DOWN_REG=1` (1.0× register-stationary W2 Down, `+643 32K / +344 128K`, 0-ULP); **`IDLE_BACKOFF_TIERS=1` (drops idle CPU `43% → 1%` and GPU to `8–9 W` after 25 s, 0% active overhead)**; `CED_REPLAY_PAD=16` (`24/24` 2-hop needles); added `/v1/completions` echo/logprobs + `/tokenize` + `/detokenize` to Rust `dsfront` | **`24/24` Needles**, **`8–9 W` idle**, full `SparkModelBench` support |
| **Waves 35–36B (LMHEAD_G16, C1_PLD/TAGE_RAS, 4-Worker Engram)** | Dec 25–26 | Two-plane 4-bit `LMHEAD_G16` (`knapcio` codec, 0-ULP certified); `C1_PLD=1` + `TAGE_RAS=1` + `TAIL_CHAIN=1`; `ENGRAM_IO_WORKERS=4` + `ENGRAM_QD=512` + `ENGRAM_STREAM_SCAN=1`; `PF_DENSE_FP4=13` + `PF_REPLAY_FP4=0` (locks `20/20 GREEN` Prompt NLL) | **`119.2` Prose**, **`247.0` Struct**, **`300.3` C8**, **`22,872` peak 128K PF**, `20/20 GREEN` Fidelity |
| **Wave 36B-Fix + Blackfrost v2 (Prior Default)** | Dec 26 | Fixed `TreeHostOut.seq` ring-aliasing C=32 crash (0 HTTP 500s on `qeval 75`); built 1 GB HTTP Range `CRC32C` patcher for Blackfrost v2 (48 `attn.wo_b` tensors); raised `DEC_FP4_SKIP=2 → 4` (`FP4_MSE=2`, `TREE_VERIFY=0`) | `60/60` AIME · `24/24` Needles · `0.8721` GREEN NLL · `74/75` qeval (0 HTTP 500) · `11–12/12` RigMark (2/3 runs on `statement-redact`) · `22,807` 128K PF, but regressed Code (`153.1`, `34.9s`) & Structured (`247.0`, `2.96s`) |
| **Wave 37 (30-Test Flag Sweep & PDL RaceLock)** | Dec 26 | Built 46-second 5-pillar screening harness; ran 30 empirical zero-compile tests; diagnosed & wrote 2-file `sample.cu`/`dspark.cu` PDL `samp_ctr` race fix (`patches/apply_pdl_racelock_fix.py`) | Proved `Wave 36B-fix` is at ~98% of flag roofline; cataloged all debunked flags |
| **Wave 38 (5 Parallel 0-ULP CUDA Kernels Screen)** | Dec 26 | Implemented & live-screened 5 new CUDA kernels (`W2-256`, `Dense-MXFP4-TMA`, `WIDE_CERT + MoE-TETRIS`, `FUSED_AR_MHC`, `SAM/Y-Tree/HFD`) + `PDL samp_ctr RaceLock` | `WIDE_CERT+TETRIS` hit `2,113 dec` C32 (`+15.7%` wall), `FUSED_AR_MHC` `+3.0%` LRU; `W2-256`, `Dense-TMA`, `SAM/Y-Tree` were slower and left OFF |
| **Wave 39 (`dsfront` Soft-Loop Trigram Pivot + Exact6 Audit)** | Dec 27 | Forensic latency & quality audit caught `+26%` Code wait / `+53%` Structured wait regression on `93-*` and word-trigram looping (`69.4%` trigrams) not caught by exact-token `LoopGuard`; added soft-loop word-trigram `</think>` pivot in `frontend/src/{guard.rs,server.rs}` (`dsfront-w39`) and enabled `PDL RaceLock` + `FUSED_AR_MHC` + `WIDE_CERT` + `MOE_TETRIS` | Eliminated loops (`loop_detected=0`, `0` DSML leaks); `Code 155.5`, `Prose 119.9`, `Structured 255.4`, `128K PF 22,846` |
| **Wave 40 ST3 Champion (Current Production)** | Dec 27 | Promoted `exp-rd-mega38` + `dsfront-w39` + SmartThink ST3 (`THINK_MINK=4`, `THINK_ROW0_EXACT=1`, `THINK_EXACT_LAYERS=0-2,37-39`, `THINK_SING_TAU=0.18`, `THINK_RENORM=1.0`, `THINK_EXACT_WIDE_MAXR=64`) + `DEC_FP4_SKIP=2` + full `K=7 + K7_PROTECT=1` (removed `--spec-gate ratio`) + `COPY_SHARED=64` + `TARGET_MT2=227` + `KEEP_EARLY_SNAPS=2` + `ENGRAM_HELPER_CPUS=6,7,8` | **ALL 5 GATES PASS:** `AIME 25/26 60/60` (`370.4 / 277.1 tok/s`), `Needles 24/24` (`36.2s`), `Fidelity 0.8738 GREEN`, `qeval 74/75 (0 500s)`, `HumanEval 162/164`, `RigMark 11/12 (0 loops, 0 DSML)`, **`Code 165.50 (30.55s)`**, **`Prose 121.75`**, **`Structured 277.84 (1.82s)`**, **`C4 221.84`**, **`Staggered C4 9.24s`**, **`Cold PF 64K 22,829 / 128K 22,778`**, **`code_T0_noThink 315.45`**, **`0/0/0/0` XID** |

---

## 2. Critical Bug Postmortems

1. **`C=32` `HTTP 500` Crash — Stale `TreeHostOut` Ring Aliasing (Fixed in `engine/`):**
   - **Symptom:** Running `qeval 75` at `C=32` triggered `rc 134` aborts (`slot <unit>'s history ends at <len>, a row at <pos>`) and cascading HTTP 500 errors whenever a batched step followed a solo tree-verify step with matching `step % 4`.
   - **Root Cause:** `ops::tree_rt().out_h[step % 4]` was only written by solo `k_spec_next` and never invalidated on non-solo steps; `Model::Impl::wait()` blindly resized `hist` using stale `th.was_tree` and stale `SampleOut::pos0`.
   - **Fix (0-ULP, zero overhead):** Stamped `th.seq = in->step + 1` and `th.unit = in->slot[0]` in `k_spec_next`, guarded `wait()` and `engram_late()` on exact `(first_wait && th.seq == want && th.unit)`, and synchronized `o.pos0` in non-spec `k_sample`/`k_stamp_nohead`. Result: **`0` HTTP 500s across all `C=32` runs (`qeval 75`: `74/75`, 100% stock parity)**.

2. **`sample.cu` PDL `samp_ctr` Data Race (Fixed in `engine/` in Wave 38/40):**
   - **Root Cause:** Under `T > 0`, `k_sample` fired `pdl_launch_dependents()` before `atomicAdd(counter, 1u)` and `*counter = 0`, racing with `k_sample_maximal_phase2` and `k_sample_tree_phase2` on the same `samp_ctr`.
   - **Outcome:** Fixed cleanly inside `engine/model/sample.cu` and `engine/dspark/dspark.cu` (and archived standalone in `patches/apply_pdl_racelock_fix.py`); `TREE_VERIFY=0` remains the production default for optimal Prose/C32 throughput and `60/60` AIME.

3. **Prefill `PF_MOE_AT_BF16=1` Non-Determinism on `M > 2,520` & `dsfront` Word-Trigram LoopGuard Fix:**
   - **Finding:** Empirical `T=0` probing showed `M <= 2,520` (`moe_prefill_fuses == true`) is 100% bit-exact deterministic (`1/3` unique SHAs, `short4` NLL `1.775061` exact across runs), whereas `M > 2,520` (`fuses == false`) uses 7-bit BF16 atomic strip adds (`red.global.add.noftz.bf16x2`), causing `±0.0011` 32K NLL variance (`0.5583–0.5613`) and `statement-redact` sensitivity on MXFP4 builds. Disabling `PF_MOE_AT_BF16=0` dropped 128K prefill by `-17%` (`22.8K → 18.6K`) without fixing `statement-redact`.
   - **Fix (`frontend/src/{guard.rs,server.rs}`):** Added a **soft-loop word-trigram `</think>` pivot** in `dsfront` so long agentic tasks cannot spiral into 32K-token thinking loops (`loop_detected = 0`, `unparsed_tool_markup = 0` across all 12 RigMark Quality tasks).

---

## 3. Negative Results — What We Tested, Measured & Rejected

Every item below was measured live on 4× DGX Spark (`GPU 2,200 MHz / CPU 1,800 MHz`) and intentionally **disabled or excluded** from our production release:

| Experiment / Flag | Measured Result vs Production Champion | Why Rejected |
|---|---|---|
| **`--ring-cap 16777216` (16 MiB)** | **`-4.4%` to `-5.0%` Cold 128K Prefill** | 4× ring buffers thrash GB10's 24 MiB L2 cache; `--ring-cap 4194304` (4 MiB) is optimal |
| **`PF_FP8_WS128=1`** | **`-4.6%` Cold 128K Prefill** | Higher register/SMEM pressure underperform `k_gemm_fp8` on GB10 |
| **`PF_DOWN_REG_DMR=1`** | **`-19.8%` Cold 128K Prefill** | Direct-MR fusion stalls prefill MoE pipeline |
| **`PF_MOE_AT=10 + PF_ASYM_STRIPS=1`** | **`-19.0%` Cold 128K Prefill** | Under-utilizes MoE prefill strips vs `PF_MOE_AT=20` |
| **`PF_UP_32X576=1 + PF_DOWN_REG=2`** | **`-33.7%` Cold 128K Prefill** | Severe occupancy collapse |
| **`PF_DENSE_FP4=15 + PF_WOA_MINL=6/8`** | **`+0.016..+0.021` Prompt NLL (RED FAIL)** | Quantizing encoder `wo_a` to MXFP4 destroys Fidelity; `PF_DENSE_FP4=13` keeps all `wo_a` in FP8 |
| **`PF_DENSE_FP4=12`** | **`-9.4%` Cold 128K Prefill (`20,520`)** | Unnecessary speed loss; `PF_DENSE_FP4=13` is already `20/20 GREEN` |
| **`FP4_MSE=0`** | `164/164` HumanEval, **BUT** 8,192-tok repetition loop on RigMark Prose #1 twice (`14/15` gates) & Code `-13 tok/s` | Unacceptable decode instability; `FP4_MSE=2` is stable 15/15 gates |
| **`FP4_MSE=1`, `C1_PLD=0 + TAGE_RAS=0`, `RING_FAST=1`** | Degraded stability (`RING_FAST=1` also degraded Fidelity `+0.00118` NLL) | Left disabled (`FP4_MSE=2`, `C1_PLD=1`, `TAGE_RAS=1`, `RING_FAST=0`) |
| **`DEC_FP4_SKIP=4` + `--spec-gate ratio` (in Wave 36B-Fix)** | `-12.4 tok/s` Code (`165.5 → 153.1`), `-30.9 tok/s` Struct (`277.8 → 247.0`), `+53%` Structured wall time, and still only 2/3 on `statement-redact` | Replaced in Wave 40 by SmartThink ST3 + `DEC_FP4_SKIP=2` + full `K=7` + `dsfront` word-trigram soft-loop pivot (`11/12`, `0` loops, `60/60` AIME, full Coding speed) |
| **Wave 38 `PF_DOWN_256=1` (256-col CTA)** | **`-2.21%` Cold 128K Prefill (`22,148`)**, 0-ULP | Lower SM wave balance than 128-col `PF_DOWN_REG=1` |
| **Wave 38 `PF_DENSE_TMA=1` (3-stage TMA WS)** | **`-6.19%` Cold 128K Prefill (`21,246`)**, 0-ULP | Worse than existing 2-stage MXFP4 dense GEMM at 2.2 GHz |
| **Wave 38 `SAM` / `HFD` / `Y-Tree` drafter** | **`-1.4%..-6.5%` LRU, `-0.9%..-1.1%` Prose** | Host/accept overhead outweighed extra accepted tokens over `C1_PLD + TAGE_RAS` |
| **`PF_MOE_AT_BF16=0` (FP32 atomic strip)** | **`-17%` Cold 128K Prefill (`22.8K → 18.6K`)** | Still did not make `statement-redact` 12/12 while giving up >4,000 tok/s of prefill throughput |
| **`--spec-gate ratio` (in `93-*` vs Wave 40)** | **`-12.4 tok/s` Code (`165.5 → 153.1`), `-30.9 tok/s` Struct (`277.8 → 247.0`), `+53%` Structured wall time** | Removing `--spec-gate ratio` (full `K=7 + K7_PROTECT=1`) + `DEC_FP4_SKIP=2` + `SmartThink ST3` recovered full C1/Coding/Structured speed with `60/60` AIME & `0` loops |
| **Wave 38 `WIDE_CERT + MOE_TETRIS + FUSED_AR_MHC`** | **`C32_ident = 1,862.5 / 2,112.8 dec` (`+15.7%` wall, 32/32 consensus)**; `LRU +3.03%` (`305.4`); **promoted in Wave 40 ST3!** | Promoted into Wave 40 ST3 (`95-WAVE40-ST3-CHAMPION-V2`) after pairing with `PDL RaceLock` and `dsfront` trigram soft-loop pivot |
| **`LOW_POWER_WAITS=1`** | Slower tail latency & slight C1/C8 variance vs `IDLE_BACKOFF_TIERS=1` | Replaced by `IDLE_BACKOFF_TIERS=1` (`0.00%` active latency impact + `8–9 W` / `1%` CPU idle) |
| **Session Store `7 GiB` + Engram `6 GiB`** | `-3.1 GiB` free unified RAM per Spark + worse C8/128K PF vs `6 GiB` session / `4 GiB` Engram | Kept `14 GiB` headroom per Spark for 1M context stability |
