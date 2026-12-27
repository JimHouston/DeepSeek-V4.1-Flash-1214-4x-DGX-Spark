# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark (Wave 40 ST3 Champion + Blackfrost v2 · `60/60` AIME · `165.5` Code · `121.8` Prose · `22.8K` Prefill)

> **Verified Production Release (`Wave 40 ST3 Champion + Blackfrost v2`, CUDA `13.5.79`, GPU strictly locked at `2,200 MHz` / CPU `1,800 MHz`, `0/0/0/0` XID):**
> - 🏆 **`60 / 60` AIME 2025 + AIME 2026 (100%)** (`370.4 tok/s` AIME25 / `277.1 tok/s` AIME26) · **`24 / 24` 2-hop Needles** (`36.21 s`)
> - 🏆 **`20.0 / 20.0 GREEN` Prompt NLL Fidelity** (`1.29122` short / `0.56128` 32K / `0.87376` overall, `ppl 2.40`, `0` non-finite)
> - 🏆 **`74 / 75` qeval (`0` HTTP 500s, `335.2 tok/s`)** · **`162 / 164` HumanEval (`356.5 tok/s`, 4× B300 FP8 parity)** · **`11 / 12` RigMark Quality (`0` loops, `0` DSML leaks)**
> - 🏆 **`165.50` Code (`30.55 s`)** · **`121.75` Prose (`12.81 s`)** · **`277.84` Structured (`1.82 s`)** · **`315.45` `code_T0_noThink`**
> - 🏆 **`C=1 117.8` (`129.0/str`)** · **`C=2 154.7`** · **`C=4 221.8` (peak `232.1`)** · **`C=8 291.9` (peak `305.7`)** · **Staggered C4 `9.24 s`** (best `9.23 s`)
> - 🏆 **Cold Prefill:** **`32K 22,266`** · **`64K 22,829`** · **`128K 22,778` (`5.75 s`)** · **`256K 22,294` (`11.76 s`)** · Warm replay **`10–20 ms`**
> - ⚡ **`7.9–9.0 W` GPU / `1%` CPU per node at idle** (3-tier idle backoff, `0.00%` active latency impact)

This is a **complete, self-contained, reproducible release** for serving `DeepSeek-V4.1-Flash-1214` (552B MoE + 96 GiB NVMe Engram, `1M` context, `64` slots) on a switched **4× NVIDIA DGX Spark (GB10 `sm_121a`)** TP4 cluster over dual-rail 400G RoCEv2. It includes:
- Full C++/CUDA `sm_121a` engine (`engine/`, `0 STACK / 0 SPILLS`) with `TreeHostOut.seq` C=32 fix, `PDL samp_ctr RaceLock`, 0-ULP `FUSED_AR_MHC`, `WIDE_CERT`, `MOE_TETRIS`, `LMHEAD_G16`, plus `dsw_convert` & `engram_pack`
- Full Rust OpenAI/Anthropic frontend (`frontend/`, `dsfront`) with `/v1/completions` echo/logprobs, `/tokenize`, `/detokenize`, and **word-trigram soft-loop `</think>` pivot** (`0` loops, `0` DSML leaks)
- Bundled 5.5 KB CF-MLP gate (`data/cfmlp_cml.bin`), one-command `./scripts/build.sh`, clean `./launch/start.sh` with all **249 verified Wave 40 flags**, 1 GB Blackfrost v2 HTTP Range `CRC32C` weight patcher (`scripts/blackfrost_v2/`), 46-second 5-pillar screening harness (`scripts/microtest_5pillar.py`), complete benchmark receipts (`results/`), and our full **40-wave optimization & negative-results chronology ([`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md))**.

> **Upstream Lineage & Licensing:** Built on the MIT-licensed C++/CUDA `dsgb10` / Pico v2 engine and `dsfront` frontend created by **Andy Shu (`@blaesus`)** and **Patrick Moorhead (`@Picom-code`)**, with MIT-licensed optimizations adapted from **knapcio** (`ds41-fast`) and **MiaAI-Lab**, and 0-ULP `FUSED_AR_MHC` / `WIDE_CERT` kernels ported from **Bonelli Systems** (`MITNC-1.0` — full license & Section 2 flow-down preserved in [`THIRD_PARTY_LICENSES/MITNC-1.0-Bonelli.txt`](THIRD_PARTY_LICENSES/MITNC-1.0-Bonelli.txt)), running on **Blackfrost Research** Curvature-Weighted DWM v2 weights over the **DeepSeek-AI** base model. See [`CREDITS.md`](CREDITS.md) and [`LICENSE`](LICENSE).

---

## Transparency & Exact Configuration Disclosure

| Parameter | Value |
|---|---|
| **Hardware** | 4× NVIDIA DGX Spark (`GB10 sm_121a`, 128 GB unified memory per node, 512 GB total) |
| **Interconnect** | Switched dual-rail 200G+200G (400G) RoCEv2 (`DSGB10_RING_DIRECT=2`, `DSGB10_RING_RSBAL=1`, `--ring-cap 4194304`) |
| **Clock Policy** | **Strictly capped at `GPU 2,200 MHz` / `CPU 1,800 MHz`** (no overclocking, no uncapped 3,003 MHz runs) |
| **CUDA / Engine** | CUDA `13.5.79`, full C++/CUDA `sm_121a` engine in [`engine/`](engine/) (`0 STACK / 0 SPILLS`, `TreeHostOut.seq` + `PDL samp_ctr RaceLock` + `FUSED_AR_MHC=1` + `WIDE_CERT=1` + `MOE_TETRIS=1`) |
| **Frontend** | Rust `dsfront` in [`frontend/`](frontend/) (CPU-pinned `0-4,10-14,17-19`, `--thinking-reserve-min 2048`, soft-loop word-trigram `</think>` pivot) |
| **Weights on Disk** | [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8@492de51351`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) (v2 Curvature-Weighted DWM: 48 `attn.wo_b` weight/scale tensors modified, 96,037/96,085 tensors bit-exact original [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)) |
| **Runtime Precision** | **SmartThink ST3** (`THINK_EXACT=7`, `THINK_MINK=4`, `THINK_ROW0_EXACT=1`, `THINK_EXACT_LAYERS=0-2,37-39`, `THINK_SING_TAU=0.18`, `THINK_RENORM=1.0`, `THINK_EXACT_WIDE_MAXR=64`, `DSML_EXACT=1`); runtime MXFP4 decode (`DEC_FP4=15`, `DEC_FP4_SKIP=2`, `FP4_MSE=2`); full `K=7 + K7_PROTECT=1` (no `--spec-gate ratio`); prefill `PF_DENSE_FP4=13` (all 20 layers `wo_a` in FP8) + `PF_REPLAY_FP4=0`; FP8 KV cache |
| **Serving Capacity** | `MAX_CTX = 1,048,576` (1M), `SLOTS = 64`, `BIG_SLOTS = 12`, `--engram-cache-mib 4096` |

---

## Verified Benchmark Results (All Suites on One Single Live Wave 40 Build)

Every number below was measured on the **exact build & 249-flag configuration in [`launch/start.sh`](launch/start.sh)** (`95-WAVE40-ST3-CHAMPION-V2`, `GPU 2,200 MHz / CPU 1,800 MHz`, `0/0/0/0` XID). Zero numbers are mixed across builds. Full official SparkModelBench receipt card: [`results/sparkmodelbench/CARD.md`](results/sparkmodelbench/CARD.md).

### 1. Full Quality Qualification (All 5 Production Gates PASS)

| Benchmark Suite | Scope & Protocol | Result | Stock 4× B300 FP8 Reference |
|---|---|---:|---:|
| **`quality_check`** | 5-item smoke & format check | 🏆 **`5 / 5` (100.0%)** | — |
| **AIME 2025** | Full 30 olympiad problems (`T=1.0, top_p=0.95, effort=50, 64K`) | 🏆 **`30 / 30` (100.0%)** in `316.7 s` (`370.4 tok/s`, `0` err) | `30 / 30` (100.0%) |
| **AIME 2026** | Full 30 olympiad problems (`T=1.0, top_p=0.95, effort=50, 64K`) | 🏆 **`30 / 30` (100.0%)** in `506.2 s` (`277.1 tok/s`, `0` err) | `30 / 30` (100.0%) |
| **2-Hop Needles** | 16K / 32K / 64K / 128K (6 depths × 4, Enntity SparkModelBench) | 🏆 **`24 / 24` (100.0%)** in **`36.21 s`** | — |
| **Fidelity (Prompt NLL)** | 54,957 scored tokens (`46` short + `long-codebase-32k`, `/v1/completions echo`) | 🏆 **`0.87376`** (`1.29122` short / `0.56128` 32K, `ppl 2.40`, `0` nf, **`20.0/20.0 GREEN`**) | — |
| **qeval 75** | 75 coding/math/JSON/reasoning tasks (`C=32, T=0.0, all-think effort=100`) | 🏆 **`74 / 75` (98.67%)**, **`335.2 tok/s`**, **`0` HTTP 500s** | `74 / 75` *(stock also fails tuple-vs-list `code_interval_intersect`)* |
| **HumanEval 164** | Full 164 real Python pass@1 (`C=32, T=1.0, top_p=0.95, effort=50`) | 🏆 **`162 / 164` (98.78%)** in `252.7 s` (`356.5 tok/s`) | `162 / 164` (98.78%) |
| **RigMark Quality** | 12 agentic coding, tool-use & document tasks (`--effort low`) | **`11 / 12`** · **`0` loops (`loop_detected=0`)** · **`0` DSML leaks** | — |
| **4-Spark NVRM XIDs** | Across entire multi-hour qualification run | **`0 / 0 / 0 / 0`** | — |

### 2. Official SparkModelBench Speed (`--effort low`, 15/15 Basic Gates PASS)

| Lane | Metric | Measured (`2,200 MHz` Cap) | Wall / Notes |
|---|---|---:|---|
| **Decode / Code** | Median of 5 runs (~5,160 tok) | **`165.50 tok/s`** | Last output **`30.55 s`** (`5/5` gates) |
| **Decode / Prose** | Median of 5 runs (~1,534 tok) | **`121.75 tok/s`** | Last output **`12.81 s`** (`5/5` gates) |
| **Decode / Structured** | Median of 5 runs (~450 tok) | **`277.84 tok/s`** | Last output **`1.82 s`** (`5/5` gates) |
| **Concurrency `C=1`** | Median of 3 rounds (256 tok code) | **`117.75 tok/s`** | **`129.02/str`** · TTFT `0.20 s` |
| **Concurrency `C=2`** | Median of 3 rounds | **`154.68 tok/s`** | `86.18/str` · TTFT `0.30 s` |
| **Concurrency `C=4`** | Median of 3 rounds | **`221.84 tok/s`** | `62.70/str` (peak **`232.1`**) · TTFT `0.30 s` |
| **Concurrency `C=8`** | Median of 3 rounds | **`291.87 tok/s`** | `41.44/str` (peak **`305.7`**) · TTFT `0.42 s` |
| **Staggered C4** | Median wall time (3 rounds) | **`9.24 s`** | Best **`9.23 s`** (`4/4` full streams) |
| **Cold Prefill `8K`** | End-to-end TTFT (`cached=0`) | **`18,129 tok/s`** | `0.45 s` · Warm replay `0.01 s` |
| **Cold Prefill `32K`** | End-to-end TTFT (`cached=0`) | **`22,266 tok/s`** | `1.47 s` · Warm replay `0.01 s` |
| **Cold Prefill `64K`** | End-to-end TTFT (`cached=0`) | **`22,829 tok/s`** | `2.87 s` · Warm replay `0.01 s` |
| **Cold Prefill `128K`** | End-to-end TTFT (`cached=0`) | **`22,778 tok/s`** | `5.75 s` · Warm replay `0.02 s` |
| **Cold Prefill `256K`** | End-to-end TTFT (`cached=0`) | **`22,294 tok/s`** | `11.76 s` · Warm replay `0.02 s` |

### 3. Solo `code_bench` (512 tok) & Idle Power

| Workload | Measured | Notes |
|---|---:|---|
| **`code_T0_noThink` (512 tok)** | **`315.45 tok/s`** | `1,791.5 ms` wall |
| **`code_T1_noThink` (512 tok)** | **`257.52 tok/s`** | `2,122.7 ms` wall |
| **`code_T1_ThinkON` (512 tok)** | **`136.22 tok/s`** | `3,944.0 ms` wall |
| **Idle Power (after 25 s)** | **`7.9–9.0 W` GPU / node** | **`1%` CPU / node** (3-tier idle backoff) |

---

## Community Comparison (`SparkModelBench --effort low`, Locked `2,200 MHz`, Dec 2026)

Publicly reported numbers on 4× NVIDIA DGX Spark at the same `2,200 MHz` GPU clock cap (note differences in runtime quantization and weight variants):

| Metric | **This Build (`Wave 40 ST3`)** *(2,200 MHz · Blackfrost v2 · runtime MXFP4 + ST3)* | `knapcio/ds41-fast v0.18` *(2,200 MHz · stock weights)* | `Bonelli W6 Pure-FP8 HQ` *(2,200 MHz · stock weights)* | `MiaAI-Lab v11` *(2,200 MHz)* |
|---|---:|---:|---:|---:|
| **RigMark Quality** | `11 / 12` *(0 loops, 0 DSML)* | `11 / 12` | **`12 / 12`** | — |
| **Fidelity (Prompt NLL)** | **`0.8738` (GREEN)** | GREEN | **`0.8701` (GREEN)** | — |
| **Decode / Code** | **`165.50`** *(+16% vs knapcio)* | `142.21` | `132.0` | `126.9` |
| **Decode / Prose** | **`121.75`** *(+39% vs knapcio)* | `87.55` | `86.8` | `81.6` |
| **Decode / Structured** | **`277.84`** *(+44% vs knapcio)* | `193.58` | `163.6` | `165.3` |
| **Concurrency C=1** | **`117.75`** *(`129.0/str`)* | `106.31` | `101.6` | `96.4` |
| **Concurrency C=2** | **`154.68`** | `134.61` | `131.1` | `128.8` |
| **Concurrency C=4** | **`221.84`** *(peak `232.1`)* | `210.20` | `196.7` | `166.8` |
| **Concurrency C=8** | `291.87` *(peak `305.7`)* | **`292.97`** | `280.9` | `213.6` |
| **Staggered C4 (wall)** | **`9.24 s`** *(-33% vs knapcio)* | `13.74 s` | — | — |
| **Cold 32K Prefill** | **`22,266`** *(+33%)* | `16,717` | — | — |
| **Cold 64K Prefill** | **`22,829`** *(+31%)* | `17,412` | — | — |
| **Cold 128K Prefill** | **`22,778`** *(+29% vs knapcio, +60% vs Bonelli HQ)* | `17,630` | `14,236` | — |
| **Cold 256K Prefill** | **`22,294`** *(+30%)* | `17,159` | — | — |

---

## Key Engineering Highlights in Wave 40 (`engine/` & `frontend/`)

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

### 4. Configure Fleet & Launch the Full 249-Flag Wave 40 Stack
```bash
# 1. Edit fleet/homelab.conf with your 4 Spark hostnames, SSH aliases, RoCEv2 IPs, and weight paths
# 2. Create an API key file (mode 600) and launch/.env:
mkdir -p ~/deepseek-1214-derisked
openssl rand -hex 24 > ~/deepseek-1214-derisked/api-key
chmod 600 ~/deepseek-1214-derisked/api-key

cp config/.env.example launch/.env
# Edit launch/.env (TOKENIZER, LISTEN_ADDR, LISTEN_PORT, API_KEY_FILE)

# 3. Start all 4 ranks + CPU-pinned dsfront
#    (auto-stages cfmlp_cml.bin to ~/.cache/dsgb10/ on all 4 ranks and copies dsgb10_rank to workers):
./launch/start.sh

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
├── README.md                                  # Overview, verified Wave 40 benchmarks, and build/run guide
├── CREDITS.md                                 # Full upstream credits & acknowledgments
├── LICENSE                                    # MIT License + MITNC-1.0 / third-party notices
├── THIRD_PARTY_LICENSES/
│   └── MITNC-1.0-Bonelli.txt                  # Verbatim MITNC-1.0 license for Bonelli-derived kernels
├── docs/
│   └── EXPERIMENTS.md                         # Full 40-wave optimization chronology, postmortems & rejected tests
├── engine/                                    # Complete C++/CUDA (sm_121a) TP4 engine + packers + service.sh
├── frontend/                                  # Complete Rust frontend (dsfront) with word-trigram soft-loop pivot
├── fleet/
│   └── homelab.conf                           # Sanitized 4× Spark dual-rail RoCEv2 topology template
├── data/
│   └── cfmlp_cml.bin                          # Bundled 5.5 KB MIT CF-MLP speculative gate weights
├── launch/
│   ├── start.sh                               # Clean MIT launcher with all 249 verified Wave 40 flags
│   ├── stop.sh                                # Clean stop wrapper
│   ├── status.sh                              # Health & status wrapper
│   └── dsfront-pinned.sh                      # Grace ARM64 CPU-pinned dsfront helper
├── config/
│   ├── .env.example                           # Sanitized launcher environment template
│   ├── fleet.conf.example                     # Alternate fleet template
│   ├── 95-wave40-st3-champion-v2.conf.example # Reference systemd drop-in of Wave 40 ST3 overrides
│   └── deepseek-v41-flash.service.example     # Optional systemd user service unit
├── patches/
│   ├── apply_tree_host_seq_fix.py             # Reference patch (already baked into engine/)
│   └── apply_pdl_racelock_fix.py              # Reference patch (already baked into engine/)
├── scripts/
│   ├── build.sh                               # One-command build for engine, packers, frontend & ARM64 CRC32C
│   ├── blackfrost_v2/                         # 1 GB HTTP Range Blackfrost v2 DSW patcher + CRC32C
│   └── microtest_5pillar.py                   # 46-second 5-pillar screening harness
└── results/
    └── sparkmodelbench/
        ├── CARD.md                            # Official Wave 40 SparkModelBench 7-lane receipt card
        └── summary.json                       # Aggregated single-build Wave 40 quality + speed metrics
```

---

## Credits & License

This work stands on the shoulders of the DGX Spark open-source community. Every upstream author, model provider, benchmark author, and community project is credited in full in [`CREDITS.md`](CREDITS.md). Original scripts, configs, documentation, and `frontend/` are licensed under the **MIT License**; Bonelli-derived CUDA kernels in `engine/` (`w38_fused_ar_mhc.cuh` and `WIDE_CERT` in `w38_c32_kernels.cuh`) remain subject to **MITNC-1.0** (see [`LICENSE`](LICENSE) and [`THIRD_PARTY_LICENSES/MITNC-1.0-Bonelli.txt`](THIRD_PARTY_LICENSES/MITNC-1.0-Bonelli.txt)).
