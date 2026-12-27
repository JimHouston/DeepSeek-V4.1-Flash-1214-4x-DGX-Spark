# Credits & Acknowledgments

This configuration recipe, weight-patching toolkit, bugfix patches, and benchmark documentation build directly upon the open models, serving engines, optimizations, and evaluation harnesses created by the DeepSeek and NVIDIA DGX Spark open-source community. We do not redistribute model weights or third-party binaries here; please follow each upstream project's repository and license.

## Models & Weights

- **DeepSeek-AI** ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)) — Original 552B MoE + Engram + DSpark model architecture, tokenizer, DSML chat encoding, and FP8 checkpoint weights.
- **Blackfrost Research** ([`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8), revision `492de51351`) — Curvature-Weighted DWM v2 weight release (`attn.wo_b` outlier damping across 24 layers), which improved 32K Prompt NLL Fidelity (`20.0/20.0 GREEN`) and long-context stability while maintaining 100% stock 4× B300 FP8 parity on AIME 25/26 (`60/60`) and HumanEval (`162/164`).

## Core Engine Lineage & DGX Spark Community

- **Andy Shu (`@blaesus`)** ([`blaesus/dsgb10`](https://github.com/blaesus/dsgb10)) — Pioneered standalone C++/CUDA (`sm_121a`) serving of DeepSeek-V4.1-Flash on 4× NVIDIA DGX Spark over raw ConnectX-7 RoCEv2 collectives and unified memory.
- **Patrick Moorhead (`@Picom-code`)** ([`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)) — Created the Pico v2 (`ds41f-4xgx10-switchless`) multi-user engine with 1M context, wide-step batching, copy/carryover drafting, exact batch invariance, and `dsfront` Rust frontend that serves as the foundation of our deployment.
- **Bonelli Systems** ([`bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark)) — Published comprehensive 4× DGX Spark Pico v2 operational recipes, precision ablations (`DEC_FP4_SKIP`, `PF_DENSE_FP4`), and 0-ULP kernel designs (`FUSED_AR_MHC` Wave 5G and `WIDE_CERT` Wave 4B, ported into `engine/model/w38_fused_ar_mhc.cuh` and `engine/kernels/w38_c32_kernels.cuh`). *(Bonelli Systems' repository is licensed under MITNC-1.0; full license text and Section 2 flow-down notice are preserved in [`THIRD_PARTY_LICENSES/MITNC-1.0-Bonelli.txt`](THIRD_PARTY_LICENSES/MITNC-1.0-Bonelli.txt) and [`LICENSE`](LICENSE).)*
- **knapcio** ([`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast), MIT License) — Independent C++/CUDA/Rust GB10 serving engine and detailed public engineering notes (`LMHEAD_G16`, L2 prefetching ideas, zero-copy `/v1/completions` handling, and [`knapcio/speedbench`](https://github.com/knapcio/speedbench)).
- **MiaAI-Lab** ([`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) & [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash)) — Published 4× DGX Spark recipes, paced L2 prefetch (`l2pf.cu`), Wave 19A optimizations (`TARGET_MT2`, `PDL_ATTN_OPT`, `KV_L2_PREFETCH`), and the `sparkDash` live monitoring & decode/prefill dashboard.
- **Jason (`@jasonchen18616`)** ([`jasonchen18616/dsgb10`](https://github.com/jasonchen18616/dsgb10)) — Native vision and agentic workload contributions to the `dsgb10` ecosystem.
- **bertholomus** ([`bertholomus/TensorFold`](https://github.com/bertholomus/TensorFold)) and **sudoingX** ([`sudoingX/dgx-spark-deepseek-v41`](https://github.com/sudoingX/dgx-spark-deepseek-v41)) — Early paced L2 prefetching and DGX Spark deployment work.
- **NVIDIA** — DGX Spark (`GB10 sm_121a`) platform, CUDA `13.5.79` Toolkit, and ConnectX-7 RoCEv2 (`rdma-core` / `libibverbs`).

## Benchmarking & Verification Suites

- **Alex Ellis / OpenFaaS Ltd** ([`alexellis/rigmark`](https://github.com/alexellis/rigmark) & [`alexellis/rigmark-quality`](https://github.com/alexellis/rigmark-quality)) — RigMark serving throughput benchmarks and the 12-task RigMark Quality agentic coding & tool-use suite.
- **Enntity (`@jmacftw`)** ([`enntity/sparkmodelbench`](https://github.com/enntity/sparkmodelbench)) — Versioned SparkModelBench 7-lane evaluation protocol adding staggered C4, Prompt NLL Fidelity, and 2-hop long-context needles.
- **OpenAI HumanEval** & **AIME 2025 / AIME 2026** — Standard coding and olympiad math reasoning qualification benchmarks.
