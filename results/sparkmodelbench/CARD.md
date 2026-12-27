# DeepSeek-V4.1-Flash-1214-DERISKED-FP8-Pico · SparkModelBench

4x NVIDIA DGX Spark GB10 · pico-exp-rd-mega38-w40-st3 + dsfront-w39

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `f69e4fda7cc9`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 7.30 | 970 |
| node-idempotency | True | True | 15.70 | 2299 |
| go-worker-pool | True | True | 70.40 | 3343 |
| go-transfer-ledger | True | True | 71.10 | 4200 |
| statement-redact | False | False | 93.40 | 16753 |
| stock-transfer | True | True | 2.80 | 377 |
| payment-recovery | True | True | 6.40 | 787 |
| ticket-routing | True | True | 1.90 | 216 |
| evidence-revisions | True | True | 2.10 | 258 |
| multilingual-evidence | True | True | 2.20 | 308 |
| long-context-retrieval | True | True | 1.40 | 97 |
| security-boundary | True | True | 5.40 | 693 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29122 | 3.64 | 0 | 14.60 |
| Long 32K doc | 31,430 | 0.56128 | 1.75 | 0 | 5.20 |
| Overall | 54,957 | 0.87376 | 2.40 | 0 | 19.80 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 36.21 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 5.06 |
| 32768 | 19,115 | 6/6 | 6.61 |
| 65536 | 38,155 | 6/6 | 11.16 |
| 131072 | 72,325 | 6/6 | 13.38 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 165.50 | 30.55 | 5160 | 5/5 |
| prose | 121.75 | 12.81 | 1534 | 5/5 |
| structured | 277.84 | 1.82 | 450 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 117.75 | 129.02 | 0.20 |
| 2 | 154.68 | 86.18 | 0.30 |
| 4 | 221.84 | 62.70 | 0.30 |
| 8 | 291.87 | 41.44 | 0.42 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 9.31 | 0.83, 0.85, 0.86, 0.87 | 0.87 | True |
| 1 | 9.24 | 0.82, 0.88, 0.86, 0.88 | 0.85 | True |
| 2 | 9.23 | 0.81, 0.86, 0.86, 0.88 | 0.86 | True |
| 3 | 9.35 | 0.80, 0.84, 0.87, 0.88 | 0.86 | True |

Median measured wall time **9.24 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.45 | 18,128.99 | 0.01 | 707,548.80 | zero cached tokens reported |
| 32768 | 1.47 | 22,266.16 | 0.01 | 4,603,540.32 | zero cached tokens reported |
| 65536 | 2.87 | 22,828.60 | 0.01 | 9,366,299.84 | zero cached tokens reported |
| 131072 | 5.75 | 22,777.67 | 0.02 | 7,814,463.72 | zero cached tokens reported |
| 262144 | 11.76 | 22,293.48 | 0.02 | 11,013,528.28 | zero cached tokens reported |
