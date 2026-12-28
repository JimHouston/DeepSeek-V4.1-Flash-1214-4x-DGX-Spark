# DeepSeek-V4.1-Flash-1214-DERISKED-FP8-Pico · SparkModelBench

4x NVIDIA DGX Spark (GB10, 512 GiB UMA, GPU capped at 2200 MHz, CPU capped at 1800 MHz) · artik777/DeepSeek-V4.1-Flash-1214-4x-DGX-Spark v1.1.0 (exp-rd-mega41 efd650bb + dsfront-1214-w41 edcf706b)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `682a9f77f66b`

Ranked Protocol 5 · varied decode · seed SHA-256 `943cb373391ebd27d83744bf92fa89da8097a84b5404275c343adf4d4ca5134a`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 7.50 | 970 |
| node-idempotency | True | True | 16.00 | 2440 |
| go-worker-pool | True | True | 81.10 | 2948 |
| go-transfer-ledger | True | True | 83.60 | 4067 |
| statement-redact | True | True | 125.20 | 17262 |
| stock-transfer | True | True | 3.00 | 373 |
| payment-recovery | True | True | 6.20 | 787 |
| ticket-routing | True | True | 1.80 | 207 |
| evidence-revisions | True | True | 2.10 | 258 |
| multilingual-evidence | True | True | 2.30 | 308 |
| long-context-retrieval | True | True | 1.00 | 129 |
| security-boundary | True | True | 4.50 | 529 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29122 | 3.64 | 0 | 14.40 |
| Long 32K doc | 31,430 | 0.55864 | 1.75 | 0 | 5.20 |
| Overall | 54,957 | 0.87225 | 2.39 | 0 | 19.59 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 16.91 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 3.06 |
| 32768 | 19,115 | 6/6 | 3.55 |
| 65536 | 38,155 | 6/6 | 5.93 |
| 131072 | 72,325 | 6/6 | 4.37 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 167.96 | 25.37 | 4049 | 5/5 |
| prose | 122.45 | 15.76 | 1922 | 5/5 |
| structured | 274.71 | 3.09 | 779 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 119.48 | 132.48 | 0.21 |
| 2 | 159.61 | 91.20 | 0.20 |
| 4 | 225.63 | 63.97 | 0.33 |
| 8 | 286.77 | 39.12 | 0.35 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 9.20 | 0.82, 0.85, 0.87, 0.87 | 0.85 | True |
| 1 | 9.16 | 0.80, 0.83, 0.86, 0.87 | 0.85 | True |
| 2 | 9.34 | 0.80, 0.84, 0.86, 0.86 | 0.84 | True |
| 3 | 9.00 | 0.81, 0.84, 0.86, 0.85 | 0.84 | True |

Median measured wall time **9.16 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.46 | 18,013.26 | 0.01 | 786,029.55 | zero cached tokens reported |
| 32768 | 1.47 | 22,270.70 | 0.01 | 2,851,374.87 | zero cached tokens reported |
| 65536 | 2.88 | 22,746.86 | 0.01 | 5,128,012.52 | zero cached tokens reported |
| 131072 | 5.76 | 22,739.29 | 0.02 | 7,675,802.30 | zero cached tokens reported |
| 262144 | 11.76 | 22,294.20 | 0.03 | 10,690,155.78 | zero cached tokens reported |
