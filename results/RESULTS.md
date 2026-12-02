# Benchmark results

Base = stock `UD-Q4_K_XL` (40 layers, no loop, no adapter). Looped = native loop (band 12-27, 3 passes, learned gates) + V3 adapter. Same engine build, same slots/KV, same sampling per benchmark.

| Benchmark | Base | Looped V3 | Max ctx/slot | Max output | Sampling | Status |
|---|---:|---:|---:|---:|---|---|
| HumanEval (164, greedy) | **155/164 = 94.5%** | **154/164 = 93.9%** | 65,536 | 8,192 | greedy | complete |
| LCB test6 (40, thinking) | **27/40 = 67.5%** | **35/40 = 87.5%** | 65,536 | 60,000 | T=0.6 p=.95 k=20 | complete |
| AIME 2026 (30) | **27/30 = 90.0%** | **28/30 = 93.3%** | 65,536 | 60,000 | T=1.0 presence 1.5 | complete |
| HMMT Feb 2026 (33) | **26/33 = 78.8%** | **28/33 = 84.8%** | 65,536 | 60,000 | T=1.0 presence 1.5 | complete |
| GPQA Diamond (198) | [not run] | 109/168 answered so far | 65,536 | 32,768 | T=0.6 p=.95 k=20 | ongoing |
| SuperGPQA (500 stratified) | [not run] | queued | 65,536 | 16,384 | T=0.6 p=.95 k=20 | ongoing |
| MMLU-Pro (700 stratified) | [not run] | queued | 65,536 | 16,384 | T=0.6 p=.95 k=20 | ongoing |
| Terminal-Bench 2.1 (89) | [not run] | [not run] | 65,536 | 4,096/turn | Docker, 8 concurrent | not started |
| SWE-bench Lite (300) | [not run] | [not run] | 65,536 | 4,096/turn | Docker, 8 workers | not started |

Raw rows: `results/*.jsonl` — one JSON object per problem (`idx`, `correct`/`ok`, `ntok`, `sec`, `finish`).
