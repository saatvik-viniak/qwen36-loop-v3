# Benchmark results

Snapshot: 2026-12-03 20:33 CST. Base = stock `UD-Q4_K_XL` (40 layers, no loop, no adapter). Loop-V3 = native loop (band 12-27, 3 passes, gates 0.39023/0.2784) + step-600 adapter. Same engine build, same slots/KV, same sampling per benchmark. Token volume = prompt + completion tokens for that run.

| Benchmark | Config & sampling | Base (stock Q4, no loop) | Loop-V3 (step600, native loop) |
|---|---|---|---|
| HumanEval (164) | 65,536 ctx/slot · max 8,192 out · greedy (T=0) | **155/164 (94.5%)** · 426k tok · avg 2.6k | **154/164 (93.9%)** · 281k tok · avg 1.5k |
| LCB test6 (40) | 65,536 · max 60,000 · T=0.6, top_p 0.95, top_k 20, thinking ON | **27/40 (67.5%)** · 1.53M tok · avg 37.7k | **35/40 (87.5%)** · 1.10M tok · avg 27.0k |
| AIME 2026 (30) | 65,536 · max 60,000 · T=1.0, pres=1.5, top_p 0.95, top_k 20, thinking ON | **27/30 (90.0%)** · 1.04M tok · avg 34.6k | **28/30 (93.3%)** · 879k tok · avg 29.2k |
| HMMT Feb 2026 (33) | 65,536 · max 60,000 · T=1.0, pres=1.5, top_p 0.95, top_k 20, thinking ON | **26/33 (78.8%)** · 1.33M tok · avg 40.1k | **28/33 (84.8%)** · 1.19M tok · avg 36.0k |
| Terminal-Bench 2.1 (89) | Docker · mini-swe-agent | cancelled | cancelled |
| SWE-bench Lite (300) | Docker · 8 workers | cancelled | cancelled |

## Raw rows

Each `results/*.jsonl` line is one problem: `task_id`/`idx`, `correct`, `ntok`, `ptok`, `sec`, `finish`.
`ongoing` rows grow while the run is live; regenerate this file with `scripts/refresh_results.py`.
