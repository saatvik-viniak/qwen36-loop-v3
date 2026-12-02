#!/usr/bin/env python3
"""Regenerate results/RESULTS.md and results/results.csv from results/*.jsonl.

Usage: python3 scripts/refresh_results.py
Reads raw per-problem rows (task_id/idx, correct, ntok, ptok) and rewrites the tables.
Benchmarks that are still running are marked `ongoing` and show correct/answered so far.
"""
import csv
import json
import os
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")

BENCH = [
    ("HumanEval (164)", "65,536 ctx/slot · max 8,192 out · greedy (T=0)",
     "he_base.jsonl", "he_v3.jsonl", 164),
    ("LCB test6 (40)", "65,536 · max 60,000 · T=0.6, top_p 0.95, top_k 20, thinking ON",
     "base_lcb40_think.jsonl", "v3_lcb40_think.jsonl", 40),
    ("AIME 2026 (30)", "65,536 · max 60,000 · T=1.0, pres=1.5, top_p 0.95, top_k 20, thinking ON",
     "base_aime26_stock.jsonl", "v3_aime26.jsonl", 30),
    ("HMMT Feb 2026 (33)", "65,536 · max 60,000 · T=1.0, pres=1.5, top_p 0.95, top_k 20, thinking ON",
     "base_hmmt26_stock.jsonl", "v3_hmmt26.jsonl", 33),
]


def stats(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path) if l.strip()]
    ok = sum(1 for r in rows if r.get("correct") is True or r.get("ok") is True)
    tot = sum(int(r.get("ntok") or 0) + int(r.get("ptok") or 0) for r in rows)
    avg = sum(int(r.get("ntok") or 0) for r in rows) / len(rows) if rows else 0
    return ok, len(rows), tot, avg


def fmt(c):
    ok, n, tot, avg = c
    toks = f"{tot / 1e3:.0f}k" if tot < 1e6 else f"{tot / 1e6:.2f}M"
    return f"**{ok}/{n} ({100 * ok / n:.1f}%)** · {toks} tok · avg {avg / 1e3:.1f}k"


def main():
    stamp = time.strftime("%Y-%m-%d %H:%M %Z")
    lines = [
        "# Benchmark results", "",
        f"Snapshot: {stamp}. Base = stock `UD-Q4_K_XL` (40 layers, no loop, no adapter). "
        "Loop-V3 = native loop (band 12-27, 3 passes, gates 0.39023/0.2784) + step-600 adapter. "
        "Same engine build, same slots/KV, same sampling per benchmark. "
        "Token volume = prompt + completion tokens for that run.", "",
        "| Benchmark | Config & sampling | Base (stock Q4, no loop) | Loop-V3 (step600, native loop) |",
        "|---|---|---|---|",
    ]
    for name, cfg, bf, vf, total in BENCH:
        lines.append(f"| {name} | {cfg} | {fmt(stats(bf))} | {fmt(stats(vf))} |")

    g = stats("v3_gpqa_diamond.jsonl")
    if g:
        state = "complete" if g[1] >= 198 else "**ongoing**"
        sep = " · " if g[1] >= 198 else " — "
        tail = "" if g[1] >= 198 else " — **ongoing**"
        lines.append(
            f"| GPQA Diamond (198) | 65,536 · max 32,768 · T=0.6, top_p 0.95, top_k 20, thinking ON "
            f"| [not run] | **{g[0]}/{g[1]} of 198 ({100 * g[0] / g[1]:.1f}%)** · {g[2] / 1e6:.2f}M tok "
            f"· avg {g[3] / 1e3:.1f}k{tail} |")
    else:
        lines.append("| GPQA Diamond (198) | 65,536 · max 32,768 · T=0.6, top_p 0.95, top_k 20, thinking ON | [not run] | [not run] |")

    lines += [
        "| MMLU-Pro (700 stratified) | 65,536 · max 16,384 · 50x14 categories · T=0.6, top_p 0.95, top_k 20 | [not run] | running 0/700 — **ongoing** |",
        "| SuperGPQA (500 stratified) | 65,536 · max 16,384 · T=0.6, top_p 0.95, top_k 20, thinking ON | [not run] | running 0/500 — **ongoing** |",
        "| Terminal-Bench 2.1 (89) | Docker · mini-swe-agent · 8 concurrent · 4,096 out/turn | [not run] | [not run] |",
        "| SWE-bench Lite (300) | Docker · 8 workers · 4,096 out/turn | [not run] | [not run] |",
        "", "## Raw rows", "",
        "Each `results/*.jsonl` line is one problem: `task_id`/`idx`, `correct`, `ntok`, `ptok`, `sec`, `finish`.",
        "`ongoing` rows grow while the run is live; regenerate this file with `scripts/refresh_results.py`.", "",
    ]
    open(os.path.join(RES, "RESULTS.md"), "w").write("\n".join(lines))

    with open(os.path.join(RES, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["benchmark", "config_sampling", "base_correct", "base_n", "base_pct",
                    "base_tokens", "v3_correct", "v3_n", "v3_pct", "v3_tokens", "status"])
        for name, cfg, bf, vf, total in BENCH:
            b, v = stats(bf), stats(vf)
            w.writerow([name, cfg, b[0], b[1], round(100 * b[0] / b[1], 1), b[2],
                        v[0], v[1], round(100 * v[0] / v[1], 1), v[2], "complete"])
        if g:
            w.writerow(["GPQA Diamond (198)", "65,536 · max 32,768 · T=0.6 p.95 k20 thinking", "", "", "", "",
                        g[0], g[1], round(100 * g[0] / g[1], 1), g[2], "complete" if g[1] >= 198 else "ongoing"])
        w.writerow(["MMLU-Pro (700 stratified)", "65,536 · max 16,384 · T=0.6 p.95 k20", "", "", "", "", 0, 0, "", "", "ongoing"])
        w.writerow(["SuperGPQA (500 stratified)", "65,536 · max 16,384 · T=0.6 p.95 k20", "", "", "", "", 0, 0, "", "", "ongoing"])
        w.writerow(["Terminal-Bench 2.1 (89)", "Docker 8 concurrent 4096/turn", "", "", "", "", "", "", "", "", "not run"])
        w.writerow(["SWE-bench Lite (300)", "Docker 8 workers 4096/turn", "", "", "", "", "", "", "", "", "not run"])
    print(f"wrote results/RESULTS.md and results/results.csv ({stamp})")


if __name__ == "__main__":
    main()
