#!/usr/bin/env python3
"""Build the public static dashboard (docs/index.html + docs/status.json) from
results/*.jsonl. Run scripts/refresh_results.py first (or let the updater do it)."""
import json
import os
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
DOCS = os.path.join(HERE, "docs")

BENCH = [
    ("HumanEval", "Python code generation · 164 problems", 164,
     "he_base.jsonl", "he_v3.jsonl", "65,536 · 8,192 out · greedy"),
    ("LiveCodeBench v6", "Competitive coding · test6 split · 40 problems", 40,
     "base_lcb40_think.jsonl", "v3_lcb40_think.jsonl", "65,536 · 60k out · T=0.6 · thinking"),
    ("AIME 2026", "Competition mathematics · 30 problems", 30,
     "base_aime26_stock.jsonl", "v3_aime26.jsonl", "65,536 · 60k out · T=1.0 · pres 1.5"),
    ("HMMT Feb 2026", "Harvard–MIT Mathematics Tournament · 33 problems", 33,
     "base_hmmt26_stock.jsonl", "v3_hmmt26.jsonl", "65,536 · 60k out · T=1.0 · pres 1.5"),
]


def stats(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path) if l.strip()]
    ok = sum(1 for r in rows if r.get("correct") is True or r.get("ok") is True)
    tot = sum(int(r.get("ntok") or 0) + int(r.get("ptok") or 0) for r in rows)
    avg = sum(int(r.get("ntok") or 0) for r in rows) / len(rows) if rows else 0
    return {"ok": ok, "n": len(rows), "tok": tot, "avg": round(avg)}


def main():
    os.makedirs(DOCS, exist_ok=True)
    now = time.time()
    stamp = time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(now))
    cards = []

    for name, sub, total, bf, vf, cfg in BENCH:
        b, v = stats(bf), stats(vf)
        cards.append({
            "name": name, "sub": sub, "total": total, "cfg": cfg,
            "base": b, "loop": v, "status": "complete",
            "delta": round(100 * v["ok"] / v["n"] - 100 * b["ok"] / b["n"], 1),
        })

    g = stats("v3_gpqa_diamond.jsonl")
    cards.append({
        "name": "GPQA Diamond", "sub": "Graduate-level science · 198 problems", "total": 198,
        "cfg": "65,536 · 32,768 out · T=0.6 · thinking",
        "base": None,
        "loop": g, "status": "running",
        "delta": None,
    })
    cards.append({
        "name": "SuperGPQA", "sub": "500 stratified problems", "total": 500,
        "cfg": "65,536 · 16,384 out · T=0.6", "base": None,
        "loop": stats("v3_supergpqa_500.jsonl"), "status": "queued", "delta": None,
    })
    cards.append({
        "name": "SuperGPQA", "sub": "500 stratified problems", "total": 500,
        "cfg": "65,536 · 16,384 out · T=0.6", "base": None,
        "loop": stats("v3_supergpqa_500.jsonl"), "status": "queued", "delta": None,
    })
    cards.append({
        "name": "MMLU-Pro", "sub": "700 stratified · 50×14 categories", "total": 700,
        "cfg": "65,536 · 16,384 out · T=0.6", "base": None,
        "loop": stats("v3_mmlu_pro_700.jsonl"), "status": "queued", "delta": None,
    })

    tb = sum(int(c["loop"]["ok"]) for c in cards[:4])
    tn = sum(int(c["loop"]["n"]) for c in cards[:4])
    bb = sum(int(c["base"]["ok"]) for c in cards[:4])
    bt = sum(int(c["base"]["tok"]) for c in cards[:4])
    lt = sum(int(c["loop"]["tok"]) for c in cards[:4])
    summary = {"base_ok": bb, "base_n": tn, "loop_ok": tb, "loop_n": tn,
               "base_tok": bt, "loop_tok": lt}

    payload = {"generated": int(now), "generated_str": stamp, "cards": cards,
               "summary": summary}
    with open(os.path.join(DOCS, "status.json"), "w") as f:
        json.dump(payload, f, indent=1)

    rows = []
    for c in cards:
        def cell(s, total):
            if not s:
                return '<td class="na">[not run]</td>'
            pct = 100 * s["ok"] / s["n"] if s["n"] else 0
            cls = "good" if pct >= 85 else ("mid" if pct >= 70 else "low")
            toks = f'{s["tok"] / 1e6:.2f}M' if s["tok"] >= 1e6 else f'{s["tok"] / 1e3:.0f}k'
            return (f'<td><span class="score {cls}">{s["ok"]}/{s["n"]}</span>'
                    f'<div class="sub">{pct:.1f}% · {toks} tok</div></td>')
        status = c["status"]
        badge = {"complete": '<span class="pill ok">complete</span>',
                 "running": '<span class="pill run">ongoing</span>',
                 "queued": '<span class="pill wait">queued</span>'}[status]
        delta = f'<span class="delta up">+{c["delta"]} pp</span>' if (c["delta"] or 0) > 0 else (
            f'<span class="delta down">{c["delta"]} pp</span>' if c["delta"] is not None else '<span class="sub">—</span>')
        rows.append(f"""      <tr>
        <td class="bench"><div class="bname">{c['name']}</div><div class="sub">{c['sub']}</div></td>
        <td class="cfg sub">{c['cfg']}</td>
        {cell(c['base'], c['total'])}
        {cell(c['loop'], c['total'])}
        <td>{delta}</td>
        <td>{badge}</td>
      </tr>""")

    tok_pct = 100 * (summary["loop_tok"] - summary["base_tok"]) / summary["base_tok"] if summary["base_tok"] else 0
    html = f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qwen3.6-35B-A3B Loop-V3 — live benchmarks</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:#0f1116; color:#e8e8ee;
         font:15px/1.5 ui-sans-serif, -apple-system, "Segoe UI", Inter, system-ui, sans-serif; }}
  .wrap {{ max-width:1180px; margin:0 auto; padding:36px 22px 60px; }}
  h1 {{ font-size:26px; margin:0 0 6px; letter-spacing:-0.01em; }}
  .lede {{ color:#9b9baa; margin:0 0 4px; }}
  .meta {{ color:#6f6f7e; font-size:13px; }}
  a {{ color:#b9a2d3; }}
  .bar {{ display:flex; gap:10px; flex-wrap:wrap; margin:22px 0 26px; }}
  .stat {{ background:#171a22; border:1px solid #232734; border-radius:12px; padding:14px 18px; }}
  .stat b {{ display:block; font-size:20px; }}
  .stat span {{ color:#8d8d9c; font-size:12px; }}
  table {{ width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }}
  th {{ text-align:left; font-size:11.5px; letter-spacing:.08em; text-transform:uppercase;
        color:#7c7c8c; font-weight:600; padding:0 10px 10px; }}
  td {{ padding:14px 10px; border-top:1px solid #1e222d; vertical-align:top; }}
  .bname {{ font-weight:650; font-size:15.5px; }}
  .sub {{ color:#8d8d9c; font-size:12.5px; }}
  .cfg {{ max-width:250px; }}
  .score {{ font-weight:700; font-size:16px; }}
  .score.good {{ color:#7fd18f; }} .score.mid {{ color:#e0c46c; }} .score.low {{ color:#e08a7a; }}
  .na {{ color:#5d5d6b; }}
  .delta.up {{ color:#7fd18f; font-weight:600; }}
  .delta.down {{ color:#e08a7a; font-weight:600; }}
  .pill {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:11.5px;
           border:1px solid; }}
  .pill.ok {{ color:#7fd18f; border-color:#2c4a35; background:#152019; }}
  .pill.run {{ color:#e8b56a; border-color:#4a3a22; background:#1f1a12; }}
  .pill.wait {{ color:#9b9baa; border-color:#2a2e3a; background:#171a22; }}
  footer {{ margin-top:30px; color:#6f6f7e; font-size:12.5px; }}
  @media (max-width:760px) {{ .cfg {{ display:none; }} }}
</style></head><body><div class="wrap">
  <h1>Qwen3.6-35B-A3B Loop-V3</h1>
  <p class="lede">Base (stock UD-Q4_K_XL, 40 layers) vs looped (layers 12–27 ×3, 72 effective, 757 MB adapter). Same engine, slots, KV and sampling per benchmark.</p>
  <p class="meta">Updated {stamp} · 3× V100-16GB · llama.cpp · 8×64K slots · q8_0 KV ·
     <a href="https://github.com/saatvik-viniak/qwen36-loop-v3">repo</a> ·
     <a href="https://huggingface.co/SV212/Qwen3.6-35B-A3B-Looped">adapter</a></p>

  <div class="bar">
    <div class="stat"><b>{summary['base_ok']}/{summary['base_n']}</b><span>base, 4 paired benchmarks</span></div>
    <div class="stat"><b>{summary['loop_ok']}/{summary['loop_n']}</b><span>looped, same problems</span></div>
    <div class="stat"><b>{tok_pct:+.1f}%</b><span>completion tokens</span></div>
    <div class="stat"><b>{summary['base_tok']/1e6:.2f}M → {summary['loop_tok']/1e6:.2f}M</b><span>tokens generated</span></div>
  </div>

  <table>
    <thead><tr><th>Benchmark</th><th>Config &amp; sampling</th><th>Base (Q4, no loop)</th><th>Loop-V3 (Q4)</th><th>Δ</th><th>Status</th></tr></thead>
    <tbody>
{chr(10).join(rows)}
    </tbody>
  </table>

  <footer>
    GPQA Diamond is still generating; its score is correct/answered so far against the 198-problem split.
    SuperGPQA and MMLU-Pro run after GPQA. Terminal-Bench 2.1 and SWE-bench Lite have not been run.
    Raw per-problem rows: <a href="https://github.com/saatvik-viniak/qwen36-loop-v3/tree/main/results">results/</a>.
    This page is regenerated from those files and republished automatically.
  </footer>
</div></body></html>
"""
    with open(os.path.join(DOCS, "index.html"), "w") as f:
        f.write(html)
    print(f"wrote docs/index.html ({stamp})")


if __name__ == "__main__":
    main()
