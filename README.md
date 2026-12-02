# Qwen3.6-35B-A3B Loop-V3

Layer looping + a trained LoRA adapter on top of
[`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)
(`UD-Q4_K_XL`). Inner layers 12-27 run three times with learned per-block gates
(40 layers -> 72 effective layers), and a rank-256 LoRA (band + outer + router adapters)
is trained over the looped graph.

**Result:** looping + adapter trades a little code-format robustness for a large gain on
competition math and on the harder code-generation split (LCB test6 67.5% -> 87.5%,
HMMT 78.8% -> 84.8%, AIME 90.0% -> 93.3%) while HumanEval stays flat within noise
(94.5% -> 93.9%).

## What is looped

| Item | Value |
|---|---|
| Base quantization | `UD-Q4_K_XL` (21 GB), 40 transformer layers |
| Loop band | layers 12-27 (16 layers) |
| Passes | 3 (band executed 3x => 72 effective layers) |
| Loop gates | `0.39023, 0.2784` (learned, per band entry) |
| LoRA | rank 256 band / rank 64 outer / rank 64 router, adapters on attention, shared-expert MLP and MoE routers |
| Training | 600 steps, seq 8192, lr 8e-6 (gate lr 1e-3), BF16, grad checkpointing |
| Deployed artifact | `Qwen3.6-35B-A3B-UD-Q4_K_XL-v3-f16dense.gguf` (23 GB, F16-dense) + merged LoRA |

The adapter config, training metadata, gates and the full training log are in
[`configs/`](configs/). The engine is a patched llama.cpp exposing
`QWEN_LOOP_NATIVE=1` + `QWEN_LOOP_GATES`, with tensor-parallel dispatch of looped layers.

## Benchmarks

Base = stock `UD-Q4_K_XL`, 40 layers, **no loop, no adapter**.
Looped = native loop + V3 adapter. Both were served with the same slot shape and KV
configuration on the same engine build; only the loop env and the adapter differ.

| Benchmark | Base (stock Q4) | Looped V3 | Status |
|---|---:|---:|---|
| HumanEval (164, greedy) | **155/164 = 94.5%** | **154/164 = 93.9%** | complete |
| LiveCodeBench test6 (40, thinking) | **27/40 = 67.5%** | **35/40 = 87.5%** | complete |
| AIME 2026 (30) | **27/30 = 90.0%** | **28/30 = 93.3%** | complete |
| HMMT Feb 2026 (33) | **26/33 = 78.8%** | **28/33 = 84.8%** | complete |
| GPQA Diamond (198) | [not run] | 109/168 answered so far | ongoing |
| SuperGPQA (500 stratified) | [not run] | queued | ongoing |
| MMLU-Pro (700 stratified) | [not run] | queued | ongoing |
| Terminal-Bench 2.1 (89) | [not run] | [not run] | not started |
| SWE-bench Lite (300) | [not run] | [not run] | not started |

Raw per-problem results are in [`results/`](results/).

### Sampling protocol

| Benchmark | Max ctx/slot | Max output | Sampling |
|---|---:|---:|---|
| HumanEval | 65,536 | 8,192 | greedy |
| LCB test6 | 65,536 | 60,000 | T=0.6, top_p 0.95, top_k 20, thinking on |
| AIME 2026 | 65,536 | 60,000 | T=1.0, presence 1.5, top_p 0.95, top_k 20 |
| HMMT Feb 2026 | 65,536 | 60,000 | T=1.0, presence 1.5, top_p 0.95, top_k 20 |
| GPQA / SuperGPQA / MMLU-Pro | 65,536 | 32,768 / 16,384 | T=0.6, top_p 0.95, top_k 20 |

## Serving (local, 3x V100 16 GB)

`scripts/serve_v3.sh` runs the looped model on GPUs 1-3 with tensor parallelism,
8 slots x 64K unified q8_0 KV, F16-dense weights and flash attention:

```bash
QWEN_LOOP_NATIVE=1 QWEN_LOOP_GATES="0.39023,0.2784" \
  llama-server -m Qwen3.6-35B-A3B-UD-Q4_K_XL-v3-f16dense.gguf \
  -c 524288 -np 8 --kv-unified --kv-unified-per-slot 65536 \
  -ctk q8_0 -ctv q8_0 -fa on --split-mode tensor
```

`scripts/serve_base.sh` is the byte-for-byte identical server for the stock model
(same slots/KV/batching, no loop env, no adapter).

## Reproducing

1. Convert/duplicate the base GGUF into the looped graph: `scripts/bake_v3_gguf.py`.
2. Train the adapter: `scripts/train_lora_v3.py` (stage 3 config in `configs/train_meta.json`).
3. Merge to GGUF: `scripts/make_lora_gguf.py` / `scripts/bake_v3_gguf.py`.
4. Serve with `scripts/serve_v3.sh`, then run the evals:
   `eval_humaneval.py`, `eval_lcb.py`, `eval_math.py`, `eval_mcq.py`
   (or the slot-saturating `pipeline_runner.py`).

## Adapter weights

The adapter is published on the Hugging Face Hub:
**[SV212/Qwen3.6-35B-A3B-Looped](https://huggingface.co/SV212/Qwen3.6-35B-A3B-Looped)** —
PEFT `adapter_model.safetensors` (673 MB) plus `router_weights.safetensors` (84 MB) — **757 MB
total** (722 MiB) — with the loop gates, tokenizer and full training log. Only the final
step-600 adapter is published; the earlier step-200 checkpoint is not.
Weights are deliberately kept out of this git repo.

## Citation

If you use this model or the code in this repo, please cite it:

```bibtex
@software{viniak2026qwen36loopv3,
  author  = {Viniak, Saatvik},
  title   = {{Qwen3.6-35B-A3B Loop-V3}: Layer Looping with a Trained LoRA Adapter},
  year    = {2026},
  month   = {12},
  url     = {https://github.com/saatvik-viniak/qwen36-loop-v3},
  note    = {Adapter: https://huggingface.co/SV212/Qwen3.6-35B-A3B-Looped}
}
```

Machine-readable metadata is in [`CITATION.cff`](CITATION.cff). The base model is
`Qwen/Qwen3.6-35B-A3B` (Apache-2.0); please cite that work too.

## Hardware and cost

- Local: 3x Tesla V100-PCIE-16GB (sm_70), 78 GB RAM.
- Cloud: A100 80 GB (sm_80) for cross-checks, ~11 compute units/hour.
