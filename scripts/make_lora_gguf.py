#!/usr/bin/env python3
"""Export a PEFT LoRA (trained on the looped band) to a llama.cpp GGUF LoRA.

Shapes (verified against llama-adapter.cpp):
  base tensor ne = (in, out)
  lora_a ne = (in, r)  -> numpy [r, in]   = PEFT A, no transpose
  lora_b ne = (r, out) -> numpy [out, r]  = PEFT B, no transpose

The adapter is emitted once per copy of the band, so llama.cpp applies it on
every recurrent pass.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from safetensors.torch import load_file

SUFFIX = {
    "linear_attn.in_proj_qkv": "attn_qkv",
    "linear_attn.in_proj_z": "attn_gate",
    "linear_attn.in_proj_b": "ssm_beta",
    "linear_attn.in_proj_a": "ssm_alpha",
    "linear_attn.out_proj": "ssm_out",
    "self_attn.o_proj": "attn_output",
    "self_attn.v_proj": "attn_v",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="qwen35moe")
    ap.add_argument("--band-start", type=int, default=12)
    ap.add_argument("--band-end", type=int, default=27)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--gguf-py", default="/content/llama.cpp/gguf-py")
    args = ap.parse_args()

    sys.path.insert(0, args.gguf_py)
    from gguf import GGUFWriter, GGUFValueType

    st = load_file(os.path.join(args.adapter, "adapter_model.safetensors"))
    cfg = json.load(open(os.path.join(args.adapter, "adapter_config.json")))
    r = int(cfg["r"])
    alpha = float(cfg.get("lora_alpha", r))
    print(f"rank={r} alpha={alpha} tensors={len(st)}")

    pairs = {}
    for k, v in st.items():
        m = re.search(r"layers\.(\d+)\.(.+?)\.lora_([AB])(?:\.\w+)?\.weight$", k)
        if not m:
            continue
        layer, suffix, ab = int(m.group(1)), m.group(2), m.group(3)
        if suffix.startswith("layer."):
            suffix = suffix[len("layer."):]
        if suffix not in SUFFIX:
            print("skip", k)
            continue
        pairs.setdefault((layer, suffix), {})[ab] = v.float().numpy()

    band_len = args.band_end - args.band_start + 1
    layers = sorted({l for l, _ in pairs})
    print(f"layers={layers[0]}..{layers[-1]} n={len(layers)} pairs={len(pairs)}")
    if layers[0] < args.band_start or layers[-1] > args.band_end:
        raise SystemExit("adapter layer outside band")

    w = GGUFWriter(args.out, args.arch, use_temp_file=False)
    w.add_key_value("general.type", "adapter", GGUFValueType.STRING)
    w.add_key_value("adapter.type", "lora", GGUFValueType.STRING)
    w.add_key_value("adapter.lora.alpha", alpha, GGUFValueType.FLOAT32)

    n_written = 0
    for (layer, suffix), ab in sorted(pairs.items()):
        if "A" not in ab or "B" not in ab:
            raise SystemExit(f"missing A/B for layer {layer} {suffix}")
        A, B = ab["A"], ab["B"]  # [r,in], [out,r]
        if A.shape[0] != r or B.shape[1] != r:
            raise SystemExit(f"rank mismatch {suffix} {A.shape} {B.shape}")
        base = f"blk.{layer}.{SUFFIX[suffix]}.weight"
        for p in range(args.passes):
            gl = layer + p * band_len
            name = f"blk.{gl}.{SUFFIX[suffix]}.weight"
            w.add_tensor(name + ".lora_a", np.ascontiguousarray(A))
            w.add_tensor(name + ".lora_b", np.ascontiguousarray(B))
            n_written += 2

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out}: {n_written} tensors, {os.path.getsize(args.out)/1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
