#!/usr/bin/env python3
"""Bake V3 PEFT LoRA (variable-rank r=256 band / r=64 prelude+coda) + unfrozen MoE routers
(router_weights.safetensors) directly into a 40-layer GGUF, and promote dense blk.* Q8_0
tensors to F16 for Volta FP16 Tensor Core speed (matching code200-f16dense.gguf).

Leaves all 256 routed MoE expert tensors (Q4_K/Q5_K) bit-exact untouched.
"""
import argparse
import json
import os
import re
import sys
import time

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


def resolve_scale(layer: int, suffix: str, cfg: dict, r_actual: int) -> float:
    """Resolve exact per-module lora_alpha / r scaling from PEFT adapter_config.json."""
    alpha_pat = cfg.get("alpha_pattern") or {}
    key = f"layers.{layer}.{suffix}"
    if key in alpha_pat:
        alpha = float(alpha_pat[key])
    else:
        alpha = float(cfg.get("lora_alpha", r_actual))
    return alpha / float(r_actual)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Stock 40-layer Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
    ap.add_argument("--adapter", required=True, help="Downloaded V3 PEFT dir (adapter_model + router_weights)")
    ap.add_argument("--out", required=True, help="Output F16-dense merged 40-layer GGUF")
    ap.add_argument("--f16-dense", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gguf-py", default="/home/svniak/llama.cpp-latest/gguf-py")
    args = ap.parse_args()

    if args.gguf_py and os.path.isdir(args.gguf_py):
        sys.path.insert(0, args.gguf_py)
    from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, quants

    def to_physical(layer: int, band_end: int = 27, extra_virtual: int = 32) -> int:
        # Virtual 72-layer layout: 0..11 prelude, 12..27 pass 0, 28..59 shared passes 1-2, 60..71 coda (physical 28..39)
        if layer >= band_end + 1 + extra_virtual:
            return layer - extra_virtual
        return layer

    t0 = time.time()
    st = load_file(os.path.join(args.adapter, "adapter_model.safetensors"))
    cfg = json.load(open(os.path.join(args.adapter, "adapter_config.json")))

    pairs = {}
    for k, v in st.items():
        m = re.search(r"layers\.(\d+)\.(?:layer\.)?(.+?)\.lora_([AB])(?:\.\w+)?\.weight$", k)
        if not m:
            continue
        layer, suffix, ab = int(m.group(1)), m.group(2), m.group(3)
        if suffix not in SUFFIX:
            continue
        pairs.setdefault((layer, suffix), {})[ab] = v.float().numpy()

    deltas = {}
    for (layer, suffix), ab in pairs.items():
        A, B = ab["A"], ab["B"]
        r_actual = int(A.shape[0])
        scale = resolve_scale(layer, suffix, cfg, r_actual)
        phys_layer = to_physical(layer)
        name = f"blk.{phys_layer}.{SUFFIX[suffix]}.weight"
        assert name not in deltas, f"Duplicate physical delta for {name}"
        deltas[name] = (B @ A) * scale  # [out, in]

    routers = {}
    rpath = os.path.join(args.adapter, "router_weights.safetensors")
    if os.path.exists(rpath):
        rst = load_file(rpath)
        for k, v in rst.items():
            rm = re.match(r"blk\.(\d+)\.ffn_gate_inp\.weight$", k)
            if rm:
                phys_layer = to_physical(int(rm.group(1)))
                rk = f"blk.{phys_layer}.ffn_gate_inp.weight"
            else:
                rk = k
            assert rk not in routers, f"Duplicate physical router for {rk}"
            routers[rk] = v.float().numpy()
    print(f"Prepared {len(deltas)} LoRA deltas + {len(routers)} MoE routers in {time.time()-t0:.1f}s", flush=True)

    reader = GGUFReader(args.base)
    arch = reader.fields["general.architecture"].contents()
    PSEUDO = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}
    writer = GGUFWriter(args.out, arch, use_temp_file=False)
    for key, field in reader.fields.items():
        if key in PSEUDO or key == "general.architecture":
            continue
        val = field.contents()
        vtype = field.types[0]
        sub = field.types[1] if len(field.types) > 1 else None
        writer.add_key_value(key, val, vtype, sub)

    merged_lora, merged_router, promoted_f16 = 0, 0, 0
    for t in reader.tensors:
        name = t.name
        qtype = t.tensor_type
        if name in routers:
            W = routers[name]
            assert W.shape == tuple(t.data.shape), f"router shape mismatch {name}: {W.shape} vs {t.data.shape}"
            writer.add_tensor(name, np.ascontiguousarray(W, dtype=np.float32), raw_dtype=GGMLQuantizationType.F32)
            merged_router += 1
        elif name in deltas:
            delta = deltas[name]
            if qtype == GGMLQuantizationType.F32:
                W = np.array(t.data, dtype=np.float32, copy=True)
                assert W.shape == delta.shape, f"{name}: {W.shape} != {delta.shape}"
                W += delta
                writer.add_tensor(name, W, raw_dtype=qtype)
            else:
                W = quants.dequantize(t.data, qtype).astype(np.float32)
                assert W.shape == delta.shape, f"{name}: {W.shape} != {delta.shape}"
                W += delta
                if args.f16_dense and qtype == GGMLQuantizationType.Q8_0:
                    writer.add_tensor(name, W.astype(np.float16), raw_dtype=GGMLQuantizationType.F16)
                    promoted_f16 += 1
                else:
                    writer.add_tensor(name, quants.quantize(W, qtype), raw_dtype=qtype)
            merged_lora += 1
        elif args.f16_dense and name.startswith("blk.") and qtype == GGMLQuantizationType.Q8_0 and "_exps." not in name:
            W = quants.dequantize(t.data, qtype).astype(np.float16)
            writer.add_tensor(name, W, raw_dtype=GGMLQuantizationType.F16)
            promoted_f16 += 1
        else:
            writer.add_tensor(name, t.data, raw_dtype=qtype)

    assert merged_lora == len(deltas), f"Merged {merged_lora}/{len(deltas)} LoRA tensors"
    assert merged_router == len(routers), f"Merged {merged_router}/{len(routers)} router tensors"
    print(f"Merged {merged_lora} LoRA + {merged_router} routers, promoted {promoted_f16} dense tensors to F16; writing...", flush=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    sz = os.path.getsize(args.out) / 1e9
    print(f"Wrote {args.out}: {sz:.2f} GB in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
