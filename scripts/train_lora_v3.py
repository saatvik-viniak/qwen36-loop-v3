#!/usr/bin/env python3
"""LoRA-train V3 on looped Qwen3.6-35B-A3B (T=3 native-compatible, BF16, chunked CE):
  - Warm-starts band 12..27 dense LoRA (r=256) from B200 (code-step200-peft)
  - Expands LoRA to MoE router (mlp.gate, r=64) across all 40 layers
  - Expands LoRA to Prelude (0..11) and Coda (28..39) dense modules (r=64)
  - Supervises ALL assistant turns in multi-turn agent trajectories (masks user/system/tool outputs)
  - Uses dedicated FP32 AdamW (lr=1e-2) for prelude-restart loop gates g1, g2
"""
import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import IterableDataset, DataLoader


BAND_DENSE_MODS = (
    r"linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"
    r"|self_attn\.(o_proj|v_proj)"
    r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj)"
)


def build_lora_config(bs: int, be: int, band_rank: int, outer_rank: int, router_rank: int):
    from peft import LoraConfig

    # Target all 40 layers' dense nn.Linear modules (mlp.gate is Qwen3_5MoeTopKRouter, unfrozen separately)
    target_regex = rf".*layers\.\d+\.({BAND_DENSE_MODS})$"

    # Build explicit rank_pattern & alpha_pattern so:
    # - band 12..27 dense modules get band_rank (256, matches B200 warm-start!)
    # - prelude 0..11 & coda 28..39 dense modules get outer_rank (64)
    rank_pattern = {}
    alpha_pattern = {}
    band_suffixes = [
        "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
        "linear_attn.in_proj_b", "linear_attn.in_proj_a", "linear_attn.out_proj",
        "self_attn.o_proj", "self_attn.v_proj",
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
    ]
    for l in range(bs, be + 1):
        for suf in band_suffixes:
            pat = f"layers.{l}.{suf}"
            rank_pattern[pat] = band_rank
            alpha_pattern[pat] = band_rank

    return LoraConfig(
        r=outer_rank,
        lora_alpha=outer_rank,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_regex,
    )


def patch_loop(model, bs: int, be: int, passes: int):
    lm = model.model.language_model
    old = list(lm.layers)
    n = len(old)
    if be >= n:
        raise SystemExit(f"band end {be} >= n_layers {n}")
    band = old[bs:be + 1]
    new = old[:be + 1] + band * (passes - 1) + old[be + 1:]
    lm.layers = torch.nn.ModuleList(new)

    types = list(lm.config.layer_types)
    new_types = types[:be + 1] + types[bs:be + 1] * (passes - 1) + types[be + 1:]
    lm.config.num_hidden_layers = len(new)
    lm.config.layer_types = new_types
    model.config.text_config.num_hidden_layers = len(new)
    model.config.text_config.layer_types = new_types
    print(f"looped: {n} -> {len(new)} layers, band {bs}..{be} x{passes}", flush=True)
    return len(new)


def install_fast_moe(model) -> int:
    import types
    seen, n = set(), 0
    for layer in model.model.language_model.layers:
        moe = getattr(layer, "mlp", None)
        experts = getattr(moe, "experts", None)
        if experts is None or id(experts) in seen:
            continue
        seen.add(id(experts))
        with torch.no_grad():
            experts.gate_up_proj = torch.nn.Parameter(
                experts.gate_up_proj.transpose(1, 2).contiguous())
            experts.down_proj = torch.nn.Parameter(
                experts.down_proj.transpose(1, 2).contiguous())

        def fast_forward(self, x, idx, w):
            T, H = x.shape
            K = idx.shape[1]
            E = self.num_experts
            flat = idx.reshape(-1).to(torch.int64)
            order = torch.argsort(flat)
            counts = torch.bincount(flat, minlength=E)
            offs = counts.cumsum(0).to(torch.int32)
            tok = torch.div(order, K, rounding_mode="floor")
            xs = x[tok]
            gu = torch._grouped_mm(xs, self.gate_up_proj, offs)
            gate, up = gu.chunk(2, dim=-1)
            act = self.act_fn(gate) * up
            out = torch._grouped_mm(act, self.down_proj, offs)
            scale = w.reshape(-1)[order].unsqueeze(-1).to(out.dtype)
            y = torch.zeros_like(x).index_add(0, tok, out * scale)
            return y

        experts.forward = types.MethodType(fast_forward, experts)
        n += 1
    print(f"fast moe installed on {n} expert modules", flush=True)
    return n


def save_adapter(model, out: str):
    import re
    from safetensors.torch import save_file
    os.makedirs(out, exist_ok=True)
    sd = {n.replace(".default", ""): p.detach().to("cpu")
          for n, p in model.named_parameters() if "lora_" in n}
    save_file(sd, os.path.join(out, "adapter_model.safetensors"))
    model.peft_config["default"].save_pretrained(out)
    # Also save unfrozen MoE router weights (deduplicated to physical 0..39 layers)
    rsd = {}
    seen_ids = set()
    for n, p in model.named_parameters():
        if p.requires_grad and "mlp.gate.weight" in n and id(p) not in seen_ids:
            seen_ids.add(id(p))
            m = re.search(r"layers\.(\d+)\.", n)
            if m:
                rsd[f"blk.{m.group(1)}.ffn_gate_inp.weight"] = p.detach().to("cpu", dtype=torch.float32)
    if rsd:
        save_file(rsd, os.path.join(out, "router_weights.safetensors"))


def warm_start_partial(model, adapter_dir: str):
    """Load matching LoRA A/B weights from an existing PEFT checkpoint; leave newly added targets zero-init."""
    import re
    from safetensors.torch import load_file
    def norm_key(k: str) -> str:
        k = k.replace(".default", "")
        k = re.sub(r"(layers\.\d+)\.layer\.", r"\1.", k)
        return k
    src = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    dst = {norm_key(n): p for n, p in model.named_parameters() if "lora_" in n}
    loaded, skipped = 0, 0
    with torch.no_grad():
        for k, v in src.items():
            kn = norm_key(k)
            if kn in dst and dst[kn].shape == v.shape:
                dst[kn].copy_(v.to(device=dst[kn].device, dtype=dst[kn].dtype))
                loaded += 1
            else:
                skipped += 1
    print(f"warm-start from {adapter_dir}: loaded={loaded}/{len(src)} skipped={skipped} total_lora_params={len(dst)}",
          flush=True)
    if loaded != len(src):
        missing = [k for k in src if norm_key(k) not in dst][:5]
        raise RuntimeError(f"Warm-start loaded {loaded}/{len(src)}! Missing sample: {missing}")


class MultiTurnAssistantDataset(IterableDataset):
    """Supervises ALL assistant turns in Qwen3.6 ChatML format (<|im_start|>assistant\\n ... <|im_end|>\\n)."""
    def __init__(self, path, tok, seq_len, max_samples=None):
        self.path, self.tok, self.seq_len = path, tok, seq_len
        self.max_samples = max_samples
        self.asst_prefix = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.im_end_id = tok.encode("<|im_end|>", add_special_tokens=False)[0]
        self.nl_id = tok.encode("\n", add_special_tokens=False)[0]

    def __iter__(self):
        n = 0
        with open(self.path) as f:
            for line in f:
                if self.max_samples and n >= self.max_samples:
                    break
                row = json.loads(line)
                item = self.build(row)
                if item is None:
                    continue
                n += 1
                yield item

    def build(self, row):
        msgs = row.get("messages")
        if not (isinstance(msgs, list) and len(msgs) >= 2):
            return None
        try:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        except Exception:
            return None
        ids = self.tok(text, truncation=True, max_length=self.seq_len,
                       return_attention_mask=False)["input_ids"]
        L = len(ids)
        if L < 64:
            return None

        labels = [-100] * L
        plen = len(self.asst_prefix)
        i = 0
        while i <= L - plen:
            if ids[i:i + plen] == self.asst_prefix:
                j = i + plen
                while j < L:
                    labels[j] = ids[j]
                    if ids[j] == self.im_end_id:
                        if j + 1 < L and ids[j + 1] == self.nl_id:
                            labels[j + 1] = ids[j + 1]
                            j += 1
                        break
                    j += 1
                i = j + 1
            else:
                i += 1

        n_sup = sum(1 for x in labels if x != -100)
        if n_sup < 32:
            return None
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    L = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, x in enumerate(batch):
        k = len(x["input_ids"])
        ids[i, :k] = torch.tensor(x["input_ids"])
        lab[i, :k] = torch.tensor(x["labels"])
        att[i, :k] = 1
    return ids, lab, att


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/content/hf-model")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--band-start", type=int, default=12)
    ap.add_argument("--band-end", type=int, default=27)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--band-rank", type=int, default=256)
    ap.add_argument("--outer-rank", type=int, default=64)
    ap.add_argument("--router-rank", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--gate-lr", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--ce-chunk", type=int, default=512)
    ap.add_argument("--grad-ckpt", action="store_true", default=True)
    ap.add_argument("--gate-init", type=float, default=0.5)
    ap.add_argument("--init-gates", default="", help="comma-separated initial gate values e.g. 0.403,0.303")
    ap.add_argument("--init-adapter", default="")
    ap.add_argument("--step-offset", type=int, default=0, help="step offset when appending Stage 2 to existing log")
    ap.add_argument("--log-dir", default="", help="optional separate dir for train_log.jsonl & train_meta.json")
    ap.add_argument("--stage-label", default="Training", help="stage label for live dashboard")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    from transformers import AutoTokenizer, Qwen3_5MoeForConditionalGeneration
    from peft import get_peft_model

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    t0 = time.time()
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        args.base, device_map={"": 0}, dtype=torch.bfloat16)
    print(f"model loaded in {(time.time()-t0)/60:.1f} min, "
          f"vram {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)
    model.config.use_cache = False
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    n_layers = patch_loop(model, args.band_start, args.band_end, args.passes)
    install_fast_moe(model)

    lcfg = build_lora_config(args.band_start, args.band_end, args.band_rank, args.outer_rank, args.router_rank)
    model = get_peft_model(model, lcfg)

    # Unfreeze MoE router weights (mlp.gate.weight) directly with gentle LR (shared across loop passes!)
    n_router = 0
    seen_r = set()
    for n, p in model.named_parameters():
        if n.endswith("mlp.gate.weight") and id(p) not in seen_r:
            p.requires_grad_(True)
            seen_r.add(id(p))
            n_router += 1
    print(f"unfroze {n_router} physical MoE router tensors (mlp.gate.weight)", flush=True)
    model.print_trainable_parameters()

    # Verify rank distribution
    r_counts = {}
    for n, p in model.named_parameters():
        if "lora_A" in n:
            r_counts[p.shape[0]] = r_counts.get(p.shape[0], 0) + 1
    print(f"LoRA A modules by rank: {r_counts}", flush=True)

    if args.init_adapter:
        warm_start_partial(model, args.init_adapter)
        rpath = os.path.join(args.init_adapter, "router_weights.safetensors")
        if os.path.exists(rpath):
            import re as _re
            from safetensors.torch import load_file as _lf
            rsd = _lf(rpath)
            r_loaded = 0
            seen_r2 = set()
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n.endswith("mlp.gate.weight") and id(p) not in seen_r2:
                        seen_r2.add(id(p))
                        m = _re.search(r"layers\.(\d+)\.", n)
                        if m and f"blk.{m.group(1)}.ffn_gate_inp.weight" in rsd:
                            v = rsd[f"blk.{m.group(1)}.ffn_gate_inp.weight"]
                            p.copy_(v.to(device=p.device, dtype=p.dtype))
                            r_loaded += 1
            print(f"warm-start routers from {rpath}: loaded={r_loaded}/{len(rsd)}", flush=True)

    # Prelude-restart scalar loop gates with dedicated FP32 AdamW
    gate_store = {}
    _lm = model.base_model.model.model.language_model
    _layers = list(_lm.layers)
    _bs, _be = args.band_start, args.band_end
    _blen = _be - _bs + 1
    if args.init_gates:
        g_inits = [float(x) for x in args.init_gates.split(",")]
    else:
        g_inits = [args.gate_init] * (args.passes - 1)
    gate_params = torch.nn.ParameterList(
        [torch.nn.Parameter(torch.tensor(math.log(gv / (1.0 - gv)), dtype=torch.float32, device=model.device))
         for gv in g_inits])
    model.add_module("loop_gates", gate_params)

    class _Start(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer
        def forward(self, hidden_states, *a, **kw):
            gate_store["h0"] = hidden_states
            return self.layer(hidden_states, *a, **kw)

    class _Blend(torch.nn.Module):
        def __init__(self, layer, gate):
            super().__init__()
            self.layer = layer
            self.gate = gate
        def forward(self, hidden_states, *a, **kw):
            h0 = gate_store["h0"]
            g = torch.sigmoid(self.gate).to(hidden_states.dtype)
            hidden_states = h0 + g * (hidden_states - h0)
            return self.layer(hidden_states, *a, **kw)

    _layers[_bs] = _Start(_layers[_bs])
    for _k in range(1, args.passes):
        _idx = _bs + _k * _blen
        if _idx < len(_layers):
            _layers[_idx] = _Blend(_layers[_idx], gate_params[_k - 1])
    _lm.layers = torch.nn.ModuleList(_layers)

    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.train()

    ds = MultiTurnAssistantDataset(args.data, tok, args.seq_len)
    dl = DataLoader(ds, batch_size=1, collate_fn=lambda b: collate(b, tok.pad_token_id), num_workers=0)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    router_params = [p for n, p in model.named_parameters() if p.requires_grad and n.endswith("mlp.gate.weight")]
    gate_param_list = list(gate_params.parameters())
    param_groups = [
        {"params": lora_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.01},
        {"params": router_params, "lr": args.lr * 0.25, "base_lr": args.lr * 0.25, "weight_decay": 0.0},
    ]
    try:
        from bitsandbytes.optim import PagedAdamW8bit
        opt_lora = PagedAdamW8bit(param_groups)
        print("lora+router optimizer: PagedAdamW8bit", flush=True)
    except Exception:
        opt_lora = AdamW(param_groups)
        print("lora+router optimizer: AdamW", flush=True)
    opt_gate = AdamW(gate_param_list, lr=args.gate_lr, weight_decay=0.0)
    print(f"gate optimizer: FP32 AdamW lr={args.gate_lr}", flush=True)

    def lr_scale(step):
        if step < args.warmup:
            return (step + 1) / max(1, args.warmup)
        p = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    log_dir = args.log_dir or args.out
    os.makedirs(log_dir, exist_ok=True)

    def write_meta(stage, cur_step):
        meta = vars(args) | {
            "n_layers": n_layers,
            "stage": stage,
            "total_steps": args.steps + args.step_offset,
            "current_step": cur_step + args.step_offset,
            "loop_gates": [round(float(torch.sigmoid(g).detach()), 5) for g in gate_params],
            "note": "Stage 2 Hard-Code & Olympiad Cooldown (854 unseen rows)" if args.step_offset > 0 else "B200 warm-start + MoE router + Prelude/Coda (r64) + multi-turn agent/code/math mix",
        }
        with open(os.path.join(log_dir, "train_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        if log_dir != args.out:
            with open(os.path.join(args.out, "train_meta.json"), "w") as f:
                json.dump(meta, f, indent=2)

    write_meta(args.stage_label, 0)

    log = open(os.path.join(log_dir, "train_log.jsonl"), "a")
    step, micro, t_start = 0, 0, time.time()
    tokens_since, step_loss_sum, step_micros = 0, 0.0, 0
    opt_lora.zero_grad(set_to_none=True)
    opt_gate.zero_grad(set_to_none=True)

    inner = model.base_model.model
    lm_head = inner.lm_head

    while step < args.steps:
        for ids, labels, att in dl:
            ids = ids.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)
            att = att.cuda(non_blocking=True)

            out = inner.model(input_ids=ids, attention_mask=att, use_cache=False)
            hidden = out.last_hidden_state
            tgt = labels[:, 1:]
            n_tok = int((tgt != -100).sum().item())
            if n_tok == 0:
                continue

            h = hidden.detach().requires_grad_(True)
            scale = 1.0 / float(n_tok * args.grad_accum)
            loss_sum = 0.0
            L = hidden.size(1)
            for s in range(0, L - 1, args.ce_chunk):
                e = min(s + args.ce_chunk, L - 1)
                logits = lm_head(h[:, s:e, :]).float()
                t = tgt[:, s:e]
                lc = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                     t.reshape(-1), ignore_index=-100, reduction="sum")
                (lc * scale).backward()
                loss_sum += float(lc.detach())
            torch.autograd.backward(hidden, h.grad)

            micro += 1
            tokens_since += int(att.sum())
            step_loss_sum += loss_sum / n_tok
            step_micros += 1

            if micro % args.grad_accum == 0:
                sc = lr_scale(step)
                for g in opt_lora.param_groups:
                    g["lr"] = g["base_lr"] * sc
                for g in opt_gate.param_groups:
                    g["lr"] = args.gate_lr * sc
                torch.nn.utils.clip_grad_norm_(lora_params + router_params, 1.0)
                torch.nn.utils.clip_grad_norm_(gate_param_list, 1.0)
                opt_lora.step()
                opt_gate.step()
                opt_lora.zero_grad(set_to_none=True)
                opt_gate.zero_grad(set_to_none=True)
                step += 1
                dt = time.time() - t_start
                tps = tokens_since / max(1e-9, dt)
                loss_mean = step_loss_sum / max(1, step_micros)
                gvals = [round(float(torch.sigmoid(g).detach()), 4) for g in gate_params]
                rec = {
                    "step": step + args.step_offset,
                    "loss": round(loss_mean, 4),
                    "lr": round(args.lr * sc, 7),
                    "tok_s": round(tps, 1),
                    "step_sec": round(dt, 1),
                    "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                    "gates": gvals,
                }
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                tokens_since, step_loss_sum, step_micros = 0, 0.0, 0
                t_start = time.time()

                if step % args.save_every == 0 or step == args.steps:
                    ck = os.path.join(args.out, f"step{step + args.step_offset}")
                    save_adapter(model, ck)
                    write_meta(args.stage_label, step)
                    print(f"saved {ck}", flush=True)
                if step >= args.steps:
                    break

    save_adapter(model, os.path.join(args.out, "final"))
    tok.save_pretrained(os.path.join(args.out, "final"))
    write_meta("Completed", step)
    print("TRAIN_V3_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
