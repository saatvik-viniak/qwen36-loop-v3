# Publishing

## Hugging Face — `SV212/Qwen3.6-35B-A3B-Looped` (uploaded)

Published (public) at <https://huggingface.co/SV212/Qwen3.6-35B-A3B-Looped>.
The bundle used for the upload lives at `/tmp/opencode/hf-publish/sv212-qwen36-looped/` (about 1.2 GB).
It contains:

| File | Size | What |
|---|---:|---|
| `adapter_model.safetensors` | 642 MB | PEFT LoRA (band r256, outer r64, router r64) |
| `router_weights.safetensors` | 81 MB | unfrozen MoE router deltas |
| `adapter_config.json` | 16 KB | PEFT config |
| `gates.txt` | 15 B | learned loop gates `0.39023,0.2784` |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | 20 MB | tokenizer carried with the adapter |
| `train_log.jsonl`, `train_meta.json` | 74 KB | full training log and stage-3 config |
| `code-step200-lora-p1.gguf` | 467 MB | GGUF LoRA for llama.cpp (`--lora`) |
| `README.md` | — | model card |

The default token on this box is read-only; a Write token was supplied for the upload. To re-upload:

```bash
HF_TOKEN=<write-token> python3 - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("SV212/Qwen3.6-35B-A3B-Looped", repo_type="model", private=False, exist_ok=True)
api.upload_folder(
    folder_path="/tmp/opencode/hf-publish/sv212-qwen36-looped",
    repo_id="SV212/Qwen3.6-35B-A3B-Looped",
    repo_type="model",
    commit_message="Loop-V3 adapter, router deltas, loop gates and GGUF LoRA",
)
print("https://huggingface.co/SV212/Qwen3.6-35B-A3B-Looped")
PY
```

A write token can be minted at <https://huggingface.co/settings/tokens> (type: *Write*).
The 23 GB merged F16-dense GGUF is **not** uploaded to the Hub; it lives on the local/NAS copy.

## GitHub — `saatvik-viniak/qwen36-loop-v3`

Public repo with the method, scripts, configs and raw per-problem results. No weights
(GitHub is not a model host); the adapter is on the Hub.

## NAS

Weights and the full GGUF set are archived at
`\\10.0.0.114\docker\llm-models\qwen36-loop-native\` (SMB, 1:1 with the local model dir).
