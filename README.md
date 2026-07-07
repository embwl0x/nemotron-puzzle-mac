# Nemotron Puzzle Mac

Prepare NVIDIA Nemotron Labs 3 Puzzle checkpoints for Apple Silicon using MLX-LM.

This project targets `nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4`.
The checkpoint is a Nemotron-H Puzzle model with heterogeneous per-layer MoE
settings plus mixed ModelOpt FP8/NVFP4 weights. Stock MLX-LM and Ollama do not
currently load that exact layout directly.

## What This Does

- Adds an MLX-LM `model_file` adapter for `nemotron_h_puzzle`.
- Preserves Puzzle's per-layer `block_configs`.
- Decodes static ModelOpt FP8 weights to BF16 at load time.
- Repacks ModelOpt NVFP4 routed experts into MLX `uint32` lanes.
- Ignores MTP/speculative tensors for the first compatible runtime path.
- Creates a prepared model directory that can be served by `mlx_lm.server`.

## Requirements

- Apple Silicon Mac with a large unified-memory budget.
- macOS with working Metal.
- Python 3.11 or newer.
- `uv`.
- `mlx-lm >= 0.31.3`.

The 75B/A9B NVFP4 checkpoint is about 50 GB on disk. A first useful target is an
M-series Mac with 128 GB unified memory.

Install `uv` first if you do not have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Quick Start

These commands download the checkpoint, prepare an MLX-LM-compatible directory,
run a one-token smoke test, and start an OpenAI-compatible local server.

```bash
git clone https://github.com/embwl0x/nemotron-puzzle-mac.git
cd nemotron-puzzle-mac
uv sync

uv run nemotron-puzzle-mac doctor

uv run nemotron-puzzle-mac download \
  --output "$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4"

uv run nemotron-puzzle-mac prepare \
  --source "$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4" \
  --output "$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4-MLX"

uv run nemotron-puzzle-mac doctor \
  --model-dir "$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4"

uv run mlx_lm.generate \
  --model "$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4-MLX" \
  --prompt "Hello." \
  --max-tokens 1 \
  --temp 0 \
  --trust-remote-code
```

Start the server:

```bash
uv run nemotron-puzzle-mac serve \
  --model-dir "$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4-MLX" \
  --host 127.0.0.1 \
  --port 8080
```

## Hugging Face Access

If the download fails with `401`, `403`, or "Repository Not Found", open the
model page in a browser, accept any required terms, then log in:

```bash
uv run hf auth login
```

Then rerun the `download` command.

If you already downloaded the checkpoint, skip `download` and point `prepare`
at your existing directory.

## What Prepare Creates

`prepare` creates a small MLX-LM-ready model directory:

```text
$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4-MLX/
```

By default it symlinks the large safetensors files and copies only small
tokenizer/config files plus `nemotron_h_puzzle_mlx.py`. This avoids duplicating
the 50 GB checkpoint. Use `--copy-weights` only if you need a standalone model
directory and have enough disk space.

## Server Usage

Check the server model id:

```bash
curl http://127.0.0.1:8080/v1/models
```

MLX-LM reports the model id as the prepared model path. Use that exact path in
OpenAI-compatible clients. Do not replace it with a short alias unless your
client layer maps that alias back to the path.

```json
"/Users/you/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4-MLX"
```

Minimal chat request:

```bash
MODEL="$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4-MLX"

curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"$MODEL\",
    \"messages\": [{\"role\": \"user\", \"content\": \"Say ok.\"}],
    \"max_tokens\": 1,
    \"temperature\": 0
  }"
```

## Expected Local Result

On an M5 Max 128 GB MacBook Pro, a one-token `mlx_lm.generate` smoke test
completed with about 55 GB peak memory. Longer prompts and larger contexts will
use more memory.

## Troubleshooting

- `Model type nemotron_h_puzzle ...`: expected warning from Transformers when
  loading through MLX-LM's local custom model hook.
- `Repository Not Found`: usually Hugging Face auth or missing model access.
- Server tries to download your `model` name: use the exact prepared model path
  returned by `/v1/models`.
- Out of memory or heavy swapping: close other model servers and reduce context.
- Do not use Ollama for this adapter. This project is the MLX-LM Mac lane.

## Status

This is an adapter-first lane for Mac testing. It is not an NVIDIA official
runtime and it does not implement MTP/speculative decoding yet.

## License

MIT for this project. The model weights and upstream runtime dependencies keep
their own licenses.
