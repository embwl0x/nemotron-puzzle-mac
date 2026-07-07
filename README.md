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
- `uv` recommended.
- `mlx-lm >= 0.31.3`.

The 75B/A9B NVFP4 checkpoint is about 50 GB on disk. A first useful target is an
M-series Mac with 128 GB unified memory.

## Install

```bash
git clone https://github.com/YOUR_ORG/nemotron-puzzle-mac.git
cd nemotron-puzzle-mac
uv sync
```

## Download

```bash
uv run nemotron-puzzle-mac download \
  --output "$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4"
```

If you already downloaded the model, skip this step.

## Prepare

```bash
uv run nemotron-puzzle-mac prepare \
  --source "$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4" \
  --output "$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4-MLX"
```

By default, `prepare` symlinks the large safetensors files and copies the small
tokenizer/config files. Use `--copy-weights` only if you need a standalone model
directory and have enough disk space.

## Serve

```bash
uv run nemotron-puzzle-mac serve \
  --model-dir "$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4-MLX" \
  --host 127.0.0.1 \
  --port 8080
```

You can also call MLX-LM directly:

```bash
uv run mlx_lm.server \
  --model "$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4-MLX" \
  --host 127.0.0.1 \
  --port 8080 \
  --trust-remote-code
```

The OpenAI-compatible model id is the prepared model path returned by
`/v1/models`, for example:

```json
"/Users/you/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4-MLX"
```

## Smoke Test

```bash
uv run mlx_lm.generate \
  --model "$HOME/Models/Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4-MLX" \
  --prompt "Hello." \
  --max-tokens 1 \
  --temp 0 \
  --trust-remote-code
```

## Status

This is an adapter-first lane for Mac testing. It is not an NVIDIA official
runtime and it does not implement MTP/speculative decoding yet.

## License

MIT for this project. The model weights and upstream runtime dependencies keep
their own licenses.
