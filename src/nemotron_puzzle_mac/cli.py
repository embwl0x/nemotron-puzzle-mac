from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import __version__

DEFAULT_REPO = "nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4"
MODEL_FILE_NAME = "nemotron_h_puzzle_mlx.py"
REQUIRED_SHARDS = [f"model-{idx:05d}-of-00005.safetensors" for idx in range(1, 6)]
SMALL_MODEL_FILES = [
    "README.md",
    "LICENSE",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
]


class UserError(RuntimeError):
    pass


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _source_model_file() -> Path:
    return Path(__file__).resolve().with_name("model_file.py")


def validate_source(source: Path) -> dict[str, Any]:
    if not source.exists():
        raise UserError(f"Source model directory does not exist: {source}")

    config_path = source / "config.json"
    if not config_path.exists():
        raise UserError(f"Missing config.json in {source}")

    config = _load_json(config_path)
    if config.get("model_type") != "nemotron_h_puzzle":
        raise UserError(f"Expected model_type=nemotron_h_puzzle, got {config.get('model_type')!r}")

    architectures = config.get("architectures") or []
    if "NemotronHPuzzleForCausalLM" not in architectures:
        raise UserError("Expected architectures to contain NemotronHPuzzleForCausalLM")

    block_configs = config.get("block_configs") or []
    if not block_configs:
        raise UserError("Missing block_configs; this does not look like a Puzzle checkpoint")

    missing = [name for name in REQUIRED_SHARDS if not (source / name).exists()]
    if missing:
        raise UserError("Missing required safetensors shards: " + ", ".join(missing))

    if not (source / "model.safetensors.index.json").exists():
        raise UserError("Missing model.safetensors.index.json")

    moe_blocks = [b for b in block_configs if b.get("block_type") == "moe"]
    if not moe_blocks:
        raise UserError("No MoE blocks found in block_configs")

    for field in ("moe_intermediate_size", "num_experts_per_tok"):
        if any(field not in block for block in moe_blocks):
            raise UserError(f"Every MoE block must define {field}")

    return config


def _prepare_config(source_config: dict[str, Any]) -> dict[str, Any]:
    config = dict(source_config)
    config["model_file"] = MODEL_FILE_NAME
    config["num_hidden_layers"] = len(config["block_configs"])
    config["architectures"] = ["NemotronHPuzzleForCausalLM"]
    config["model_type"] = "nemotron_h_puzzle"
    config.pop("quantization", None)
    config.pop("quantization_config", None)
    config["mlx_puzzle_adapter"] = {
        "package": "nemotron-puzzle-mac",
        "version": __version__,
        "notes": [
            "MTP tensors are present but ignored by the first MLX-LM adapter.",
            "ModelOpt FP8 weights are decoded to BF16 at load time.",
            "ModelOpt NVFP4 routed experts are repacked to MLX uint32 lanes at load time.",
        ],
    }
    return config


def _link_or_copy(src: Path, dst: Path, copy: bool, force: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if not force:
            return
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()

    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


def prepare(args: argparse.Namespace) -> int:
    source = Path(args.source).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    config = validate_source(source)

    output.mkdir(parents=True, exist_ok=True)

    for name in SMALL_MODEL_FILES:
        src = source / name
        if src.exists():
            shutil.copy2(src, output / name)

    for name in REQUIRED_SHARDS + ["mtp.safetensors"]:
        src = source / name
        if src.exists():
            _link_or_copy(src, output / name, copy=args.copy_weights, force=args.force)

    shutil.copy2(_source_model_file(), output / MODEL_FILE_NAME)
    _write_json(output / "config.json", _prepare_config(config))

    print(f"Prepared MLX-LM model directory: {output}")
    print()
    print("Serve with:")
    print(f"  mlx_lm.server --model {output} --host 127.0.0.1 --port 8080 --trust-remote-code")
    print()
    print("Smoke test with:")
    print(
        f"  mlx_lm.generate --model {output} --prompt 'Write one sentence.' "
        "--max-tokens 8 --trust-remote-code"
    )
    return 0


def download(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    destination = Path(args.output).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=args.repo,
        local_dir=destination,
        local_dir_use_symlinks=False,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "tokenizer*",
            "special_tokens_map.json",
            "chat_template.jinja",
            "README.md",
            "LICENSE",
            "model*.safetensors",
            "mtp.safetensors",
            "configuration_*.py",
            "modeling_*.py",
        ],
    )
    print(f"Downloaded {args.repo} to {destination}")
    return 0


def doctor(args: argparse.Namespace) -> int:
    source = Path(args.model_dir).expanduser().resolve() if args.model_dir else None
    print(f"nemotron-puzzle-mac {__version__}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"Machine: {platform.machine()}")

    try:
        import mlx.core as mx

        print(f"MLX Metal available: {mx.metal.is_available()}")
    except Exception as exc:
        print(f"MLX import failed: {exc}")
        return 1

    try:
        import mlx_lm  # noqa: F401

        print("mlx-lm import: ok")
    except Exception as exc:
        print(f"mlx-lm import failed: {exc}")
        return 1

    if source:
        config = validate_source(source)
        block_counts: dict[str, int] = {}
        for block in config["block_configs"]:
            block_counts[block["block_type"]] = block_counts.get(block["block_type"], 0) + 1
        print(f"Model directory: {source}")
        print(f"Blocks: {block_counts}")
        print("Source validation: ok")

    return 0


def serve(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir).expanduser().resolve()
    server_bin = shutil.which("mlx_lm.server")
    if server_bin:
        command = [server_bin]
    else:
        command = [sys.executable, "-m", "mlx_lm.server"]
    command.extend(
        [
            "--model",
            str(model_dir),
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--trust-remote-code",
        ]
    )
    print("Starting:", " ".join(command))
    return subprocess.call(command)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nemotron-puzzle-mac",
        description="Prepare NVIDIA Nemotron Labs 3 Puzzle checkpoints for MLX-LM on Apple Silicon.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_download = sub.add_parser("download", help="Download the HF checkpoint")
    p_download.add_argument("--repo", default=DEFAULT_REPO)
    p_download.add_argument("--output", required=True)
    p_download.set_defaults(func=download)

    p_prepare = sub.add_parser("prepare", help="Create an MLX-LM-ready model directory")
    p_prepare.add_argument("--source", required=True)
    p_prepare.add_argument("--output", required=True)
    p_prepare.add_argument("--copy-weights", action="store_true", help="Copy weights instead of symlinking")
    p_prepare.add_argument("--force", action="store_true", help="Replace existing output files")
    p_prepare.set_defaults(func=prepare)

    p_doctor = sub.add_parser("doctor", help="Check local runtime and optional checkpoint layout")
    p_doctor.add_argument("--model-dir")
    p_doctor.set_defaults(func=doctor)

    p_serve = sub.add_parser("serve", help="Start mlx_lm.server for a prepared directory")
    p_serve.add_argument("--model-dir", required=True)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", default=8080, type=int)
    p_serve.set_defaults(func=serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except UserError as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
