from __future__ import annotations

import json
from pathlib import Path

from nemotron_puzzle_mac.cli import MODEL_FILE_NAME, _prepare_config, validate_source


def _write_json(path: Path, data: dict):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_prepare_config_adds_model_file_and_strips_quantization():
    source = {
        "architectures": ["NemotronHPuzzleForCausalLM"],
        "model_type": "nemotron_h_puzzle",
        "block_configs": [{"block_type": "mamba"}, {"block_type": "moe", "moe_intermediate_size": 1280, "num_experts_per_tok": 4}],
        "quantization_config": {"quant_method": "modelopt"},
    }
    prepared = _prepare_config(source)
    assert prepared["model_file"] == MODEL_FILE_NAME
    assert prepared["num_hidden_layers"] == 2
    assert "quantization_config" not in prepared
    assert "mlx_puzzle_adapter" in prepared


def test_validate_source_accepts_expected_layout(tmp_path: Path):
    config = {
        "architectures": ["NemotronHPuzzleForCausalLM"],
        "model_type": "nemotron_h_puzzle",
        "block_configs": [
            {"block_type": "mamba"},
            {"block_type": "moe", "moe_intermediate_size": 1280, "num_experts_per_tok": 4},
        ],
    }
    _write_json(tmp_path / "config.json", config)
    _write_json(tmp_path / "model.safetensors.index.json", {"weight_map": {}})
    for idx in range(1, 6):
        (tmp_path / f"model-{idx:05d}-of-00005.safetensors").write_bytes(b"")

    assert validate_source(tmp_path)["model_type"] == "nemotron_h_puzzle"

