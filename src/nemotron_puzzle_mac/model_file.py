"""MLX-LM custom model file for Nemotron-H Puzzle checkpoints.

This module is copied into a prepared model directory and loaded by MLX-LM via
``config.json``'s ``model_file`` hook. It intentionally depends on MLX-LM's
existing Nemotron-H implementation for attention, Mamba, dense MLP, and cache
behavior, then adds Puzzle's heterogeneous per-layer MoE configuration plus
ModelOpt FP8/NVFP4 weight handling.
"""

from dataclasses import dataclass, replace
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.nemotron_h import (
    ArraysCache,
    KVCache,
    MambaRMSNormGated as _MambaRMSNormGated,  # imported to keep MLX-LM registration stable
    ModelArgs as _NemotronHArgs,
    MoEGate,
    NemotronHAttention,
    NemotronHMLP,
    NemotronHMamba2Mixer,
    create_attention_mask,
    create_ssm_mask,
)


def _e4m3fn_lut() -> mx.array:
    values: list[float] = []
    for byte in range(256):
        sign = -1.0 if byte & 0x80 else 1.0
        exponent = (byte >> 3) & 0x0F
        mantissa = byte & 0x07
        if exponent == 0:
            value = 0.0 if mantissa == 0 else (mantissa / 8.0) * (2.0**-6)
        elif exponent == 0x0F and mantissa == 0x07:
            value = float("nan")
        else:
            value = (1.0 + mantissa / 8.0) * (2.0 ** (exponent - 7))
        values.append(sign * value)
    return mx.array(values, dtype=mx.float32)


_F8_E4M3FN_LUT = _e4m3fn_lut()


def _decode_e4m3fn(raw: mx.array, scale: mx.array | float = 1.0) -> mx.array:
    return (_F8_E4M3FN_LUT[raw.astype(mx.uint32)] * scale).astype(mx.bfloat16)


def _pack_nvfp4_u8_to_u32(weight: mx.array) -> mx.array:
    if weight.shape[-1] % 4 != 0:
        raise ValueError(f"NVFP4 packed last dimension must be divisible by 4: {weight.shape}")
    lanes = weight.reshape(*weight.shape[:-1], weight.shape[-1] // 4, 4).astype(mx.uint32)
    return lanes[..., 0] | (lanes[..., 1] << 8) | (lanes[..., 2] << 16) | (lanes[..., 3] << 24)


@dataclass
class ModelArgs(_NemotronHArgs):
    block_configs: Optional[list[dict[str, Any]]] = None
    mtp_block_configs: Optional[list[dict[str, Any]]] = None
    model_file: Optional[str] = None

    _block_type_to_char = {"mamba": "M", "attention": "*", "moe": "E", "mlp": "-"}

    def __post_init__(self):
        if self.block_configs:
            self.layers_block_type = [block["block_type"] for block in self.block_configs]
            self.hybrid_override_pattern = [
                self._block_type_to_char[block_type] for block_type in self.layers_block_type
            ]
            self.num_hidden_layers = len(self.block_configs)
        super().__post_init__()

    def args_for_layer(self, layer_idx: int) -> tuple["ModelArgs", str]:
        if not self.block_configs:
            block_type = self.hybrid_override_pattern[layer_idx]
            return self, block_type

        block_config = dict(self.block_configs[layer_idx])
        block_type_name = block_config.pop("block_type")
        block_type = self._block_type_to_char[block_type_name]
        return replace(self, **block_config), block_type


class ModelOptNVFP4SwitchLinear(nn.Module):
    """Gathered quantized linear with ModelOpt NVFP4 global-scale support."""

    def __init__(self, input_dims: int, output_dims: int, num_experts: int):
        super().__init__()
        if input_dims % 16 != 0:
            raise ValueError(f"NVFP4 input dimension must be divisible by 16: {input_dims}")
        self.weight = mx.zeros((num_experts, output_dims, input_dims // 8), dtype=mx.uint32)
        self.scales = mx.zeros((num_experts, output_dims, input_dims // 16), dtype=mx.uint8)
        self.global_scale = mx.ones((num_experts,), dtype=mx.float32)
        self.group_size = 16
        self.bits = 4
        self.mode = "nvfp4"
        self.freeze()

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        out = mx.gather_qmm(
            x,
            self["weight"],
            self["scales"],
            None,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=False,
        )
        scale = mx.expand_dims(self["global_scale"][indices], (-1, -2))
        return out * scale.astype(out.dtype)


class ModelOptNVFP4SwitchMLP(nn.Module):
    def __init__(self, input_dims: int, hidden_dims: int, num_experts: int):
        super().__init__()
        self.fc1 = ModelOptNVFP4SwitchLinear(input_dims, hidden_dims, num_experts)
        self.fc2 = ModelOptNVFP4SwitchLinear(hidden_dims, input_dims, num_experts)
        self.activation = nn.ReLU2()

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        x = self.fc1(x, indices)
        x = self.activation(x)
        x = self.fc2(x, indices)
        return x.squeeze(-2)


class NemotronHPuzzleMoE(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.config = config
        self.moe_latent_size = config.moe_latent_size
        expert_input_dim = config.moe_latent_size or config.hidden_size
        self.switch_mlp = ModelOptNVFP4SwitchMLP(
            expert_input_dim,
            config.moe_intermediate_size,
            config.n_routed_experts,
        )
        self.gate = MoEGate(config)
        if config.n_shared_experts is not None:
            self.shared_experts = NemotronHMLP(
                config,
                intermediate_size=config.moe_shared_expert_intermediate_size,
            )
        if config.moe_latent_size is not None:
            self.fc1_latent_proj = nn.Linear(
                config.hidden_size, config.moe_latent_size, bias=config.mlp_bias
            )
            self.fc2_latent_proj = nn.Linear(
                config.moe_latent_size, config.hidden_size, bias=config.mlp_bias
            )

    def __call__(self, x: mx.array) -> mx.array:
        residuals = x
        inds, scores = self.gate(x)

        if self.moe_latent_size is not None:
            x = self.fc1_latent_proj(x)

        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)

        if self.moe_latent_size is not None:
            y = self.fc2_latent_proj(y)

        if self.config.n_shared_experts is not None:
            y = y + self.shared_experts(residuals)
        return y


class NemotronHPuzzleBlock(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        layer_args, block_type = args.args_for_layer(layer_idx)
        self.norm = nn.RMSNorm(layer_args.hidden_size, eps=layer_args.layer_norm_epsilon)
        self.block_type = block_type

        if block_type == "M":
            self.mixer = NemotronHMamba2Mixer(layer_args)
        elif block_type == "*":
            self.mixer = NemotronHAttention(layer_args)
        elif block_type == "-":
            self.mixer = NemotronHMLP(layer_args)
        elif block_type == "E":
            self.mixer = NemotronHPuzzleMoE(layer_args)
        else:
            raise ValueError(f"Unsupported Puzzle block type {block_type!r} at layer {layer_idx}")

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None, cache: Optional[Any] = None):
        hidden_states = self.norm(x)
        if self.block_type in ("M", "*"):
            hidden_states = self.mixer(hidden_states, mask=mask, cache=cache)
        else:
            hidden_states = self.mixer(hidden_states)
        return x + hidden_states


class NemotronHPuzzleModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embeddings = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [NemotronHPuzzleBlock(args, idx) for idx in range(args.num_hidden_layers)]
        self.norm_f = nn.RMSNorm(args.hidden_size, eps=args.layer_norm_epsilon)
        self.fa_idx = 0
        self.ssm_idx = 0
        for block_type in args.hybrid_override_pattern:
            if block_type == "*":
                break
            if block_type == "M":
                self.fa_idx += 1
        for block_type in args.hybrid_override_pattern:
            if block_type == "*":
                self.ssm_idx += 1
            elif block_type == "M":
                break

    def __call__(self, inputs: mx.array, cache: Optional[Any] = None):
        hidden_states = self.embeddings(inputs)
        if cache is None:
            cache = [None] * len(self.layers)

        attn_mask = create_attention_mask(hidden_states, cache[self.fa_idx])
        ssm_mask = create_ssm_mask(hidden_states, cache[self.ssm_idx])

        cache_counter = 0
        for layer in self.layers:
            if layer.block_type in ("M", "*"):
                layer_cache = cache[cache_counter]
                cache_counter += 1
            else:
                layer_cache = None
            mask = attn_mask if layer.block_type == "*" else ssm_mask
            hidden_states = layer(hidden_states, mask=mask, cache=layer_cache)

        return self.norm_f(hidden_states)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.backbone = NemotronHPuzzleModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.model_type = args.model_type

    @property
    def layers(self):
        return self.backbone.layers

    def __call__(self, inputs: mx.array, cache: Optional[Any] = None):
        return self.lm_head(self.backbone(inputs, cache=cache))

    def make_cache(self):
        caches = []
        for layer in self.layers:
            if layer.block_type == "M":
                caches.append(ArraysCache(size=2))
            elif layer.block_type == "*":
                caches.append(KVCache())
        return caches

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        weights = {
            key: value
            for key, value in weights.items()
            if not key.startswith("mtp.") and not key.endswith((".k_scale", ".v_scale"))
        }

        for key, value in list(weights.items()):
            if "conv1d.weight" in key and value.shape[-1] != 1:
                weights[key] = value.moveaxis(2, 1)

        self._decode_static_fp8(weights)
        self._stack_modelopt_nvfp4_experts(weights)
        return weights

    def _decode_static_fp8(self, weights: dict[str, mx.array]) -> None:
        for key, value in list(weights.items()):
            if not key.endswith(".weight"):
                continue
            scale_key = key[:-7] + ".weight_scale"
            global_key = key[:-7] + ".weight_scale_2"
            if scale_key not in weights or global_key in weights:
                continue
            if value.dtype != mx.uint8:
                continue
            scale = weights.pop(scale_key)
            weights.pop(key[:-7] + ".input_scale", None)
            weights[key] = _decode_e4m3fn(value, scale)

    def _stack_modelopt_nvfp4_experts(self, weights: dict[str, mx.array]) -> None:
        for layer_idx in range(self.args.num_hidden_layers):
            if self.layers[layer_idx].block_type != "E":
                continue

            prefix = f"backbone.layers.{layer_idx}.mixer"
            for source_name, dest_name in (("up_proj", "fc1"), ("down_proj", "fc2")):
                first = f"{prefix}.experts.0.{source_name}.weight"
                if first not in weights:
                    continue

                packed = []
                scales = []
                global_scales = []
                for expert_idx in range(self.args.n_routed_experts):
                    base = f"{prefix}.experts.{expert_idx}.{source_name}"
                    packed.append(_pack_nvfp4_u8_to_u32(weights.pop(f"{base}.weight")))
                    scales.append(weights.pop(f"{base}.weight_scale"))
                    global_scales.append(weights.pop(f"{base}.weight_scale_2"))
                    weights.pop(f"{base}.input_scale", None)

                dest = f"{prefix}.switch_mlp.{dest_name}"
                weights[f"{dest}.weight"] = mx.stack(packed)
                weights[f"{dest}.scales"] = mx.stack(scales)
                weights[f"{dest}.global_scale"] = mx.stack(global_scales).reshape(
                    self.args.n_routed_experts
                )

    @property
    def cast_predicate(self):
        def predicate(key):
            return "e_score_correction_bias" not in key and "A_log" not in key

        return predicate


MambaRMSNormGated = _MambaRMSNormGated
