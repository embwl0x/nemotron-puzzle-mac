from __future__ import annotations

import mlx.core as mx

from nemotron_puzzle_mac.model_file import Model, ModelArgs, ModelOptNVFP4SwitchLinear


def _tiny_args() -> ModelArgs:
    return ModelArgs(
        model_type="nemotron_h_puzzle",
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        max_position_embeddings=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        attention_bias=False,
        mamba_num_heads=2,
        mamba_head_dim=8,
        mamba_proj_bias=False,
        ssm_state_size=4,
        conv_kernel=4,
        n_groups=1,
        mlp_bias=False,
        layer_norm_epsilon=1e-5,
        use_bias=False,
        use_conv_bias=True,
        moe_shared_expert_intermediate_size=16,
        moe_latent_size=16,
        n_group=1,
        n_routed_experts=2,
        n_shared_experts=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        block_configs=[
            {"block_type": "moe", "moe_intermediate_size": 16, "num_experts_per_tok": 1}
        ],
    )


def test_model_args_builds_heterogeneous_puzzle_pattern():
    args = _tiny_args()
    assert args.num_hidden_layers == 1
    assert args.hybrid_override_pattern == ["E"]
    layer_args, block_type = args.args_for_layer(0)
    assert block_type == "E"
    assert layer_args.moe_intermediate_size == 16
    assert layer_args.num_experts_per_tok == 1


def test_sanitize_stacks_modelopt_nvfp4_experts_and_decodes_static_fp8():
    model = Model(_tiny_args())
    prefix = "backbone.layers.0.mixer"
    weights = {
        f"{prefix}.shared_experts.up_proj.weight": mx.array([[0x38] * 16] * 16, dtype=mx.uint8),
        f"{prefix}.shared_experts.up_proj.weight_scale": mx.array(1.0, dtype=mx.float32),
    }
    for expert_idx in range(2):
        for proj in ("up_proj", "down_proj"):
            base = f"{prefix}.experts.{expert_idx}.{proj}"
            weights[f"{base}.weight"] = mx.zeros((16, 8), dtype=mx.uint8)
            weights[f"{base}.weight_scale"] = mx.array([[0x38] * 1] * 16, dtype=mx.uint8)
            weights[f"{base}.weight_scale_2"] = mx.array(1.0, dtype=mx.float32)
            weights[f"{base}.input_scale"] = mx.array(1.0, dtype=mx.float32)

    sanitized = model.sanitize(weights)
    assert sanitized[f"{prefix}.switch_mlp.fc1.weight"].shape == (2, 16, 2)
    assert sanitized[f"{prefix}.switch_mlp.fc1.scales"].shape == (2, 16, 1)
    assert sanitized[f"{prefix}.switch_mlp.fc1.global_scale"].shape == (2,)
    assert sanitized[f"{prefix}.switch_mlp.fc2.weight"].shape == (2, 16, 2)
    assert sanitized[f"{prefix}.shared_experts.up_proj.weight"].dtype == mx.bfloat16
    assert not any(".experts.0." in key for key in sanitized)


def test_modelopt_nvfp4_switch_linear_forward_shape():
    layer = ModelOptNVFP4SwitchLinear(input_dims=16, output_dims=8, num_experts=2)
    layer.scales = mx.array([[[0x38], [0x38], [0x38], [0x38], [0x38], [0x38], [0x38], [0x38]]] * 2, dtype=mx.uint8)
    layer.global_scale = mx.ones((2,), dtype=mx.float32)
    x = mx.ones((1, 1, 1, 1, 16), dtype=mx.bfloat16)
    indices = mx.array([[[0]]], dtype=mx.int32)
    y = layer(x, indices)
    mx.eval(y)
    assert y.shape == (1, 1, 1, 1, 8)

