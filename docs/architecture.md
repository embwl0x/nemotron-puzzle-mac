# Architecture

`nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4` is not a plain
Nemotron-H checkpoint. It uses a Puzzle wrapper that carries per-layer
`block_configs`.

The adapter mirrors the upstream model design:

1. MLX-LM loads a prepared directory whose `config.json` points to
   `nemotron_h_puzzle_mlx.py` through `model_file`.
2. `ModelArgs` parses `block_configs` and builds an 88-layer hybrid pattern.
3. Mamba and attention layers reuse MLX-LM's Nemotron-H implementation.
4. MoE layers use each layer's own `moe_intermediate_size` and
   `num_experts_per_tok`.
5. Static ModelOpt FP8 weights are decoded to BF16 during load.
6. Routed expert ModelOpt NVFP4 tensors are repacked from `uint8` nibbles into
   MLX `uint32` lanes and served through `gather_qmm`.
7. `weight_scale_2` is retained as a per-expert global scale and multiplied
   after the gathered quantized matmul.

MTP tensors are currently ignored. This keeps the first Mac runtime compatible
with standard autoregressive generation while leaving speculative decoding as a
separate optimization.

