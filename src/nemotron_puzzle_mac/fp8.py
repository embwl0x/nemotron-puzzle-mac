"""Small MLX helpers for ModelOpt FP8/NVFP4 checkpoint layouts."""

from __future__ import annotations

import mlx.core as mx


def e4m3fn_lut() -> mx.array:
    """Return a 256-entry float32 decode table for safetensors F8_E4M3 bytes."""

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


_F8_E4M3FN_LUT = e4m3fn_lut()


def decode_e4m3fn(raw: mx.array, scale: mx.array | float = 1.0, dtype=mx.bfloat16) -> mx.array:
    """Decode raw F8_E4M3 bytes and apply a scalar or broadcastable scale."""

    decoded = _F8_E4M3FN_LUT[raw.astype(mx.uint32)] * scale
    return decoded.astype(dtype)


def pack_nvfp4_u8_to_u32(weight: mx.array) -> mx.array:
    """Repack ModelOpt NVFP4 U8 pairs into MLX uint32 lanes.

    ModelOpt stores two 4-bit values per byte with shape ``[..., input / 2]``.
    MLX quantized kernels expect eight 4-bit values per uint32 with shape
    ``[..., input / 8]``.
    """

    if weight.shape[-1] % 4 != 0:
        raise ValueError(f"NVFP4 packed last dimension must be divisible by 4: {weight.shape}")

    lanes = weight.reshape(*weight.shape[:-1], weight.shape[-1] // 4, 4).astype(mx.uint32)
    return lanes[..., 0] | (lanes[..., 1] << 8) | (lanes[..., 2] << 16) | (lanes[..., 3] << 24)

