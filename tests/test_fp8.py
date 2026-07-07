from __future__ import annotations

import mlx.core as mx

from nemotron_puzzle_mac.fp8 import decode_e4m3fn, pack_nvfp4_u8_to_u32


def test_decode_e4m3fn_known_values():
    raw = mx.array([0x00, 0x38, 0x40, 0x46, 0x78, 0xF8], dtype=mx.uint8)
    decoded = decode_e4m3fn(raw, dtype=mx.float32)
    mx.eval(decoded)
    assert decoded.tolist() == [0.0, 1.0, 2.0, 3.5, 256.0, -256.0]


def test_pack_nvfp4_u8_to_u32_little_endian_lanes():
    raw = mx.array([[0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF]], dtype=mx.uint8)
    packed = pack_nvfp4_u8_to_u32(raw)
    mx.eval(packed)
    assert packed.dtype == mx.uint32
    assert packed.shape == (1, 2)
    assert packed.tolist() == [[0x67452301, 0xEFCDAB89]]

