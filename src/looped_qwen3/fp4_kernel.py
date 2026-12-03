"""Bit-packed FP4 (E2M1) KV cache compression and Hopper Triton SRAM unpack kernel."""

from __future__ import annotations

import os
from typing import Tuple

import torch

from .csa2 import _E2M1_BOUNDARIES, _E2M1_MAX, _E2M1_POSITIVE_LEVELS, _E4M3_MAX, _E4M3_MIN_SUBNORMAL

if "TRITON_LIBCUDA_PATH" not in os.environ and os.path.exists("/.singularity.d/libs/libcuda.so.1"):
    os.environ["TRITON_LIBCUDA_PATH"] = "/.singularity.d/libs"

try:
    import triton
    import triton.language as tl

    if os.path.exists("/.singularity.d/libs/libcuda.so.1"):
        knobs = getattr(triton, "knobs", None)
        nvidia_knobs = getattr(knobs, "nvidia", None) if knobs is not None else None
        if nvidia_knobs is not None and not getattr(nvidia_knobs, "libcuda_path", None):
            nvidia_knobs.libcuda_path = "/.singularity.d/libs"

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU/non-Triton environments use PyTorch fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


def _validate_fp4_shapes(last_dim: int, group_size: int) -> None:
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}.")
    if last_dim % group_size != 0 or last_dim % 2 != 0:
        raise ValueError(
            f"Last dimension {last_dim} must be divisible by group_size ({group_size}) and 2."
        )


def pack_fp4_e2m1(x: torch.Tensor, group_size: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack a floating-point tensor `(..., D)` into nibble-packed FP4 E2M1 + E4M3 group scales.

    Each pair of adjacent FP4 codes is packed into one `uint8` byte (`low | (high << 4)`),
    with one `float8_e4m3fn` scale per `group_size` elements along the last dimension.
    Physical storage drops from `2 * D` bytes (BF16) to `D/2 + D/16` bytes (`3.5556x` at `group_size=16`).
    """
    orig_shape = x.shape
    last_dim = orig_shape[-1]
    _validate_fp4_shapes(last_dim, group_size)

    num_groups = last_dim // group_size
    x_fp32 = x.contiguous().float().reshape(*orig_shape[:-1], num_groups, group_size)
    amax = x_fp32.abs().amax(dim=-1, keepdim=True)
    zero_block = amax == 0

    scale = (amax / _E2M1_MAX).clamp(min=_E4M3_MIN_SUBNORMAL, max=_E4M3_MAX)
    scale = torch.where(zero_block, torch.ones_like(scale), scale)
    scale_e4m3 = scale.to(torch.float8_e4m3fn)
    scale_fp32 = torch.where(zero_block, torch.ones_like(scale), scale_e4m3.float().clamp(min=_E4M3_MIN_SUBNORMAL))
    scales_out = scale_fp32.to(torch.float8_e4m3fn).squeeze(-1).contiguous()

    scaled = x_fp32 / scale_fp32
    sign_bit = (scaled < 0).to(torch.uint8)
    mag = scaled.abs().clamp(max=_E2M1_MAX)
    boundaries = x_fp32.new_tensor(_E2M1_BOUNDARIES)
    mag_idx = torch.bucketize(mag, boundaries).to(torch.uint8)

    nibble = (sign_bit << 3) | mag_idx
    nibble = torch.where(zero_block, torch.zeros_like(nibble), nibble)
    pairs = nibble.reshape(*orig_shape[:-1], last_dim // 2, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
    return packed, scales_out


def unpack_fp4_e2m1_torch(
    packed: torch.Tensor,
    scales: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    group_size: int = 16,
) -> torch.Tensor:
    """Reference PyTorch unpacker for nibble-packed FP4 E2M1 + E4M3 group scales."""
    if packed.dtype != torch.uint8:
        raise TypeError(f"Expected packed tensor with dtype uint8, got {packed.dtype}.")
    out_dim = packed.shape[-1] * 2
    _validate_fp4_shapes(out_dim, group_size)
    expected_groups = out_dim // group_size
    if scales.shape != (*packed.shape[:-1], expected_groups):
        raise ValueError(
            f"Expected scales shape {(*packed.shape[:-1], expected_groups)}, got {tuple(scales.shape)}."
        )

    packed_i = packed.to(torch.int32)
    low_nib = packed_i & 0xF
    high_nib = (packed_i >> 4) & 0xF
    nibbles = torch.stack((low_nib, high_nib), dim=-1).reshape(*packed.shape[:-1], expected_groups, group_size)

    sign_bit = (nibbles >> 3) & 1
    mag_idx = nibbles & 0x7
    levels = torch.tensor(_E2M1_POSITIVE_LEVELS, dtype=torch.float32, device=packed.device)
    mag = levels[mag_idx]
    vals = torch.where(sign_bit != 0, -mag, mag)

    scale_f32 = scales.contiguous().view(torch.float8_e4m3fn).float().unsqueeze(-1)
    dequant = (vals * scale_f32).reshape(*packed.shape[:-1], out_dim)
    return dequant.to(dtype=out_dtype)


if _TRITON_AVAILABLE:

    def _build_fp4_autotune_configs():
        return [
            triton.Config({"BLOCK_ROWS": 32, "BLOCK_COLS": 64}, num_warps=2, num_stages=2),
            triton.Config({"BLOCK_ROWS": 32, "BLOCK_COLS": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_ROWS": 64, "BLOCK_COLS": 64}, num_warps=2, num_stages=2),
            triton.Config({"BLOCK_ROWS": 64, "BLOCK_COLS": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_ROWS": 64, "BLOCK_COLS": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_ROWS": 64, "BLOCK_COLS": 64}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_ROWS": 128, "BLOCK_COLS": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_ROWS": 128, "BLOCK_COLS": 64}, num_warps=4, num_stages=4),
            triton.Config({"BLOCK_ROWS": 128, "BLOCK_COLS": 64}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_ROWS": 256, "BLOCK_COLS": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_ROWS": 256, "BLOCK_COLS": 64}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_ROWS": 256, "BLOCK_COLS": 64}, num_warps=8, num_stages=4),
            triton.Config({"BLOCK_ROWS": 64, "BLOCK_COLS": 32}, num_warps=2, num_stages=2),
            triton.Config({"BLOCK_ROWS": 64, "BLOCK_COLS": 32}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_ROWS": 128, "BLOCK_COLS": 32}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_ROWS": 256, "BLOCK_COLS": 32}, num_warps=8, num_stages=4),
            # Wider row tiles: the unpack is a pure streaming kernel, so long contiguous
            # rows amortize the per-program prologue and saturate HBM.
            triton.Config({"BLOCK_ROWS": 256, "BLOCK_COLS": 128}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_ROWS": 512, "BLOCK_COLS": 64}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_ROWS": 512, "BLOCK_COLS": 64}, num_warps=4, num_stages=4),
            triton.Config({"BLOCK_ROWS": 512, "BLOCK_COLS": 32}, num_warps=8, num_stages=4),
        ]

    _FP4_AUTOTUNE_CONFIGS = _build_fp4_autotune_configs()

    @triton.jit
    def _decode_e4m3_scale(s_u8):
        """Decode finite E4M3FN byte `[0..255]` (non-NaN) to FP32 in registers."""
        s_sign = (s_u8 >> 7) & 1
        s_mag_u8 = s_u8 & 0x7F
        s_e = (s_mag_u8 >> 3) & 0xF
        s_m = s_mag_u8 & 0x7
        s_norm = (((s_e + 120) << 23) | (s_m << 20)).to(tl.float32, bitcast=True)
        s_sub = s_m.to(tl.float32) * (1.0 / 512.0)
        s_mag = tl.where(s_e == 0, s_sub, s_norm)
        return tl.where(s_sign != 0, -s_mag, s_mag)

    @triton.jit
    def _decode_e2m1_nibble(nibble):
        """Decode 4-bit E2M1 nibble `[0..15]` to FP32 in registers without global tables."""
        sign_bit = (nibble >> 3) & 1
        mag_idx = nibble & 0x7
        exp = (mag_idx >> 1) & 3
        mant = mag_idx & 1
        mag_bits = tl.where(
            exp == 0,
            tl.where(mant != 0, 0x3F000000, 0),
            ((exp + 126) << 23) | (mant << 22),
        )
        mag_val = mag_bits.to(tl.float32, bitcast=True)
        return tl.where(sign_bit != 0, -mag_val, mag_val)

    @triton.autotune(
        configs=_FP4_AUTOTUNE_CONFIGS,
        key=["packed_cols", "num_groups", "HALF_GROUP", "IS_BF16"],
    )
    @triton.jit
    def _fp4_unpack_triton_coalesced_u32_kernel(
        packed_ptr,
        scales_ptr,
        out_u32_ptr,
        num_rows,
        packed_cols,
        num_groups,
        stride_p_row,
        stride_s_row,
        stride_o_u32_row,
        HALF_GROUP: tl.constexpr,
        IS_BF16: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)

        row_offs = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        col_offs = pid_c * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        # Tell the compiler the column block is a full, aligned, contiguous run so
        # loads coalesce into 128-bit transactions instead of per-lane gathers.
        col_offs = tl.max_contiguous(tl.multiple_of(col_offs, BLOCK_COLS), BLOCK_COLS)
        row_mask = row_offs < num_rows
        col_mask = col_offs < packed_cols
        mask_2d = row_mask[:, None] & col_mask[None, :]

        packed_u8 = tl.load(
            packed_ptr + row_offs[:, None] * stride_p_row + col_offs[None, :],
            mask=mask_2d,
            other=0,
        ).to(tl.int32)

        g_offs = col_offs // HALF_GROUP
        s_u8 = tl.load(
            scales_ptr + row_offs[:, None] * stride_s_row + g_offs[None, :],
            mask=mask_2d & (g_offs[None, :] < num_groups),
            other=0,
        ).to(tl.int32)
        scale = _decode_e4m3_scale(s_u8)

        low_val = _decode_e2m1_nibble(packed_u8 & 0xF) * scale
        high_val = _decode_e2m1_nibble((packed_u8 >> 4) & 0xF) * scale

        if IS_BF16:
            low_u16 = low_val.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
            high_u16 = high_val.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        else:
            low_u16 = low_val.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)
            high_u16 = high_val.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)

        packed_u32 = low_u16 | (high_u16 << 16)
        tl.store(
            out_u32_ptr + row_offs[:, None] * stride_o_u32_row + col_offs[None, :],
            packed_u32,
            mask=mask_2d,
        )

    @triton.autotune(
        configs=_FP4_AUTOTUNE_CONFIGS,
        key=["packed_cols", "num_groups", "HALF_GROUP", "OUT_DTYPE_ID"],
    )
    @triton.jit
    def _fp4_unpack_triton_kernel(
        packed_ptr,
        scales_ptr,
        out_ptr,
        num_rows,
        packed_cols,
        num_groups,
        stride_p_row,
        stride_s_row,
        stride_o_row,
        HALF_GROUP: tl.constexpr,
        OUT_DTYPE: tl.constexpr,
        OUT_DTYPE_ID: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)

        row_offs = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        col_offs = pid_c * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        row_mask = row_offs < num_rows
        col_mask = col_offs < packed_cols
        mask_2d = row_mask[:, None] & col_mask[None, :]

        packed_u8 = tl.load(
            packed_ptr + row_offs[:, None] * stride_p_row + col_offs[None, :],
            mask=mask_2d,
            other=0,
        ).to(tl.int32)

        g_offs = col_offs // HALF_GROUP
        s_u8 = tl.load(
            scales_ptr + row_offs[:, None] * stride_s_row + g_offs[None, :],
            mask=mask_2d & (g_offs[None, :] < num_groups),
            other=0,
        ).to(tl.int32)
        scale = _decode_e4m3_scale(s_u8)

        low_val = _decode_e2m1_nibble(packed_u8 & 0xF) * scale
        high_val = _decode_e2m1_nibble((packed_u8 >> 4) & 0xF) * scale

        out_base = out_ptr + row_offs[:, None] * stride_o_row
        tl.store(out_base + (2 * col_offs)[None, :], low_val.to(OUT_DTYPE), mask=mask_2d)
        tl.store(out_base + (2 * col_offs + 1)[None, :], high_val.to(OUT_DTYPE), mask=mask_2d)


def unpack_fp4_e2m1_triton(
    packed: torch.Tensor,
    scales: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    group_size: int = 16,
) -> torch.Tensor:
    """Unpack nibble-packed FP4 E2M1 + E4M3 scales into BF16/FP16/FP32 using Triton SRAM decoding."""
    if not packed.is_cuda or not scales.is_cuda or not _TRITON_AVAILABLE:
        return unpack_fp4_e2m1_torch(packed, scales, out_dtype=out_dtype, group_size=group_size)

    if packed.dtype != torch.uint8:
        raise TypeError(f"Expected packed tensor with dtype uint8, got {packed.dtype}.")
    dtype_map = {
        torch.bfloat16: (tl.bfloat16, 0),
        torch.float16: (tl.float16, 1),
        torch.float32: (tl.float32, 2),
    }
    if out_dtype not in dtype_map:
        raise ValueError(f"Unsupported out_dtype {out_dtype}; expected bfloat16, float16, or float32.")

    packed_cols = packed.shape[-1]
    out_dim = packed_cols * 2
    _validate_fp4_shapes(out_dim, group_size)
    num_groups = out_dim // group_size
    if scales.shape != (*packed.shape[:-1], num_groups):
        raise ValueError(
            f"Expected scales shape {(*packed.shape[:-1], num_groups)}, got {tuple(scales.shape)}."
        )

    packed_2d = packed.contiguous().reshape(-1, packed_cols)
    scales_u8_2d = scales.contiguous().view(torch.uint8).reshape(-1, num_groups)
    num_rows = packed_2d.shape[0]
    out = torch.empty((*packed.shape[:-1], out_dim), dtype=out_dtype, device=packed.device)
    if num_rows == 0:
        return out

    grid = lambda meta: (triton.cdiv(num_rows, meta["BLOCK_ROWS"]), triton.cdiv(packed_cols, meta["BLOCK_COLS"]))
    if out_dtype in (torch.bfloat16, torch.float16):
        out_u32_2d = out.view(torch.uint32).reshape(num_rows, packed_cols)
        _fp4_unpack_triton_coalesced_u32_kernel[grid](
            packed_2d,
            scales_u8_2d,
            out_u32_2d,
            num_rows,
            packed_cols,
            num_groups,
            packed_2d.stride(0),
            scales_u8_2d.stride(0),
            out_u32_2d.stride(0),
            HALF_GROUP=group_size // 2,
            IS_BF16=(out_dtype == torch.bfloat16),
        )
    else:
        out_2d = out.reshape(num_rows, out_dim)
        tl_dtype, dtype_id = dtype_map[out_dtype]
        _fp4_unpack_triton_kernel[grid](
            packed_2d,
            scales_u8_2d,
            out_2d,
            num_rows,
            packed_cols,
            num_groups,
            packed_2d.stride(0),
            scales_u8_2d.stride(0),
            out_2d.stride(0),
            HALF_GROUP=group_size // 2,
            OUT_DTYPE=tl_dtype,
            OUT_DTYPE_ID=dtype_id,
        )
    return out
