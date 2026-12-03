"""Hopper H200 FP8 blockwise scaling utilities built on NVIDIA Transformer Engine.

Precision policy (AGENTS.md Section 4):
  - Always use `transformer_engine.common.recipe.Float8BlockScaling` (1x128 activation/gradient
    scaling, 128x128 weight scaling, `Format.HYBRID` or `Format.E4M3`).
  - Set `NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1` on Hopper H200 before TE recipe creation.
  - NEVER use `DelayedScaling`: weight-tied recurrent loops (`r = 0..R-1`) pass different
    activation scales through the same weights, corrupting delayed per-tensor amax history.
  - Precision boundary: only the 140 linear projections inside `model.core` (layers 4..23)
    are replaced with `te.Linear`. Embeddings, `lm_head`, `prelude`, `coda`, `RMSNorm`,
    `q_norm`/`k_norm`, `engram_table`, `engram_gates`, `csa2_indexer`, and `exit_gate` remain
    in BF16/FP32 outside FP8 autocast.
"""

from __future__ import annotations

import contextlib
import inspect
import os
from typing import Any, Dict, Iterator, Optional

import torch
import torch.nn as nn


_FP8_CORE_ATTRS = (
    ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
    ("mlp", ("gate_proj", "up_proj", "down_proj")),
)


def configure_hopper_fp8_env() -> str:
    """Ensure Hopper FP8 blockwise FP32 scale support is enabled in the environment."""
    return os.environ.setdefault("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1")


def _import_te() -> Any:
    try:
        import transformer_engine.pytorch as te  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "NVIDIA Transformer Engine (`transformer_engine.pytorch`) is required for Hopper FP8 "
            "blockwise scaling. Run inside the PyTorch 25.10+ container on H200."
        ) from exc
    return te


def _import_te_recipe() -> Any:
    try:
        import transformer_engine.common.recipe as te_recipe  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "NVIDIA Transformer Engine (`transformer_engine.common.recipe`) is required for "
            "`Float8BlockScaling`."
        ) from exc
    return te_recipe


def build_fp8_block_scaling_recipe(
    fp8_format: str = "HYBRID",
    scaling_mode: str = "block",
) -> Any:
    """Build a Hopper H200 FP8 recipe (`Float8BlockScaling` or `Float8CurrentScaling`, never `DelayedScaling`)."""
    configure_hopper_fp8_env()
    fmt_name = fp8_format.strip().upper()
    if fmt_name not in ("HYBRID", "E4M3"):
        raise ValueError(
            f"Unsupported fp8_format {fp8_format!r} for Hopper FP8 scaling; expected 'HYBRID' or 'E4M3'."
        )

    mode = scaling_mode.strip().lower()
    if mode not in ("block", "current"):
        raise ValueError(
            f"Unsupported scaling_mode {scaling_mode!r}; expected 'block' or 'current' "
            f"(DelayedScaling is forbidden)."
        )

    te_recipe = _import_te_recipe()
    cls_name = "Float8BlockScaling" if mode == "block" else "Float8CurrentScaling"
    recipe_cls = getattr(te_recipe, cls_name, None)
    if recipe_cls is None:
        raise RuntimeError(
            f"Installed `transformer_engine.common.recipe` does not expose `{cls_name}`."
        )

    fmt_enum = getattr(te_recipe.Format, fmt_name)
    sig_params = inspect.signature(recipe_cls).parameters
    kwargs: Dict[str, Any] = {}
    if "fp8_format" in sig_params:
        kwargs["fp8_format"] = fmt_enum
    if mode == "block":
        if "x_block_scaling_dim" in sig_params:
            kwargs["x_block_scaling_dim"] = 1
        if "w_block_scaling_dim" in sig_params:
            kwargs["w_block_scaling_dim"] = 2
        if "grad_block_scaling_dim" in sig_params:
            kwargs["grad_block_scaling_dim"] = 1
    # TE evaluates `NVTE_FP8_BLOCK_SCALING_FP32_SCALES` at class definition time for the default;
    # pass `use_f32_scales` explicitly so runtime env configuration always takes effect.
    if "use_f32_scales" in sig_params:
        kwargs["use_f32_scales"] = os.environ.get("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1") == "1"

    recipe = recipe_cls(**kwargs)
    delayed_cls = getattr(te_recipe, "DelayedScaling", None)
    if delayed_cls is not None and isinstance(recipe, delayed_cls):
        raise RuntimeError("DelayedScaling is forbidden for weight-tied looped models.")
    return recipe


build_fp8_recipe = build_fp8_block_scaling_recipe


def replace_core_linears_with_te(model: nn.Module) -> int:
    """Replace `model.core` attention & MLP linear projections with `te.Linear`.

    Leaves `embed_tokens`, `lm_head`, `prelude`, `coda`, norms, Engram, `csa2_indexer`, and
    `exit_gate` untouched in BF16/FP32. Asserts every core linear dimension is divisible by 128.
    """
    core = getattr(model, "core", None)
    if core is None or not isinstance(core, nn.ModuleList):
        raise ValueError("Expected `model.core` to be a `nn.ModuleList` of core decoder layers.")

    te = _import_te()
    te_linear_cls = te.Linear
    supports_device_kwarg = "device" in inspect.signature(te_linear_cls.__init__).parameters

    replaced = 0
    for layer_pos, layer in enumerate(core):
        for submod_name, proj_names in _FP8_CORE_ATTRS:
            submod = getattr(layer, submod_name)
            for proj_name in proj_names:
                lin = getattr(submod, proj_name)
                if lin.in_features % 128 != 0 or lin.out_features % 128 != 0:
                    raise ValueError(
                        f"Hopper FP8 blockwise scaling requires dimensions divisible by 128, got "
                        f"core[{layer_pos}].{submod_name}.{proj_name}: ({lin.in_features}, {lin.out_features})."
                    )
                if isinstance(lin, te_linear_cls):
                    continue
                if not isinstance(lin, nn.Linear):
                    raise TypeError(
                        f"Expected nn.Linear at core[{layer_pos}].{submod_name}.{proj_name}, got {type(lin)}."
                    )

                init_kwargs: Dict[str, Any] = {
                    "bias": lin.bias is not None,
                    "params_dtype": lin.weight.dtype,
                }
                if supports_device_kwarg:
                    init_kwargs["device"] = lin.weight.device

                te_lin = te_linear_cls(lin.in_features, lin.out_features, **init_kwargs).to(
                    device=lin.weight.device
                )
                with torch.no_grad():
                    te_lin.weight.copy_(lin.weight)
                    if lin.bias is not None and te_lin.bias is not None:
                        te_lin.bias.copy_(lin.bias)
                setattr(submod, proj_name, te_lin)
                replaced += 1

    return replaced


def count_te_linears(model: nn.Module) -> Dict[str, int]:
    """Count `te.Linear` modules partitioned by `core`, `prelude`, `coda`, and `other`."""
    counts: Dict[str, int] = {"core": 0, "prelude": 0, "coda": 0, "other": 0, "total": 0}
    try:
        te = _import_te()
    except ImportError:
        return counts

    te_linear_cls = te.Linear
    for name, mod in model.named_modules():
        if not isinstance(mod, te_linear_cls):
            continue
        if name.startswith("core."):
            counts["core"] += 1
        elif name.startswith("prelude."):
            counts["prelude"] += 1
        elif name.startswith("coda."):
            counts["coda"] += 1
        else:
            counts["other"] += 1
        counts["total"] += 1
    return counts


@contextlib.contextmanager
def fp8_core_autocast(
    enabled: bool,
    recipe: Any = None,
    is_first_microbatch: Optional[bool] = None,
) -> Iterator[None]:
    """Context manager wrapping a single recurrent loop pass `r` of `model.core` in TE FP8.

    Notes for weight-tied `R=3` loops with `Float8BlockScaling` in TE 2.8+:
      - `Float8BlockScaling` computes fresh stateless blockwise scales per GEMM (no delayed amax
        history state shared or corrupted across loops `0..R-1`).
      - Wrapping each loop pass `r` separately keeps every loop pass cleanly scoped, and leaving
        `is_first_microbatch=None` (no persistent weight caching across calls) avoids any
        weight-cache collision across `R=3` passes inside a single autograd graph.
    """
    _ = is_first_microbatch  # Weight caching is intentionally disabled across weight-tied loops.
    if not enabled:
        yield
        return

    te = _import_te()
    te_recipe = _import_te_recipe()
    if recipe is None:
        recipe = build_fp8_block_scaling_recipe()
    delayed_cls = getattr(te_recipe, "DelayedScaling", None)
    if delayed_cls is not None and isinstance(recipe, delayed_cls):
        raise ValueError(
            "DelayedScaling is forbidden for weight-tied core loops; use Float8BlockScaling or Float8CurrentScaling."
        )

    fp8_autocast_fn = getattr(te, "fp8_autocast", None)
    if fp8_autocast_fn is not None:
        ctx = fp8_autocast_fn(enabled=True, fp8_recipe=recipe)
    else:
        ctx = te.autocast(enabled=True, recipe=recipe)

    with ctx:
        yield


@contextlib.contextmanager
def fp8_autocast_disabled(enabled: bool) -> Iterator[None]:
    """Temporarily disable active TE FP8 autocast (e.g., for `engram_gates` inside the core loop)."""
    if not enabled:
        yield
        return

    te = _import_te()
    fp8_autocast_fn = getattr(te, "fp8_autocast", None)
    if fp8_autocast_fn is not None:
        ctx = fp8_autocast_fn(enabled=False)
    else:
        ctx = te.autocast(enabled=False)

    with ctx:
        yield
