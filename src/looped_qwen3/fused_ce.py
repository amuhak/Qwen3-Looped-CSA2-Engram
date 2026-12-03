"""Memory-efficient fused linear + cross-entropy with Liger / CutCE / compiled-chunk backends.

Supports:
  - `"liger"`: Liger-Kernel fused linear + cross-entropy Triton kernel (CUDA only, self-tested).
  - `"cut_ce"`: Apple Cut Cross-Entropy (`cut_cross_entropy.linear_cross_entropy`, CUDA only, self-tested).
  - `"compiled_chunk"`: Checkpointed `[chunk_tokens, hidden]` `F.linear` + `@torch.compile`
    `F.cross_entropy(..., reduction="none")`, letting cuBLAS execute full-vocab Tensor Core GEMMs
    while Inductor fuses the BF16->FP32 cast directly inside online softmax.
  - `"tiled_python"`: Original pure-PyTorch vocab-tile implementation (kept for A/B comparison).
  - `"auto"`: Resolves directly to `"compiled_chunk"` (verified fastest on H200; `"liger"` and
    `"cut_ce"` remain available as explicit opt-in backends).
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint

DEFAULT_CHUNK_TOKENS = 4096
DEFAULT_VOCAB_TILE = 8192

_VALID_CE_BACKENDS = ("auto", "liger", "cut_ce", "compiled_chunk", "tiled_python")

# Cache probe results keyed by (backend_name, device_type, device_index)
_PROBE_CACHE: Dict[Tuple[str, str, Optional[int]], Tuple[bool, str, Optional[Callable[..., torch.Tensor]]]] = {}


class _FusedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        chunk_tokens: int,
        vocab_tile: int,
    ) -> torch.Tensor:
        n_tokens, _ = hidden.shape
        vocab_size = weight.shape[0]
        device = hidden.device
        out = torch.zeros(n_tokens, dtype=torch.float32, device=device)
        lse = torch.zeros(n_tokens, dtype=torch.float32, device=device)

        for r0 in range(0, n_tokens, chunk_tokens):
            r1 = min(n_tokens, r0 + chunk_tokens)
            h = hidden[r0:r1]
            tgt = targets[r0:r1]
            rows = r1 - r0
            running_max = torch.full((rows,), float("-inf"), dtype=torch.float32, device=device)
            running_sum = torch.zeros((rows,), dtype=torch.float32, device=device)
            target_logit = torch.zeros((rows,), dtype=torch.float32, device=device)

            for v0 in range(0, vocab_size, vocab_tile):
                v1 = min(vocab_size, v0 + vocab_tile)
                logits = F.linear(h, weight[v0:v1]).float()
                tile_max = logits.amax(dim=-1)
                new_max = torch.maximum(running_max, tile_max)
                running_sum = running_sum * torch.exp(running_max - new_max) + torch.exp(
                    logits - new_max.unsqueeze(-1)
                ).sum(dim=-1)
                running_max = new_max

                in_tile = (tgt >= v0) & (tgt < v1)
                idx = (tgt - v0).clamp_(0, v1 - v0 - 1)
                gathered = logits.gather(dim=-1, index=idx.unsqueeze(-1)).squeeze(-1)
                target_logit = torch.where(in_tile, gathered, target_logit)

            row_lse = running_max + running_sum.log()
            lse[r0:r1] = row_lse
            token_ce = row_lse - target_logit
            valid = tgt != ignore_index
            out[r0:r1] = torch.where(valid, token_ce, torch.zeros_like(token_ce))

        ctx.save_for_backward(hidden, weight, targets, lse)
        ctx.ignore_index = int(ignore_index)
        ctx.chunk_tokens = int(chunk_tokens)
        ctx.vocab_tile = int(vocab_tile)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
        hidden, weight, targets, lse = ctx.saved_tensors
        n_tokens, _ = hidden.shape
        vocab_size = weight.shape[0]
        chunk_tokens = ctx.chunk_tokens
        vocab_tile = ctx.vocab_tile

        grad_hidden = torch.zeros_like(hidden)
        grad_weight = torch.zeros_like(weight)
        go_all = grad_output.float().contiguous()

        for r0 in range(0, n_tokens, chunk_tokens):
            r1 = min(n_tokens, r0 + chunk_tokens)
            h = hidden[r0:r1]
            tgt = targets[r0:r1]
            go = go_all[r0:r1]
            valid = (tgt != ctx.ignore_index).to(torch.float32)
            row_lse = lse[r0:r1].unsqueeze(-1)

            for v0 in range(0, vocab_size, vocab_tile):
                v1 = min(vocab_size, v0 + vocab_tile)
                w = weight[v0:v1]
                logits = F.linear(h, w).float()
                probs = torch.exp(logits - row_lse)

                in_tile = (tgt != ctx.ignore_index) & (tgt >= v0) & (tgt < v1)
                idx = (tgt - v0).clamp_(0, v1 - v0 - 1).unsqueeze(-1)
                d = probs * (go * valid).unsqueeze(-1)
                d.scatter_add_(dim=1, index=idx.to(torch.int64), src=(-go * in_tile.to(torch.float32)).unsqueeze(-1))

                d_bf = d.to(h.dtype)
                grad_hidden[r0:r1] += d_bf @ w
                grad_weight[v0:v1] += (d_bf.t() @ h).to(grad_weight.dtype)

        return grad_hidden, grad_weight, None, None, None, None


def _self_test_external_ce(
    fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor],
    device: torch.device,
) -> Tuple[bool, str]:
    """Run a tiny numerical + gradient + ignore_index parity check on `device`."""
    try:
        with torch.enable_grad():
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            gen = torch.Generator(device="cpu").manual_seed(0)
            h0 = (torch.randn(16, 64, generator=gen) * 0.2).to(device=device, dtype=dtype)
            w0 = (torch.randn(256, 64, generator=gen) * 0.02).to(device=device, dtype=dtype)
            tgt = torch.randint(0, 256, (16,), generator=gen, dtype=torch.long).to(device=device)
            tgt[:3] = -100
            tgt[10] = -100

            h_ref = h0.detach().clone().requires_grad_(True)
            w_ref = w0.detach().clone().requires_grad_(True)
            ce_ref = F.cross_entropy(F.linear(h_ref, w_ref).float(), tgt, ignore_index=-100, reduction="none")
            (ce_ref.sum() / 12.0).backward()

            h_cand = h0.detach().clone().requires_grad_(True)
            w_cand = w0.detach().clone().requires_grad_(True)
            ce_cand = fn(h_cand, w_cand, tgt, -100)
            if ce_cand.shape != (16,):
                return False, f"unexpected shape {tuple(ce_cand.shape)} != (16,)"
            if not torch.isfinite(ce_cand).all():
                return False, "non-finite forward output"
            ignored_max = float(ce_cand[tgt == -100].abs().max().item())
            if ignored_max > 1e-6:
                return False, f"ignored positions not zero (max={ignored_max})"
            loss_diff = float((ce_cand.float() - ce_ref.float()).abs().max().item())
            if loss_diff > 5e-3:
                return False, f"forward max_diff={loss_diff:.4e} > 5e-3"

            (ce_cand.sum() / 12.0).backward()
            if h_cand.grad is None or w_cand.grad is None:
                return False, "missing gradients"
            if not (torch.isfinite(h_cand.grad).all() and torch.isfinite(w_cand.grad).all()):
                return False, "non-finite gradients"
            h_diff = float((h_cand.grad.float() - h_ref.grad.float()).abs().max().item())
            w_diff = float((w_cand.grad.float() - w_ref.grad.float()).abs().max().item())
            if h_diff > 5e-3 or w_diff > 5e-3:
                return False, f"grad mismatch h={h_diff:.4e}, w={w_diff:.4e}"
            return True, f"ok (loss_diff={loss_diff:.2e}, h_grad_diff={h_diff:.2e}, w_grad_diff={w_diff:.2e})"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _build_liger_runner(device: torch.device) -> Tuple[bool, str, Optional[Callable[..., torch.Tensor]]]:
    if device.type != "cuda":
        return False, "Liger requires CUDA", None
    try:
        from liger_kernel.transformers.fused_linear_cross_entropy import (  # type: ignore[import-not-found]
            LigerFusedLinearCrossEntropyLoss,
        )
    except Exception as exc:
        return False, f"import failed: {exc}", None

    try:
        sig = inspect.signature(LigerFusedLinearCrossEntropyLoss.__init__)
        if "reduction" not in sig.parameters:
            return False, "LigerFusedLinearCrossEntropyLoss lacks `reduction` arg", None
        fwd_sig = inspect.signature(LigerFusedLinearCrossEntropyLoss.forward)
        fwd_params = list(fwd_sig.parameters.keys())
    except Exception as exc:
        return False, f"signature inspection failed: {exc}", None

    # Standard Liger signature: forward(self, lin_weight, _input, target, bias=None)
    weight_first = (
        len(fwd_params) >= 4
        and ("weight" in fwd_params[1].lower() or "lin_weight" in fwd_params[1].lower())
    )

    def _run_liger(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
        init_kwargs: Dict[str, Any] = {"ignore_index": int(ignore_index), "reduction": "none"}
        loss_mod = LigerFusedLinearCrossEntropyLoss(**init_kwargs)
        if weight_first:
            out = loss_mod(weight, hidden, targets)
        else:
            out = loss_mod(hidden, weight, targets)
        if isinstance(out, tuple):
            out = out[0]
        return out.float().view(-1)

    ok, reason = _self_test_external_ce(_run_liger, device)
    return ok, reason, (_run_liger if ok else None)


def _build_cut_ce_runner(device: torch.device) -> Tuple[bool, str, Optional[Callable[..., torch.Tensor]]]:
    if device.type != "cuda":
        return False, "CutCE requires CUDA", None
    try:
        from cut_cross_entropy import linear_cross_entropy  # type: ignore[import-not-found]
    except Exception as exc:
        return False, f"import failed: {exc}", None

    try:
        sig = inspect.signature(linear_cross_entropy)
        params = sig.parameters
    except Exception as exc:
        return False, f"signature inspection failed: {exc}", None

    if "reduction" not in params or "ignore_index" not in params:
        return False, f"unexpected cut_cross_entropy signature: {list(params.keys())}", None

    def _run_cut_ce(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
        # cut_cross_entropy expects e [N, D], c [V, D], targets [N]
        out = linear_cross_entropy(
            hidden,
            weight,
            targets,
            ignore_index=int(ignore_index),
            reduction="none",
        )
        if isinstance(out, tuple):
            out = out[0]
        return out.float().view(-1)

    ok, reason = _self_test_external_ce(_run_cut_ce, device)
    return ok, reason, (_run_cut_ce if ok else None)


def _probe_external_backend(
    backend_name: str,
    device: torch.device,
) -> Tuple[bool, str, Optional[Callable[..., torch.Tensor]]]:
    key = (backend_name, device.type, device.index if device.type == "cuda" else None)
    cached = _PROBE_CACHE.get(key)
    if cached is not None:
        return cached

    if backend_name == "liger":
        res = _build_liger_runner(device)
    elif backend_name == "cut_ce":
        res = _build_cut_ce_runner(device)
    else:
        raise ValueError(f"Unexpected external CE backend probe: {backend_name!r}")

    _PROBE_CACHE[key] = res
    return res


def resolve_ce_backend(requested: str = "auto", device: Optional[torch.device | str] = None) -> str:
    """Resolve the active CE backend (`auto` -> `compiled_chunk`; `liger` / `cut_ce` are explicit opt-ins)."""
    req = requested.strip().lower()
    if req not in _VALID_CE_BACKENDS:
        raise ValueError(f"Unsupported ce_backend {requested!r}; expected one of {_VALID_CE_BACKENDS}.")

    if device is None:
        dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    else:
        dev = torch.device(device)

    if req == "auto":
        return "compiled_chunk"

    if req in ("liger", "cut_ce"):
        ok, reason, _runner = _probe_external_backend(req, dev)
        if not ok:
            raise RuntimeError(f"Requested CE backend {req!r} unavailable on {dev}: {reason}")
        return req

    return req


def _ce_loss_eager(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
    return F.cross_entropy(logits.float(), targets, ignore_index=ignore_index, reduction="none")


_COMPILED_CE_LOSS: Optional[Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]] = None


def _get_compiled_ce_loss(device: torch.device) -> Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]:
    global _COMPILED_CE_LOSS
    if device.type != "cuda":
        return _ce_loss_eager
    if _COMPILED_CE_LOSS is None:
        _COMPILED_CE_LOSS = torch.compile(_ce_loss_eager, fullgraph=False, dynamic=False)
    return _COMPILED_CE_LOSS


def _compiled_chunk_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    chunk_tokens: int,
) -> torch.Tensor:
    """Checkpointed chunked F.linear + @torch.compile F.cross_entropy(..., reduction='none')."""
    n_tokens = hidden.shape[0]
    if n_tokens == 0:
        return hidden.new_zeros((0,), dtype=torch.float32)

    ce_op = _get_compiled_ce_loss(hidden.device)
    use_ckpt = torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad)

    def _chunk_fn(h_chunk: torch.Tensor, w: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
        logits_chunk = F.linear(h_chunk, w)
        return ce_op(logits_chunk, t_chunk, int(ignore_index))

    if n_tokens <= chunk_tokens:
        if use_ckpt:
            return torch_checkpoint.checkpoint(_chunk_fn, hidden, weight, targets, use_reentrant=False)
        return _chunk_fn(hidden, weight, targets)

    chunks = []
    for r0 in range(0, n_tokens, chunk_tokens):
        r1 = min(n_tokens, r0 + chunk_tokens)
        h_chunk = hidden[r0:r1]
        t_chunk = targets[r0:r1]
        if use_ckpt:
            chunks.append(torch_checkpoint.checkpoint(_chunk_fn, h_chunk, weight, t_chunk, use_reentrant=False))
        else:
            chunks.append(_chunk_fn(h_chunk, weight, t_chunk))
    return torch.cat(chunks, dim=0)


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    vocab_tile: int = DEFAULT_VOCAB_TILE,
    backend: str = "auto",
) -> torch.Tensor:
    """Per-token cross-entropy without materializing full-sequence `[B*L, vocab]` logits.

    Args:
        hidden: `[N, D]` activations (BF16/FP16/FP32).
        weight: `[vocab, D]` LM-head weight (may be tied to the token embedding).
        targets: `[N]` int64 labels; entries equal to `ignore_index` yield loss `0.0`.
        chunk_tokens: token rows processed per chunk (`DEFAULT_CHUNK_TOKENS=4096`).
        vocab_tile: vocabulary columns per tile for `tiled_python`.
        backend: `"auto" | "liger" | "cut_ce" | "compiled_chunk" | "tiled_python"`.

    Returns:
        `[N]` FP32 per-token CE matching `F.cross_entropy(..., reduction="none")`.
    """
    if hidden.dim() != 2:
        raise ValueError(f"hidden must be 2D [N, D], got {tuple(hidden.shape)}")
    if weight.dim() != 2 or weight.shape[1] != hidden.shape[1]:
        raise ValueError(
            f"weight must be [vocab, {hidden.shape[1]}], got {tuple(weight.shape)}"
        )
    if targets.dim() != 1 or targets.shape[0] != hidden.shape[0]:
        raise ValueError(f"targets must be [{hidden.shape[0]}], got {tuple(targets.shape)}")
    if chunk_tokens <= 0 or vocab_tile <= 0:
        raise ValueError("chunk_tokens and vocab_tile must be positive")

    resolved = resolve_ce_backend(backend, device=hidden.device)
    if resolved in ("liger", "cut_ce"):
        ok, reason, runner = _probe_external_backend(resolved, hidden.device)
        if not ok or runner is None:
            raise RuntimeError(f"CE backend {resolved!r} failed probe: {reason}")
        return runner(hidden, weight, targets, int(ignore_index))
    if resolved == "compiled_chunk":
        return _compiled_chunk_linear_cross_entropy(
            hidden, weight, targets, ignore_index=int(ignore_index), chunk_tokens=int(chunk_tokens)
        )
    return _FusedLinearCrossEntropy.apply(
        hidden, weight, targets, int(ignore_index), int(chunk_tokens), int(vocab_tile)
    )
