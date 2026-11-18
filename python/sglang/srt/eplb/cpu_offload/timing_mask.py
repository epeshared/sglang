"""Timing-only bound for single-slot CPU offload: drop the hottest local expert on GPU.

``CPU_OFFLOAD_TIMING_HOT_MASK`` selects the mode, read once at import:

- unset / ``off``: no-op, the default.
- ``select``: run the same selection kernels but drop nothing; output must stay
  bitwise identical to plain GPU, so ``T(select) - T(mask)`` isolates the saving.
- ``mask``: drop every pair routed to this step's hottest local expert.
  Numerically wrong on purpose (one expert is skipped); use for timing only.
"""

import os

import torch

_MODES = ("off", "select", "mask")


def read_mode() -> str:
    mode = os.environ.get("CPU_OFFLOAD_TIMING_HOT_MASK", "").strip().lower() or "off"
    if mode not in _MODES:
        raise ValueError(f"CPU_OFFLOAD_TIMING_HOT_MASK must be one of {_MODES}, got {mode!r}")
    return mode


TIMING_HOT_MASK_MODE = read_mode()

# Never produced by routing (ids are >= -1), so masked_fill on it is a no-op.
_NO_MATCH = -2


def drop_hottest_local_expert(
    topk_ids: torch.Tensor, *, local_lo: int, num_local: int, drop: bool
) -> torch.Tensor:
    """Graph-capturable; ``drop`` only changes data, so both modes launch the same kernels."""
    local = topk_ids.long() - local_lo
    owned = (local >= 0) & (local < num_local)
    # Unowned pairs land in an overflow bucket at index num_local.
    buckets = torch.where(owned, local, num_local).flatten()
    counts = torch.zeros(num_local + 1, dtype=torch.int32, device=topk_ids.device)
    counts.scatter_add_(0, buckets, torch.ones_like(buckets, dtype=torch.int32))
    # max(dim=0) returns value and index together; indexing by a device scalar would sync.
    top, hot = counts[:num_local].max(dim=0)
    active = (top > 0) & drop
    target = torch.where(active, hot + local_lo, _NO_MATCH).to(topk_ids.dtype)
    return topk_ids.masked_fill(topk_ids == target, -1)
