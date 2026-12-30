"""Monotonic alignment search, and the masks and hard paths of the training engines."""
from typing import Optional

import numpy as np
import torch
from torch.nn import functional as F


def maximum_path_numpy(value: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Monotonic alignment search, vectorized over the batch.

    value: [b, t_s, t_t] float32 — rows = text positions, columns = frames
    mask: [b, t_s, t_t] bool
    Returns the alignment path [b, t_s, t_t] float32.
    """
    value = value * mask
    b, t_s, t_t = value.shape
    max_neg_val = -1e9
    direction = np.zeros(value.shape, dtype=np.int64)
    v = np.zeros((b, t_s), dtype=np.float32)
    s_range = np.arange(t_s).reshape(1, -1)
    for j in range(t_t):
        v0 = np.pad(v, [[0, 0], [1, 0]], mode="constant", constant_values=max_neg_val)[:, :-1]
        max_mask = v >= v0
        v_max = np.where(max_mask, v, v0)
        direction[:, :, j] = max_mask
        v = np.where(s_range <= j, v_max + value[:, :, j], max_neg_val)
    direction = np.where(mask, direction, 1)

    path = np.zeros(value.shape, dtype=np.float32)
    index = mask[:, :, 0].sum(1).astype(np.int64) - 1
    index_range = np.arange(b)
    for j in reversed(range(t_t)):
        path[index_range, index, j] = 1
        index = np.maximum(0, index + direction[index_range, index, j] - 1)
    return path * mask


def maximum_path(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The hard monotonic path of ``value``.

    value, mask: [b, t_text, t_mel]. The path has the dtype and device of ``value``.
    """
    path = maximum_path_numpy(
        value.detach().cpu().numpy().astype(np.float32),
        mask.detach().cpu().numpy().astype(bool),
    )
    return torch.from_numpy(path).to(device=value.device, dtype=value.dtype)


def sequence_mask(length, max_length: Optional[int] = None):
    """[b] lengths -> [b, max_length] boolean mask."""
    if max_length is None:
        max_length = length.max()
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


def duration_path(duration, b: int, t_x: int, t_y: int, dtype: torch.dtype):
    """[b, t_x] durations (any shape with t_x last) -> unmasked [b, t_x, t_y] path."""
    cum_duration_flat = torch.cumsum(duration, -1).view(b * t_x)
    path = sequence_mask(cum_duration_flat, t_y).to(dtype).view(b, t_x, t_y)
    return path - F.pad(path, (0, 0, 1, 0, 0, 0))[:, :-1]


def generate_path(duration: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Expand per-token durations to a hard path.

    duration: [b, t_text]; mask and result: [b, t_text, t_mel].
    """
    b, t_x, t_y = mask.shape
    return duration_path(duration, b, t_x, t_y, mask.dtype) * mask
