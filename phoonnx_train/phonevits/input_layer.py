"""The PhoneVITS text-encoder input: grapheme and special embeddings, and phone features with a residual."""
import math
from typing import Sequence

import torch
from torch import nn

from phoonnx_train.phonevits.units import FIRST_GRAPHEME_ID, PHONE

#: Rows of the kind embedding.
PHONE_KIND = 2  # 0 is a special, 1 a grapheme


class PhoneInput(nn.Module):
    """The input layer of ``TextEncoder``.

    A special or a grapheme id takes a row of one embedding table. A phone
    position (id ``PHONE``) takes ``W f + b + e[s]``: ``f`` is the feature vector
    of its segment, and ``e`` is a residual row of each segment of the training
    inventory. ``segment_index`` is the inventory index of the segment, or -1 for
    an unseen segment and at every other position; -1 selects no residual. A kind
    row is added to every position. ``e`` and the kind rows start at zero.

    The learned tables are scaled by the square root of the hidden size, as the
    id embedding of VITS is. ``residual_dropout`` zeroes the residual of a phone
    position, and ``feature_dropout`` zeroes single features, both in training only.
    """

    def __init__(self, num_symbols: int, num_segments: int, num_features: int, hidden_channels: int,
                 residual_dropout: float = 0.1, feature_dropout: float = 0.0):
        super().__init__()
        for name, value in (("residual_dropout", residual_dropout), ("feature_dropout", feature_dropout)):
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} needs 0 <= p < 1; got {value}")
        self.scale = math.sqrt(hidden_channels)
        self.residual_dropout = residual_dropout
        self.feature_dropout = feature_dropout
        self.tokens = nn.Embedding(num_symbols, hidden_channels)
        nn.init.normal_(self.tokens.weight, 0.0, hidden_channels ** -0.5)
        self.proj = nn.Linear(num_features, hidden_channels)
        nn.init.normal_(self.proj.weight, 0.0, num_features ** -0.5)
        nn.init.zeros_(self.proj.bias)
        self.residual = nn.Embedding(num_segments, hidden_channels)
        nn.init.zeros_(self.residual.weight)
        self.kind = nn.Embedding(3, hidden_channels)
        nn.init.zeros_(self.kind.weight)

    def forward(self, ids: torch.Tensor, features: torch.Tensor, segment_index: torch.Tensor) -> torch.Tensor:
        """Input vectors ``[b, t, hidden]`` of ids ``[b, t]``, features ``[b, t, F]`` and segment indices ``[b, t]``."""
        is_phone = (ids == PHONE).unsqueeze(-1)
        if self.training and self.feature_dropout > 0:
            features = features * (torch.rand_like(features) >= self.feature_dropout)
        residual = self.residual(segment_index.clamp(min=0)) * (segment_index >= 0).unsqueeze(-1)
        if self.training and self.residual_dropout > 0:
            residual = residual * (torch.rand_like(residual[..., :1]) >= self.residual_dropout)
        phone = self.proj(features) + residual * self.scale
        own = torch.where(is_phone, phone, self.tokens(ids) * self.scale)
        kinds = (ids >= FIRST_GRAPHEME_ID).long()
        kinds = torch.where(is_phone.squeeze(-1), torch.full_like(kinds, PHONE_KIND), kinds)
        return own + self.kind(kinds) * self.scale


class SegmentFeatures(nn.Module):
    """The feature vector of each segment of the training inventory, ``[N, F]``, looked up by index."""

    def __init__(self, features: Sequence[Sequence[float]]):
        super().__init__()
        self.register_buffer("table", torch.tensor(features, dtype=torch.float32).reshape(len(features), -1),
                             persistent=False)

    def forward(self, segment_index: torch.Tensor) -> torch.Tensor:
        """``[b, t, F]`` features; zeros where the index is -1."""
        return self.table[segment_index.clamp(min=0)] * (segment_index >= 0).unsqueeze(-1)
