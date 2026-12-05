"""The PhoneVITS text-encoder input: grapheme embeddings and phone features in one id space."""
import math
from typing import Any, Dict, Mapping

import torch
from torch import nn

from phoonnx_train.vits.input_features import FeatureInput

#: Row of each symbol kind in the kind embedding.
KINDS = ("phone", "grapheme")


class MixedInput(nn.Module):
    """An input layer for ``TextEncoder`` that reads both symbol kinds.

    A grapheme id takes a learned vector. A phone id takes the composition
    :class:`FeatureInput` over its phone features. Both then add the learned
    vector of their kind. The kind of each id is fixed, so :meth:`table` gives
    one vector per id and ``TextEncoder.bake_input`` folds the layer into one
    ``nn.Embedding``.
    """

    def __init__(self, symbol_kinds: Mapping[str, str], phone_features: Dict[str, Any], hidden_channels: int):
        super().__init__()
        n_vocab = len(phone_features["features"])
        if sorted(int(i) for i in symbol_kinds) != list(range(n_vocab)):
            raise ValueError(f"symbol_kinds must give a kind to each of the {n_vocab} ids")
        kinds = [KINDS.index(symbol_kinds[str(i)]) for i in range(n_vocab)]
        self.register_buffer("kinds", torch.tensor(kinds), persistent=False)
        self.register_buffer("is_grapheme", (self.kinds == KINDS.index("grapheme"))[:, None], persistent=False)
        self.scale = math.sqrt(hidden_channels)
        self.phones = FeatureInput(phone_features, hidden_channels, "composition")
        self.graphemes = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.graphemes.weight, 0.0, hidden_channels ** -0.5)
        self.kind = nn.Embedding(len(KINDS), hidden_channels)
        nn.init.normal_(self.kind.weight, 0.0, hidden_channels ** -0.5)

    def table(self) -> torch.Tensor:
        """The input vector of every id, ``[n_vocab, hidden]``."""
        return self(torch.arange(self.kinds.size(0), device=self.kinds.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        own = torch.where(self.is_grapheme[x], self.graphemes(x) * self.scale, self.phones(x))
        return own + self.kind(self.kinds[x]) * self.scale
