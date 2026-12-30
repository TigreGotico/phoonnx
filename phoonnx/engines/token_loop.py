"""The parts of the autoregressive token loop that the codec-LM engines have in common."""
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime

from phoonnx.engines._sampling import ranked, softmax


def read_kv_shape(session: onnxruntime.InferenceSession, prefix: str,
                  suffix: str = "") -> Tuple[List[str], int, int]:
    """The KV-cache inputs of a graph that match ``prefix`` and ``suffix``.

    Returns their names, and the head count and head size of the first one. Both are
    0 when no input matches.
    """
    cache = [i for i in session.get_inputs()
             if i.name.startswith(prefix) and i.name.endswith(suffix)]
    if not cache:
        return [], 0, 0
    shape = cache[0].shape  # [batch, heads, length, head_dim]
    return [i.name for i in cache], int(shape[1]), int(shape[3])


def decode(session: onnxruntime.InferenceSession, prompt_ids: List[int],
           cache: Dict[str, str], empty: np.ndarray,
           pick: Callable[[Dict[str, np.ndarray], List[int]], Optional[int]],
           max_new: int) -> List[int]:
    """Prefill the prompt, then feed back one token per step through the same graph.

    For a graph that takes ``input_ids``, ``attention_mask`` and ``position_ids``.
    ``cache`` maps each past input to its present output, and ``empty`` is the past
    of the prefill. ``pick`` gets the graph outputs and the tokens so far, and returns
    the next token, or ``None`` to stop. A result of ``max_new`` tokens hit the limit.
    """
    out_names = [o.name for o in session.get_outputs()]
    ids = np.asarray(prompt_ids, np.int64).reshape(1, -1)
    length = ids.shape[1]
    feed = {
        "input_ids": ids,
        "attention_mask": np.ones((1, length), np.int64),
        "position_ids": np.arange(length, dtype=np.int64)[None, :],
        **{past: empty for past in cache},
    }
    named = dict(zip(out_names, session.run(None, feed)))

    generated: List[int] = []
    for step in range(max_new):
        token = pick(named, generated)
        if token is None:
            break
        generated.append(token)
        if step == max_new - 1:
            break
        position = length + step
        feed = {
            "input_ids": np.asarray([[token]], np.int64),
            "attention_mask": np.ones((1, position + 1), np.int64),
            "position_ids": np.asarray([[position]], np.int64),
            **{past: named[present] for past, present in cache.items()},
        }
        named = dict(zip(out_names, session.run(None, feed)))
    return generated


def filter_top_k_top_p(scores: np.ndarray, top_k: int, top_p: float) -> np.ndarray:
    """Set to ``-inf`` the scores outside the top-k, then those outside the nucleus."""
    s = scores
    if 0 < top_k < s.shape[0]:
        threshold = float(np.partition(s, -top_k)[-top_k])
        s = np.where(s < threshold, -np.inf, s)
    if 0 < top_p < 1:
        order = ranked(s, top_k)
        cumulative = np.cumsum(softmax(s[order]))
        keep = np.ones(order.shape[0], bool)
        # keep every token up to and including the one that crosses top_p
        keep[1:] = cumulative[:-1] < top_p
        masked = np.full_like(s, -np.inf)
        masked[order[keep]] = s[order[keep]]
        s = masked
    return s
