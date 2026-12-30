"""Outputs of the alignment and masking helpers that each training engine uses.

Each helper is reached through the name that the engine's own code imports.
The literals are the sha256 of the outputs over seeded inputs: equal literals
mean bit-equal helpers. Inputs are given in one layout, ``[b, t_text, t_mel]``,
and converted to the layout of the helper.
"""
import hashlib
import importlib
from functools import lru_cache

import numpy as np
import pytest

torch = pytest.importorskip("torch")

SEEDS = range(50)


def _resolve(dotted: str):
    module, *attrs = dotted.split(":")
    obj = importlib.import_module(module)
    for attr in attrs[0].split("."):
        obj = getattr(obj, attr)
    return obj


def _digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        assert t.device.type == "cpu"
        h.update(f"{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def _lengths(rng, group):
    """Batch of true (text, mel) lengths inside 3..40 tokens and 10..200 frames."""
    b = rng.randint(1, 5)
    if group == "short":  # more tokens than frames
        t_mel = rng.randint(10, 39, size=b)
        t_text = np.array([rng.randint(m + 1, 41) for m in t_mel])
    else:
        t_mel = rng.randint(10, 201, size=b)
        t_text = np.array([rng.randint(3, min(40, m) + 1) for m in t_mel])
    return t_text, t_mel


def _lens_mask(lengths, size):
    return np.arange(size)[None, :] < lengths[:, None]


@lru_cache(maxsize=None)
def _mas_cases(group):
    """(value, mask) pairs ``[b, t_text, t_mel]``.

    ``float``: log-likelihoods, the scores of VITS, GlowTTS, Matcha and Rapido.
    ``probs``: non-negative scores with exact zeros, the input of StyleTTS2.
    ``ties``: small integers, where many paths have the same sum.
    ``short``: log-likelihoods with more tokens than frames.
    """
    cases = []
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        t_text, t_mel = _lengths(rng, group)
        b = len(t_text)
        # one padded column and row beyond the longest item, in some batches
        shape = (b, int(t_text.max()) + seed % 2, int(t_mel.max()) + seed % 3)
        if group == "ties":
            value = rng.randint(-2, 1, size=shape).astype(np.float64)
        elif group == "probs":
            value = rng.random_sample(shape)
            value *= value
            value *= value
            value[value < 0.05] = 0.0
        else:
            value = rng.standard_normal(shape) * rng.choice([1.0, 30.0, 1000.0]) - 5.0
        mask = _lens_mask(t_text, shape[1])[:, :, None] & _lens_mask(t_mel, shape[2])[:, None, :]
        dtype = [torch.float32, torch.float32, torch.float64, torch.float16][seed % 4]
        value = torch.from_numpy(value).to(dtype)
        mask = torch.from_numpy(mask)
        if seed % 5:
            mask = mask.to(dtype)
        cases.append((value, mask))
    return cases


def _text_first(fn, value, mask):
    return fn(value, mask)


def _mel_first(fn, value, mask):
    return fn(value.transpose(1, 2).contiguous(), mask.transpose(1, 2).contiguous()).transpose(1, 2)


MAS = {
    "vits": ("phoonnx_train.vits.models:monotonic_align.maximum_path", _mel_first),
    "glowtts": ("phoonnx_train.glowtts.glow:maximum_path", _mel_first),
    "matcha": ("phoonnx_train.matcha.lightning:maximum_path", _text_first),
    "rapido": ("phoonnx_train.rapido.alignment:maximum_path", _text_first),
    "styletts2": ("phoonnx_train.styletts2.utils:maximum_path", _text_first),
    "fastpitch": ("phoonnx_train.fastpitch.model:maximum_path", _text_first),
}
MAS_GROUPS = ("float", "probs", "ties", "short")


def _mas_digest(copy, group):
    dotted, call = MAS[copy]
    fn = _resolve(dotted)
    out = []
    for value, mask in _mas_cases(group):
        path = call(fn, value, mask)
        assert path.dtype == value.dtype and path.shape == value.shape
        out.append(path)
    return _digest(out)


@lru_cache(maxsize=None)
def _sequence_mask_cases():
    """Argument tuples: integer lengths with and without a maximum, float lengths with one."""
    cases = []
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        _, t_mel = _lengths(rng, "float")
        lengths = torch.from_numpy(t_mel).to(torch.int32 if seed % 2 else torch.int64)
        cases.append((lengths,))
        cases.append((lengths, int(t_mel.max()) + seed % 4))
        cases.append((lengths, lengths.max()))
        cases.append((lengths, 7))
        cases.append((lengths.float() - 0.5 * (seed % 2), int(t_mel.max()) + 2))
    return cases


SEQUENCE_MASK = {
    "vits": "phoonnx_train.vits.models:sequence_mask",
    "glowtts": "phoonnx_train.glowtts.glow:sequence_mask",
    "xvits": "phoonnx_train.xvits.export:sequence_mask",
    "glowtts_encoder": "phoonnx_train.glowtts.encoder:sequence_mask",
    "matcha": "phoonnx_train.matcha.lightning:sequence_mask",
    "matcha_text_encoder": "phoonnx_train.matcha.text_encoder:sequence_mask",
    "optispeech": "phoonnx_train.optispeech.model.generator:sequence_mask",
    "fastpitch": "phoonnx_train.fastpitch.model:sequence_mask",
}


@lru_cache(maxsize=None)
def _generate_path_cases():
    """(duration ``[b, t_text]``, mask ``[b, t_text, t_mel]``) pairs."""
    cases = []
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        t_text, t_mel = _lengths(rng, "float")
        b = len(t_text)
        n_text, n_mel = int(t_text.max()) + seed % 2, int(t_mel.max()) + seed % 3
        duration = rng.random_sample((b, n_text)) * 2.0 * (t_mel / t_text)[:, None]
        duration *= _lens_mask(t_text, n_text)
        if seed % 3 == 0:
            duration = np.ceil(duration)
        elif seed % 3 == 1:
            duration = np.ceil(duration) * 1.15  # a length scale on whole frames
        mask = _lens_mask(t_text, n_text)[:, :, None] & _lens_mask(t_mel, n_mel)[:, None, :]
        dtype = [torch.float32, torch.float32, torch.float64, torch.float16][seed % 4]
        duration = torch.from_numpy(duration).to(dtype)
        if seed % 7 == 0:
            duration = duration.ceil().to(torch.int64)
        cases.append((duration, torch.from_numpy(mask).to(dtype)))
    return cases


def _flat_path(fn, duration, mask):
    return fn(duration, mask)


def _channel_path(fn, duration, mask):
    """VITS layout: ``[b, 1, t_text]`` and ``[b, 1, t_mel, t_text]``."""
    out = fn(duration.unsqueeze(1), mask.transpose(1, 2).unsqueeze(1))
    assert out.shape == (mask.shape[0], 1, mask.shape[2], mask.shape[1])
    return out.squeeze(1).transpose(1, 2)


GENERATE_PATH = {
    "vits": ("phoonnx_train.vits.models:commons.generate_path", _channel_path),
    "matcha": ("phoonnx_train.matcha.lightning:generate_path", _flat_path),
    "optispeech": ("phoonnx_train.optispeech.utils:generate_path", _flat_path),
    "fastpitch": ("phoonnx_train.fastpitch.model:generate_path", _flat_path),
}


def _sequence_mask_digest(copy):
    fn = _resolve(SEQUENCE_MASK[copy])
    out = [fn(*args) for args in _sequence_mask_cases()]
    assert all(t.dtype == torch.bool for t in out)
    return _digest(out)


def _generate_path_digest(copy):
    dotted, call = GENERATE_PATH[copy]
    fn = _resolve(dotted)
    out = []
    for duration, mask in _generate_path_cases():
        path = call(fn, duration, mask)
        assert path.dtype == mask.dtype and path.shape == mask.shape
        out.append(path)
    return _digest(out)


# equal literals: bit-equal helpers. FastPitch moves on a tie, the others stay.
_MAS = {
    "float": "6093551922b19e1e12fe299545fe2f041de4462514aa4a7122e109d5427dd5c9",
    "probs": "91b8c837cad06990c1eea2db50fdd2bb3c19c7166e737a2f83bb45546c86094d",
    "ties": "2bad05dfdba526605889e8472c4f56742fd922b679ae958e9c45366c4ce46271",
    "short": "bbe76277d6d4af4aaaf18342173bf5ad2d5c3d871cf03707a0ab235d09d97cd3",
}
EXPECTED_MAS = {
    "vits": _MAS,
    "glowtts": _MAS,
    "matcha": _MAS,
    "rapido": _MAS,
    "styletts2": _MAS,
    "fastpitch": {**_MAS,
                  "probs": "f8b52e09cd7ca56dfd7961d16f4638aff373fd0633d3e2447c182a75fb4b497f",
                  "ties": "a7d27dc1362a83ff4f167164d3d089ba15c5032a7264cd9ae79d2b178620c618"},
}
EXPECTED_SEQUENCE_MASK = "c063ec684de8610668b924d687cb16160f900b601991ba69d381d0d7730b533a"
EXPECTED_GENERATE_PATH = "3bd9ad0ef2022c6ca83d8cb9c0cbb4c77e8b2dbe32945aaf25a232177a87f523"


@pytest.mark.parametrize("group", MAS_GROUPS)
@pytest.mark.parametrize("copy", MAS)
def test_maximum_path(copy, group):
    assert _mas_digest(copy, group) == EXPECTED_MAS[copy][group]


@pytest.mark.parametrize("copy", SEQUENCE_MASK)
def test_sequence_mask(copy):
    assert _sequence_mask_digest(copy) == EXPECTED_SEQUENCE_MASK


@pytest.mark.parametrize("copy", GENERATE_PATH)
def test_generate_path(copy):
    assert _generate_path_digest(copy) == EXPECTED_GENERATE_PATH
