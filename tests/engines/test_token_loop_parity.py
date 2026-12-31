"""The token ids every autoregressive loop draws from fake graphs and seed 0.

A fake model graph seeds its output from the step and from a checksum of all it is fed:
the name, shape and bytes of every input. The output is the logits; for the two global
graphs of MOSS-TTS-Nano it is the hidden state. Each cache output is the fed past plus
new positions, filled with a value that names the step, the layer, and key or value.
So a loop that feeds back another token, mask, position or cache tensor, or puts a
cache tensor in another input, draws other ids. The embedding graph of Chatterbox
returns the ids and positions it is fed. Each graph the loop runs also refuses an input
of another dtype. ``stop`` cases end before the limit, ``cap`` cases at it.
"""
import zlib

import numpy as np
import pytest

from phoonnx.engines import sparktts
from phoonnx.engines.chatterbox import STOP_SPEECH_TOKEN
from phoonnx.engines.mosstts import (
    AUDIO_ASSISTANT_SLOT_TOKEN_ID, AUDIO_END_TOKEN_ID, N_VQ, MossTTSNanoAdapter,
)
from phoonnx.engines.orpheus import AUDIO_TOKEN_BASE, AUDIO_TOKEN_LAST, END_OF_SPEECH
from phoonnx.util import LOG
from tests.engines import test_chatterbox, test_llasa, test_mosstts, test_neutts, test_orpheus
from tests.engines import test_outetts, test_sparktts
from tests.engines.test_llasa import adapter as llasa_adapter  # noqa: F401  (fixture)
from tests.engines.test_neutts import adapter as neutts_adapter  # noqa: F401  (fixture)

PROMPT = [1, 2, 3, 12, 13, 14]
CAP = 80
STOP_LIMIT = 400

#: the inputs that are float32; every other input is an integer
FLOAT_INPUTS = ("past_key", "past_value", "local_past", "inputs_embeds", "global_hidden",
                "exaggeration")


def _seed(feed, int_type=np.int64):
    """A checksum of all a graph is fed. Fails on an input of another dtype."""
    crc = 0
    for name in sorted(feed):
        array = feed[name]
        assert array.dtype == (np.float32 if name.startswith(FLOAT_INPUTS) else int_type), name
        crc = zlib.crc32(f"{name}{array.shape}".encode(), crc)
        crc = zlib.crc32(array.tobytes(), crc)
    return crc


def _caches(feed, past, present, layers, step, new, axis=2):
    """The cache outputs of one run: each fed past plus ``new`` positions of its own value.

    ``past`` and ``present`` are name templates with the layer ``i`` and the kind ``k``.
    """
    out = {}
    for i in range(layers):
        for j, k in enumerate(("key", "value")):
            fed = feed[past.format(i=i, k=k)]
            shape = list(fed.shape)
            shape[axis] = new
            fill = np.full(shape, (step * 100 + i * 2 + j) * 1e-4, np.float32)
            out[present.format(i=i, k=k)] = np.concatenate([fed, fill], axis=axis)
    return out


def _draw(size, *key):
    return np.random.default_rng([int(k) for k in key]).normal(0.0, 2.0, size).astype(np.float32)


def _end_bias(logits, end, stop):
    logits[..., end] = logits[..., end] + 0.5 if stop else -100.0
    return logits


def _llasa(request, params, stop):
    ad = request.getfixturevalue("llasa_adapter")

    def fn(feed, i):
        logits = _draw((1, 1, test_llasa.VOCAB), i, _seed(feed))
        out = _caches(feed, "past_key_values.{i}.{k}", "present.{i}.{k}", test_llasa.LAYERS,
                      i, feed["input_ids"].shape[1])
        out["logits"] = _end_bias(logits, test_llasa.END_ID, stop)
        return out

    session = test_llasa._FakeSession(test_llasa._lm_names(), fn, test_llasa._lm_inputs())
    return session, ad.generate(session, PROMPT, params, np.random.default_rng(0))


def _neutts(request, params, stop):
    ad = request.getfixturevalue("neutts_adapter")

    def fn(feed, i):
        logits = _draw((1, test_neutts.VOCAB), i, _seed(feed))
        _end_bias(logits, test_neutts.END_ID, stop)
        _end_bias(logits, test_neutts.EOS_ID, stop)
        out = _caches(feed, "past_{k}_{i}", "present_{k}_{i}", test_neutts.LAYERS,
                      i, feed["input_ids"].shape[1])
        out["logits"] = logits
        return out

    session = test_neutts._FakeSession(test_neutts._lm_names(), fn, test_neutts._lm_inputs())
    return session, ad.generate(session, PROMPT, params, np.random.default_rng(0))


def _orpheus(request, params, stop):
    def fn(feed, i):
        seq = feed["input_ids"].shape[1]
        logits = np.full((1, seq, AUDIO_TOKEN_LAST + 1), -100.0, np.float32)
        logits[0, -1, AUDIO_TOKEN_BASE:AUDIO_TOKEN_BASE + 40] = _draw(40, i, _seed(feed))
        logits[0, -1, END_OF_SPEECH] = 2.0 if stop else -100.0
        caches = _caches(feed, "past_key_values.{i}.{k}", "present.{i}.{k}",
                         test_orpheus.LAYERS, i, seq)
        return [logits, *caches.values()]

    session = test_orpheus._FakeSession(fn)
    ad = test_orpheus._adapter()
    return session, ad.generate(session, PROMPT, params, np.random.default_rng(0))


def _outetts(request, params, stop):
    def fn(feed, i):
        seq = feed["input_ids"].shape[1]
        logits = np.full((1, seq, test_outetts.VOCAB), -10.0, np.float32)
        logits[0, -1] = _draw(test_outetts.VOCAB, i, _seed(feed))
        _end_bias(logits, test_outetts.AUDIO_END_ID, stop)
        _end_bias(logits, test_outetts.EOS_ID, stop)
        out = _caches(feed, "past_key_values.{i}.{k}", "present.{i}.{k}", test_outetts.LAYERS,
                      i, seq)
        out["logits"] = logits
        return out

    session = test_outetts._FakeSession(test_outetts._lm_names(), fn, test_outetts._lm_inputs())
    ad = test_outetts._adapter()
    return session, ad.generate(session, PROMPT, params, np.random.default_rng(0))


def _sparktts(request, params, stop):
    ad = test_sparktts._adapter()
    eos = ad.special["<|im_end|>"]
    layers, heads, dim = (test_sparktts.NUM_LAYERS, test_sparktts.NUM_KV_HEADS,
                          test_sparktts.HEAD_DIM)
    kv = [f"{i}.{k}" for i in range(layers) for k in ("key", "value")]
    inputs = [(name, ["batch", "seq"]) for name in ("input_ids", "attention_mask", "position_ids")]
    inputs += [(f"past_key_values.{n}", ["batch", heads, "past", dim]) for n in kv]

    def fn(feed, i):
        seq = feed["input_ids"].shape[1]
        logits = np.full((1, seq, test_sparktts.VOCAB), -1e9, np.float32)
        logits[0, -1, 100:140] = _draw(40, i, _seed(feed))
        logits[0, -1, eos] = 2.0 if stop else -1e9
        out = _caches(feed, "past_key_values.{i}.{k}", "present.{i}.{k}", layers, i, seq)
        out["logits"] = logits
        return out

    session = test_llasa._FakeSession(["logits"] + [f"present.{n}" for n in kv], fn, inputs)
    request.getfixturevalue("monkeypatch").setattr(
        sparktts, "MAX_NEW_TOKENS", STOP_LIMIT if stop else CAP)
    return session, ad._generate(session, np.asarray([PROMPT], np.int64), params["temperature"],
                                 params["top_k"], params["top_p"], np.random.default_rng(0))


def _chatterbox(request, params, stop):
    ad, _ = test_chatterbox._sampling_adapter(STOP_LIMIT if stop else CAP)
    layers = 2
    ad.past_names = [f"past_key_values.{i}.{k}" for i in range(layers) for k in ("key", "value")]
    ad.num_kv_heads, ad.head_dim = 2, 2
    ad.embed_inputs = {"input_ids", "position_ids", "exaggeration"}
    ad.lm_needs_pos = True
    steps = iter(range(STOP_LIMIT))

    def embed(_, feed):
        _seed(feed)
        # the embedding holds the id and the position, so the LM checksum sees both
        return [np.stack([feed["input_ids"], feed["position_ids"]], axis=-1).astype(np.float32)]

    def lm(_, feed):
        i = next(steps)
        seq = feed["inputs_embeds"].shape[1]
        logits = np.full((1, seq, STOP_SPEECH_TOKEN + 1), -1e9, np.float32)
        logits[0, -1, 10:50] = _draw(40, i, _seed(feed))
        logits[0, -1, STOP_SPEECH_TOKEN] = 2.0 if stop else -1e9
        caches = _caches(feed, "past_key_values.{i}.{k}", "present.{i}.{k}", layers, i, seq)
        return [logits, *caches.values()]

    ad.embed_tokens = test_chatterbox._Graph(embed)
    session = test_chatterbox._Graph(lm)
    reference = (np.zeros(2400, np.float32), 24000)
    req = test_chatterbox._req(reference_audio=reference, seed=0, **params)
    audio = ad.synthesize(req, session).audio
    # the decoder stand-in returns its token input: prompt token, speech tokens, silence
    return session, [int(t) for t in audio[1:-3]]


def _mosstts(request, params, stop):
    ad = MossTTSNanoAdapter()
    test_mosstts._wire(ad)
    ad.local_layers = 2
    layers = test_mosstts.LAYERS

    def global_graph(feed, i):
        hidden = _seed(feed, np.int32) % (1 << 20) * 1e-6
        seq = feed["input_ids"].shape[1]
        if "past_key_0" in feed:
            past, step = feed, i + 1
        else:  # the prefill has no past input, and is the step before the first decode
            step = 0
            empty = np.zeros((1, 0, 12, 64), np.float32)
            past = {f"past_{k}_{j}": empty for j in range(layers) for k in ("key", "value")}
        out = _caches(past, "past_{k}_{i}", "present_{k}_{i}", layers, step, seq, axis=1)
        out["global_hidden"] = np.full((1, seq, test_mosstts.HIDDEN), hidden, np.float32)
        return out

    def local_graph(feed, i):
        text = np.zeros(AUDIO_ASSISTANT_SLOT_TOKEN_ID + 1, np.float32)
        text[AUDIO_ASSISTANT_SLOT_TOKEN_ID] = 2.0
        text[AUDIO_END_TOKEN_ID] = 1.0 if stop else -100.0
        audio = np.full((1, N_VQ, 1024), -100.0, np.float32)
        audio[0, :, :40] = _draw((N_VQ, 40), i, _seed(feed, np.int32))
        out = _caches(feed, "local_past_{k}_{i}", "local_present_{k}_{i}", ad.local_layers,
                      i, 1, axis=1)
        out.update(text_logits=text, audio_logits=audio)
        return out

    prefill = test_mosstts._FakeSession(test_mosstts._global_names(), global_graph)
    ad.decode_step = test_mosstts._FakeSession(test_mosstts._global_names(), global_graph)
    ad.local_cached_step = test_mosstts._FakeSession(
        ["text_logits", "audio_logits"] + [f"local_present_{k}_{j}" for j in range(ad.local_layers)
                                           for k in ("key", "value")], local_graph)
    p = {**ad.default_params(), **params, "sample_mode": "full",
         "max_new_frames": 40 if stop else 6}
    frames = ad.generate_frames(prefill, ad.build_prompt_rows([list(range(N_VQ))], PROMPT), p,
                                np.random.default_rng(0))
    return prefill, [token for frame in frames for token in frame]


ALT = {"temperature": 0.7, "top_k": 20, "repetition_penalty": 1.5}

#: engine -> (runner, sampling options of each setting)
ENGINES = {
    "llasa": (_llasa, {"default": {}, "alt": {"temperature": 0.7, "top_p": 0.7}}),
    "neutts": (_neutts, {"default": {}, "alt": ALT}),
    "orpheus": (_orpheus, {"default": {}, "alt": {"temperature": 0.7, "repetition_penalty": 1.5}}),
    "outetts": (_outetts, {"default": {}, "alt": {**ALT, "min_p": 0.1}}),
    "sparktts": (_sparktts, {"default": {"temperature": 0.8, "top_k": 50, "top_p": 0.95},
                             "alt": {"temperature": 0.7, "top_k": 20, "top_p": 0.8}}),
    "chatterbox": (_chatterbox, {"default": {}, "alt": {"temperature": 0.7, "top_p": 0.7}}),
    "mosstts": (_mosstts, {"default": {}, "alt": {"audio_temperature": 0.7, "audio_top_k": 20,
                                                   "audio_repetition_penalty": 1.5,
                                                   "text_temperature": 0.7}}),
}

#: returned ids of a run that reaches its limit; chatterbox drops the last sampled id
CAP_LENGTH = {"chatterbox": CAP - 1, "mosstts": 6 * N_VQ}

EXPECTED = {
    ("llasa", "default", True): [
        14, 15, 28, 41, 30, 44, 46, 44, 29, 48, 11, 25, 37, 22, 27, 31, 33, 12, 25, 49, 34, 19, 49,
        35, 38, 49, 39, 21, 34, 45, 15, 49, 38, 12, 32, 18, 25, 49, 26, 38, 11, 11, 36, 48, 38, 18,
        22, 12, 12, 11, 40, 35, 10, 31, 31, 18, 36, 40, 21, 22, 28, 19, 40, 15, 46, 23, 24, 45, 13,
        21, 11, 17],
    ("llasa", "default", False): [
        14, 15, 28, 41, 30, 44, 46, 44, 29, 48, 41, 46, 34, 49, 15, 39, 37, 28, 38, 21, 30, 49, 48,
        16, 46, 32, 25, 17, 29, 27, 48, 20, 46, 10, 48, 17, 23, 27, 35, 21, 14, 39, 35, 36, 35, 46,
        17, 36, 27, 33, 17, 35, 10, 31, 31, 18, 36, 40, 21, 22, 28, 19, 40, 15, 46, 23, 24, 45, 13,
        21, 11, 18, 46, 47, 24, 18, 33, 35, 29, 17],
    ("llasa", "alt", True): [
        38, 26, 15, 18, 13, 42, 10],
    ("llasa", "alt", False): [
        38, 26, 15, 18, 13, 42, 10, 24, 26, 24, 35, 39, 34, 49, 16, 14, 44, 43, 12, 30, 12, 13, 12,
        25, 13, 15, 27, 36, 12, 12, 17, 43, 34, 36, 25, 24, 46, 29, 27, 28, 33, 29, 39, 42, 42, 10,
        17, 13, 14, 23, 21, 34, 17, 38, 44, 47, 18, 30, 29, 28, 40, 37, 28, 27, 39, 46, 22, 32, 33,
        32, 39, 29, 47, 41, 38, 29, 25, 19, 20, 20],
    ("neutts", "default", True): [
        56, 16, 13],
    ("neutts", "default", False): [
        56, 16, 13, 21, 50, 49, 41, 53, 60, 63, 41, 14, 61, 18, 59, 9, 45, 45, 7, 61, 18, 8, 54,
        56, 25, 57, 61, 46, 16, 20, 10, 36, 35, 34, 28, 30, 55, 33, 62, 37, 46, 3, 26, 17, 3, 31,
        2, 23, 23, 40, 58, 27, 52, 31, 34, 0, 26, 43, 34, 0, 39, 15, 3, 18, 43, 44, 16, 47, 54, 22,
        11, 52, 18, 49, 48, 54, 13, 58, 59, 32],
    ("neutts", "alt", True): [
        56, 18, 36, 15, 48, 62, 57, 58, 26, 16, 52],
    ("neutts", "alt", False): [
        56, 18, 36, 15, 48, 62, 57, 58, 26, 16, 52, 0, 58, 4, 33, 63, 53, 44, 24, 26, 10, 25, 55,
        45, 51, 30, 62, 42, 46, 42, 32, 19, 7, 28, 22, 42, 9, 17, 57, 45, 33, 8, 61, 47, 16, 39,
        34, 35, 14, 54, 23, 21, 49, 10, 24, 13, 21, 35, 22, 23, 29, 3, 4, 31, 3, 37, 17, 38, 22, 1,
        40, 61, 50, 50, 18, 43, 27, 63, 54, 11],
    ("orpheus", "default", True): [
        128289, 128294, 128293, 128295, 128286, 128284, 128296, 128281, 128288, 128300, 128295,
        128266, 128298],
    ("orpheus", "default", False): [
        128289, 128294, 128293, 128295, 128286, 128284, 128296, 128281, 128288, 128300, 128295,
        128266, 128298, 128280, 128302, 128304, 128285, 128287, 128292, 128297, 128272, 128268,
        128274, 128289, 128284, 128290, 128293, 128275, 128280, 128294, 128284, 128284, 128273,
        128296, 128287, 128291, 128299, 128304, 128294, 128282, 128280, 128288, 128276, 128267,
        128280, 128283, 128289, 128285, 128280, 128277, 128277, 128271, 128305, 128284, 128270,
        128283, 128305, 128301, 128274, 128273, 128290, 128279, 128274, 128280, 128288, 128276,
        128269, 128304, 128284, 128279, 128293, 128298, 128288, 128283, 128274, 128279, 128297,
        128300, 128300, 128283],
    ("orpheus", "alt", True): [
        128289, 128294, 128293, 128288, 128302, 128300, 128283, 128294, 128277, 128297, 128300,
        128274, 128304, 128267, 128304, 128296, 128295, 128278, 128276, 128284, 128271, 128291,
        128278, 128287, 128285, 128266, 128298, 128282, 128292, 128286, 128273, 128269, 128270,
        128290, 128283, 128295, 128290, 128301, 128292, 128281, 128295, 128279, 128272, 128272,
        128283, 128303, 128275, 128280, 128275, 128288, 128300, 128295, 128305],
    ("orpheus", "alt", False): [
        128289, 128294, 128293, 128288, 128302, 128300, 128283, 128294, 128277, 128297, 128300,
        128274, 128304, 128267, 128304, 128296, 128295, 128278, 128276, 128284, 128271, 128291,
        128292, 128285, 128303, 128301, 128287, 128299, 128281, 128269, 128294, 128273, 128272,
        128290, 128283, 128284, 128293, 128298, 128280, 128282, 128282, 128270, 128280, 128298,
        128284, 128301, 128275, 128283, 128271, 128295, 128298, 128266, 128305, 128284, 128272,
        128268, 128272, 128286, 128297, 128270, 128279, 128294, 128287, 128297, 128287, 128292,
        128268, 128301, 128285, 128276, 128277, 128304, 128286, 128299, 128293, 128287, 128277,
        128302, 128300, 128283],
    ("outetts", "default", True): [
        25, 18, 1, 18, 13, 54, 40, 37, 19],
    ("outetts", "default", False): [
        25, 18, 1, 18, 13, 54, 40, 38, 8, 61, 21, 13, 28, 45, 24, 24, 57, 39, 12, 58, 23, 22, 34,
        42, 40, 15, 29, 52, 18, 53, 63, 18, 11, 42, 26, 13, 55, 24, 12, 51, 35, 4, 9, 1, 39, 41,
        62, 61, 31, 48, 63, 59, 16, 7, 59, 44, 17, 46, 0, 13, 12, 27, 56, 13, 8, 56, 40, 49, 20,
        19, 61, 15, 28, 41, 38, 37, 14, 30, 33, 41],
    ("outetts", "alt", True): [
        38, 26, 15],
    ("outetts", "alt", False): [
        38, 26, 15, 14, 41, 42, 45, 8, 46, 50, 44, 1, 51, 20, 39, 21, 60, 56, 8, 31, 8, 4, 27, 60,
        48, 43, 57, 35, 38, 55, 52, 19, 8, 30, 54, 23, 16, 53, 61, 24, 37, 10, 27, 32, 61, 61, 49,
        52, 7, 58, 40, 34, 17, 13, 29, 0, 23, 34, 16, 9, 2, 40, 3, 35, 38, 36, 28, 62, 26, 15, 37,
        44, 33, 45, 23, 41, 46, 54, 57, 41],
    ("sparktts", "default", True): [
        114, 137, 116, 125, 121],
    ("sparktts", "default", False): [
        114, 137, 116, 125, 121, 124, 121, 127, 139, 108, 127, 110, 137, 127, 136, 139, 133, 110,
        111, 109, 105, 128, 103, 132, 110, 127, 100, 102, 110, 112, 134, 113, 134, 107, 119, 123,
        123, 135, 134, 112, 110, 102, 108, 116, 103, 127, 112, 134, 110, 114, 124, 132, 114, 130,
        132, 111, 139, 139, 101, 130, 108, 120, 138, 110, 135, 126, 111, 105, 118, 132, 123, 134,
        108, 109, 128, 110, 123, 137, 137, 102],
    ("sparktts", "alt", True): [
        109, 117, 102, 125, 109, 118, 114, 132, 121, 107, 114, 113, 124, 101, 134, 118, 134, 116,
        108, 131, 108, 120, 108, 131, 131, 112, 119, 100, 132, 104, 108, 123, 101, 135, 119, 123,
        123, 126, 102, 107, 129, 139, 136, 139, 117, 117, 134, 130, 136, 119, 101, 132, 129, 124,
        127],
    ("sparktts", "alt", False): [
        109, 117, 102, 125, 109, 118, 114, 132, 121, 107, 114, 113, 124, 101, 134, 118, 134, 116,
        108, 131, 108, 120, 108, 131, 131, 112, 119, 100, 132, 104, 108, 123, 101, 135, 119, 123,
        113, 122, 125, 111, 109, 119, 106, 127, 109, 131, 115, 137, 124, 133, 111, 132, 129, 124,
        127, 107, 105, 107, 128, 119, 116, 129, 108, 125, 119, 122, 122, 115, 130, 119, 110, 134,
        108, 102, 138, 103, 112, 106, 135, 129],
    ("chatterbox", "default", True): [
        30, 44, 23, 26],
    ("chatterbox", "default", False): [
        37, 15, 38, 31, 10, 27, 35, 34, 29, 17, 14, 22, 40, 25, 26, 16, 21, 12, 25, 39, 29, 13, 27,
        33, 43, 32, 19, 31, 27, 39, 36, 24, 49, 28, 45, 11, 22, 25, 14, 48, 20, 38, 47, 48, 32, 42,
        26, 23, 26, 41, 40, 41, 25, 46, 22, 46, 22, 22, 16, 37, 44, 32, 49, 45, 13, 26, 16, 32, 25,
        26, 14, 20, 42, 32, 39, 41, 49, 36, 25],
    ("chatterbox", "alt", True): [
        31, 32, 47, 43, 28, 31, 36, 33, 25, 48, 46, 13, 27, 25, 47, 30, 20, 17, 34, 16, 38, 18, 26,
        39, 37, 12, 10, 29, 27, 39, 26, 19, 30, 18, 22, 38, 40, 23, 35, 28, 43, 33, 15, 23, 43, 44,
        42],
    ("chatterbox", "alt", False): [
        31, 32, 47, 43, 28, 31, 36, 33, 25, 48, 41, 42, 49, 43, 21, 10, 13, 38, 39, 26, 35, 46, 37,
        47, 15, 35, 29, 44, 31, 12, 45, 20, 49, 28, 19, 15, 32, 27, 11, 23, 11, 34, 20, 24, 22, 25,
        42, 29, 49, 35, 42, 23, 13, 17, 40, 38, 10, 30, 27, 19, 48, 43, 17, 20, 42, 23, 44, 20, 31,
        35, 40, 39, 40, 38, 25, 38, 18, 16, 30],
    ("mosstts", "default", True): [
        26, 0, 1, 25, 32, 20, 31, 20, 25, 36, 1, 28, 19, 32, 11, 30, 16, 4, 3, 2, 19, 37, 19, 28,
        39, 37, 33, 12, 22, 31, 26, 38, 31, 35, 35, 33, 3, 22, 8, 12, 25, 11, 27, 14, 27, 11, 30,
        29, 34, 5, 7, 14, 15, 34, 14, 5, 28, 15, 6, 34, 10, 5, 6, 22, 3, 24, 36, 21, 35, 25, 11,
        17, 23, 37, 0, 13, 18, 16, 15, 32],
    ("mosstts", "default", False): [
        26, 0, 1, 25, 32, 20, 31, 20, 25, 36, 1, 28, 19, 32, 11, 30, 16, 4, 3, 2, 19, 37, 19, 28,
        39, 37, 33, 12, 22, 31, 26, 38, 31, 35, 35, 33, 3, 22, 8, 12, 25, 11, 27, 14, 27, 11, 30,
        29, 34, 5, 7, 14, 15, 34, 14, 5, 28, 15, 6, 34, 10, 5, 6, 22, 3, 24, 36, 21, 35, 25, 11,
        17, 23, 37, 0, 13, 18, 16, 15, 32, 30, 24, 25, 21, 38, 38, 2, 29, 34, 39, 13, 33, 31, 18,
        36, 23],
    ("mosstts", "alt", True): [
        26, 0, 1, 25, 32, 20, 31, 14, 24, 22, 2, 16, 14, 25, 9, 39, 0, 31, 1, 4, 20, 14, 13, 8, 31,
        35, 20, 32, 23, 17, 17, 24, 23, 22, 20, 32, 9, 38, 21, 7, 11, 25, 38, 5, 21, 2, 39, 23, 20,
        2, 19, 10, 27, 35, 8, 4, 5, 14, 3, 19, 12, 23, 1, 34, 22, 14, 32, 3, 36, 13, 32, 29, 35,
        36, 37, 39, 19, 30, 23, 31, 27, 34, 7, 31, 33, 24, 0, 26, 10, 39, 21, 36, 22, 37, 12, 22,
        35, 28, 35, 20, 30, 12, 20, 27, 0, 27, 8, 37, 20, 28, 36, 17, 8, 24, 36, 21, 21, 26, 14,
        12, 3, 15, 22, 23, 28, 34, 30, 19],
    ("mosstts", "alt", False): [
        26, 0, 1, 25, 32, 20, 31, 14, 24, 22, 2, 16, 14, 25, 9, 39, 0, 31, 1, 4, 20, 14, 13, 8, 31,
        35, 20, 32, 23, 17, 17, 24, 23, 22, 20, 32, 9, 38, 21, 7, 11, 25, 38, 5, 21, 2, 39, 23, 20,
        2, 19, 10, 27, 35, 8, 4, 5, 14, 3, 19, 12, 23, 1, 34, 22, 14, 32, 3, 36, 13, 32, 29, 35,
        36, 37, 39, 19, 30, 23, 31, 27, 34, 7, 31, 33, 24, 0, 26, 10, 39, 21, 36, 22, 37, 12, 22],
}


def _case(request, engine, setting, stop):
    """The fake session of one case and the ids its loop returns."""
    run, settings = ENGINES[engine]
    params = dict(settings[setting])
    # sparktts, chatterbox and mosstts take their limit from elsewhere
    if engine not in ("sparktts", "chatterbox", "mosstts"):
        params["max_new_tokens"] = STOP_LIMIT if stop else CAP
    return run(request, params, stop)


@pytest.mark.parametrize("stop", [True, False], ids=["stop", "cap"])
@pytest.mark.parametrize("setting", ["default", "alt"])
@pytest.mark.parametrize("engine", list(ENGINES))
def test_loop_draws_the_stored_ids(request, engine, setting, stop):
    _, tokens = _case(request, engine, setting, stop)
    cap = CAP_LENGTH.get(engine, CAP)
    if stop:
        longest = {"chatterbox": STOP_LIMIT - 1, "mosstts": 40 * N_VQ}.get(engine, STOP_LIMIT)
        assert 0 < len(tokens) < longest
    else:
        assert len(tokens) == cap
    assert [int(t) for t in tokens] == EXPECTED[engine, setting, stop]


@pytest.mark.parametrize("engine", ["llasa", "neutts", "outetts", "sparktts"])
def test_the_model_does_not_run_after_the_last_token(request, engine):
    session, tokens = _case(request, engine, "default", False)
    # the prefill gives the first token, each later run one more
    assert (len(tokens), len(session.feeds)) == (CAP, CAP)


def test_llasa_warns_at_the_token_limit(request, monkeypatch):
    warnings = []
    monkeypatch.setattr(LOG, "warning", lambda *args: warnings.append(args))
    _case(request, "llasa", "default", False)
    assert warnings == [("Llasa hit the %d-token cap (%.1fs) without an end token", 80, 1.6)]
