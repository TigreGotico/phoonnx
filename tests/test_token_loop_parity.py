"""The token ids every autoregressive loop draws from fixed logits and seed 0.

Each fake graph seeds its logits from the step and from what the loop feeds it (the last
token, the mask, the position, the cache length), so a loop that feeds back something
else draws other ids. ``stop`` cases end on the stop token, ``cap`` cases at the limit.
"""
import numpy as np
import pytest

from phoonnx.engines import sparktts
from phoonnx.engines.chatterbox import STOP_SPEECH_TOKEN
from phoonnx.engines.mosstts import (
    AUDIO_ASSISTANT_SLOT_TOKEN_ID, AUDIO_END_TOKEN_ID, N_VQ, MossTTSNanoAdapter,
)
from phoonnx.engines.orpheus import AUDIO_TOKEN_BASE, AUDIO_TOKEN_LAST, END_OF_SPEECH
from tests import test_chatterbox, test_llasa, test_mosstts, test_neutts, test_orpheus
from tests import test_outetts, test_sparktts
from tests.test_llasa import adapter as llasa_adapter  # noqa: F401  (fixture)
from tests.test_neutts import adapter as neutts_adapter  # noqa: F401  (fixture)

PROMPT = [1, 2, 3, 12, 13, 14]
CAP = 80
STOP_LIMIT = 400


def _draw(size, *key):
    return np.random.default_rng([int(k) for k in key]).normal(0.0, 2.0, size).astype(np.float32)


def _feed_key(feed, step):
    """What the loop fed to this step, as seed material."""
    past = next(v for n, v in feed.items() if n.startswith("past_"))
    position = feed["position_ids"][0, -1] if "position_ids" in feed else 0
    return (step, feed["input_ids"][0, -1], feed["attention_mask"].sum(), position,
            past.shape[2])


def _end_bias(logits, end, stop):
    logits[..., end] = logits[..., end] + 0.5 if stop else -100.0
    return logits


def _llasa(request, params, stop):
    ad = request.getfixturevalue("llasa_adapter")

    def fn(feed, i):
        seq = feed["input_ids"].shape[1]
        past = feed["past_key_values.0.key"].shape[2]
        logits = _draw((1, 1, test_llasa.VOCAB), *_feed_key(feed, i))
        out = {"logits": _end_bias(logits, test_llasa.END_ID, stop)}
        for j in range(test_llasa.LAYERS):
            for k in ("key", "value"):
                out[f"present.{j}.{k}"] = np.zeros(
                    (1, test_llasa.KV_HEADS, past + seq, test_llasa.HEAD_DIM), np.float32)
        return out

    session = test_llasa._FakeSession(test_llasa._lm_names(), fn, test_llasa._lm_inputs())
    return ad.generate(session, PROMPT, params, np.random.default_rng(0))


def _neutts(request, params, stop):
    ad = request.getfixturevalue("neutts_adapter")

    def fn(feed, i):
        seq = feed["input_ids"].shape[1]
        past = feed["past_key_0"].shape[2]
        logits = _draw((1, test_neutts.VOCAB), *_feed_key(feed, i))
        _end_bias(logits, test_neutts.END_ID, stop)
        _end_bias(logits, test_neutts.EOS_ID, stop)
        out = {"logits": logits}
        for j in range(test_neutts.LAYERS):
            for k in ("key", "value"):
                out[f"present_{k}_{j}"] = np.zeros(
                    (1, test_neutts.KV_HEADS, past + seq, test_neutts.HEAD_DIM), np.float32)
        return out

    session = test_neutts._FakeSession(test_neutts._lm_names(), fn, test_neutts._lm_inputs())
    return ad.generate(session, PROMPT, params, np.random.default_rng(0))


def _orpheus(request, params, stop):
    def fn(feed, i):
        seq = feed["input_ids"].shape[1]
        past = feed["past_key_values.0.key"].shape[2]
        logits = np.full((1, seq, AUDIO_TOKEN_LAST + 1), -100.0, np.float32)
        logits[0, -1, AUDIO_TOKEN_BASE:AUDIO_TOKEN_BASE + 40] = _draw(40, *_feed_key(feed, i))
        logits[0, -1, END_OF_SPEECH] = 2.0 if stop else -100.0
        present = np.zeros((1, test_orpheus.KV_HEADS, past + seq, test_orpheus.HEAD_DIM),
                           np.float32)
        return [logits] + [present] * (2 * test_orpheus.LAYERS)

    session = test_orpheus._FakeSession(fn)
    return test_orpheus._adapter().generate(session, PROMPT, params, np.random.default_rng(0))


def _outetts(request, params, stop):
    def fn(feed, i):
        seq = feed["input_ids"].shape[1]
        past = feed["past_key_values.0.key"].shape[2]
        logits = np.full((1, seq, test_outetts.VOCAB), -10.0, np.float32)
        logits[0, -1] = _draw(test_outetts.VOCAB, *_feed_key(feed, i))
        _end_bias(logits, test_outetts.AUDIO_END_ID, stop)
        _end_bias(logits, test_outetts.EOS_ID, stop)
        out = {"logits": logits}
        for j in range(test_outetts.LAYERS):
            for k in ("key", "value"):
                out[f"present.{j}.{k}"] = np.zeros(
                    (1, test_outetts.KV_HEADS, past + seq, test_outetts.HEAD_DIM), np.float32)
        return out

    session = test_outetts._FakeSession(test_outetts._lm_names(), fn, test_outetts._lm_inputs())
    return test_outetts._adapter().generate(session, PROMPT, params, np.random.default_rng(0))


def _sparktts(request, params, stop):
    ad = test_sparktts._adapter()
    eos = ad.special["<|im_end|>"]

    class Session(test_sparktts._FakeLMSession):
        def run(self, output_names, feed):
            outputs = super().run(output_names, feed)
            logits = np.full_like(outputs[0], -1e9)
            logits[0, -1, 100:140] = _draw(40, *_feed_key(feed, self.step))
            logits[0, -1, eos] = 2.0 if stop else -1e9
            return [logits] + outputs[1:]

    request.getfixturevalue("monkeypatch").setattr(
        sparktts, "MAX_NEW_TOKENS", STOP_LIMIT if stop else CAP)
    return ad._generate(Session([0]), np.asarray([PROMPT], np.int64), params["temperature"],
                        params["top_k"], params["top_p"], np.random.default_rng(0))


def _chatterbox(request, params, stop):
    ad, _ = test_chatterbox._sampling_adapter(STOP_LIMIT if stop else CAP)

    def lm(_, feed):
        step = feed["attention_mask"].shape[1]
        seq = feed["inputs_embeds"].shape[1]
        logits = np.full((1, seq, STOP_SPEECH_TOKEN + 1), -1e9, np.float32)
        logits[0, -1, 10:50] = _draw(40, step, feed["past_key_values.0.key"].shape[2])
        logits[0, -1, STOP_SPEECH_TOKEN] = 1.0 if stop else -1e9
        return [logits, np.zeros((1, 1, step, 1), np.float32)]

    reference = (np.zeros(2400, np.float32), 24000)
    req = test_chatterbox._req(reference_audio=reference, seed=0, **params)
    audio = ad.synthesize(req, test_chatterbox._Graph(lm)).audio
    # the decoder stand-in returns its token input: prompt token, speech tokens, silence
    return [int(t) for t in audio[1:-3]]


def _mosstts(request, params, stop):
    ad = MossTTSNanoAdapter()
    prefill = test_mosstts._wire(ad)

    def fn(feed, i):
        key = (i, feed["audio_token_id"][0], feed["channel_index"][0], feed["step_type"][0],
               feed["past_valid_lengths"][0])
        text = np.zeros(AUDIO_ASSISTANT_SLOT_TOKEN_ID + 1, np.float32)
        text[AUDIO_ASSISTANT_SLOT_TOKEN_ID] = 2.0
        text[AUDIO_END_TOKEN_ID] = 1.0 if stop else -100.0
        audio = np.full((1, N_VQ, 1024), -100.0, np.float32)
        audio[0, :, :40] = _draw((N_VQ, 40), *key)
        cache = np.zeros((1, 1, 12, 64), np.float32)
        return {"text_logits": text, "audio_logits": audio,
                "local_present_key_0": cache, "local_present_value_0": cache}

    ad.local_cached_step = test_mosstts._FakeSession(
        ["text_logits", "audio_logits", "local_present_key_0", "local_present_value_0"], fn)
    p = {**ad.default_params(), **params, "sample_mode": "full",
         "max_new_frames": 40 if stop else 6}
    frames = ad.generate_frames(prefill, ad.build_prompt_rows([list(range(N_VQ))], PROMPT), p,
                                np.random.default_rng(0))
    return [token for frame in frames for token in frame]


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
        20, 33, 27, 16, 31, 24, 11, 48, 10, 35, 36, 19, 37, 48, 17, 43, 18, 46, 46, 31, 49, 28, 16,
        16, 32, 44, 14, 28, 41],
    ("llasa", "default", False): [
        20, 33, 27, 16, 31, 24, 11, 48, 10, 13, 12, 49, 34, 18, 34, 34, 16, 36, 10, 34, 49, 28, 12,
        19, 27, 30, 38, 11, 39, 26, 31, 18, 15, 25, 10, 31, 37, 20, 36, 13, 44, 40, 22, 40, 10, 22,
        26, 16, 29, 29, 24, 31, 19, 24, 47, 33, 42, 44, 22, 42, 41, 43, 22, 34, 42, 15, 46, 20, 46,
        47, 45, 34, 29, 21, 48, 30, 40, 24, 31, 23],
    ("llasa", "alt", True): [
        17, 15, 20, 44, 40, 27, 18, 17, 44, 41, 10, 16, 11],
    ("llasa", "alt", False): [
        17, 15, 20, 44, 40, 27, 18, 17, 44, 29, 24, 43, 32, 47, 23, 22, 43, 29, 38, 16, 35, 14, 43,
        22, 13, 32, 36, 18, 12, 36, 12, 35, 42, 24, 26, 46, 36, 32, 46, 34, 40, 43, 40, 17, 18, 12,
        44, 44, 38, 14, 15, 13, 19, 24, 49, 19, 15, 21, 43, 33, 48, 26, 19, 19, 44, 23, 21, 46, 34,
        35, 35, 25, 29, 20, 24, 27, 33, 37, 30, 37],
    ("neutts", "default", True): [
        17, 60, 34, 13],
    ("neutts", "default", False): [
        17, 60, 34, 13, 61, 32, 23, 20, 52, 9, 32, 17, 29, 25, 58, 9, 61, 22, 51, 45, 1, 8, 44, 56,
        25, 46, 63, 31, 56, 28, 48, 16, 10, 24, 26, 21, 54, 61, 27, 62, 57, 54, 48, 4, 57, 25, 22,
        26, 28, 47, 40, 20, 36, 10, 19, 33, 37, 60, 25, 3, 38, 28, 16, 13, 0, 58, 59, 49, 12, 55,
        18, 52, 35, 58, 42, 45, 32, 61, 60, 17],
    ("neutts", "alt", True): [
        30, 10, 7, 18, 55, 52, 34, 27, 20, 60, 42, 1, 41, 0, 62, 32, 61, 22, 51, 45, 1, 8, 44, 56,
        17, 31, 57, 63, 47, 37, 28, 36, 2, 48, 38, 19, 14, 38, 63, 43, 39, 17, 35],
    ("neutts", "alt", False): [
        30, 10, 7, 18, 55, 52, 34, 27, 20, 60, 42, 1, 41, 0, 62, 32, 61, 22, 51, 45, 1, 8, 44, 56,
        23, 22, 62, 47, 53, 41, 28, 36, 2, 48, 43, 14, 37, 62, 63, 46, 15, 11, 20, 26, 9, 59, 40,
        38, 13, 53, 54, 25, 56, 17, 11, 29, 24, 56, 39, 7, 14, 3, 19, 36, 33, 8, 10, 62, 12, 45, 57,
        55, 40, 49, 21, 17, 40, 58, 56, 50],
    ("orpheus", "default", True): [
        128285, 128274, 128305, 128274, 128292, 128293, 128304, 128302, 128300, 128298, 128303,
        128267, 128301, 128269, 128283, 128294, 128297, 128280, 128281, 128291, 128271, 128271,
        128278, 128276, 128294, 128281, 128275, 128299, 128299, 128283, 128296, 128298, 128270,
        128295, 128282, 128267, 128281, 128289, 128299, 128281, 128291, 128291, 128272, 128266,
        128281, 128295, 128276, 128304, 128267, 128298, 128293, 128276, 128304],
    ("orpheus", "default", False): [
        128285, 128274, 128305, 128274, 128292, 128293, 128304, 128302, 128300, 128298, 128303,
        128267, 128301, 128269, 128283, 128294, 128297, 128280, 128281, 128291, 128271, 128271,
        128278, 128276, 128286, 128290, 128303, 128297, 128288, 128297, 128293, 128277, 128279,
        128275, 128273, 128280, 128282, 128284, 128304, 128270, 128293, 128268, 128271, 128270,
        128304, 128292, 128272, 128274, 128281, 128283, 128298, 128299, 128279, 128268, 128285,
        128286, 128282, 128296, 128284, 128277, 128269, 128284, 128277, 128286, 128289, 128292,
        128278, 128299, 128270, 128282, 128296, 128300, 128296, 128287, 128285, 128289, 128289,
        128301, 128276, 128276],
    ("orpheus", "alt", True): [
        128285, 128274, 128276],
    ("orpheus", "alt", False): [
        128285, 128274, 128276, 128266, 128304, 128303, 128271, 128293, 128281, 128293, 128302,
        128270, 128298, 128300, 128284, 128280, 128269, 128292, 128294, 128277, 128267, 128282,
        128296, 128292, 128280, 128289, 128292, 128289, 128297, 128294, 128278, 128291, 128276,
        128288, 128273, 128279, 128295, 128305, 128283, 128287, 128281, 128283, 128289, 128285,
        128276, 128286, 128288, 128272, 128266, 128290, 128293, 128276, 128304, 128275, 128278,
        128268, 128285, 128299, 128271, 128268, 128290, 128275, 128268, 128301, 128277, 128302,
        128268, 128305, 128303, 128270, 128304, 128297, 128288, 128304, 128279, 128276, 128290,
        128302, 128303, 128282],
    ("outetts", "default", True): [
        17, 60, 34, 13],
    ("outetts", "default", False): [
        17, 60, 34, 13, 61, 32, 16, 45, 45, 56, 16, 27, 56, 2, 45, 54, 1, 14, 36, 22, 43, 20, 33,
        61, 59, 56, 48, 27, 43, 35, 62, 35, 61, 26, 1, 45, 11, 48, 62, 25, 53, 12, 16, 16, 49, 35,
        31, 20, 55, 20, 15, 1, 32, 35, 20, 37, 25, 49, 51, 28, 34, 3, 19, 36, 33, 8, 9, 56, 10, 9,
        32, 44, 42, 43, 30, 51, 47, 45, 32, 2],
    ("outetts", "alt", True): [
        17, 60, 34, 21, 47, 44, 42, 37, 36, 56, 16, 9, 54, 35, 52],
    ("outetts", "alt", False): [
        17, 60, 34, 21, 47, 44, 42, 37, 36, 56, 16, 9, 54, 35, 52, 15, 51, 49, 43, 30, 4, 18, 50,
        46, 42, 36, 62, 45, 53, 41, 28, 27, 50, 50, 25, 28, 39, 37, 53, 11, 24, 33, 50, 38, 8, 55,
        19, 63, 15, 45, 50, 24, 35, 0, 26, 26, 46, 62, 10, 14, 2, 22, 19, 36, 3, 40, 23, 58, 43, 29,
        36, 47, 31, 60, 32, 29, 51, 58, 59, 52],
    ("sparktts", "default", True): [
        112, 128, 137, 126, 126, 103, 113, 139, 130, 109, 107, 113, 111, 134, 137, 137, 119, 115,
        132, 112, 110, 104, 113, 101, 137, 139],
    ("sparktts", "default", False): [
        112, 128, 137, 126, 126, 103, 113, 139, 130, 109, 107, 113, 111, 134, 137, 137, 119, 115,
        132, 112, 110, 104, 113, 101, 137, 139, 122, 125, 126, 104, 120, 125, 108, 113, 128, 112,
        105, 132, 122, 100, 123, 124, 118, 139, 108, 126, 136, 127, 118, 107, 131, 113, 120, 118,
        119, 122, 118, 133, 124, 124, 126, 121, 119, 114, 129, 131, 105, 106, 108, 126, 131, 139,
        113, 120, 100, 111, 131, 122, 121, 138],
    ("sparktts", "alt", True): [
        106, 129, 115, 117],
    ("sparktts", "alt", False): [
        106, 129, 115, 117, 122, 114, 117, 129, 124, 134, 119, 117, 137, 110, 110, 114, 115, 117,
        104, 115, 102, 109, 103, 134, 128, 117, 129, 108, 119, 132, 124, 121, 134, 103, 125, 112,
        105, 105, 111, 132, 124, 135, 133, 134, 125, 134, 110, 132, 121, 106, 125, 137, 123, 106,
        135, 132, 101, 138, 125, 128, 114, 132, 114, 118, 130, 126, 132, 136, 117, 138, 100, 123,
        132, 106, 106, 133, 119, 132, 100, 100],
    ("chatterbox", "default", True): [
        12, 43, 47, 24, 21, 45, 27, 32, 43, 26, 44, 14, 12, 12, 48, 16, 11, 42, 12, 29, 35, 49, 47,
        30, 13, 38, 15, 30, 41, 36, 10, 23, 33, 23, 46, 26, 13, 23, 36, 25, 10, 11, 15, 10, 32, 35,
        20, 25, 17, 10, 42, 22, 38, 40, 27, 29, 26, 12, 36, 22, 49, 35, 26, 28, 17, 20, 28, 28, 34,
        27, 37, 40, 45, 20, 14, 22, 32, 31, 45, 12, 45, 45, 22, 49, 19],
    ("chatterbox", "default", False): [
        12, 43, 47, 24, 21, 45, 27, 32, 43, 41, 44, 14, 27, 12, 10, 16, 37, 42, 12, 29, 35, 48, 19,
        30, 13, 38, 11, 48, 49, 36, 16, 20, 33, 48, 46, 27, 13, 23, 36, 25, 42, 11, 14, 10, 32, 35,
        20, 25, 17, 27, 42, 22, 17, 40, 27, 29, 26, 12, 36, 22, 49, 35, 26, 27, 15, 20, 28, 28, 34,
        27, 37, 40, 45, 20, 14, 22, 20, 42, 45],
    ("chatterbox", "alt", True): [
        25, 43, 47, 24, 38, 48, 27, 36, 43, 28, 42, 14, 23, 12, 46, 16, 49, 11, 12, 28, 35, 48, 48,
        41, 13, 38, 31, 10, 49, 36, 23, 21, 30, 25, 46, 27, 45, 40, 17, 33, 42, 11, 26, 10, 32, 23,
        20, 49, 17, 49, 42, 44, 25, 40, 27, 29, 26, 16, 36, 22, 32, 35, 26, 19, 15, 17, 28, 46, 34,
        27, 27, 38, 31, 49, 20, 33, 37, 28, 41, 12, 42, 47, 48, 14, 24, 38, 42, 38, 46, 37, 14, 37,
        34, 10, 45, 20, 26, 43, 23, 24, 16, 46, 39, 37, 10, 18, 25, 39, 13, 10, 49, 30, 25, 10, 41,
        40, 40, 23, 33, 19, 46, 47, 29, 25, 45, 29, 14, 41, 47, 15, 42, 26, 42, 21, 39, 20, 39, 47,
        18, 11, 42, 42, 25, 28, 23, 32, 42, 35, 13, 31, 49, 31, 26, 13, 40, 16, 25, 15, 47, 36, 20,
        12, 38, 43, 31, 46, 15, 41, 44, 42, 27, 45, 39, 35, 47, 27, 37, 30, 18, 21, 31, 42, 39, 16,
        18, 17, 22, 44, 24, 41, 16, 42, 16, 12, 32, 28, 12, 49, 33, 37, 31, 46, 23, 23, 47, 34, 40,
        11, 23, 47, 12, 43, 18, 28, 42, 32, 19, 31, 32, 34, 48, 23, 41, 34, 43, 31, 27, 19, 32, 17,
        13, 10, 27, 39, 29, 10, 39, 13, 37, 32, 14, 30, 46, 31, 21, 29, 38, 28, 32, 27, 18, 39, 29,
        23, 31, 16, 45, 45, 36, 20, 31, 21, 29, 38, 24, 24, 32, 44, 25, 48, 39, 18, 35, 16, 42, 39,
        48, 44, 49, 20, 23, 31, 26, 27, 40, 28, 27, 28, 22, 29, 18, 22, 43, 43, 10, 48, 41, 41, 40,
        28, 27, 25, 31, 33, 40, 10, 33, 30, 35, 40, 36, 38, 29, 31, 45, 24, 37, 32, 19, 19, 29, 38,
        48, 20, 27, 36, 40, 42, 45, 26],
    ("chatterbox", "alt", False): [
        25, 43, 47, 24, 38, 48, 27, 36, 43, 28, 42, 14, 23, 12, 46, 16, 49, 11, 12, 28, 35, 48, 48,
        41, 13, 38, 31, 10, 49, 36, 23, 21, 30, 25, 46, 27, 45, 40, 17, 33, 42, 11, 26, 10, 32, 23,
        20, 49, 17, 49, 42, 44, 25, 40, 27, 29, 26, 16, 36, 22, 32, 35, 26, 19, 15, 19, 28, 46, 34,
        27, 27, 38, 31, 49, 20, 33, 37, 28, 48],
    ("mosstts", "default", True): [
        36, 3, 0, 33, 31, 18, 7, 14, 31, 32, 1, 21, 6, 3, 7, 17, 35, 26, 2, 6, 17, 20, 31, 18, 37,
        38, 26, 31, 37, 11, 17, 33, 11, 38, 15, 37, 18, 25, 8, 15, 12, 26, 28, 23, 16, 4, 30, 22,
        24, 6, 12, 27, 8, 32, 38, 3, 9, 5, 3, 13, 7, 35, 5, 36, 5, 18, 36, 11, 34, 14, 11, 12, 36,
        28, 13, 20, 29, 26, 29, 5],
    ("mosstts", "default", False): [
        36, 3, 0, 33, 31, 18, 7, 14, 31, 32, 1, 21, 6, 3, 7, 17, 35, 26, 2, 6, 17, 20, 31, 18, 37,
        38, 26, 31, 37, 11, 17, 33, 11, 38, 15, 37, 18, 25, 8, 15, 12, 26, 28, 23, 16, 4, 30, 22,
        24, 6, 12, 27, 8, 32, 38, 3, 9, 5, 3, 13, 7, 35, 5, 36, 5, 18, 36, 11, 34, 14, 11, 12, 36,
        28, 13, 20, 29, 26, 29, 5, 18, 29, 13, 38, 39, 38, 0, 31, 21, 29, 12, 39, 25, 26, 14, 27],
    ("mosstts", "alt", True): [
        38, 18, 6, 34, 37, 13, 39, 36, 25, 24, 0, 28, 6, 3, 7, 17, 35, 26, 2, 12, 31, 19, 26, 19,
        34, 35, 9, 31, 37, 11, 19, 12, 11, 38, 14, 23, 10, 29, 6, 14, 33, 30, 32, 13, 28, 2, 28, 13,
        24, 6, 12, 27, 8, 32, 38, 1, 18, 23, 1, 29, 13, 31, 1, 20, 0, 9, 35, 32, 26, 21, 18, 39, 23,
        39, 38, 24, 23, 32, 25, 32, 18, 29, 30, 37, 34, 28, 2, 38, 36, 36, 10, 37, 24, 24, 25, 37,
        39, 15, 9, 0, 38, 4, 27, 7, 1, 37, 3, 32, 2, 36, 30, 24, 20, 20, 37, 30, 11, 11, 34, 2, 17,
        5, 22, 17, 31, 20, 0, 5],
    ("mosstts", "alt", False): [
        38, 18, 6, 34, 37, 13, 39, 36, 25, 24, 0, 28, 6, 3, 7, 17, 35, 26, 2, 12, 31, 19, 26, 19,
        34, 35, 9, 31, 37, 11, 19, 12, 11, 38, 14, 23, 10, 29, 6, 14, 33, 30, 32, 13, 28, 2, 28, 13,
        24, 6, 12, 27, 8, 32, 38, 1, 18, 23, 1, 29, 13, 31, 1, 20, 0, 9, 35, 32, 26, 21, 18, 39, 23,
        39, 38, 24, 23, 32, 25, 32, 18, 29, 30, 37, 34, 28, 2, 38, 36, 36, 10, 37, 24, 24, 25, 37],
}


@pytest.mark.parametrize("stop", [True, False], ids=["stop", "cap"])
@pytest.mark.parametrize("setting", ["default", "alt"])
@pytest.mark.parametrize("engine", list(ENGINES))
def test_loop_draws_the_stored_ids(request, engine, setting, stop):
    run, settings = ENGINES[engine]
    params = dict(settings[setting])
    if stop:
        params["max_new_tokens"] = STOP_LIMIT
    else:
        params["max_new_tokens"] = CAP
    if engine in ("sparktts", "chatterbox", "mosstts"):
        del params["max_new_tokens"]  # their limit is not a sampling parameter
    tokens = run(request, params, stop)
    cap = CAP_LENGTH.get(engine, CAP)
    if stop:
        longest = {"chatterbox": STOP_LIMIT - 1, "mosstts": 40 * N_VQ}.get(engine, STOP_LIMIT)
        assert 0 < len(tokens) < longest
    else:
        assert len(tokens) == cap
    assert [int(t) for t in tokens] == EXPECTED[engine, setting, stop]
