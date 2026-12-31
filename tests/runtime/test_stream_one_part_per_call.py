"""An engine that cuts its text gives ``TTSVoice.stream`` one chunk per model call.

Each engine runs its own ``encode_text`` and ``synthesize``. The tokenizer and the
graphs are stubs: the ids are the code points of the prompt, and the audio of a call
is a constant that names the sentence in those ids.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from phoonnx.config import AudioPost, SynthesisConfig, VoiceConfig
from phoonnx.engines.arktts import ArkTTSAdapter
from phoonnx.engines.base import AdapterSynthesisRequest
from phoonnx.engines.llasa import LlasaAdapter
from phoonnx.engines.magpie import MagpieAdapter
from phoonnx.engines.neutts import NeuTTSAdapter
from phoonnx.engines.orpheus import OrpheusAdapter
from phoonnx.engines.outetts import OuteTTSAdapter
from phoonnx.engines.qwen3tts import Qwen3TTSAdapter
from phoonnx.engines.sparktts import SparkTTSAdapter
from phoonnx.engines.supertonic import SuperTonicAdapter
from phoonnx.engines.tinyvoca import PEAK, TinyVocaAdapter
from phoonnx.voice import TTSVoice
from tests.runtime.test_prepare_render import CONFIG

SENTENCES = ("Alpha one two.", "Bravo three four.", "Carol five six.")
TEXT = " ".join(SENTENCES)
PARTS = [np.full(10 * n, n / 10, dtype=np.float32) for n in (1, 2, 3)]


def _ids(text):
    return [ord(c) for c in text]


def _audio(ids):
    """The audio of one model call, by the one sentence that *ids* spell."""
    text = "".join(chr(int(i)) for i in np.asarray(ids).reshape(-1) if i)
    found = [n for n, sentence in enumerate(SENTENCES) if sentence in text]
    assert len(found) == 1, text
    return PARTS[found[0]].copy()


def _encoded(text, *args, **kwargs):
    return SimpleNamespace(ids=_ids(text))


def _set(adapter, **attributes):
    for name, value in attributes.items():
        setattr(adapter, name, value)
    return adapter


def _arktts():
    return _set(ArkTTSAdapter(), tokenizer=SimpleNamespace(tokenize=_ids), fast_ar=object(), decoder=object(),
                build_prompt=lambda ids: ids,
                generate_codes=lambda session, prompt, params, rng: np.asarray(prompt),
                decode_codes=_audio)


def _llasa():
    return _set(LlasaAdapter(), tokenizer=SimpleNamespace(encode=_encoded), codec=object(),
                generate=lambda session, ids, p, rng: ids, token_ids_to_codes=lambda ids: ids,
                decode_codes=_audio)


def _magpie():
    codec = SimpleNamespace(run=lambda names, feed: [_audio(feed["codes"])])
    graphs = dict.fromkeys(("encoder", "cross_kv", "decoder", "local", "audio_embed", "lt_embed"), object())
    return _set(MagpieAdapter(), tokenizer=SimpleNamespace(kinds={}, encode=lambda text, lang, name: _ids(text)),
                codec=codec, context_embeddings=object(), sub_tokenizer_name=lambda lang: "en",
                _resolve_speaker=lambda request: 0, generate_codes=lambda ids, speaker, params: ids, **graphs)


def _neutts():
    return _set(NeuTTSAdapter(), tokenizer=SimpleNamespace(encode=_encoded), codec=object(),
                _espeak=lambda text: text, generate=lambda session, ids, p, rng: ids,
                token_ids_to_codes=lambda ids: ids, decode_codes=_audio)


def _orpheus():
    return _set(OrpheusAdapter(), tokenizer=object(), snac=object(), resolve_voice=lambda voice, config: "tara",
                build_prompt_ids=lambda chunk, name: _ids(chunk), generate=lambda session, ids, p, rng: ids,
                token_ids_to_codes=lambda ids: [ids], decode_codes=lambda codes: _audio(codes[0]))


def _outetts():
    return _set(OuteTTSAdapter(), tokenizer=SimpleNamespace(encode=_encoded), codec=object(),
                resolve_speaker=lambda voice, config: None, build_prompt=lambda chunk, speaker: chunk,
                generate=lambda session, ids, p, rng: ids, token_ids_to_codes=lambda ids: [ids],
                decode_codes=lambda codes: _audio(codes[0]))


def _qwen3tts():
    graphs = dict.fromkeys(("text_embed", "codec_embed", "predictor_prefill", "predictor_step",
                            "sub_codec_embed", "decoder"), object())
    return _set(Qwen3TTSAdapter(), tokenizer=SimpleNamespace(tokenize=_ids),
                build_prompt=lambda ids, speaker, language: (ids, None),
                generate_codes=lambda session, prompt, pad, params, rng: np.asarray(prompt),
                decode_codes=_audio, **graphs)


def _sparktts():
    vocoder = SimpleNamespace(run=lambda names, feed: [_audio(feed["semantic_tokens"])])
    return _set(SparkTTSAdapter(), tokenizer=SimpleNamespace(tokenize=_ids), vocoder=vocoder,
                special={"<|bicodec_semantic_0|>": 0}, _resolve_speaker=lambda request, ids: ([0], None),
                build_prompt=lambda ids, *rest: ids, _generate=lambda session, prompt, *rest: prompt)


def _supertonic():
    seen = []

    def durations(names, feed):
        seen.append(feed["text_ids"])
        return [np.array([0.01], dtype=np.float32)]

    return _set(SuperTonicAdapter(), tokenizer=SimpleNamespace(tokenize=_ids),
                duration_predictor=SimpleNamespace(run=durations),
                text_encoder=SimpleNamespace(run=lambda names, feed: [np.zeros(1, np.float32)]),
                vocoder=SimpleNamespace(run=lambda names, feed: [_audio(seen[-1])]),
                style_ttl=np.zeros(1, np.float32), style_dp=np.zeros(1, np.float32),
                pad_text_to=0, pad_latent_to=0)


ENGINES = [(_arktts, {"max_chunk_chars": 20}), (_llasa, {"max_chunk_chars": 20}),
           (_magpie, {}), (_neutts, {"max_chunk_chars": 20}), (_orpheus, {"max_chunk_chars": 20}),
           (_outetts, {"max_chunk_words": 4}), (_qwen3tts, {"max_chunk_chars": 20}),
           (_sparktts, {"max_chunk_chars": 20}), (_supertonic, {"max_chunk_chars": 20})]


def _voice(adapter):
    config = VoiceConfig.from_dict(dict(CONFIG, phoneme_type="graphemes", alphabet="graphemes"))
    session = SimpleNamespace(run=lambda names, feed: [feed["noisy_latent"]])
    return TTSVoice(config=config, session=session, adapter=adapter)


@pytest.mark.parametrize("make, extra", ENGINES, ids=[make.__name__[1:] for make, _ in ENGINES])
def test_each_piece_is_one_chunk_of_the_stream(make, extra):
    raw = SynthesisConfig(audio=AudioPost(normalize=False), extra=extra)
    parts = [chunk.audio_float_array for chunk in _voice(make()).stream(TEXT, raw)]

    assert [part.size for part in parts] == [10, 20, 30]
    for part, expected in zip(parts, PARTS):
        np.testing.assert_array_equal(part, expected)


@pytest.mark.parametrize("make, extra", ENGINES, ids=[make.__name__[1:] for make, _ in ENGINES])
@pytest.mark.parametrize("normalize", [False, True])
def test_the_chunks_join_to_the_synthesized_audio(make, extra, normalize):
    config = SynthesisConfig(audio=AudioPost(normalize=normalize), extra=extra)
    parts = [chunk.audio_float_array for chunk in _voice(make()).stream(TEXT, config)]
    whole = [chunk.audio_float_array for chunk in _voice(make()).synthesize(TEXT, config)]

    assert len(parts) == len(whole) == 3
    np.testing.assert_array_equal(np.concatenate(parts), np.concatenate(whole))


class _Graph:
    """A graph with one input, whose runs give four samples at each of *levels* in turn."""

    def __init__(self, *levels):
        self.levels = iter(levels)

    def run(self, names, feed):
        return [np.full((1, 4), next(self.levels), np.float32)]

    def get_inputs(self):
        return [SimpleNamespace(name="tokens")]

    def get_outputs(self):
        return [SimpleNamespace(name="audio")]


def test_a_cut_tinyvoca_sentence_is_one_part_at_the_level_of_the_whole():
    """The gain of a loud piece scales the quiet piece too, so no piece can leave early."""
    adapter = _set(TinyVocaAdapter(), bos=1, eos=2, word_gap=3, full_stop=9, marks={9}, closing=set(),
                   clause_marks={9}, max_input_tokens=5)
    session = _Graph(0.5, 1.98, 0.5, 1.98)
    ids = np.array([[1, 4, 4, 3, 4, 9, 2]], dtype=np.int64)
    request = AdapterSynthesisRequest(phoneme_ids=ids, phoneme_lengths=np.array([7], dtype=np.int64))

    parts = [result.audio for result in adapter.synthesize_stream(request, session)]
    whole = adapter.synthesize(request, session).audio

    assert len(parts) == 1
    np.testing.assert_array_equal(parts[0], whole)
    np.testing.assert_allclose(whole, [0.5 * PEAK / 1.98] * 4 + [PEAK] * 4, rtol=1e-6)
