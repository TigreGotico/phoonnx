"""Tiny Vanya (region23/tiny-vanya): its upstream config, its token path and the speaker of each graph.

tests/fixtures/tiny_vanya_m1.json is onnx/m1.json of region23/tiny-vanya at
4c2bd5ccae1fd397c192d4bcb2d9962a2c6acc20 without its pronunciation table.
Upstream's ``tiny_vanya.text`` gives a token the id of its place in ``symbols``,
and ``onnx_infer.Speech`` feeds the place of the voice in ``voices``.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from huggingface_hub import get_hf_file_metadata

from phoonnx import formats
from phoonnx.config import (AudioPost, Engine, PhonemeType, Stages, SynthesisConfig,
                            VoiceConfig)
from phoonnx.engines.base import AdapterSynthesisRequest
from phoonnx.engines.tinyvoca import TinyVocaAdapter
from phoonnx.model_manager import TTSModelManager
from phoonnx.voice import TTSVoice
from tests.conftest import retry_download
from tests.harness.fake_engine import FakeAdapter, FakeSession


class _SpyAdapter(FakeAdapter):
    """The fake adapter, with its ``synthesize`` calls recorded."""

    def __init__(self):
        self.synthesize = Mock(wraps=self.synthesize)


UPSTREAM = json.loads((Path(__file__).parent.parent / "fixtures" / "tiny_vanya_m1.json").read_text(encoding="utf-8"))


def _config(**engine_params):
    config = VoiceConfig.from_dict(formats.convert_config(UPSTREAM))
    config.engine_params = engine_params
    return config


def test_upstream_config_converts():
    native = formats.convert_config(UPSTREAM)
    assert native["engine"] == Engine.TINYVOCA.value
    assert native["phoneme_type"] == PhonemeType.TINY_VANYA.value
    assert native["lang_code"] == "ru-RU"
    assert native["audio"]["sample_rate"] == 24000 and native["hop_length"] == 256
    assert native["speaker_id_map"] == {"F1": 0, "M1": 1}
    assert native["num_symbols"] == 116


def test_token_ids_are_the_places_in_symbols():
    tokenizer = _config().tokenizer
    symbols = UPSTREAM["symbols"]
    assert tokenizer.vocabulary.char2idx == {symbol: i for i, symbol in enumerate(symbols)}
    # the specials of upstream's tiny_vanya.text
    assert symbols[:5] == ["<pad>", "<bos>", "<eos>", "<sp>", "<unk>"]


def _sent(text):
    adapter = _SpyAdapter()
    adapter.synthesize.return_value = SimpleNamespace(audio=np.zeros(4, np.float32), extras={})
    voice = TTSVoice(session=FakeSession(), config=_config(), adapter=adapter)
    list(voice.synthesize(text, SynthesisConfig(audio=AudioPost(normalize=False), stages=Stages())))
    return [(c.args[0].phoneme_ids[0].tolist(), c.args[0].stress[0].tolist())
            for c in adapter.synthesize.call_args_list]


def test_each_clause_sends_the_tiny_vanya_ids_and_stress():
    # upstream tiny_vanya 0.4.11 phonemize() of "Привет!" and "Как дела?":
    # p rʲ i vʲ ˈe t ! and k ˈɑ k <sp> dʲ i ɭ ˈɑ ?
    assert _sent("Привет! Как дела?") == [
        ([1, 17, 51, 76, 47, 75, 19, 8, 2], [0, 0, 0, 0, 0, 1, 0, 0, 0]),
        ([1, 21, 71, 21, 3, 43, 76, 34, 71, 7, 2], [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0]),
    ]


def test_graph_gets_the_speaker_of_its_index_entry():
    adapter = TinyVocaAdapter()
    adapter.configure(_config(speaker_id=1))
    session = MagicMock()
    session.get_inputs.return_value = [SimpleNamespace(name=n) for n in ("tokens", "stress", "voice")]
    request = AdapterSynthesisRequest(phoneme_ids=np.array([[1, 21, 2]], dtype=np.int64),
                                      phoneme_lengths=np.array([3], dtype=np.int64),
                                      speaker_id=None, params={})
    assert adapter.build_feed_dict(request, session)["voice"].tolist() == [1]
    request.speaker_id = 0
    assert adapter.build_feed_dict(request, session)["voice"].tolist() == [0]


def _graph_calls(text):
    """The tokens fed to the graph, one list per call, through the real adapter and a stand-in graph."""
    session = MagicMock()
    session.get_inputs.return_value = [SimpleNamespace(name=n) for n in (
        "tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range", "pitch_offset")]
    session.get_outputs.return_value = [SimpleNamespace(name="audio"), SimpleNamespace(name="durations")]
    session.run.side_effect = lambda _, feed: [
        np.zeros((1, feed["tokens"].shape[1]), np.float32),
        np.ones((1, feed["tokens"].shape[1]), np.int64)]
    adapter = TinyVocaAdapter()
    voice = TTSVoice(session=session, config=_config(), adapter=adapter)
    list(voice.synthesize(text, SynthesisConfig(audio=AudioPost(normalize=False), stages=Stages())))
    return [(c.args[1]["tokens"][0].tolist(), c.args[1]["stress"][0].tolist()) for c in session.run.call_args_list]


def test_a_sentence_with_a_comma_is_one_graph_call():
    # upstream tiny_vanya 0.4.11 onnx_infer.Speech: one call for the sentence, ids of phonemize("Привет, как дела?")
    assert _graph_calls("Привет, как дела?") == [
        ([1, 17, 51, 76, 47, 75, 19, 5, 21, 71, 21, 3, 43, 76, 34, 71, 7, 2],
         [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0])]


def test_a_sentence_with_a_colon_is_one_graph_call():
    # upstream segments.finished() adds the full stop (6): phonemize("Он сказал: «да».")
    assert _graph_calls("Он сказал: «да»") == [
        ([1, 80, 31, 3, 25, 21, 70, 26, 71, 34, 10, 11, 20, 71, 11, 6, 2],
         [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0])]


def test_a_sentence_over_the_token_limit_is_cut_at_a_comma():
    calls = _graph_calls("Мы шли домой, " * 50 + "и пришли.")
    assert len(calls) > 1
    for tokens, stress in calls:
        assert len(tokens) <= TinyVocaAdapter.max_input_tokens and len(stress) == len(tokens)
        assert tokens[0] == 1 and tokens[-1] == 2 and 2 not in tokens[1:-1] and 1 not in tokens[1:-1]
    assert calls[0][0][-2] == 5  # the first call ends at a comma


def test_clause_chunks_stay_one_call_per_clause():
    session = MagicMock()
    session.get_inputs.return_value = [SimpleNamespace(name=n) for n in ("tokens", "stress")]
    session.get_outputs.return_value = [SimpleNamespace(name="audio"), SimpleNamespace(name="durations")]
    session.run.side_effect = lambda _, feed: [np.zeros((1, feed["tokens"].shape[1]), np.float32),
                                               np.ones((1, feed["tokens"].shape[1]), np.int64)]
    voice = TTSVoice(session=session, config=_config(), adapter=TinyVocaAdapter())
    list(voice.synthesize("Привет, как дела?",
                          SynthesisConfig(audio=AudioPost(normalize=False), stages=Stages(chunk="clause"))))
    assert session.run.call_count == 2


@pytest.mark.parametrize("voice_id,model_sha256,step", [
    ("tiny-vanya/M1/ru", "91c131aef9ea12692d0159130102e3f4be7903c83f5d8403faf20fee924af1f7", 1178743),
    ("tiny-vanya/F1/ru", "a18f51254af1ee68d73e4294764b6d4f819de4d5079a2d3beb517fd85be01dc6", 1044576),
])
def test_the_index_loads_the_released_files_of_each_voice(tmp_path, voice_id, model_sha256, step):
    """The sha256 values are those of SHA256SUMS in Tiny Vanya v0.4.14. The test reads the network."""
    manager = TTSModelManager(cache_path=str(tmp_path / "voices.json"))
    manager.merge_default_voices()
    info = manager.voices[voice_id]
    assert retry_download(get_hf_file_metadata, info.model_url).etag == model_sha256
    assert retry_download(info.download_config)["step"] == step
