"""The fake voice runs every synthesis path of a real ``TTSVoice``."""
import numpy as np

from phoonnx.engines.base import BaseOnnxAdapter
from tests.harness.fake_engine import fake_voice

# "ab c." by CONFIG: a=4, b=5, space=3, c=6, the full stop left out; BOS=1, EOS=2, and the blank 0 between
IDS = [1, 0, 4, 0, 5, 0, 3, 0, 6, 0, 2]


def test_the_fake_voice_speaks_one_chunk_of_256_samples_for_each_id():
    voice = fake_voice()
    (chunk,) = voice.synthesize("ab c.")
    assert len(chunk.audio_float_array) == 256 * len(IDS)
    assert chunk.sample_rate == 22050
    (feed,) = voice.session.runs
    assert feed["input"].tolist() == [IDS]
    assert feed["input_lengths"].tolist() == [len(IDS)]


def test_the_fake_voice_speaks_through_every_other_path():
    voice = fake_voice()
    assert [len(c.audio_float_array) for c in voice.stream("ab c.")] == [256 * len(IDS)]
    (utterance,) = voice.prepare("ab c.")
    assert len(voice.render(utterance).audio_float_array) == 256 * len(IDS)
    chunks = list(voice.synthesize_ssml("<speak>ab c.</speak>"))
    assert np.sum([len(c.audio_float_array) for c in chunks]) == 256 * len(IDS)
    assert [feed["input"].tolist() for feed in voice.session.runs] == [[IDS]] * 3


def test_the_fake_adapter_is_a_real_adapter():
    voice = fake_voice()
    assert isinstance(voice.adapter, BaseOnnxAdapter)
    assert voice.adapter.READS_TEXT is False


def test_config_fields_replace_fields_of_the_config():
    assert fake_voice(sample_rate=16000).config.sample_rate == 16000
