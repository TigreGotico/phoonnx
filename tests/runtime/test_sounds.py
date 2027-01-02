"""The sounds of a voice: the key ``inference.sounds``, the files, and ``<audio src="sound:NAME">``."""
import json
import os
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from phoonnx import sounds
from phoonnx.config import AudioPost, SpeakerReference, SynthesisConfig, VoiceConfig
from phoonnx.engines import get_adapter
from phoonnx.errors import VoiceLoadError
from phoonnx.sounds import Sounds, Take, sounds_folder
from phoonnx.ssml import parse_ssml
from phoonnx.ssml.render import Renderer
from phoonnx.voice import TTSVoice

RATE = 16000
LETTERS = "abcdefghijklmnopqrstuvwxyz ."
SPOKEN = 1000
"""Samples of one sentence of the voice."""


def write(path, level=0.25, ms=100, rate=RATE, channels=1, width=2):
    """A WAV file with one *level* in all its samples."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        value = int(level * (32768 if width == 2 else 128))
        wav.writeframes(value.to_bytes(width, "little", signed=True) * (rate * ms // 1000 * channels))
    return path


@pytest.fixture
def warned(monkeypatch):
    """The warnings of the module."""
    said = []
    monkeypatch.setattr(sounds, "LOG", SimpleNamespace(warning=lambda text, *values: said.append(text % values)))
    return said


class _Session:
    """A model that says every sentence as 1000 samples of a quiet constant."""

    def __init__(self):
        self.runs = 0

    def get_inputs(self):
        return [SimpleNamespace(name=name, shape=[1]) for name in ("input", "input_lengths", "scales")]

    def get_outputs(self):
        return [SimpleNamespace(name="output")]

    def run(self, _outputs, _feed):
        self.runs += 1
        return [np.full((1, 1, SPOKEN), 0.01, np.float32)]


def config_dict(**inference):
    return {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode", "alphabet": "unicode",
            "lang_code": "en-US", "audio": {"sample_rate": RATE}, "inference": inference,
            "phoneme_id_map": {"_": [0], "^": [1], "$": [2], **{c: [i + 3] for i, c in enumerate(LETTERS)}}}


def voice_of(tmp_path, **inference):
    """A voice whose config file is in *tmp_path*, loaded with a model that is not real."""
    path = tmp_path / "config.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(config_dict(**inference)), encoding="utf-8")
    with mock.patch("phoonnx.voice.open_session", lambda model_path, *_: (_Session(), get_adapter("vits"), model_path, {})):
        return TTSVoice.load(tmp_path / "voice.onnx", path)


def levels(voice, ssml, config=None):
    """``(samples, level of the middle sample)`` of each chunk."""
    config = config or SynthesisConfig(audio=AudioPost(normalize=False))
    return [(len(c.audio_float_array), round(float(c.audio_float_array[len(c.audio_float_array) // 2]), 3))
            for c in voice.synthesize_ssml(ssml, config)]


SAID = (SPOKEN, 0.01)


# -- the key ----------------------------------------------------------------------------------------------------------

def test_a_relative_folder_is_one_beside_the_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path.parent)
    voice = voice_of(tmp_path, sounds="my/sounds")
    assert voice.config.sounds == "my/sounds"
    assert voice.config.sounds_folder == str((tmp_path / "my" / "sounds").resolve())


@pytest.mark.parametrize("value", ["../outside", "sounds/../../outside", "/etc"])
def test_a_folder_outside_the_folder_of_the_config_is_refused(tmp_path, value):
    with pytest.raises(VoiceLoadError, match="config.json: inference.sounds names a folder inside"):
        voice_of(tmp_path, sounds=value)


def test_an_absolute_path_is_refused_also_inside_the_folder(tmp_path):
    with pytest.raises(ValueError, match="inference.sounds"):
        sounds_folder(str(tmp_path / "sounds"), str(tmp_path))


def test_a_link_to_a_folder_outside_is_refused(tmp_path):
    (tmp_path / "outside").mkdir()
    (tmp_path / "voice").mkdir()
    (tmp_path / "voice" / "sounds").symlink_to(tmp_path / "outside")
    with pytest.raises(VoiceLoadError, match="inference.sounds"):
        voice_of(tmp_path / "voice", sounds="sounds")


@pytest.mark.parametrize("value", [3, True, ["sounds"], {"laugh": "laugh.wav"}])
def test_a_value_that_is_not_text_is_an_error_of_the_load(tmp_path, value):
    with pytest.raises(VoiceLoadError, match="config.json: inference.sounds is the name of a folder, not"):
        voice_of(tmp_path, sounds=value)


@pytest.mark.parametrize("inference", [{}, {"sounds": None}])
def test_a_voice_without_the_key_has_no_sounds(tmp_path, inference):
    voice = voice_of(tmp_path, **inference)
    assert voice.config.sounds is None and voice.config.sounds_folder is None
    assert "sounds" not in voice.config.to_dict()["inference"]


def test_the_key_is_in_the_inference_block_of_a_written_config():
    config = VoiceConfig.from_dict(config_dict(sounds="sounds"))
    written = config.to_dict()
    assert written["inference"]["sounds"] == "sounds" and "sounds" not in written
    assert VoiceConfig.from_dict(written).sounds == "sounds"


def test_the_written_config_of_a_loaded_voice_loads_again(tmp_path):
    written = voice_of(tmp_path / "first", sounds="sounds").config.to_dict()
    assert str(tmp_path) not in json.dumps(written)
    write(tmp_path / "second" / "sounds" / "laugh.wav")
    voice = voice_of(tmp_path / "second", **written["inference"])
    assert levels(voice, '<speak>hi <audio src="sound:laugh"/></speak>') == [SAID, (1600, 0.25)]


def test_a_config_with_no_file_warns_and_plays_from_the_folder_that_it_is_given(tmp_path, warned):
    write(tmp_path / "laugh.wav")
    voice = TTSVoice(session=_Session(), config=VoiceConfig.from_dict(config_dict(sounds="sounds")), adapter=get_adapter("vits"))
    ssml = '<speak><audio src="sound:laugh">hi</audio></speak>'
    assert levels(voice, ssml) == [SAID]
    assert len(warned) == 1 and "names the folder 'sounds', and its sounds_folder is not set" in warned[0]
    voice.config.sounds_folder = str(tmp_path)
    assert levels(voice, ssml) == [(1600, 0.25)]


# -- a voice whose sounds are not right ---------------------------------------------------------------------------------

def test_a_missing_folder_breaks_no_call(tmp_path):
    voice = voice_of(tmp_path, sounds="sounds")
    assert levels(voice, "<speak>hi</speak>") == [SAID]
    assert levels(voice, '<speak>hi <audio src="sound:laugh">ha</audio></speak>') == [SAID]


def test_a_wrong_file_breaks_no_call_and_is_reported_when_it_is_asked_for(tmp_path, warned):
    (write(tmp_path / "sounds" / "laugh.wav").parent / "sob.wav").write_bytes(b"not a sound")
    voice = voice_of(tmp_path, sounds="sounds")
    assert levels(voice, '<speak>hi <audio src="sound:laugh"/></speak>')[-1] == (1600, 0.25)
    assert warned == []
    assert levels(voice, '<speak><audio src="sound:sob">hi</audio></speak>') == [SAID]
    assert len(warned) == 1 and "the sound 'sob' cannot play" in warned[0] and "sob.wav is not a WAV file" in warned[0]


@pytest.mark.parametrize("wrong, reason", [({"width": 1}, "8-bit"), ({"ms": 0}, "0 samples"), ({"ms": 10_100}, "at most 10 s"),
                                           ({"channels": 3}, "3 channels"), ({"rate": 400_000}, "400000 Hz")])
def test_a_file_that_is_no_short_16_bit_sound_does_not_play(tmp_path, warned, wrong, reason):
    write(tmp_path / "laugh.wav", **wrong)
    assert Sounds(str(tmp_path)).next("laugh") is None
    assert len(warned) == 1 and reason in warned[0]


@pytest.mark.parametrize("damage, reason", [
    (lambda wav: wav[:44], "ends before its last sample"),
    (lambda wav: wav[:-3], "ends before its last sample"),  # in the middle of a stereo frame
    (lambda wav: wav[:12] + b"JUNK" + (0x7FFFFFFF).to_bytes(4, "little") + wav[12:], "not a WAV file that can be read"),
    (lambda wav: wav[:24] + bytes(4) + wav[28:], "at 0 Hz"),
])
def test_a_damaged_file_leaves_the_rest_of_the_document_as_it_is(tmp_path, warned, damage, reason):
    path = write(tmp_path / "sounds" / "laugh.wav", channels=2)
    path.write_bytes(damage(path.read_bytes()))
    ssml = '<speak>hi<break time="100ms"/><audio src="sound:laugh">ha</audio></speak>'
    assert levels(voice_of(tmp_path, sounds="sounds"), ssml) == [SAID, (1600, 0.0), SAID]
    assert len(warned) == 1 and reason in warned[0]


@pytest.mark.parametrize("error", [OSError(5, "Input/output error"), PermissionError(13, "Permission denied")])
def test_a_folder_that_cannot_be_listed_leaves_the_rest_of_the_document_as_it_is(tmp_path, monkeypatch, warned, error):
    write(tmp_path / "sounds" / "laugh.wav")
    glob = Path.glob

    def listed(self, pattern, **options):
        if self == tmp_path / "sounds":
            raise error
        return glob(self, pattern, **options)

    monkeypatch.setattr(Path, "glob", listed)
    ssml = '<speak>hi<break time="100ms"/><audio src="sound:laugh">ha</audio></speak>'
    assert levels(voice_of(tmp_path, sounds="sounds"), ssml) == [SAID, (1600, 0.0), SAID]
    assert len(warned) == 1 and "the sound 'laugh' cannot play" in warned[0] and error.strerror in warned[0]


def test_a_link_to_itself_does_not_play(tmp_path, warned):
    (tmp_path / "laugh.wav").symlink_to(tmp_path / "laugh.wav")
    assert Sounds(str(tmp_path)).next("laugh") is None
    assert len(warned) == 1


def test_a_file_that_goes_away_during_the_call_still_plays(tmp_path):
    path = write(tmp_path / "sounds" / "laugh.wav")
    config = SynthesisConfig(audio=AudioPost(normalize=False))
    chunks = voice_of(tmp_path, sounds="sounds").synthesize_ssml('<speak>hi <audio src="sound:laugh"/></speak>', config)
    next(chunks)
    path.unlink()
    sounds._read.cache_clear()
    assert [len(chunk.audio_float_array) for chunk in chunks] == [1600]


def test_a_call_finds_a_sound_that_an_earlier_call_did_not_find(tmp_path):
    voice = voice_of(tmp_path, sounds="sounds")
    ssml = '<speak><audio src="sound:laugh">hi</audio></speak>'
    assert levels(voice, ssml) == [SAID]
    write(tmp_path / "sounds" / "laugh.wav")
    assert levels(voice, ssml) == [(1600, 0.25)]


def test_a_call_plays_the_file_that_replaced_another(tmp_path):
    """Also a file with the size and the time of the old one."""
    path = write(tmp_path / "sounds" / "laugh.wav", 0.25)
    voice = voice_of(tmp_path, sounds="sounds")
    ssml = '<speak><audio src="sound:laugh"/></speak>'
    assert levels(voice, ssml) == [(1600, 0.25)]
    other, before = write(tmp_path / "other.wav", 0.5), path.stat()
    os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(other, path)
    assert levels(voice, ssml) == [(1600, 0.5)]


def test_a_file_is_read_one_time(tmp_path):
    write(tmp_path / "laugh.wav")
    first, second = Sounds(str(tmp_path)), Sounds(str(tmp_path))
    assert first.next("laugh") is first.next("laugh") is second.next("laugh")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes")
def test_a_named_pipe_does_not_stop_the_call(tmp_path, warned):
    os.mkfifo(tmp_path / "laugh.wav")
    with mock.patch.object(wave, "open", side_effect=AssertionError("the pipe is opened")):
        assert Sounds(str(tmp_path)).next("laugh") is None
    assert len(warned) == 1 and "laugh.wav is not a regular file" in warned[0]


def test_a_link_to_a_file_outside_does_not_play(tmp_path, warned):
    (tmp_path / "sounds").mkdir()
    (tmp_path / "sounds" / "laugh.wav").symlink_to(write(tmp_path / "private.wav"))
    assert Sounds(str(tmp_path / "sounds")).next("laugh") is None
    assert len(warned) == 1 and "link to a file outside" in warned[0]


# -- the sounds in a text -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["laugh", "beep", "breath"])
def test_a_sound_plays_the_file_of_its_name(tmp_path, name):
    """A file named as a made sound plays too."""
    write(tmp_path / "sounds" / f"{name}.wav")
    voice = voice_of(tmp_path, sounds="sounds")
    assert levels(voice, f'<speak>hi <audio src="sound:{name}">ha</audio> ho</speak>') == [SAID, (1600, 0.25), SAID]


@pytest.mark.parametrize("source", ["sound:sob", "sound:../private", "sound:", "laugh", "sounds/laugh.wav", "https://x/laugh.wav"])
def test_the_text_inside_is_read_for_a_source_that_is_no_sound(tmp_path, source):
    write(tmp_path / "sounds" / "laugh.wav")
    write(tmp_path / "private.wav")
    voice = voice_of(tmp_path, sounds="sounds")
    assert levels(voice, f'<speak><audio src="{source}">hi</audio></speak>') == [SAID]


def test_the_takes_follow_each_other_in_the_order_of_their_numbers(tmp_path):
    for number, level in ((1, 0.1), (2, 0.2), (10, 0.3)):
        write(tmp_path / "sounds" / f"laugh-{number}.wav", level)
    write(tmp_path / "sounds" / "laughter.wav", 0.9)
    voice = voice_of(tmp_path, sounds="sounds")
    ssml = "<speak>" + '<audio src="sound:laugh"/>' * 4 + "</speak>"
    for _ in range(2):  # each call starts at the first one
        assert [level for _, level in levels(voice, ssml)] == [0.1, 0.2, 0.3, 0.1]


def test_a_sound_has_the_rate_and_the_level_of_the_speech(tmp_path):
    write(tmp_path / "sounds" / "laugh.wav", 0.4, rate=48000, channels=2)
    voice = voice_of(tmp_path, sounds="sounds")
    config = SynthesisConfig(audio=AudioPost(normalize=False, volume=0.5))
    ssml = '<speak>hi <prosody volume="50"><audio src="sound:laugh" soundLevel="-6.02dB"/></prosody></speak>'
    samples, level = levels(voice, ssml, config)[-1]
    assert (samples, level) == (1600, pytest.approx(0.05, abs=0.002))


def test_the_channels_of_a_stereo_file_are_mixed(tmp_path):
    path = write(tmp_path / "laugh.wav")
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, RATE, 0, "NONE", ""))
        wav.writeframes(np.tile(np.array([0.25, 0.75]) * 32768, 800).astype("<i2").tobytes())
    take = Sounds(str(tmp_path)).next("laugh")
    assert take.samples.shape == (800,) and np.allclose(take.samples, 0.5)


def test_the_name_in_a_text_can_have_capitals(tmp_path):
    write(tmp_path / "sounds" / "laugh.wav")
    voice = voice_of(tmp_path, sounds="sounds")
    assert levels(voice, '<speak><audio src=" SOUND:Laugh ">hi</audio></speak>') == [(1600, 0.25)]


def test_a_part_of_a_millisecond_plays_and_counts_as_a_whole_one(tmp_path):
    samples = np.full(1601, 0.25, np.float32)
    take = Take(samples, RATE)
    assert take.ms == 101
    piece, = parse_ssml('<speak><audio src="sound:laugh"/></speak>', take_of=lambda name: take)
    assert piece.sound.ms == 101
    assert len(take.at(RATE, 1.0)) == 1601


def test_the_rate_of_a_sound_is_converted_one_time_and_before_the_first_chunk(tmp_path, monkeypatch):
    converted = []
    resample = sounds.resample
    monkeypatch.setattr(sounds, "resample", lambda audio, *rates: converted.append(rates) or resample(audio, *rates))
    write(tmp_path / "sounds" / "laugh-1.wav", rate=48000)
    write(tmp_path / "sounds" / "laugh-2.wav", rate=8000)
    voice = voice_of(tmp_path, sounds="sounds")
    ssml = "<speak>hi " + '<audio src="sound:laugh"/>' * 4 + "</speak>"
    chunks = voice.synthesize_ssml(ssml)
    next(chunks)
    assert converted == [(48000, RATE), (8000, RATE)]
    assert [len(chunk.audio_float_array) for chunk in chunks] == [1600] * 4
    list(voice.synthesize_ssml(ssml))
    assert len(converted) == 2


@pytest.mark.parametrize("around, level, gain", [
    (["200"], "+6.02dB", 2.0), (["200"], "x-loud", 2.0), (["10"], "+20dB", 1.0), (["50", "50"], "-6.02dB", 0.125),
    (["150"], "50%", 0.75), ([], "+6.02dB", 2.0), (["50"], None, 0.5)])
def test_the_level_of_a_sound_changes_the_volume_in_force(around, level, gain):
    sound = '<audio src="sound:laugh"' + (f' soundLevel="{level}"' if level else "") + "/>"
    for volume in around:
        sound = f'<prosody volume="{volume}">{sound}</prosody>'
    piece, = parse_ssml(f"<speak>{sound}</speak>", take_of=lambda name: Take(np.ones(1600, np.float32), RATE))
    assert piece.sound.volume == pytest.approx(gain, abs=0.001)


def test_a_duration_counts_the_take_that_plays(tmp_path):
    write(tmp_path / "sounds" / "laugh-1.wav", ms=100)
    write(tmp_path / "sounds" / "laugh-2.wav", ms=1000)
    voice = voice_of(tmp_path, sounds="sounds")
    fitted = '<prosody duration="{}"><audio src="sound:laugh"/>hi</prosody>'
    laugh, said, other, said_too = (
        length for length, _ in levels(voice, f"<speak>{fitted.format('200ms')}{fitted.format('1100ms')}</speak>"))
    assert (laugh, other) == (1600, 16000)
    assert (said, said_too) == (pytest.approx(1600, abs=20), pytest.approx(1600, abs=20))


def test_a_cloned_or_converted_voice_plays_no_sound(tmp_path):
    write(tmp_path / "sounds" / "laugh.wav")
    voice = voice_of(tmp_path, sounds="sounds")
    reference = SpeakerReference(audio="other.wav")
    plain = SynthesisConfig()
    for config, length in ((plain, 100), (replace(plain, reference=reference), None),
                           (replace(plain, audio=AudioPost(voice_conversion=reference)), None)):
        renderer = Renderer(voice, config, None, None, False, None, None)
        take = renderer.sounds.next("laugh")
        assert (take and take.ms) == length


def test_the_sounds_count_in_the_budget_of_a_document(tmp_path):
    write(tmp_path / "sounds" / "laugh.wav", ms=10_000)
    voice = voice_of(tmp_path, sounds="sounds")
    assert len(levels(voice, "<speak>" + '<audio src="sound:laugh"/>' * 20 + "</speak>")) == 12


def test_the_budget_counts_the_take_that_plays(tmp_path):
    write(tmp_path / "sounds" / "laugh-1.wav", ms=10_000)
    write(tmp_path / "sounds" / "laugh-2.wav", ms=1_000)
    voice = voice_of(tmp_path, sounds="sounds")
    assert len(levels(voice, "<speak>" + '<audio src="sound:laugh"/>' * 30 + "</speak>")) == 21
