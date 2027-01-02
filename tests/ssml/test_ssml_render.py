"""The order of the chunks and the marks that :class:`phoonnx.ssml.render.Renderer` gives.

The voice is a fake: each word of a piece is one sentence of 100 samples at 16000 Hz, and the
model's own rate is 22050 Hz, so a chunk made at the wrong rate shows.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from phoonnx import audio_fx
from phoonnx.config import SynthesisConfig
from phoonnx.sounds import Take
from phoonnx.ssml.pieces import Breaths, Mark, Piece, Recording, Sound
from phoonnx.ssml.render import Renderer
from phoonnx.voice import AudioChunk

MODEL_RATE, SPEECH_RATE, SENTENCE = 22050, 16000, 100


class FakeVoice:
    config = SimpleNamespace(sample_rate=MODEL_RATE, length_scale=1.0, engine_params={},
                             lang_code="en-US", lang_id_map={},
                             noise_scale=None, noise_w_scale=None, sounds=None, sounds_folder=None)

    def __init__(self):
        self.events = []  # what was synthesized and yielded, in order

    def takes_language(self, code):
        return False

    adapter = session = None  # read by native_pitch, which no piece here needs
    _engine_defaults = {}

    def synthesize(self, text, syn_config=None, include_alignments=False, _post_run=None):
        self.events.append(("synthesize", text))
        for _ in text.split() if text != "mute" else []:
            yield AudioChunk(sample_rate=SPEECH_RATE, sample_width=2, sample_channels=1,
                             audio_float_array=np.full(SENTENCE, 0.001, dtype=np.float32))


def render(pieces, seed=None):
    voice = FakeVoice()
    marks = []
    renderer = Renderer(voice, SynthesisConfig(), None, None, False,
                        lambda name, at: (marks.append((name, at)), voice.events.append(("mark", name))), seed)
    chunks = []
    for chunk in renderer.chunks(pieces):
        voice.events.append(("chunk", len(chunk.audio_float_array)))
        chunks.append(chunk)
    return chunks, marks, voice.events


def shape(chunks):
    return [(len(c.audio_float_array), c.sample_rate) for c in chunks]


def test_a_pause_before_speech_is_made_at_the_rate_of_the_speech():
    chunks, _, _ = render([Piece("one", pause_ms=250)])
    assert shape(chunks) == [(4000, SPEECH_RATE), (SENTENCE, SPEECH_RATE)]
    assert not chunks[0].audio_float_array.any()


def test_a_later_pause_is_heard_before_its_speech_is_made():
    _, _, events = render([Piece("one"), Piece("two", pause_ms=250)])
    assert events == [("synthesize", "one"), ("chunk", SENTENCE), ("chunk", 4000),
                      ("synthesize", "two"), ("chunk", SENTENCE)]


def test_a_mark_inside_a_pause_is_called_at_its_millisecond():
    piece = Piece("two", pause_ms=300, marks=(Mark("in", 100), Mark("end", 300)))
    chunks, marks, events = render([Piece("one"), piece])
    assert shape(chunks) == [(SENTENCE, SPEECH_RATE), (1600, SPEECH_RATE), (3200, SPEECH_RATE),
                             (SENTENCE, SPEECH_RATE)]
    assert marks == [("in", (SENTENCE + 1600) / SPEECH_RATE), ("end", (SENTENCE + 4800) / SPEECH_RATE)]
    assert events[2:6] == [("chunk", 1600), ("mark", "in"), ("chunk", 3200), ("mark", "end")]


def test_a_breath_follows_every_second_sentence_and_each_has_its_own_seed():
    breaths = Breaths(volume=1.0, ms=20, every=2)
    chunks, _, _ = render([Piece("a b c d e", breaths=breaths)], seed=7)
    assert [len(c.audio_float_array) for c in chunks] == [100, 100, 320, 100, 100, 320, 100]
    for chunk, seed in zip((chunks[2], chunks[5]), (8, 9)):
        np.testing.assert_array_equal(chunk.audio_float_array,
                                      audio_fx.breath(SPEECH_RATE, 20, 1.0, seed=seed))


def test_a_sound_before_the_first_speech_waits_for_its_rate():
    beep = Piece("", pause_ms=10, sound=Sound("beep", 20), marks=(Mark("m", 10),))
    chunks, marks, events = render([beep, Piece("one")])
    assert shape(chunks) == [(160, SPEECH_RATE), (320, SPEECH_RATE), (SENTENCE, SPEECH_RATE)]
    assert events[0] == ("synthesize", "one")
    assert marks == [("m", 160 / SPEECH_RATE)]


def test_a_recording_is_converted_to_the_rate_of_the_speech_before_the_first_chunk():
    take = Take(np.full(800, 0.01, np.float32), 8000)
    recording = Recording("sound:laugh", take.ms, take=take)
    voice = FakeVoice()
    chunks = Renderer(voice, SynthesisConfig(), None, None, False, None, None).chunks(
        [Piece("one"), Piece("", sound=recording)])
    assert next(chunks).sample_rate == SPEECH_RATE
    assert len(take._converted[SPEECH_RATE]) == 1600
    assert shape(chunks) == [(1600, SPEECH_RATE)]


def test_sounds_with_no_speech_at_all_are_made_at_the_rate_of_the_model():
    chunks, _, _ = render([Piece("", sound=Sound("beep", 20))])
    assert shape(chunks) == [(441, MODEL_RATE)]


def test_a_piece_with_no_audio_still_yields_its_pause_and_its_mark():
    chunks, marks, _ = render([Piece("mute", pause_ms=100, marks=(Mark("m", 100),))])
    assert shape(chunks) == [(2205, MODEL_RATE)]
    assert marks == [("m", 0.1)]


@pytest.mark.parametrize("name", ["shout", "tremble"])
def test_the_effect_of_a_piece_is_in_its_audio(monkeypatch, name):
    monkeypatch.setattr(audio_fx, name, lambda samples, rate: np.full(samples.size, rate / 100_000, np.float32))
    chunks, _, _ = render([Piece("one"), Piece("two", effects=(name,))])
    assert [float(np.max(c.audio_float_array)) for c in chunks] == [pytest.approx(0.001), pytest.approx(0.16)]
