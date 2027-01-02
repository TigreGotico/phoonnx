"""SSML read into pieces a voice can speak, and synthesized in order."""
import io
import re
import wave
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from phoonnx.config import SynthesisConfig, AudioPost
from phoonnx.ssml import SUPPORTED_TAGS, Piece, looks_like_ssml, parse_ssml, strip_ssml
from phoonnx.ssml.reader import _TAG
from unittest.mock import MagicMock

from phoonnx.voice import AudioChunk, TTSVoice

# -- reading the markup -------------------------------------------------------------------


def test_a_break_before_the_first_words_is_kept():
    got = parse_ssml('<speak><break time="750ms"/>Once upon a time there lived a man.</speak>', "en-US")
    assert [(p.text, p.pause_ms) for p in got] == [("Once upon a time there lived a man.", 750)]
    got = parse_ssml('<speak>but on one condition only <break time="200ms"/> that you give me the child.</speak>')
    assert [(p.text, p.pause_ms) for p in got] == [
        ("but on one condition only", 0), ("that you give me the child.", 200)]


def test_an_opening_paragraph_adds_no_pause_but_a_break_inside_it_does():
    assert parse_ssml("<speak><p>Il était une fois.</p></speak>", "fr-FR")[0].pause_ms == 0
    assert parse_ssml('<speak><p><break time="600ms"/>Il était une fois.</p></speak>')[0].pause_ms == 600


def test_breaks_add_up_and_are_bounded():
    got = parse_ssml('<speak>a<break time="200ms"/><break time="300ms"/>b</speak>')
    assert got[1].pause_ms == 500
    got = parse_ssml('<speak>a<break time="99999s"/>b</speak>')
    assert got[1].pause_ms == 10_000
    got = parse_ssml('<speak>a<break strength="strong"/>b</speak>')
    assert got[1].pause_ms == 750


@pytest.mark.parametrize("markup, rate, volume", [
    ('<prosody rate="slow">x</prosody>', 0.8, 1.0),
    ('<prosody rate="+20%">x</prosody>', 1.2, 1.0),
    ('<prosody rate="150%">x</prosody>', 1.5, 1.0),
    ('<prosody volume="soft">x</prosody>', 1.0, 0.65),
    ('<prosody volume="-6dB">x</prosody>', 1.0, 0.501),
    ('<emphasis level="strong">x</emphasis>', 0.9, 1.15),
])
def test_prosody_and_emphasis_become_pace_and_level(markup, rate, volume):
    (piece,) = parse_ssml(f"<speak>{markup}</speak>")
    assert piece.rate == pytest.approx(rate, abs=0.01)
    assert piece.volume == pytest.approx(volume, abs=0.01)


def test_a_word_in_another_language_gets_that_language():
    got = parse_ssml('<speak>I say <lang xml:lang="fr-FR">bonjour</lang> often.</speak>', "en-US")
    assert [(p.text, p.lang) for p in got] == [("I say", "en-US"), ("bonjour", "fr-FR"), ("often.", "en-US")]


def test_sub_and_phoneme_become_words_the_voice_can_read():
    (piece,) = parse_ssml('<speak><sub alias="World Wide Web">WWW</sub></speak>')
    assert piece.text == "World Wide Web"
    (piece,) = parse_ssml('<speak><phoneme alphabet="ipa" ph="həˈloʊ">hello</phoneme></speak>')
    assert piece.text == "[[ həˈloʊ ]]"


def test_what_a_voice_cannot_do_is_read_as_words_never_as_tags():
    (piece,) = parse_ssml('<speak><amazon:domain name="news">Secret</amazon:domain> words</speak>')
    assert piece.text == "Secret words"
    (piece,) = parse_ssml('<speak>Hello <emotion name="happy">there</emotion> friend</speak>')
    assert piece.text == "Hello there friend"


def test_silent_text_is_not_said():
    assert parse_ssml('<speak><prosody volume="silent">hush</prosody></speak>') == []
    assert parse_ssml("<speak>  </speak>") == []
    assert parse_ssml("") == []


@pytest.mark.parametrize("broken", ["<speak>unclosed <break time='1s'/> words", "<speak><p>a</speak>",
                                    "<speak>a & b</speak>", "<speak><break time='1s'>x</speak>"])
def test_markup_that_does_not_parse_costs_its_pauses_not_the_reply(broken):
    got = parse_ssml(broken)
    assert got and all(piece.pause_ms == 0 for piece in got)
    assert "<" not in "".join(piece.text for piece in got)


@pytest.mark.parametrize("markup", [
    '<speak><break time="1.2.3s"/>x</speak>', '<speak><prosody rate="..%">x</prosody></speak>',
    '<speak><prosody volume="99999999999999999999dB">x</prosody></speak>',
])
def test_a_number_that_is_not_one_costs_its_markup_not_the_reply(markup):
    got = parse_ssml(markup)
    assert got and got[0].text == "x"


@pytest.mark.parametrize("text, expected", [
    ("<speak>Hello</speak>", True), ('He said <break time="1s"/> hi', True),
    ("a paragraph goes between <p> and </p>", False), ("2 < 3 and 5 > 4", False), ("", False), (None, False),
])
def test_only_real_markup_counts_as_ssml(text, expected):
    assert looks_like_ssml(text) is expected


def test_the_plain_text_is_what_a_screen_shows():
    assert strip_ssml('<speak>Hello <break time="1s"/> world <emphasis>now</emphasis>.</speak>') == "Hello world now."
    assert strip_ssml(None) == ""


def test_tags_are_stripped_in_linear_time():
    import time
    start = time.perf_counter()
    strip_ssml("<" * 200_000)
    assert time.perf_counter() - start < 2.0


def test_the_supported_tags_are_these_in_this_order():
    assert SUPPORTED_TAGS == ("speak", "break", "prosody", "emphasis", "say-as", "phoneme", "lang", "voice",
                              "p", "s", "sub", "w", "token", "lookup", "mark", "audio", "seq", "par", "media",
                              "desc", "metadata", "meta", "lexicon", "amazon:effect", "amazon:auto-breaths",
                              "amazon:breath", "amazon:domain", "amazon:emotion", "alexa:name")


def test_the_tags_that_mark_a_text_as_ssml_are_the_ones_only_ssml_has():
    names = re.search(r"\(\?:ssml:\)\?\(\?:(.*?)\|\(\?:amazon\|alexa\)", _TAG.pattern).group(1)
    assert names.split("|") == ["speak", "break", "prosody", "emphasis", "say-as", "phoneme", "lang", "voice", "w"]


def test_the_supported_tags_include_the_ones_the_reader_understands():
    assert {"speak", "break", "prosody", "emphasis", "say-as", "phoneme", "lang", "sub"} <= set(SUPPORTED_TAGS)


# -- synthesizing -----------------------------------------------------------------------------


class RecordingVoice(TTSVoice):
    """A voice whose synthesize() records the text and settings instead of running a model."""

    frontend = None  # no phonemizer: these documents hold no say-as
    adapter = MagicMock()
    _engine_defaults = {}
    session = object()

    def __init__(self, lang_id_map=None):  # no model: skip TTSVoice.__init__
        self.config = SimpleNamespace(sounds=None, sounds_folder=None,
                                          sample_rate=22050, length_scale=1.0, lang_code="en-US",
                                      lang_id_map=lang_id_map or {}, engine_params={},
                                      noise_scale=None, noise_w_scale=None,
                                      num_speakers=1, default_speaker_id=None)
        self.calls = []

    def synthesize(self, text, syn_config=None, include_alignments=False, **_):
        self.calls.append((text, syn_config))
        audio = np.full(2205, 0.1, dtype=np.float32)
        yield AudioChunk(sample_rate=22050, sample_width=2, sample_channels=1, audio_float_array=audio)


def test_pauses_become_silence_and_speech_keeps_its_order():
    voice = RecordingVoice()
    chunks = list(voice.synthesize_ssml('<speak>One.<break time="500ms"/>Two.</speak>'))
    assert [c.audio_float_array.max() > 0 for c in chunks] == [True, False, True]
    assert len(chunks[1].audio_float_array) == 11025
    assert [t for t, _ in voice.calls] == ["One.", "Two."]


def test_rate_divides_the_length_scale_and_volume_multiplies_the_samples_setting():
    voice = RecordingVoice()
    list(voice.synthesize_ssml('<speak><prosody rate="fast" volume="soft">quick</prosody></speak>',
                               SynthesisConfig(length_scale=1.2, audio=AudioPost(volume=0.8))))
    (text, config), = voice.calls
    assert config.length_scale == pytest.approx(1.2 / 1.25)
    assert config.audio.volume == pytest.approx(0.8 * 0.65)


def test_a_piece_at_the_ordinary_pace_leaves_the_configuration_alone():
    voice = RecordingVoice()
    base = SynthesisConfig(length_scale=1.1)
    list(voice.synthesize_ssml("<speak>plain words</speak>", base))
    assert voice.calls[0][1] is base


def test_a_multilingual_voice_gets_the_language_id_and_a_monolingual_one_does_not():
    multi = RecordingVoice({"en": 0, "fr": 1})
    list(multi.synthesize_ssml('<speak>Say <lang xml:lang="fr-FR">bonjour</lang>.</speak>'))
    # the English piece gets English's id, the French word French's; the lone "." is dropped
    assert [(t, c.language) for t, c in multi.calls] == [("Say", 0), ("bonjour", 1)]
    mono = RecordingVoice()
    list(mono.synthesize_ssml('<speak>Say <lang xml:lang="fr-FR">bonjour</lang>.</speak>'))
    assert all(c.language is None for _, c in mono.calls)


def test_the_wav_has_one_format_and_the_pauses_in_it():
    voice = RecordingVoice()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        voice.synthesize_ssml_wav('<speak>a<break time="1s"/>b</speak>', out)
    with wave.open(io.BytesIO(buffer.getvalue())) as handle:
        assert handle.getframerate() == 22050 and handle.getnchannels() == 1
        assert handle.getnframes() == 2205 * 2 + 22050


def test_plain_text_given_to_the_ssml_path_is_still_spoken():
    voice = RecordingVoice()
    list(voice.synthesize_ssml("just words, no markup"))
    assert [t for t, _ in voice.calls] == ["just words, no markup"]


def test_a_comparison_in_plain_text_is_not_markup():
    from phoonnx.ssml import looks_like_ssml

    assert not looks_like_ssml("The range is 1 < w and w > 0.")
    assert not looks_like_ssml("if a <b and c> d")
    assert looks_like_ssml('Wait <break time="1s"/> now')
    assert looks_like_ssml("<speak>Hi</speak>")
    assert looks_like_ssml("<emphasis level='strong'>no</emphasis>")


def test_silence_before_speech_uses_the_speech_rate():
    """A leading <break> is made at the rate of the chunks after it (e.g. super-resolution)."""
    import numpy as np

    from phoonnx.voice import AudioChunk, TTSVoice

    class _Voice(TTSVoice):
        frontend = None  # no phonemizer: the document holds no say-as
        adapter = MagicMock()
        _engine_defaults = {}
        session = object()

    voice = _Voice.__new__(_Voice)

    class _Config:
        sample_rate = 22050
        noise_scale = None
        length_scale = 1.0
        noise_w_scale = None
        lang_code = "en"
        lang_id_map = None
        engine_params = {}
        num_speakers = 1
        default_speaker_id = None
        sounds = sounds_folder = None

    voice.config = _Config()

    def fake_synthesize(text, syn_config=None, include_alignments=False, **_):
        yield AudioChunk(sample_rate=48000, sample_width=2, sample_channels=1,
                         audio_float_array=np.ones(480, dtype=np.float32) * 0.1)

    voice.synthesize = fake_synthesize
    chunks = list(voice.synthesize_ssml('<speak><break time="100ms"/>Hello</speak>'))
    assert [c.sample_rate for c in chunks] == [48000, 48000]
    assert len(chunks[0].audio_float_array) == 4800
