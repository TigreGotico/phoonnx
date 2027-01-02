"""``AudioPost.pauses``: the silence at each punctuation mark, in plain text and in SSML.

The text goes through the real frontend. The engine is a double that makes a tone for each letter and a short
silence at each mark, and it gives the samples of each id, so no model runs.
"""
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from phoonnx.audio import AudioChunk
from phoonnx.config import Alphabet, AudioPost, SynthesisConfig, VoiceConfig
from phoonnx.encoders import TextEncoder
from phoonnx.engines.base import AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.pauses import (MARKS, STYLES, Join, Pauses, edges, end_of, heard, joined, marks_in, pauses_for, start_of,
                            widen, with_pauses, without_end)
from phoonnx.voice import TTSVoice
from scriptconv.frontend import Stages

RATE = 16000
SOUND = RATE // 20
GAP = RATE // 20
LETTERS = "abcdefghijklmnopqrstuvwxyz"
IDS = {char: [number] for number, char in enumerate("_^$ " + LETTERS + ".,;:?!()…—")}
SPEECH = range(4, 4 + len(LETTERS))
CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode", "alphabet": "unicode",
          "lang_code": "en-US", "audio": {"sample_rate": RATE}, "num_symbols": len(IDS), "keep_punctuation": True,
          "phoneme_id_map": IDS}


def _tone(samples):
    return (0.5 * np.sin(2 * np.pi * 220 * np.arange(samples) / RATE)).astype(np.float32)


class _Engine(VitsAdapter):
    """0.05 s of tone for each letter, 0.05 s of silence for each mark, and nothing for the rest."""

    def __init__(self, durations=True):
        super().__init__()
        self.durations, self.paces, self.tail = durations, [], np.zeros(0, np.float32)

    def synthesize(self, request, session):
        self.paces.append(request.params["length_scale"])
        ids = request.phoneme_ids[0].tolist()
        counts = [SOUND if i in SPEECH else GAP if i >= SPEECH.stop else 0 for i in ids]
        audio = np.concatenate([_tone(n) if i in SPEECH else np.zeros(n, np.float32) for i, n in zip(ids, counts)]
                               + [self.tail])
        counts[-1] += len(self.tail)
        return AdapterSynthesisResult(audio=audio, extras={"counts": np.asarray(counts) if self.durations else None})


def _make(durations=True, **config):
    voice = TTSVoice(config=VoiceConfig.from_dict({**CONFIG, **config}), session=None, adapter=_Engine(durations))
    infer = voice._infer

    def with_counts(ids, syn_config, alignments=False, streams=None, text=None):
        made = []
        engine = voice.adapter.synthesize
        voice.adapter.synthesize = lambda request, session: made.append(engine(request, session)) or made[-1]
        try:
            audio, _ = infer(ids, syn_config, False, streams, text)
        finally:
            voice.adapter.synthesize = engine
        return audio, made[-1].extras["counts"] if alignments else None

    voice._infer = with_counts
    return voice


@pytest.fixture
def voice():
    return _make()


def _config(pauses, **options):
    return SynthesisConfig(audio=AudioPost(normalize=False, pauses=pauses), **options)


def _audio(chunks):
    return np.concatenate([chunk.audio_float_array for chunk in chunks])


def _runs(audio):
    """The milliseconds of each silence between two sounds."""
    size = RATE // 200
    loud = [np.abs(audio[i:i + size]).max() > 0.02 for i in range(0, len(audio) - size + 1, size)]
    runs, length = [], None
    for frame in loud:
        if frame:
            if length:
                runs.append(length * 5)
            length = 0
        elif length is not None:
            length += 1
    return runs


def _silences(chunks):
    return _runs(_audio(chunks))


def _speech(*parts):
    """A tone for each number of seconds above zero, and a silence for each one below."""
    return np.concatenate([_tone(int(part * RATE)) if part > 0 else np.zeros(int(-part * RATE), np.float32)
                           for part in parts])


FLAT = {"style": "natural", "comma": 200, "semicolon": 300, "colon": 350, "stop": 500, "question": 600,
        "paragraph": 900, "ellipsis": 700, "line": 400, "aside": 150}


# -- plain text ---------------------------------------------------------------------------------------------------------


def test_each_mark_has_its_time(voice):
    comma, stop, question = _silences(voice.synthesize("un, deux. Trois? Quatre", _config(FLAT)))
    # A short phrase takes a shorter stop: 75 % inside a sentence, 90 % at the end of one.
    assert comma == pytest.approx(0.75 * 200, abs=10)
    assert stop == pytest.approx(0.9 * 500, abs=10)
    assert question == pytest.approx(0.9 * 600, abs=10)


def test_a_longer_phrase_takes_a_longer_stop(voice):
    short, = _silences(voice.synthesize("oui, non", _config(FLAT)))
    long, = _silences(voice.synthesize("mot" * 20 + ", non", _config(FLAT)))
    assert short < long <= 235


@pytest.mark.parametrize("text, expected", [
    ("un. Deux.\n\nTrois", [450, 900]),
    ("un titre\n\nTrois", [400]),       # words that end in no mark
    ("du pain, du lait:\n\nTrois", [150, 400]),
])
def test_a_blank_line_is_longer_than_a_sentence(voice, text, expected):
    assert _silences(voice.synthesize(text, _config(FLAT))) == [pytest.approx(ms, abs=10) for ms in expected]


def test_a_voice_that_shows_no_mark_stops_between_sentences():
    voice = _make(keep_punctuation=False)
    assert _silences(voice.synthesize("un. Deux\n\nTrois", _config(FLAT))) == [
        pytest.approx(500, abs=10), pytest.approx(900, abs=10)]


def test_a_mark_that_the_sentence_runs_past_is_an_aside(voice):
    assert _silences(voice.synthesize('"Stop!" he said. Yes', _config(FLAT)))[0] == pytest.approx(0.75 * 150, abs=10)


def test_sentences_in_one_call_keep_their_stops(voice):
    config = _config(FLAT, stages=Stages(chunk="paragraph"))
    assert _silences(voice.synthesize("un. Deux", config)) == [pytest.approx(450, abs=10)]


def test_an_engine_that_does_not_name_its_words_keeps_its_own_pauses(voice):
    prepare = voice.prepare
    voice.prepare = lambda text, config=None: (replace(u, text="", symbols=None) for u in prepare(text, config))
    assert _silences(voice.synthesize("un. Trois", _config(FLAT))) == [50]


def _reads_text(voice, parts):
    """Make *voice* an engine that reads text, in *parts* calls for each sentence."""
    encoder = TextEncoder(voice.frontend, lambda text, config: [[5, 6]] * parts)
    voice.prepare = lambda text, config=None: encoder.encode(text, config)


@pytest.mark.parametrize("text", ["un deux", "un deux."])
def test_the_parts_of_one_sentence_are_not_two_sentences(voice, text):
    """An engine that reads text cuts a long sentence, and each part has the text of the whole sentence."""
    _reads_text(voice, 2)
    assert len(_audio(voice.synthesize(text, _config(FLAT)))) == 4 * SOUND


@pytest.mark.parametrize("parts", [1, 2])
def test_two_paragraphs_with_the_same_words_are_two_paragraphs(voice, parts):
    _reads_text(voice, parts)
    same = _silences(voice.synthesize("un.\n\nun.", _config(FLAT)))
    assert same == _silences(voice.synthesize("un.\n\ndeux.", _config(FLAT))) == [pytest.approx(900, abs=10)]


def test_the_last_sentence_adds_no_silence(voice):
    assert len(_audio(voice.synthesize("un.", _config(FLAT)))) == 2 * SOUND + GAP


@pytest.mark.parametrize("text", ["... well", ". Hello", ", and then"])
@pytest.mark.parametrize("make", ["synthesize", "synthesize_ssml"])
def test_a_text_that_starts_with_a_mark_starts_with_its_words(voice, text, make):
    first = next(iter(getattr(voice, make)(text, _config("natural"))))
    assert edges(first.audio_float_array, RATE)[0] <= GAP


def test_the_sound_is_whole(voice):
    text = "un, deux; trois. Quatre"
    before, after = (_audio(voice.synthesize(text, _config(pauses))) for pauses in (None, FLAT))
    assert np.sum(np.abs(after)) == pytest.approx(np.sum(np.abs(before)), rel=0.02)


def test_the_alignments_sum_to_the_audio(voice):
    for chunk in voice.synthesize("un, deux. Trois; quatre", _config(FLAT), include_alignments=True):
        assert int(np.sum(chunk.phoneme_id_samples)) == len(chunk.audio_float_array)
        assert sum(a.num_samples for a in chunk.phoneme_alignments) == len(chunk.audio_float_array)


def test_the_alignments_stay_out_when_nobody_asked(voice):
    chunk = next(iter(voice.synthesize("un, deux", _config(FLAT))))
    assert chunk.phoneme_id_samples is None and chunk.phoneme_alignments is None


def test_a_story_is_slower(voice):
    for style in ("natural", "story"):
        list(voice.synthesize("un", _config(style)))
    natural, story = voice.adapter.paces
    assert story == pytest.approx(natural / STYLES["story"].pace)


def test_a_breath_comes_in_a_long_pause():
    text = "mot" * 40 + ". Et puis"
    energy = [float(np.sum(_audio(_make().synthesize(text, _config({**FLAT, "stop": 900, "breath": breath}))) ** 2))
              for breath in (0.0, 1.0)]
    assert energy[1] > energy[0]


def test_phonemic_input_has_its_pauses(voice):
    config = _config(FLAT, input_alphabet=Alphabet.UNICODE)
    assert _silences(voice.synthesize("un, deux", config)) == [pytest.approx(150, abs=10)]


def test_stream_gives_one_chunk_for_each_call_with_the_same_pauses(voice):
    text = "un, deux. Trois"
    parts = list(voice.stream(text, _config(FLAT)))
    assert len(parts) == 2 and _silences(parts) == _silences(voice.synthesize(text, _config(FLAT)))


def test_a_sentence_is_made_before_the_next_one_is_read(voice):
    read, prepare = [], voice.prepare

    def watched(text, config=None):
        for utterance in prepare(text, config):
            read.append(utterance.text)
            yield utterance

    voice.prepare = watched
    next(iter(voice.synthesize("un. Deux. Trois", _config(FLAT))))
    assert read == ["un."]


# -- SSML ---------------------------------------------------------------------------------------------------------------


def _ssml(voice, body, pauses=None):
    return _silences(voice.synthesize_ssml(f"<speak>{body}</speak>", _config(FLAT if pauses is None else pauses)))


def test_a_mark_is_called_when_the_words_after_it_start(voice):
    called, written = {}, 0
    for chunk in voice.synthesize_ssml("<speak>one. <mark name='m'/>two</speak>", _config("natural"),
                                       on_mark=lambda name, seconds: called.setdefault(name, seconds)):
        sound = np.flatnonzero(np.abs(chunk.audio_float_array) > 0.02)
        if "m" in called:
            assert called["m"] == pytest.approx((written + sound[0]) / RATE, abs=0.005)
            break
        written += len(chunk.audio_float_array)
    assert called["m"] == pytest.approx(0.15 + 0.9 * 0.75, abs=0.01)


def test_a_break_says_its_own_time(voice):
    assert _ssml(voice, 'un.<break time="1s"/> Deux') == [pytest.approx(1050, abs=10)]
    assert _ssml(voice, 'un.<break strength="none"/> Deux') == [pytest.approx(50, abs=10)]


def test_a_sentence_before_a_tag_keeps_its_stop(voice):
    assert _ssml(voice, 'un. <prosody pitch="+0%">Deux</prosody>') == [pytest.approx(450, abs=10)]


def test_a_document_keeps_its_stops_when_the_engine_does_not_name_its_words(voice):
    prepare = voice.prepare
    voice.prepare = lambda text, config=None: (replace(u, text="", symbols=None) for u in prepare(text, config))
    assert _ssml(voice, 'un. <prosody pitch="+0%">Deux</prosody>') == [pytest.approx(450, abs=10)]


def test_a_sentence_before_a_sound_keeps_its_stop(voice):
    audio = _audio(voice.synthesize_ssml("<speak>un. <amazon:breath/>Deux</speak>", _config(FLAT)))
    first = 2 * SOUND
    assert np.abs(audio[first:first + RATE * 440 // 1000]).max() == 0.0  # the stop, and then the breath


def test_a_mark_after_a_tag_belongs_to_the_words_before(voice):
    assert _ssml(voice, "<emphasis>un</emphasis>, deux") == [pytest.approx(200, abs=15)]


def test_a_paragraph_element_is_a_paragraph(voice):
    assert _ssml(voice, "<p>un.</p><p>Deux</p>") == [pytest.approx(900, abs=10)]
    assert _ssml(voice, "<p>un</p><p>Deux</p>") == [pytest.approx(900, abs=10)]  # needs no mark


def test_a_sentence_element_is_a_sentence(voice):
    assert _ssml(voice, "<s>un</s><s>Deux</s>") == [pytest.approx(500, abs=10)]
    assert _ssml(voice, "<s>un.</s><s>Deux</s>") == [pytest.approx(450, abs=10)]


def test_a_blank_line_in_a_document_is_layout(voice):
    assert _ssml(voice, "un.\n\n<emphasis>Deux</emphasis>") == _ssml(voice, "un. <emphasis>Deux</emphasis>")
    assert _ssml(voice, "un\n\ndeux") == []


def test_the_long_form_domain_reads_a_story(voice):
    story, = _ssml(voice, '<amazon:domain name="long-form">un. Deux</amazon:domain>', "natural")
    assert story > _ssml(voice, "un. Deux", "natural")[0]
    assert _ssml(voice, '<amazon:domain name="long-form">un. Deux</amazon:domain>', False) == [story]
    assert _ssml(voice, '<amazon:domain name="news">un. Deux</amazon:domain>', False) == [50]


def test_a_comma_after_a_bracket_keeps_its_time_before_a_tag(voice):
    pauses = {**FLAT, "bracket": 0, "comma": 1000}
    assert _ssml(voice, "<emphasis>un (deux),</emphasis> trois", pauses)[-1] == pytest.approx(0.9 * 1000, abs=10)


def test_a_story_after_plain_words_starts_with_its_paragraph(voice):
    body = 'un<amazon:domain name="long-form"><p>Deux</p></amazon:domain>'
    assert _ssml(voice, body, "off") == [pytest.approx(STYLES["story"].paragraph, abs=10)]
    first = next(iter(voice.synthesize_ssml(f"<speak>{body[2:]}</speak>", _config("off"))))
    assert edges(first.audio_float_array, RATE)[0] == 0  # nothing is owed before the first words


@pytest.mark.parametrize("mark", [",", ".", "\u2026"])
def test_a_break_wins_over_the_mark_after_it(voice, mark):
    assert _ssml(voice, f'un<break time="1s"/>{mark} deux') == [pytest.approx(1000, abs=10)]
    assert _ssml(voice, f'un<break strength="none"/>{mark} deux') in ([], [0])
    fitted = f'un<break time="1s"/><prosody duration="200ms">{mark} deux</prosody>'
    assert _ssml(voice, fitted) == [pytest.approx(1000, abs=10)]


def test_a_break_wins_for_its_own_words_only(voice):
    body = 'un<break time="1s"/>, deux <emphasis>trois</emphasis>, quatre'
    assert _ssml(voice, body)[-1] == _ssml(voice, "<emphasis>trois</emphasis>, quatre")[-1] >= 100


def test_the_stop_of_a_story_comes_before_the_plain_words(voice):
    story = '<amazon:domain name="long-form">un.</amazon:domain>'
    audio = _audio(voice.synthesize_ssml(f"<speak>{story} deux {story}</speak>", _config("off")))
    stop = 2 * SOUND + int(0.9 * 1.1 * RATE)
    assert np.abs(audio[2 * SOUND:stop - 100]).max() == 0.0
    # The plain words owe nothing to the next story.
    assert _runs(audio[stop:]) == []


def test_a_duration_is_that_of_the_words(voice):
    audio = _audio(voice.synthesize_ssml('un. <prosody duration="300ms">Deuxtrois</prosody>', _config(FLAT)))
    first = int(np.argmax(np.abs(audio[RATE // 4:]) > 0.02)) + RATE // 4
    assert (len(audio) - first) / RATE == pytest.approx(0.3, abs=0.06)


@pytest.mark.parametrize("words, duration", [("Undeuxtrois", "400ms"), ("Undeuxtrois", "900ms"), ("Mot" * 15, "900ms")])
def test_the_stop_after_a_fitted_sentence_is_the_one_asked_for(voice, words, duration):
    """The stretch changes the silence at the end of the sentence, and it still counts in the stop."""
    after = " <emphasis>Quatre</emphasis>"
    plain = _ssml(voice, f"{words}." + after)
    fitted = _ssml(voice, f'<prosody duration="{duration}">{words}.</prosody>' + after)
    assert max(fitted) == pytest.approx(plain[0], abs=25)


# -- the settings -------------------------------------------------------------------------------------------------------


def test_auto_reads_a_long_text_as_a_story():
    assert pauses_for("auto", "Il est midi.") is STYLES["natural"]
    assert pauses_for(True, "mot " * 200) is STYLES["story"]
    assert pauses_for(False) is None and pauses_for(None) is None


def test_auto_counts_the_words_of_a_document_and_not_its_tags(voice):
    for words in ('<prosody pitch="+0%">un</prosody> ' * 60, "un " * 100):
        list(voice.synthesize_ssml(f"<speak>{words}</speak>", _config("auto")))
    assert voice.adapter.paces[0] == pytest.approx(1.0)
    assert voice.adapter.paces[-1] == pytest.approx(1.0 / STYLES["story"].pace)


def test_a_mapping_changes_a_style():
    assert pauses_for({"style": "story", "comma": 300}).comma == 300
    assert pauses_for({"style": "story", "comma": 300}).stop == STYLES["story"].stop


@pytest.mark.parametrize("setting", ["poem", {"coma": 3}, {"comma": -1}, {"pace": 9}, {"comma": "long"}])
def test_a_wrong_setting_is_refused(setting):
    with pytest.raises(ValueError, match="pauses"):
        pauses_for(setting)


# -- the marks in the symbols -------------------------------------------------------------------------------------------


def test_the_marks_of_each_script_have_a_kind():
    assert [MARKS[mark] for mark in "،，；؛。؟？！\u037e"] == [
        "comma", "comma", "semicolon", "semicolon", "stop", "question", "question", "exclamation", "question"]


def test_the_kind_of_a_mark_comes_from_its_symbol():
    kinds = [kind for _, kind in marks_in("a, b; c — (d): 3.5 e… 16:30 f! g.")]
    assert kinds == ["comma", "semicolon", "dash", "bracket", "bracket", "colon", "ellipsis", "exclamation", "stop"]
    assert [kind for _, kind in marks_in("a! b.", sentence=True)] == ["aside", "stop"]


@pytest.mark.parametrize("symbols, kind", [
    ("he left.", "stop"), ("(rˈiːəli?)", "question"), ("hi (ðˈɛə)", "bracket"), ("(ðˈɛə,)", "comma"), ("(ðˈɛə).", "stop"), ("a, b", ""),
    ("", ""), ("你好。", "stop")])
def test_the_mark_that_ends_the_symbols(symbols, kind):
    assert end_of(symbols) == kind


def test_marks_side_by_side_at_the_end_are_the_one_with_the_longest_pause():
    assert end_of("hi (ðˈɛə),", Pauses(bracket=0, comma=1000)) == "comma"
    assert end_of("hi (ðˈɛə),", Pauses(bracket=1000, comma=0)) == "bracket"
    assert end_of("(rˈiːəli?)", Pauses(bracket=1000, question=100)) == "question"


def test_the_marks_before_the_first_sound():
    assert start_of(", a.") == ["comma"] and start_of("(a)") == [] and start_of("a,") == []


# -- the silence in the samples -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("middle", [0.016, 0.05, 0.2])
def test_two_marks_take_two_silences(middle):
    """The sound between the two marks can be shorter than the reach of the search for a silence."""
    audio = _speech(0.5, -0.1, middle, -0.1, 0.5)
    ends = [int(seconds * RATE) for seconds in (0.5, 0.6, 0.6 + middle, 0.7 + middle)]
    out, added = widen(audio, RATE, [("comma", *ends[:2]), ("semicolon", *ends[2:])], Pauses(comma=300, semicolon=500))
    assert _runs(out) == [pytest.approx(225, abs=12), pytest.approx(375, abs=12)]
    assert [100 + 1000 * n / RATE for n in added] == [pytest.approx(225, abs=6), pytest.approx(375, abs=6)]


@pytest.mark.parametrize("between, second", [
    (np.zeros(RATE // 5, np.float32), 0.7),  # the sound between the two marks cannot be heard
    (0.03 * _tone(RATE // 50), 0.605),  # it is faint, and the second mark has no silence of its own
])
def test_a_silence_with_two_marks_is_widened_once(between, second):
    audio = np.concatenate([_speech(0.5, -0.1), between, _speech(0.5)])
    spans = [("comma", RATE // 2, RATE * 6 // 10), ("semicolon", int(second * RATE), int(second * RATE) + RATE // 100)]
    out, _ = widen(audio, RATE, spans, Pauses(comma=800, semicolon=900))
    assert max(_runs(out)) == pytest.approx(0.75 * 800, abs=30)


@pytest.mark.parametrize("level", [1.0, 10 ** (-22 / 20), 10 ** (-33 / 20)])
def test_a_mark_with_no_silence_near_it_is_left_alone(level):
    """A faint sound that goes on is a sound: no silence goes in it."""
    audio = np.concatenate([_tone(RATE), level * _tone(RATE)])
    out, added = widen(audio, RATE, [("comma", RATE * 3 // 2, RATE * 3 // 2 + 800)], Pauses())
    assert out is audio and added == [0]


def test_a_silence_as_long_as_the_pause_stays_as_it_is():
    audio = _speech(1.0, -0.4, 1.0)
    out, added = widen(audio, RATE, [("comma", RATE, RATE * 14 // 10)], Pauses(comma=300))
    assert out is audio and added == [0]


def test_the_silence_at_the_end_of_the_audio_is_not_the_one_of_a_mark():
    audio = _speech(1.0, -0.1)
    out, added = widen(audio, RATE, [("comma", RATE, RATE * 11 // 10)], Pauses())
    assert out is audio and added == [0]


def test_a_mark_takes_the_silence_near_it():
    # "abcde, fghij; klmno." at five letters a second, with the closed lips of a "p" in the second part
    audio = _speech(1.0, -0.12, 0.5, -0.05, 0.5, -0.2, 1.0, -0.3)
    assert [(kind, round(start / RATE, 2), round((end - start) / RATE, 2))
            for kind, start, end in heard(audio, RATE, "abcde, fghij; klmno.")] == [
        ("comma", 1.0, 0.12), ("semicolon", 2.17, 0.2)]


def test_a_closure_inside_a_word_is_not_the_silence_of_a_mark():
    assert heard(_speech(1.0, -0.09, 1.3), RATE, "abcde fg, hijkl.") == []
    assert heard(_speech(1.0, -0.07, 1.0), RATE, "abcde, fghij.") == []  # under 0.08 s, also at the mark


def test_a_mark_with_no_silence_near_it_is_left_out():
    assert heard(_speech(4.0), RATE, "abcde, fghij.") == []
    assert heard(_speech(0.4, -0.3, 5.0), RATE, "abcdefghijklmnopqrstuvwxyz, abc.") == []
    assert heard(np.zeros(RATE, np.float32), RATE, "a, b.") == heard(np.zeros(0, np.float32), RATE, "a, b.") == []


def test_marks_side_by_side_are_the_one_with_the_longest_pause():
    speech = _speech(1.0, -0.2, 1.0)
    assert [kind for kind, *_ in heard(speech, RATE, "(abcde), fghij.", Pauses(bracket=0, comma=1000))] == ["comma"]
    assert [kind for kind, *_ in heard(speech, RATE, "(abcde), fghij.", Pauses(bracket=1000, comma=0))] == ["bracket"]


def test_a_voice_with_no_durations_stops_at_its_marks():
    voice = _make(durations=False)
    text = "aaaa, aaaa; aaaa."
    assert _silences(voice.synthesize(text, _config(FLAT))) == [50, 50]  # 0.05 s can be a consonant
    voice.adapter.synthesize = lambda request, session: AdapterSynthesisResult(
        audio=_speech(1.0, -0.1, 1.0, -0.1, 1.0), extras={"counts": None})
    comma, semicolon = _silences(voice.synthesize(text, _config({**FLAT, "comma": 300, "semicolon": 500})))
    assert 220 <= comma <= 345 and 370 <= semicolon <= 575


def test_many_marks_take_no_time():
    start = time.perf_counter()
    heard(_speech(*[0.1, -0.1] * 2000), RATE, "ab, " * 5000)
    heard(_speech(*[0.1, -0.1] * 200), RATE, "ab, " * 400)
    marks_in("," * 20000 + "a)" * 7000)
    assert time.perf_counter() - start < 3


# -- the join -----------------------------------------------------------------------------------------------------------


def _chunk(audio):
    return AudioChunk(sample_rate=RATE, sample_width=2, sample_channels=1, audio_float_array=audio)


def test_the_cut_at_the_end_removes_only_silence():
    faint = np.concatenate([_tone(RATE), 0.01 * _tone(RATE // 5)])
    assert joined(_chunk(faint), np.zeros(0, np.float32), trailing=True).audio_float_array is faint
    empty = _speech(1.0, -0.2)
    assert len(joined(_chunk(empty), np.zeros(0, np.float32), trailing=True).audio_float_array) == RATE * 103 // 100


def test_audio_with_two_dimensions_stays_as_it_is():
    chunk = _chunk(np.zeros((1, 800), np.float32))
    assert joined(chunk, np.zeros(100, np.float32), trailing=True) is chunk


def test_the_silence_that_was_cut_is_not_counted(voice):
    voice.adapter.tail = np.zeros(RATE // 10, np.float32)
    assert _ssml(voice, "<emphasis>un</emphasis>, deux") == [pytest.approx(200, abs=15)]


def test_words_that_go_on_after_a_tag_lose_the_silence_between_them(voice):
    voice.adapter.tail = np.zeros(RATE // 5, np.float32)
    assert _ssml(voice, "<emphasis>un</emphasis> deux") == [pytest.approx(30, abs=10)]


def test_the_silence_at_the_start_of_the_words_counts_in_the_stop():
    join = Join(Pauses(stop=500, breath=0))
    join.follows(_chunk(_tone(RATE)), "stop")
    asked = join.owed
    assert len(join.silence(_chunk(_speech(-0.2, 1.0)))) / RATE == pytest.approx(asked - 0.2, abs=0.01)


def test_the_marks_keep_their_place_when_the_audio_has_another_rate(voice):
    """Super-resolution gives more samples than the durations of the model add up to."""
    config = _config(FLAT)
    utterance, = voice.prepare("unun, deux", config)
    chunk = voice._render(utterance, config, True, voice._post.start(config))
    twice = replace(chunk, sample_rate=2 * RATE, audio_float_array=np.repeat(chunk.audio_float_array, 2))
    made = with_pauses(twice, utterance, Pauses(comma=400), voice.config.tokenizer, False)
    assert _runs(made.audio_float_array[::2]) == [pytest.approx(300, abs=10)]


def test_a_cut_longer_than_the_last_sound_keeps_the_sum():
    assert without_end([1050, 50, 0], 70).tolist() == [1030, 0, 0]
    assert without_end([5, 5], 20).tolist() == [0, 0]
