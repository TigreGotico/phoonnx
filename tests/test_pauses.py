"""``AudioPost.pauses``: the silence at each punctuation mark, in plain text and in SSML.

The engine is a fake that makes a tone for each sound and the short silence of a voice at each mark, and it
gives the samples of each id, so no model runs.
"""
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from phoonnx.config import AudioPost, SynthesisConfig, VoiceConfig
from phoonnx.encoders import SymbolEncoder, Utterance
from phoonnx.engines.base import AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.pauses import (heard, STYLES, VERSE_LINE_END, Passage, Pauses, end_of, kinds_of, marks_of, passages, pauses_for,
                            widen)
from phoonnx.line_breaks import pause_at_line_breaks
from phoonnx.pacing import changed_counts, without_end
from phoonnx.request import build_request
from phoonnx.voice import TTSVoice

RATE = 16000
SOUND = RATE // 10
GAP = RATE // 20
MARKS = ".,;:?!"
IDS = {"_": [0], "^": [1], "$": [2], "a": [3], " ": [4], **{mark: [5 + i] for i, mark in enumerate(MARKS)}}
CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode", "alphabet": "unicode",
          "lang_code": "en-US", "audio": {"sample_rate": RATE}, "num_symbols": len(IDS), "phoneme_id_map": IDS}


def _tone(samples):
    return (0.5 * np.sin(2 * np.pi * 220 * np.arange(samples) / RATE)).astype(np.float32)


class _Engine(VitsAdapter):
    """0.1 s of tone for each letter, 0.05 s of silence for each mark, and nothing for the rest."""

    def __init__(self, durations=True):
        super().__init__()
        self.durations, self.paces, self.tail = durations, [], 0

    def synthesize(self, request, session):
        self.paces.append(request.params["length_scale"])
        ids = request.phoneme_ids[0].tolist()
        counts = [SOUND if i == 3 else GAP if i >= 5 else 0 for i in ids]
        audio = np.concatenate([_tone(n) if i == 3 else np.zeros(n, np.float32) for i, n in zip(ids, counts)])
        if self.tail:
            audio = np.concatenate([audio, np.zeros(self.tail, np.float32)])
            counts[-1] += self.tail
        return AdapterSynthesisResult(audio=audio, extras={"counts": np.asarray(counts) if self.durations else None})


class _Voice(TTSVoice):
    frontend = None

    def prepare(self, text, config=None):
        """Each sentence of *text*, a letter "a" for each word."""
        start = 0
        for end, mark in enumerate(text + "."):
            if mark in ".?!" and (end + 1 >= len(text) or text[end + 1].isspace()) and text[start:end].strip():
                sentence = text[start:end + 1].strip()
                symbols = ["a" if part.isalnum() else ";" if part == "…" else part
                           for part in _parts(sentence)]
                yield Utterance(text=sentence, symbols=tuple(symbols), ids=tuple(IDS[s][0] for s in symbols if s in IDS))
                start = end + 1


def _parts(sentence):
    word = False
    for char in sentence:
        if char.isalnum():
            if not word:
                yield "a"
            word = True
        else:
            word = False
            if char in MARKS + "…":
                yield char


@pytest.fixture
def voice():
    return _make()


def _make(durations=True):
    voice = _Voice.__new__(_Voice)
    voice.config = VoiceConfig.from_dict(CONFIG)
    voice.adapter, voice.session, voice.model_path = _Engine(durations), None, None
    voice._infer = lambda ids, config, alignments, streams=None, text=None: (
        lambda result: (result.audio, result.extras["counts"] if alignments else None))(
        voice.adapter.synthesize(build_request(voice.config, voice.adapter, ids, config, streams, text,
                                               defaults=voice._engine_defaults), None))
    return voice


def _config(pauses, **audio):
    return SynthesisConfig(audio=AudioPost(normalize=False, pauses=pauses, **audio))


def _silences(chunks):
    """The milliseconds of each silence between two sounds."""
    audio = np.concatenate([chunk.audio_float_array for chunk in chunks])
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


FLAT = {"style": "natural", "comma": 200, "semicolon": 300, "colon": 350, "stop": 500, "question": 600, "paragraph": 900,
        "ellipsis": 700, "line": 400}


def test_no_setting_keeps_the_pauses_of_the_voice(voice):
    assert _silences(voice.synthesize("un, deux. Trois", _config(None))) == [50, 50]
    assert _silences(voice.synthesize("un, deux. Trois", _config("off"))) == [50, 50]


def test_each_mark_has_its_time(voice):
    comma, stop, question = _silences(voice.synthesize("un, deux. Trois ? Quatre", _config(FLAT)))
    # A short phrase takes a shorter stop, never under 65 % (85 % at the end of a sentence).
    assert 0.65 * 200 - 10 <= comma <= 200
    assert 0.85 * 500 - 10 <= stop <= 500
    assert 0.85 * 600 - 10 <= question <= 600


def test_a_longer_phrase_takes_a_longer_stop(voice):
    short = _silences(voice.synthesize("oui, non", _config(FLAT)))[0]
    # Every word is one sound of 0.1 s, and the silence comes after all of them.
    long = _silences(voice.synthesize(" ".join(["mot"] * 20) + ", non", _config(FLAT)))[-1]
    assert short < long <= 200 * 1.15


def test_a_paragraph_is_longer_than_a_sentence(voice):
    stop, paragraph = _silences(voice.synthesize("un. Deux.\n\nTrois", _config(FLAT)))
    assert paragraph == pytest.approx(900, abs=10) and stop < 600


def test_a_paragraph_ends_when_the_engine_does_not_name_its_words(voice):
    """An engine that splits a long text itself gives chunks with no words, and the passage says how it ended."""
    prepare = voice.prepare
    voice.prepare = lambda text, config=None: (replace(u, text="", symbols=()) for u in prepare(text, config))
    paragraph, = _silences(voice.synthesize("un.\n\nTrois", _config(FLAT)))
    assert paragraph == pytest.approx(900, abs=10)


def test_a_question_that_the_sentence_runs_past_is_an_aside(voice):
    """"Qui ?" demanda le loup: the engine reads two sentences, and the words after the mark belong to the first."""
    pauses = {**FLAT, "question": 900, "exclamation": 900, "aside": 300}
    for text in ("un? deux.", "un! deux."):
        goes_on, = _silences(voice.synthesize(text, _config(pauses)))
        ends, = _silences(voice.synthesize(text.replace("deux", "Deux"), _config(pauses)))
        assert goes_on < 350 and ends > 700


def test_a_question_before_a_tag_is_an_aside_too(voice):
    """"Qui ?" <emphasis>demanda</emphasis> le loup: the words after the mark are in the next piece."""
    pauses = {**FLAT, "question": 900, "aside": 300}
    goes_on = _ssml(voice, 'un? <emphasis level="none">deux</emphasis>.', pauses)[0]
    assert goes_on < 350 and _ssml(voice, 'un? <emphasis level="none">Deux</emphasis>.', pauses)[0] > 700
    assert _ssml(voice, 'un? <break time="800ms"/>deux.', pauses)[0] == pytest.approx(800, abs=60)
    assert _ssml(voice, "<p>un?</p><p>deux.</p>", pauses)[0] == pytest.approx(900, abs=60)


def test_sentences_of_phonemes_have_no_words_to_look_at(voice):
    """A voice that reads its input as IPA gives utterances with no text."""
    prepare = voice.prepare
    voice.prepare = lambda text, config=None: (replace(u, text=None) for u in prepare(text, config))
    stop, = _silences(voice.synthesize("un? deux.", _config(FLAT)))
    assert stop > 500


def test_the_last_sentence_adds_no_silence(voice):
    chunks = list(voice.synthesize("un.", _config(FLAT)))
    assert len(chunks[-1].audio_float_array) == SOUND + GAP


def test_the_sound_is_whole(voice):
    before = np.concatenate([c.audio_float_array for c in voice.synthesize("un, deux; trois. Quatre", _config(None))])
    after = np.concatenate([c.audio_float_array for c in voice.synthesize("un, deux; trois. Quatre", _config(FLAT))])
    assert np.sum(np.abs(after)) == pytest.approx(np.sum(np.abs(before)), rel=0.02)


def test_the_alignments_sum_to_the_audio(voice):
    for chunk in voice.synthesize("un, deux. Trois ; quatre", _config(FLAT), include_alignments=True):
        assert int(np.sum(chunk.phoneme_id_samples)) == len(chunk.audio_float_array)
        assert sum(a.num_samples for a in chunk.phoneme_alignments) == len(chunk.audio_float_array)


def test_the_alignments_stay_out_when_nobody_asked(voice):
    chunk = next(iter(voice.synthesize("un, deux", _config(FLAT))))
    assert chunk.phoneme_id_samples is None and chunk.phoneme_alignments is None


def test_a_voice_with_no_durations_still_has_its_stops():
    comma, stop = _silences(_make(durations=False).synthesize("un, deux. Trois", _config(FLAT)))
    assert comma == 50 and stop >= 0.85 * 500 - 10


def test_a_story_is_slower(voice):
    list(voice.synthesize("un", _config("natural")))
    list(voice.synthesize("un", _config("story")))
    natural, story = voice.adapter.paces
    assert story == pytest.approx(natural / STYLES["story"].pace)


def test_a_breath_comes_in_a_long_pause():
    text = " ".join(["mot"] * 40) + ". Et puis"
    quiet = _make().synthesize(text, _config({**FLAT, "stop": 900}))
    breathing = _make().synthesize(text, _config({**FLAT, "stop": 900, "breath": 1.0}))
    energy = [float(np.sum(np.concatenate([c.audio_float_array for c in chunks]) ** 2)) for chunks in (quiet, breathing)]
    assert energy[1] > energy[0]


def test_stream_has_the_same_pauses(voice):
    text = "un, deux. Trois"
    assert _silences(voice.stream(text, _config(FLAT))) == _silences(voice.synthesize(text, _config(FLAT)))


# SSML.
def _ssml(voice, body, pauses=None):
    return _silences(voice.synthesize_ssml(f"<speak>{body}</speak>", _config(FLAT if pauses is None else pauses)))


def test_a_break_says_its_own_time(voice):
    assert _ssml(voice, 'un.<break time="1s"/> Deux')[0] == pytest.approx(1050, abs=10)
    assert _ssml(voice, 'un.<break strength="none"/> Deux')[0] == pytest.approx(50, abs=10)


def test_a_sentence_before_a_tag_keeps_its_stop(voice):
    assert _ssml(voice, 'un. <prosody pitch="+0%">Deux</prosody>')[0] >= 0.85 * 500 - 10


def test_a_mark_after_a_tag_belongs_to_the_words_before(voice):
    assert _ssml(voice, "<emphasis>un</emphasis>, deux")[0] == pytest.approx(200, abs=15)


def test_a_paragraph_element_is_a_paragraph(voice):
    assert _ssml(voice, "<p>un.</p><p>Deux</p>")[0] == pytest.approx(900, abs=10)


def test_the_long_form_domain_reads_a_story(voice):
    story = _ssml(voice, '<amazon:domain name="long-form">un. Deux</amazon:domain>', "natural")
    assert story[0] > _ssml(voice, "un. Deux", "natural")[0]


@pytest.mark.parametrize("body", [
    "un.\n\n<emphasis>Deux</emphasis>", "<emphasis>un.</emphasis>\n\nDeux", "<emphasis>un</emphasis>.\n\nDeux",
    "<emphasis>un.</emphasis>\n\n<emphasis>Deux</emphasis>", '<lang xml:lang="fr-FR">un.</lang>\n \nDeux',
    "un.\n\n<s>Deux</s>", "<s>un.</s>\n\nDeux", 'un.\n\n<mark name="m"/>Deux',
])
def test_a_blank_line_beside_a_tag_is_a_paragraph(voice, body):
    assert _ssml(voice, body) == [pytest.approx(900, abs=10)]


def test_a_blank_line_adds_nothing_where_it_ends_no_paragraph(voice):
    first = next(iter(voice.synthesize_ssml("<speak>\n\n<emphasis>Un</emphasis></speak>", _config(FLAT))))
    assert np.abs(first.audio_float_array[:RATE // 50]).max() > 0.02  # no silence before the first words
    assert _ssml(voice, "<s>un.</s>\n\n<s>Deux</s>") == _ssml(voice, "<s>un.</s><s>Deux</s>")
    assert _ssml(voice, 'un.\n\n<break time="300ms"/><emphasis>Deux</emphasis>')[0] == pytest.approx(350, abs=10)


@pytest.mark.parametrize("mark", [",", ".", "\u2026", ".\n\n"])
def test_a_break_wins_over_the_mark_after_it(voice, mark):
    assert _ssml(voice, f'un<break time="1s"/>{mark} deux') == [pytest.approx(1000, abs=10)]
    assert _ssml(voice, f'un<break strength="none"/>{mark} deux') in ([], [0])
    fitted = f'un<break time="1s"/><prosody duration="100ms">{mark} deux</prosody>'
    assert _ssml(voice, fitted) == [pytest.approx(1000, abs=10)]


def test_a_break_wins_for_its_own_words_only(voice):
    body = 'un<break time="1s"/>, deux <emphasis>trois</emphasis>, quatre'
    assert _ssml(voice, body)[-1] == _ssml(voice, "<emphasis>trois</emphasis>, quatre")[-1] >= 100


# The settings.
def test_auto_reads_a_long_text_as_a_story():
    assert pauses_for("auto", "Il est midi.") is STYLES["natural"]
    assert pauses_for(True, "mot " * 200) is STYLES["story"]
    assert pauses_for(False) is None and pauses_for(None) is None


def test_a_mapping_changes_a_style():
    assert pauses_for({"style": "story", "comma": 300}).comma == 300
    assert pauses_for({"style": "story", "comma": 300}).stop == STYLES["story"].stop


@pytest.mark.parametrize("setting", ["poem", {"coma": 3}, {"comma": -1}, {"pace": 9}, {"comma": "long"}])
def test_a_wrong_setting_is_refused(setting):
    with pytest.raises(ValueError, match="pauses"):
        pauses_for(setting)


# The text.
@pytest.mark.parametrize("text, expected", [
    ("Il part ! Elle reste.", ["Il part !", "Elle reste."]),
    ("Il part.Elle reste.", ["Il part. Elle reste."]),
    ("Il attendit... puis partit.", ["Il attendit… puis partit."]),
    ("« Qui est là ? » demanda le loup. « Moi ! » dit-il.", ["Qui est là ? demanda le loup. Moi ! dit-il."]),
    ("Voir exemple.com et 3.5 km.", ["Voir exemple.com et 3.5 km."]),
    ("...", []),
])
def test_sentences(text, expected):
    assert [passage.text for passage in passages(text)] == expected


@pytest.mark.parametrize("text, expected", [
    ("“Hello” he said.", "Hello he said."), ("“the wall” by the river.", "the wall by the river."),
    ("„Hallo“ sagte er.", "Hallo sagte er."), ("»Hallo« sagte er.", "Hallo sagte er."),
    ("“Come here,” she said.", "Come here, she said."), ("She said “hello” twice.", "She said hello twice."),
    ("Il dit « oui », puis non.", "Il dit oui, puis non."), ("“Où ?” dit-il.", "Où ? dit-il."),
    ("Il dit : « Oui »\nElle rit.", "Il dit : Oui\nElle rit.")])
def test_a_quotation_mark_leaves_the_words_apart(text, expected):
    assert [p.text for p in passages(text)] == [expected]


def test_the_mark_with_the_longest_pause_is_the_one_that_counts():
    """The bracket and the comma of "(there), " are side by side, and the settings say which of the two is heard."""
    speech, text = _speech(1.0, -0.2, 1.0), "(abcde), fghij."
    assert [kind for kind, *_ in heard(speech, RATE, text, Pauses(bracket=0, comma=1000))] == ["comma"]
    assert [kind for kind, *_ in heard(speech, RATE, text, Pauses(bracket=1000, comma=0))] == ["bracket"]


def test_wrapped_prose_is_one_paragraph():
    text = ("Il était une fois une petite fille dont le père et la\nmère étaient morts. Elle était si pauvre qu'elle\n"
            "n'avait ni chambre ni lit.\n\nElle partit.")
    first, second = passages(text)
    assert "\n" not in first.text and first.after == "paragraph" and second == Passage("Elle partit.")


def test_a_page_break_inside_a_sentence_is_no_paragraph():
    assert [p.text for p in passages("Il est nuit noire, personne ne\n\nme verra.")] == ["Il est nuit noire, personne ne me verra."]


def test_a_poem_keeps_its_lines():
    text = "Maître Corbeau, sur un arbre perché,\nTenait en son bec un fromage.\nApprenez que tout flatteur\nVit aux dépens."
    passage, = passages(text)
    assert passage.verse and passage.text.count(VERSE_LINE_END) == 4
    assert f"flatteur{VERSE_LINE_END}\nVit" in passage.text


def test_a_list_is_no_poem():
    assert [p.text for p in passages("Lait\nŒufs\nPain")] == ["Lait\nŒufs\nPain"]


def test_marks():
    assert marks_of("Oui, non ; « si ? » dit-il… Ah ! Bon : 3,5 à 16:30 - fin.") == [
        "comma", "semicolon", "aside", "ellipsis", "exclamation", "colon", "dash", "stop"]
    assert kinds_of([";", ",", "."], "Il attendit… puis, seul, partit.") == ["ellipsis", "comma", "stop"]
    assert kinds_of([";", "."], None) == ["semicolon", "stop"]
    assert end_of("Il dit : « oui. »", ()) == "stop" and end_of("Il dit", (".",)) == ""


@pytest.mark.parametrize("text, kind", [
    ("He left. (Nobody saw him.)", "stop"), ("(Really?)", "question"), ("(« Oui ! »)", "exclamation"),
    ("[He left.]", "stop"), ("Hi (there)", "bracket"), ("Really? (yes)", "bracket"), ("(there,)", "bracket"),
    ("Prices rose, by 50%", ""), ("Yes: 5 €", ""), ("He left. 50%.", "stop"), ("He left.", "stop"),
])
def test_the_mark_that_ends_a_text(text, kind):
    assert end_of(text, ()) == kind


def test_a_bracket_around_a_sentence_keeps_its_paragraph(voice):
    voice.prepare = lambda text, config=None: [Utterance(text=text, symbols=("a",), ids=(3,))]
    assert _silences(voice.synthesize("(Un.)\n\nDeux", _config(FLAT))) == [pytest.approx(900, abs=10)]


@pytest.mark.parametrize("middle", [0.016, 0.05, 0.2])
def test_two_marks_take_two_silences(middle):
    """The sound between the two marks can be shorter than the reach of the search for a silence."""
    audio = _speech(0.5, -0.1, middle, -0.1, 0.5)
    ends = [int(seconds * RATE) for seconds in (0.5, 0.6, 0.6 + middle, 0.7 + middle)]
    out, added = widen(audio, RATE, [("comma", *ends[:2]), ("semicolon", *ends[2:])], Pauses(comma=300, semicolon=500))
    comma, semicolon = _silences([SimpleNamespace(audio_float_array=out)])
    assert (comma, semicolon) == (pytest.approx(225, abs=12), pytest.approx(375, abs=12))
    assert [100 + 1000 * n / RATE for _, n in added] == [pytest.approx(225, abs=6), pytest.approx(375, abs=6)]


@pytest.mark.parametrize("between, second", [
    (np.zeros(RATE // 5, np.float32), 0.7),  # the sound between the two marks cannot be heard
    (0.03 * _tone(RATE // 50), 0.605),  # it is faint, and the second mark has no silence of its own
])
def test_a_silence_with_two_marks_is_widened_once(between, second):
    audio = np.concatenate([_speech(0.5, -0.1), between, _speech(0.5)])
    spans = [("comma", RATE // 2, RATE * 6 // 10), ("semicolon", int(second * RATE), int(second * RATE) + RATE // 100)]
    out, _ = widen(audio, RATE, spans, Pauses(comma=800, semicolon=900))
    assert max(_silences([SimpleNamespace(audio_float_array=out)])) == pytest.approx(0.75 * 800, abs=30)


def test_a_mark_with_no_silence_near_it_is_left_alone():
    audio = _tone(RATE)
    out, added = widen(audio, RATE, [("comma", RATE // 2, RATE // 2 + 800)], Pauses())
    assert out is audio and added == [(0, 0)]


@pytest.mark.parametrize("text", ["Hello!" + " " * 20000 + "lowercase", "a" + "\n" * 20000 + "b", "a" + " " * 20000 + "b",
                                  ")" * 20000, "!" + ")" * 20000 + "x", "!" * 20000 + "a", "a )" * 7000, ". " * 10000 + "x"])
def test_a_long_run_of_one_character_takes_no_time(text):
    start = time.perf_counter()
    for passage in passages(text):
        marks_of(passage.text)
    assert time.perf_counter() - start < 0.3


def test_many_marks_take_no_time():
    start = time.perf_counter()
    assert kinds_of([","] * 4000, "a, b; " * 1500) == ["comma"] * 4000
    assert time.perf_counter() - start < 0.3


def test_a_line_of_fifty_characters_can_be_wrapped_prose():
    assert pause_at_line_breaks("a" * 49 + "\nb") == "a" * 49 + ",\nb"
    assert pause_at_line_breaks("a" * 50 + "\nb") == "a" * 50 + "\nb"
    assert pause_at_line_breaks("a" * 48 + "\u00bb)\nb") == "a" * 48 + "\u00bb)\nb"


def test_a_paragraph_element_needs_no_mark(voice):
    assert _ssml(voice, "<p>un</p><p>Deux</p>")[0] == pytest.approx(900, abs=10)


def test_the_silence_that_was_cut_is_not_counted(voice):
    voice.adapter.tail = RATE // 10
    assert _ssml(voice, "<emphasis>un</emphasis>, deux")[0] == pytest.approx(200, abs=15)


def test_a_cut_longer_than_the_last_sound_keeps_the_sum():
    assert without_end([1050, 50, 0], 70).tolist() == [1030, 0, 0]
    assert without_end([5, 5], 20).tolist() == [0, 0]


def test_the_stop_of_a_story_comes_before_the_plain_words(voice):
    story = '<amazon:domain name="long-form">un.</amazon:domain>'
    chunks = voice.synthesize_ssml(f"<speak>{story} deux {story}</speak>", _config("off"))
    audio = np.concatenate([chunk.audio_float_array for chunk in chunks])
    # "un" is 0.1 s long. The stop comes right after it, and not between "deux" and the next story.
    assert np.abs(audio[RATE * 2 // 10:RATE * 5 // 10]).max() < 0.02


def test_a_duration_is_that_of_the_words(voice):
    chunks = list(voice.synthesize_ssml('un. <prosody duration="300ms">Deux trois</prosody>', _config(FLAT)))
    audio = np.concatenate([chunk.audio_float_array for chunk in chunks])
    first = int(np.argmax(np.abs(audio[RATE // 4:]) > 0.02)) + RATE // 4
    assert (len(audio) - first) / RATE == pytest.approx(0.3, abs=0.06)


@pytest.mark.parametrize("body", ['un.\n\n<emphasis level="none">Deux</emphasis>', '<emphasis level="none">un.</emphasis>\n\nDeux',
                                  '<emphasis level="none">un.</emphasis>\n \n<emphasis level="none">Deux</emphasis>'])
def test_a_blank_line_beside_a_tag_is_a_paragraph(voice, body):
    assert _ssml(voice, body)[0] == pytest.approx(900, abs=10)
    assert _ssml(voice, body, "off")[0] == pytest.approx(50, abs=10)


def test_a_break_beside_a_blank_line_says_its_own_time(voice):
    assert _ssml(voice, 'un.\n\n<break time="300ms"/>\n\n<emphasis level="none">Deux</emphasis>')[0] == pytest.approx(350, abs=10)


@pytest.mark.parametrize("sound", ['<amazon:breath duration="short" volume="x-loud"/>',
                                   '<say-as interpret-as="expletive">mot</say-as>'])
def test_the_stop_of_a_sentence_comes_before_a_sound(voice, sound):
    before, *after = _ssml(voice, f"un. {sound} Deux")
    assert before >= 0.85 * 500 - 10
    assert sum(after) < 100
    # 50 ms of the voice and 100 ms of the break, and a breath starts softly.
    assert 100 <= _ssml(voice, f'un. <break time="100ms"/>{sound} Deux')[0] < 250


def _cut_by_the_engine(voice):
    """*voice* as an engine that cuts a long text into parts and does not say which words are in each."""
    read = type(voice).prepare
    voice.prepare = lambda text, config=None: (
        replace(part, text=None, symbols=None) for part in read(voice, text, config))
    voice.adapter.durations = False
    return voice


@pytest.mark.parametrize("mark, least", [(".", 500), ("?", 600), ("\u2026", 700)])
def test_the_last_part_of_a_cut_passage_keeps_its_mark(voice, mark, least):
    text = f"un. deux{mark}\nTrois."
    assert _silences(_cut_by_the_engine(voice).synthesize(text.replace("\n", "\n\n"), _config(FLAT)))[-1] == pytest.approx(
        900, abs=10)
    assert _ssml(voice, f'un. deux{mark} <emphasis level="none">Trois</emphasis>')[-1] >= 0.85 * least - 10


def test_the_alignments_show_the_mark_of_the_text():
    """A voice that is given ".!" for "!" still says "!" in its alignments, and no sample is lost."""
    voice = _make()
    voice.config = VoiceConfig.from_dict({**CONFIG, "final_marks": {"!": ".!"}})
    encoder = SymbolEncoder(None, voice.config.tokenizer, voice.config.final_marks)
    voice.prepare = lambda text, config=None: iter([replace(encoder.encode_symbols(["a", ",", "a", "!"], None), text=text)])
    for pauses in ("off", FLAT):
        chunk, = voice.synthesize("un, deux!", _config(pauses), include_alignments=True)
        assert len(chunk.phoneme_ids) > len(chunk.phonemes)
        assert [alignment.phoneme for alignment in chunk.phoneme_alignments] == chunk.phonemes
        assert sum(alignment.num_samples for alignment in chunk.phoneme_alignments) == len(chunk.audio_float_array)


def test_a_word_blank_after_the_mark_hides_no_mark():
    """A tokenizer that ends the text with a word blank keeps it, after the one mark of the text."""
    voice = _make()
    voice.config = VoiceConfig.from_dict({
        **CONFIG, "final_marks": {"!": ".!"}, "add_blank_word": True, "blank_at_end": True, "blank_word": "#",
        "num_symbols": len(IDS) + 1, "phoneme_id_map": {**IDS, "#": [len(IDS)]}})
    encoder = SymbolEncoder(None, voice.config.tokenizer, voice.config.final_marks)
    voice.prepare = lambda text, config=None: iter([replace(encoder.encode_symbols(["a", ",", "a", "!"], None), text=text)])
    chunk, = voice.synthesize("un, deux!", _config("off"), include_alignments=True)
    assert [alignment.phoneme for alignment in chunk.phoneme_alignments] == ["a", ",", "a", "!", "#"]
    assert sum(alignment.num_samples for alignment in chunk.phoneme_alignments) == len(chunk.audio_float_array)


def test_a_mark_with_several_ids_is_one_mark():
    """A vocabulary can spell a mark with more than one id: all of them are the one mark of the text."""
    voice = _make()
    more = len(IDS)
    voice.config = VoiceConfig.from_dict({
        **CONFIG, "final_marks": {"!": ".!"}, "num_symbols": more + 2,
        "phoneme_id_map": {**IDS, ".": [more, more + 1]}})
    encoder = SymbolEncoder(None, voice.config.tokenizer, voice.config.final_marks)
    voice.prepare = lambda text, config=None: iter([replace(encoder.encode_symbols(["a", ",", "a", "!"], None), text=text)])
    chunk, = voice.synthesize("un, deux!", _config("off"), include_alignments=True)
    assert set(voice.config.tokenizer.tokenize(["."])) >= {more, more + 1}
    assert [alignment.phoneme for alignment in chunk.phoneme_alignments] == ["a", ",", "a", "!"]
    assert sum(alignment.num_samples for alignment in chunk.phoneme_alignments) == len(chunk.audio_float_array)


def test_a_sentence_is_rendered_before_the_next_is_prepared(voice):
    """The first sound does not wait for the text of the second sentence."""
    done, read, render = [], voice.prepare, voice._render

    def prepare(text, config=None):
        for utterance in read(text, config):
            done.append("prepare")
            yield utterance

    voice.prepare = prepare
    voice._render = lambda *args: done.append("render") or render(*args)
    list(voice.synthesize("un. Deux.", _config(FLAT)))
    assert done == ["prepare", "render"] * 2


def test_a_silence_far_too_long_is_cut_and_a_longer_one_is_not():
    """The voice's own comma varies: 0.6 s goes down to one and a half times the pause, and 0.25 s stays."""
    def read(silence):
        audio = np.concatenate([_tone(RATE), np.zeros(silence, np.float32), _tone(RATE)])
        out, ((_, added),) = widen(audio, RATE, [("comma", RATE, RATE + silence)], Pauses(comma=200))
        assert len(out) == len(audio) + added
        assert out[:RATE - 200].tolist() == audio[:RATE - 200].tolist() and out[200 - RATE:].tolist() == audio[200 - RATE:].tolist()
        return added

    assert read(RATE * 6 // 10) == pytest.approx(-(RATE * 6 // 10 - 1.5 * 0.2 * RATE * 0.82), abs=RATE // 50)
    assert read(RATE // 4) == 0


def test_a_cut_leaves_the_sounds_beside_it_whole():
    """A pause of 1 ms leaves less silence than two fades need: the fades stay in what is left."""
    audio = np.concatenate([_tone(RATE), np.zeros(RATE * 6 // 10, np.float32), _tone(RATE)])
    out, ((at, size),) = widen(audio, RATE, [("comma", RATE, RATE * 16 // 10)], Pauses(comma=1))
    assert size < 0 and RATE <= at and at - size <= RATE * 16 // 10
    assert out[:RATE].tolist() == audio[:RATE].tolist() and out[-RATE:].tolist() == audio[-RATE:].tolist()


def test_a_cut_comes_off_the_sounds_that_held_it():
    counts = np.array([1536, 256, 256, 256, 256, 9472, 1536])  # a, blank, comma, blank, space, blank, a
    changed = changed_counts(counts, 1.0, [(3000, -7000)], [2])
    assert changed.tolist() == [1536, 256, 256, 256, 256, 9472 - 7000, 1536]
    assert changed_counts(counts, 2.0, [(6000, -14000)], [2]).tolist() == changed.tolist()
    assert changed_counts(counts, 1.0, [(1700, 800)], [2]).tolist() == [1536, 256, 1056, 256, 256, 9472, 1536]


def test_two_marks_in_one_silence_cut_it_once():
    audio = np.concatenate([_tone(RATE), np.zeros(RATE, np.float32), _tone(RATE)])
    out, ((_, first), (_, second)) = widen(audio, RATE, [("comma", RATE, RATE * 3 // 2), ("comma", RATE * 3 // 2, RATE * 2)], Pauses())
    assert first < 0 and second == 0 and len(out) == len(audio) + first


class _Tripled:
    """A super-resolution engine that gives three samples for each one."""

    @staticmethod
    def upscale(audio, rate):
        return np.repeat(audio, 3), rate * 3


@pytest.mark.parametrize("pauses", ["off", FLAT])
def test_the_durations_are_samples_of_the_upscaled_audio(voice, pauses):
    voice._post.super_resolution = lambda config: _Tripled()
    voice.adapter.tail = GAP
    chunks = list(voice.synthesize_ssml("<speak>un, <emphasis level='none'>deux</emphasis> trois. Quatre</speak>",
                                        _config(pauses), include_alignments=True))
    assert {chunk.sample_rate for chunk in chunks} == {3 * RATE}
    for chunk in (chunk for chunk in chunks if chunk.phoneme_ids):
        counts = np.asarray(chunk.phoneme_id_samples)
        assert counts.sum() == pytest.approx(len(chunk.audio_float_array), abs=3)
        assert sum(alignment.num_samples for alignment in chunk.phoneme_alignments) == counts.sum()
        sounds = [count for count, i in zip(counts, chunk.phoneme_ids) if i == 3]
        assert min(sounds) >= 3 * SOUND - 3


def test_no_style_adds_a_sound():
    assert [name for name, style in STYLES.items() if style.breath] == []


def test_one_silence_between_two_marks_grows_once():
    """A soft sound between two marks can leave them in one silence."""
    audio = np.concatenate([_tone(RATE), np.zeros(RATE // 10, np.float32), _tone(RATE)])
    one = [("comma", RATE, RATE + RATE // 10)]
    two = [("comma", RATE, RATE + RATE // 20), ("comma", RATE + RATE // 20, RATE + RATE // 10)]
    assert len(widen(audio, RATE, two, Pauses(comma=400))[0]) == len(widen(audio, RATE, one, Pauses(comma=400))[0])


# -- a voice that gives no durations ------------------------------------------------------------------------------------


@pytest.mark.parametrize("duration", ("400ms", "1500ms"))
def test_the_stop_after_a_fitted_sentence_is_the_one_asked_for(voice, duration):
    """The fitting stretches the silence at the end of the sentence, and it still counts in the stop."""
    plain = _silences(list(voice.synthesize_ssml("Un deux trois. <emphasis>Quatre</emphasis> cinq", _config(FLAT))))
    fitted = _silences(list(voice.synthesize_ssml(
        f'<prosody duration="{duration}">Un deux trois.</prosody> <emphasis>Quatre</emphasis> cinq', _config(FLAT))))
    assert max(fitted) == pytest.approx(max(plain), abs=25)


def _speech(*parts):
    """A tone for each number of seconds above zero, and a silence for each one below."""
    return np.concatenate([_tone(int(part * RATE)) if part > 0 else np.zeros(int(-part * RATE), np.float32) for part in parts])


def test_a_mark_takes_the_silence_near_it():
    # "abcde, fghij; klmno." at five letters a second, with the closed lips of a "p" in the second part
    audio = _speech(1.0, -0.12, 0.5, -0.05, 0.5, -0.2, 1.0, -0.3)
    spans = heard(audio, RATE, "abcde, fghij; klmno.")
    assert [(kind, round(start / RATE, 2), round((end - start) / RATE, 2)) for kind, start, end in spans] == [
        ("comma", 1.0, 0.12), ("semicolon", 2.17, 0.2)]


def test_a_mark_with_no_silence_near_it_is_left_out():
    assert heard(_speech(4.0), RATE, "abcde, fghij.") == []
    assert heard(_speech(0.4, -0.3, 5.0), RATE, "abcdefghijklmnopqrstuvwxyz, abc.") == []
    assert heard(np.zeros(RATE, np.float32), RATE, "a, b.") == heard(np.zeros(0, np.float32), RATE, "a, b.") == []


def test_marks_side_by_side_are_one():
    spans = heard(_speech(1.0, -0.2, 1.0), RATE, "« abcde ! », fghij.")
    assert [kind for kind, _, _ in spans] == ["exclamation"]


def test_a_voice_with_no_durations_stops_at_its_marks():
    voice = _make(durations=False)
    text = "a a a a, a a a a; a a a a."
    plain = _silences(voice.synthesize(text, _config(None)))
    assert plain == [50, 50]
    assert _silences(voice.synthesize(text, _config(FLAT))) == plain  # 0.05 s can be a consonant
    voice.adapter.synthesize = lambda request, session: AdapterSynthesisResult(
        audio=_speech(1.0, -0.1, 1.0, -0.1, 1.0), extras={"counts": None})
    comma, semicolon = _silences(voice.synthesize(text, _config({**FLAT, "comma": 300, "semicolon": 500})))
    assert 220 <= comma <= 345 and 370 <= semicolon <= 575


def test_a_long_text_with_many_marks_takes_no_time():
    start = time.perf_counter()
    heard(_speech(*[0.1, -0.1] * 2000), RATE, "ab, " * 5000)
    heard(_speech(*[0.1, -0.1] * 200), RATE, "ab, " * 400)
    assert time.perf_counter() - start < 3
