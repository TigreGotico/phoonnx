"""``AudioPost.expression``: who whispers, shouts, sobs or laughs in a tale, and the sounds of a voice."""
import time
import wave
from dataclasses import replace

import numpy as np
import pytest

from phoonnx import audio_fx
from phoonnx.config import SpeakerReference
from phoonnx.expression import MANNERS, dramatized, is_joke
from phoonnx.sounds import Sounds
from phoonnx.ssml import Piece, parse_ssml
from phoonnx.ssml.pieces import Mark
from phoonnx.ssml.reader import within_budget
from phoonnx.ssml.render import text_lang
from tests.test_pauses import RATE, _config, _make

LENGTHS = {"laugh": 1500, "giggle": 900, "sob": 1500, "cry": 1800, "scream": 1200, "sigh": 900, "gasp": 500}


def acted(text, lang="fr", length_of=LENGTHS.get):
    """``(words, manner)`` of each part, and the sounds as ``(name, None)``."""
    names = {(m.effects, m.pitch, m.rate, m.volume): name for name, m in MANNERS.items()}
    out = []
    for piece in dramatized([Piece(text, lang)], lang, length_of):
        if piece.sound:
            out.append((piece.sound.kind, None))
        else:
            out.append((piece.text.strip(), names.get((piece.effects, piece.pitch, piece.rate, piece.volume), "")))
    return out


def manners(text, lang="fr"):
    """The manner of each part that has one."""
    return [manner for _, manner in acted(text, lang, lambda _name: None) if manner]


def sounds(text, lang="fr"):
    return [name for name, manner in acted(text, lang) if manner is None]


@pytest.mark.parametrize("text, manner", [
    ("« Approche », murmura le loup.", "whispered"),
    ("« Approche, mon enfant », dit-elle à voix basse.", "whispered"),
    ("Il lui dit à l’oreille : « Suis-moi. »", "whispered"),
    ("« Au secours ! » cria-t-il.", "shouted"),
    ("Le géant hurla : « Qui ose me réveiller ? »", "shouted"),
    ("Le loup lui cria en adoucissant un peu sa voix : « Tire la chevillette. »", "soft"),
    ("« Entre », dit le loup d’une grosse voix.", "deep"),
    ("« C’est moi », répondit la souris d’une petite voix.", "small"),
    ("« J’ai peur », dit Zoé d’une voix tremblante.", "trembling"),
    ("« Maman », dit-elle en sanglotant.", "sobbing"),
    ("« Bien joué », dit-il en riant.", "laughing"),
    ("« Hélas », soupira la reine.", "sighing"),
    ("« Que vous êtes joli ! » s’écria le renard.", "excited"),
])
def test_a_french_quotation_has_the_manner_of_its_verb(text, manner):
    assert manners(text) == [manner]


@pytest.mark.parametrize("text, manner", [
    ("“Come here,” she whispered.", "whispered"),
    ("He said under his breath, “Not now.”", "whispered"),
    ('"Run!" Peter shouted.', "shouted"),
    ("‘Who’s been sitting in my chair?’ said the bear in a great deep voice.", "deep"),
    ("“I am lost,” sobbed the girl.", "sobbing"),
    ("“You again,” he chuckled.", "laughing"),
    ("“If only,” said the queen with a deep sigh.", "sighing"),
])
def test_an_english_quotation_has_the_manner_of_its_verb(text, manner):
    assert manners(text, "en-US") == [manner]


@pytest.mark.parametrize("text, lang", [
    ("Il est neuf heures vingt.", "fr"),
    ("Le ministre a crié : « Non ! »", "fr"),                 # the news
    ("« Reste », dit-il sans crier.", "fr"),
    ("« Reste », dit-elle. Le vent hurla.", "fr"),            # the next sentence
    ("« Reste », dit le roi, et tout le monde cria.", "fr"),  # somebody else
    ("« Que faire ? » lorsqu’il grogna de nouveau.", "fr"),
    ("“Stay,” said the king, and everybody laughed.", "en"),
    ("“Stay,” he said, and she did not whisper.", "en"),
    ("Alice could hear whispers, such as, “Not at all!”", "en"),
    ("« Bleib », flüsterte er.", "de"),                       # a language that is not read
])
def test_other_words_change_nothing(text, lang):
    whole = [Piece(text, lang)]
    assert dramatized(whole, lang, LENGTHS.get) == whole


def test_the_narrator_inside_a_quotation_keeps_the_normal_voice():
    assert acted("« Viens, murmura-t-elle, approche-toi. » Il vint.") == [
        ("« Viens,", "whispered"), ("murmura-t-elle", ""), (", approche-toi. »", "whispered"), ("Il vint.", "")]


def test_a_line_of_dialogue_with_a_dash_is_a_quotation():
    assert acted("— Chut, chuchota Zoé Bérubé, il dort.\n— Qui ça ? demanda le roi.") == [
        ("— Chut,", "whispered"), ("chuchota Zoé Bérubé", ""), (", il dort.", "whispered"), ("— Qui ça ? demanda le roi.", "")]


def test_the_speaker_goes_on_in_the_same_manner_and_the_answer_does_not():
    text = "« Écoute », murmura-t-elle. « Quelqu’un vient. » « Où ? » demanda-t-il."
    assert [words for words, manner in acted(text) if manner] == ["« Écoute »", "« Quelqu’un vient. »"]


@pytest.mark.parametrize("text, lang, heard", [
    ("Tous les enfants éclatèrent de rire.", "fr", ["laugh"]),
    ("Elle fondit en larmes.", "fr", ["sob"]),
    ("Il n’éclata pas de rire.", "fr", []),
    ("Elle poussa un cri de joie.", "fr", []),
    ("Elle poussa un petit cri.", "fr", ["gasp"]),
    ("La sorcière poussa un terrible hurlement.", "fr", ["scream"]),
    ("She burst into tears.", "en", ["sob"]),
    ("Alice gave a little scream of laughter.", "en", []),
    ("He did not begin to laugh.", "en", []),
])
def test_the_narrator_names_a_sound(text, lang, heard):
    assert sounds(text, lang) == heard
    if heard:
        assert acted(text, lang)[0] == (text, "")  # after the sentence


@pytest.mark.parametrize("text, lang, name, rest", [
    ("Ha ha ha ! Tu m’as eu.", "fr", "laugh", "Tu m’as eu."),
    ("Hahaha, c’est drôle.", "fr", "laugh", "c’est drôle."),
    ("Snif, snif… Je suis triste.", "fr", "sob", "Je suis triste."),
    ("Ouin ! Ouin ! Je veux maman.", "fr", "cry", "Je veux maman."),
    ("Aaaah ! Un fantôme !", "fr", "scream", "Un fantôme !"),
    ("Boo hoo, I lost it.", "en", "cry", "I lost it."),
])
def test_a_laugh_written_with_letters_is_heard_as_one(text, lang, name, rest):
    assert acted(text, lang) == [(name, None), (rest, "")]
    # A voice without the sound reads the letters.
    assert acted(text, lang, lambda _name: None) == [(text, "")]


@pytest.mark.parametrize("text", ["Ah ! vous voilà.", "Ah, ah bon.", "Il a mal.", "Hé ! hé ! mon ami."])
def test_a_short_interjection_is_words(text):
    assert sounds(text) == []


def test_the_same_sound_does_not_come_at_each_sentence():
    assert sounds("Il éclata de rire. Elle éclata de rire. Ils éclatèrent de rire.") == ["laugh"]


@pytest.mark.parametrize("text, lang, joke", [
    ("Quel est le comble pour un électricien ? De ne pas être au courant.", "fr", True),
    ("Pourquoi les plongeurs plongent-ils en arrière ? Parce que sinon ils tombent dans le bateau.", "fr", True),
    ("Why did the scarecrow win an award? Because he was outstanding in his field.", "en", True),
    ("Why is the sky blue?", "en", False),
    ("Pourquoi pas ?", "fr", False),
    ("Il fait beau.", "fr", False),
    ("What do you call a bear? " + "word " * 100, "en", False),
])
def test_a_joke_waits_before_its_answer_and_ends_on_a_laugh(text, lang, joke):
    assert is_joke(text, lang) is joke
    pieces = dramatized([Piece(text, lang)], lang, LENGTHS.get)
    assert [p.reading for p in pieces if p.text] == ["joke" if joke else ""]
    assert [p.sound.kind for p in pieces if p.sound] == (["giggle"] if joke else [])


def test_the_markup_of_the_author_comes_first():
    pieces = parse_ssml('<speak><prosody pitch="high">« Viens », murmura-t-il.</prosody> « Viens », murmura-t-il.</speak>', "fr")
    high, *rest = dramatized(pieces, "fr", LENGTHS.get)
    assert (high.text, high.effects) == (pieces[0].text, ())
    assert rest[0].effects == ("whisper",)


def test_a_reader_with_a_pace_of_its_own_still_acts():
    pieces = parse_ssml('<speak><prosody rate="88%" volume="-6dB">« Au feu ! » cria-t-il.</prosody></speak>', "fr")
    quote, narrator = dramatized(pieces, "fr", LENGTHS.get)
    shouted = MANNERS["shouted"]
    assert quote.effects == shouted.effects
    assert quote.rate == pytest.approx(0.88 * shouted.rate)
    assert quote.volume == pytest.approx(pieces[0].volume * shouted.volume)
    assert (narrator.rate, narrator.effects) == (0.88, ())


@pytest.mark.parametrize("between", ['<break time="300ms"/>', "</s><s>", "</p><p>"])
def test_a_pause_between_a_quotation_and_its_verb_hides_nothing(between):
    ssml = f"<speak><p><s>« Viens ! »{between}murmura le loup. « Au feu ! » cria-t-il.</s></p></speak>"
    pieces = dramatized(parse_ssml(ssml, "fr"), "fr", lambda _name: None)
    said = [(p.text.replace(" ", ""), p.effects) for p in pieces if p.effects]
    assert said == [("«Viens!»", ("whisper",)), ("«Aufeu!»", ("shout",))]


def test_a_joke_with_a_beat_before_its_end_laughs_once_and_last():
    ssml = "<speak>Quel est le comble pour un électricien ?<break time=\"800ms\"/>De ne pas être au courant.</speak>"
    pieces = dramatized(parse_ssml(ssml, "fr"), "fr", LENGTHS.get)
    assert [p.reading for p in pieces] == ["joke"] * 3
    assert [p.sound and p.sound.kind for p in pieces] == [None, None, "giggle"]


@pytest.mark.parametrize("ssml", [
    "<speak>Elle éclata de rire. <break time='1s'/>Puis elle partit.</speak>",
    "<speak><s>Elle éclata de rire.</s><s>Puis elle partit.</s></speak>",
])
def test_a_sound_at_the_edge_of_a_part_is_heard_once(ssml):
    pieces = dramatized(parse_ssml(ssml, "fr"), "fr", LENGTHS.get)
    assert [p.sound.kind if p.sound else p.text.strip() for p in pieces] == ["Elle éclata de rire.", "laugh", "Puis elle partit."]


def test_many_parts_take_no_time():
    pieces = [Piece("« Viens », murmura-t-il.", "fr")] * 10000
    start = time.perf_counter()
    assert len(dramatized(pieces, "fr", LENGTHS.get)) == 20000
    assert time.perf_counter() - start < 6


def test_no_word_is_lost_and_the_pause_stays_first():
    text = "« Viens », murmura-t-il. Elle éclata de rire. « Non ! » cria-t-elle, et elle partit."
    pieces = dramatized([Piece(text, "fr", pause_ms=700, marks=(Mark("m", 0),))], "fr", LENGTHS.get)
    assert "".join(p.text for p in pieces).replace(" ", "") == text.replace(" ", "")
    assert [(p.pause_ms, p.marks) for p in pieces if p.pause_ms or p.marks] == [(700, (Mark("m", 0),))]


def test_a_wide_space_hides_no_denial():
    pieces = dramatized([Piece("She had not " + " " * 60 + "laughed out loud.", "en")], "en", LENGTHS.get)
    assert not any(piece.sound for piece in pieces)
    assert any(piece.sound for piece in dramatized([Piece("She laughed out loud.", "en")], "en", LENGTHS.get))


def test_a_wide_space_hides_no_words_of_the_narrator():
    for wide in (" ", " " * 61, "\n" + " " * 200):
        quote = f"« Viens,{wide}murmura-t-elle,{wide}approche-toi. »"
        said = [(p.text.strip(" «»,\n"), p.effects) for p in dramatized([Piece(quote, "fr")], "fr", LENGTHS.get) if p.text.strip(" «»,\n")]
        assert said == [("Viens", ("whisper",)), ("murmura-t-elle", ()), ("approche-toi.", ("whisper",))]


@pytest.mark.parametrize("between, kept", [('<mark name="m"/>', ("m", 0)), ('<mark name="m"/><break time="300ms"/>', ("m", 300))])
def test_a_laugh_cut_by_a_mark_is_made_once(between, kept):
    pieces = dramatized(parse_ssml(f"<speak>ha{between}ha!</speak>", "en"), "en", LENGTHS.get)
    assert [p.sound.kind for p in pieces if p.sound] == ["laugh"]
    assert "ha" not in "".join(p.text for p in pieces)
    assert ("".join(mark.name for p in pieces for mark in p.marks), sum(p.pause_ms for p in pieces)) == kept
    after = dramatized(parse_ssml(f"<speak>ha{between}ha! Come in.</speak>", "en"), "en", LENGTHS.get)
    assert [bool(p.sound) for p in after] == [True, False] and after[1].text.strip() == "Come in." and [mark.name for mark in after[1].marks] == ["m"]


def test_a_pause_inside_a_laugh_is_kept():
    """The words around the pause became the laugh. The pause goes to the next words, before their mark."""
    asked = parse_ssml('<speak>ha<break time="300ms"/>ha!<mark name="m"/>Come in.</speak>', "en")
    pieces = within_budget(dramatized(asked, "en", LENGTHS.get))
    assert [p.sound.kind for p in pieces if p.sound] == ["laugh"]
    assert sum(p.pause_ms for p in pieces) == 300
    assert pieces[-1].marks == (Mark("m", 300),)


@pytest.mark.parametrize("text", ["« " * 20000, "« a » cria " * 5000, "ha " * 20000, "— a, dit-il " * 5000, "," * 50000,
                                  "« a, dit-il " * 5000, "“a” " * 10000,
                                  "not laughed out loud " * 5000, "« " + "a, dit le roi " * 5000 + "»", "ha ha ! x " * 10000,
                                  "ha ha ! x Aaaa ! x " * 10000, "not " + " " * 100000 + "laughed out loud. " * 2000,
                                  "« ha ha ! x » cria-t-il. " * 3000,
                                  "« a,  dit-il,  " * 5000, "« " + "a,   dit le roi " * 90 + "»"])
def test_hostile_text_takes_no_time(text):
    start = time.perf_counter()
    for lang in ("fr", "en"):
        dramatized([Piece(text, lang)], lang, LENGTHS.get)
    assert time.perf_counter() - start < 4


# -- the voice ----------------------------------------------------------------------------------------------------------


def _write(path, samples, rate=RATE, channels=1, width=2):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels), wav.setsampwidth(width), wav.setframerate(rate)
        wav.writeframes((np.asarray(samples) * 32767).astype("<i2").tobytes()[:len(samples) * width * channels])


@pytest.fixture
def folder(tmp_path):
    for name, level in (("laugh-1", 0.1), ("laugh-2", 0.2), ("giggle", 0.3)):
        _write(tmp_path / f"{name}.wav", level * np.sin(np.arange(RATE // 2) * 0.3))
    (tmp_path / "NOTES.md").write_text("not a sound")
    return tmp_path


@pytest.fixture
def voice(folder):
    voice = _make()
    voice.config = replace(voice.config, sounds=str(folder))
    return voice


def test_the_takes_of_a_sound_follow_each_other(folder):
    bank = Sounds(folder)
    assert bank.names() == ["giggle", "laugh"]
    assert (bank.length_ms("laugh"), bank.length_ms("sob")) == (500, None)
    peaks = [round(float(np.abs(bank.take("laugh", RATE)).max()), 1) for _ in range(3)]
    assert peaks == [0.1, 0.2, 0.1]
    assert len(bank.take("laugh", 2 * RATE)) == pytest.approx(RATE, abs=2)


@pytest.mark.parametrize("make, message", [
    (lambda d: _write(d / "sob.wav", np.zeros(11 * RATE)), "up to 10 s"),
    (lambda d: _write(d / "sob.wav", np.zeros(RATE), width=1), "8-bit"),
    (lambda d: (d / "sob.wav").write_text("no"), "not a WAV"),
])
def test_a_wrong_file_is_refused(tmp_path, make, message):
    make(tmp_path)
    with pytest.raises(ValueError, match=message):
        Sounds(tmp_path)
    with pytest.raises(ValueError, match="no folder"):
        Sounds(tmp_path / "none")


def test_the_audio_element_plays_a_sound_or_reads_its_text(voice):
    seconds = lambda text: sum(len(c.audio_float_array) for c in voice.synthesize_ssml(text)) / RATE
    assert seconds('<speak>a <audio src="sound:laugh">ha</audio></speak>') == pytest.approx(0.6, abs=0.01)
    assert seconds('<speak>a <audio src="sound:sob">ha</audio></speak>') == pytest.approx(0.2, abs=0.01)
    assert seconds('<speak>a <audio src="https://example.com/a.wav">ha</audio></speak>') == pytest.approx(0.2, abs=0.01)


def test_plain_text_and_the_stream_are_acted(voice):
    voice.config = replace(voice.config, lang_code="fr-FR")
    text = "Il éclata de rire."
    config = replace(_config("natural"), audio=replace(_config("natural").audio, expression=True))
    whole = np.concatenate([c.audio_float_array for c in voice.synthesize(text, config)])
    plain = np.concatenate([c.audio_float_array for c in voice.synthesize(text, _config("natural"))])
    assert len(whole) >= len(plain) + RATE // 2
    assert sum(len(c.audio_float_array) for c in voice.stream(text, config)) == len(whole)


def test_a_text_with_nothing_to_act_gives_the_same_samples(voice):
    config = _config("natural")
    acting = replace(config, audio=replace(config.audio, expression=True))
    a, b = ([c.audio_float_array for c in voice.synthesize("One two. Three!", c)] for c in (config, acting))
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_a_cloned_voice_plays_no_sound_of_another(voice):
    config = _config(None)
    assert voice._sound_length(config)("laugh") == 500
    assert voice._sound_length(replace(config, reference=SpeakerReference(audio="x.wav")))("laugh") is None


def _speechlike(seconds=1.0):
    time_ = np.arange(int(RATE * seconds)) / RATE
    return (0.3 * sum(np.sin(2 * np.pi * 150 * k * time_) / k for k in range(1, 20))).astype(np.float32) * 0.6


def test_a_shout_is_louder_and_brighter_and_stays_in_range():
    speech = _speechlike()
    loud = audio_fx.shout(speech, RATE)
    share = lambda x: np.sum(np.abs(np.fft.rfft(x))[1000:4000] ** 2) / np.sum(np.abs(np.fft.rfft(x)) ** 2)
    assert np.sqrt(np.mean(loud ** 2)) > 1.3 * np.sqrt(np.mean(speech ** 2))
    assert share(loud) > 1.5 * share(speech)
    assert np.abs(audio_fx.shout(np.ones(4000, np.float32), RATE)).max() <= 0.97
    assert len(loud) == len(speech)


def test_the_loudest_shout_is_not_distorted():
    time_ = np.arange(RATE) / RATE
    tone = (np.sin(2 * np.pi * 200 * time_) * np.where((time_ > 0.4) & (time_ < 0.6), 1.0, 0.4)).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(audio_fx.shout(tone, RATE) * np.hanning(RATE)))
    assert spectrum[600] < 0.001 * spectrum[200]  # flattened peaks are a third harmonic, at 0.1


def test_a_trembling_voice_keeps_its_length_and_wavers():
    speech = _speechlike()
    moved = audio_fx.tremble(speech, RATE)
    assert len(moved) == len(speech) and np.isfinite(moved).all()
    level = [np.sqrt(np.mean(moved[i:i + 800] ** 2)) for i in range(1600, len(moved) - 1600, 400)]
    assert max(level) > 1.1 * min(level)


def test_the_sounds_of_a_tale_stay_in_the_budget_of_a_document(voice, tmp_path):
    for take in (1, 2):  # each take is long, or the short one keeps the sounds in the budget by itself
        _write(tmp_path / f"laugh-{take}.wav", np.full(10 * RATE, 0.1))
    acting = _config(None, expression=True)
    for speak in (voice.synthesize, voice.synthesize_ssml):
        text = "ha ha ! x " * 14
        audio = np.concatenate([c.audio_float_array for c in speak(text, acting)])
        assert len(audio) / RATE < 122


def test_a_mark_left_alone_after_a_quotation_is_not_said(voice):
    asked = []
    prepare = voice.prepare
    voice.prepare = lambda text, config=None: asked.append(text) or prepare(text, config)
    list(voice.synthesize('He whispered: "Come here".', _config(None, expression=True)))
    assert [text for text in asked if not any(letter.isalnum() for letter in text)] == []


def test_the_language_with_the_id_zero_is_kept(voice):
    voice.config = replace(voice.config, lang_code="fr-FR", lang_id_map={"en-US": 0, "fr-FR": 1})
    assert voice.takes_language(0)
    assert text_lang(voice, replace(_config(None), language=0)) == "en-US"
    assert text_lang(voice, replace(_config(None), language=None)) == "fr-FR"


@pytest.mark.parametrize("ssml, lang, name, level", [
    ('<prosody volume="-6dB">« Ha ha ha ! » dit-il.</prosody>', "fr", "laugh", 1.0),
    ('<prosody volume="-6dB">What do you call a deer with no eyes? No idea!</prosody>', "en", "giggle", 0.8)])
def test_a_sound_is_as_loud_as_the_words_around_it(ssml, lang, name, level):
    pieces = dramatized(parse_ssml(f"<speak>{ssml}</speak>", lang), lang, LENGTHS.get)
    (kind, volume), = [(piece.sound.kind, piece.sound.volume) for piece in pieces if piece.sound]
    assert (kind, volume) == (name, pytest.approx(level * 10 ** (-6 / 20), rel=0.01))


def test_a_language_that_the_voice_does_not_speak_is_refused():
    voice = _make()
    voice.config = replace(voice.config, lang_code="fr-FR", lang_id_map={"en-US": 0, "fr-FR": 1})
    config = replace(_config(None, expression=True), language="ja-JP")
    with pytest.raises(ValueError, match="ja-JP"):
        list(voice.synthesize("« Chut », murmura-t-elle.", config))


def test_a_long_run_of_marks_is_read_fast():
    start = time.perf_counter()
    dramatized([Piece("Il cria " + "!" * 60_000 + "x", "fr")], "fr", LENGTHS.get)
    assert time.perf_counter() - start < 2


def test_a_pitch_that_the_author_sets_is_kept_also_when_it_is_the_voice_s_own():
    for pitch in ("0st", "+1st"):
        ssml = f'<speak><prosody pitch="{pitch}">"Stop!" she shouted.</prosody></speak>'
        assert all(not piece.effects for piece in dramatized(parse_ssml(ssml, "en"), "en", LENGTHS.get)), pitch
    assert any(p.effects for p in dramatized(parse_ssml('<speak>"Stop!" she shouted.</speak>', "en"), "en", LENGTHS.get))


def test_a_laugh_that_ends_after_its_quotation_is_not_read_again():
    pieces = dramatized([Piece("He shouted:\n\u2014 Ha ha!\nHa ha! Run.", "en")], "en", LENGTHS.get)
    assert [p.sound.kind for p in pieces if p.sound] == ["laugh"]
    assert "ha" not in " ".join(p.text for p in pieces).lower().split("run")[0].replace("shouted", "")


def test_a_sound_in_a_quiet_passage_is_quiet():
    for volume, gain in (("silent", 0.0), ("-6dB", 10 ** (-6 / 20))):
        ssml = f'<speak><prosody volume="{volume}"><audio src="sound:laugh">ha</audio></prosody></speak>'
        heard, = [p.sound.volume for p in parse_ssml(ssml, "en", length_of=LENGTHS.get) if p.sound]
        assert heard == pytest.approx(gain, abs=0.01)


def test_a_comma_alone_after_an_acted_quotation_keeps_its_pause():
    from tests.test_pauses import FLAT, _silences
    config = _config({**FLAT, "comma": 400}, expression=True)
    read = lambda gap: _silences(_make().synthesize_ssml(f'<speak>He whispered: "Come",<mark name="x"/>{gap}then left.</speak>', config))
    assert read("") == pytest.approx(read(" "), abs=15)
