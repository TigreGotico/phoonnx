"""A voice with ``phonemizer_identity_by_lang`` reads each language through the phonemizer of its entry."""
import logging
import re
from dataclasses import asdict
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pytest
from scriptconv import frontend as scriptconv_frontend
from scriptconv.phonemizers import get_phonemizer
from scriptconv.phonemizers.base import BasePhonemizer

from phoonnx.config import Alphabet, PhonemeType, SynthesisConfig, VoiceConfig
from phoonnx.engines import get_adapter
from phoonnx.voice import TTSVoice

LANG_ID_MAP = {"und": 0, "pt-PT": 1, "pt-BR": 2, "gl": 3, "es-ES": 4, "es-CO": 5, "ca": 6, "an": 7,
               "ast": 8, "mwl": 9, "eu": 10, "ca-x-balear": 11, "ca-x-occident": 12, "ca-x-valencia": 13}


def _entry(backend, lang):
    return {"backend": backend, "distribution": backend, "version": "1.0", "lang": lang,
            "revision": "r1", "frontend": None}


BY_LANG = {
    "pt-PT": _entry("tugaphone", "pt-PT"), "pt-BR": _entry("tugaphone", "pt-BR"),
    "mwl": _entry("orthography2ipa", "mwl"), "gl": _entry("orthography2ipa", "gl-ES"),
    "es-ES": _entry("orthography2ipa", "es-ES"), "es-CO": _entry("orthography2ipa", "es-419"),
    "ca": _entry("orthography2ipa", "ca"), "ca-x-balear": _entry("orthography2ipa", "ca-x-balear"),
    "ca-x-occident": _entry("orthography2ipa", "ca-x-occident"),
    "ca-x-valencia": _entry("orthography2ipa", "ca-x-valencia"),
    "an": _entry("orthography2ipa", "an"), "ast": _entry("orthography2ipa", "ast"),
    "eu": _entry("orthography2ipa", "eu"),
}

# Every IPA symbol the test texts can give, except U+0361, which the model lacks.
SYMBOLS = sorted(set("abcdefghijklmnopqrstuvwxyzɐɛɔəɾʃʒʎɲŋθβðɣʝçxʁɨũãõẽĩɫʧʤ ˈˌː.,") - {"͡"})


class _Echo(BasePhonemizer):
    """Reads each letter of a text as one symbol."""

    def phonemize_string(self, text, lang):
        return text


class _Session:
    def __init__(self):
        self.feeds = []

    def get_inputs(self):
        return [SimpleNamespace(name=n, shape=[1]) for n in ("input", "input_lengths", "scales", "langid")]

    def get_outputs(self):
        return [SimpleNamespace(name="output")]

    def run(self, outputs, feed):
        self.feeds.append(feed)
        return [np.zeros((1, 1, 64), np.float32)]


def _voice(by_lang=BY_LANG, lang_code="pt-PT"):
    config = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "tugaphone",
              "alphabet": "ipa", "lang_code": lang_code, "audio": {"sample_rate": 16000},
              "lang_id_map": LANG_ID_MAP, "phonemizer_identity_by_lang": by_lang,
              "phoneme_id_map": {"_": [0], "^": [1], "$": [2], **{c: [i + 3] for i, c in enumerate(SYMBOLS)}}}
    session = _Session()
    voice = TTSVoice(session=session, config=VoiceConfig.from_dict(config), adapter=get_adapter("vits"))
    voice.feeds = session.feeds
    # The provenance check of the default language builds its encoder: leave a cache that only the test fills.
    if voice._provenance_thread is not None:
        voice._provenance_thread.join(timeout=30)
    voice._languages.encoders.clear()
    return voice


def _frontend_of(voice, language):
    """The frontend that *language* uses: the voice's own, or that of its entry."""
    return voice._languages.encoders.get(language, voice.encoder).frontend


@pytest.mark.parametrize("language,text,backend,lang,language_id", [
    ("gl", "O can corre pola rúa", "Orthography2IPAPhonemizer", "gl-ES", 3),
    ("es-CO", "El perro corre por la calle", "Orthography2IPAPhonemizer", "es-419", 5),
    ("pt-BR", "O cão corre pela rua", "TugaphonePhonemizer", "pt-BR", 2),
])
def test_a_language_reads_through_its_entry(language, text, backend, lang, language_id):
    voice = _voice()
    utterance = next(voice.prepare(text, SynthesisConfig(language=language)))
    frontend = _frontend_of(voice, language)
    assert (type(frontend.backend).__name__, frontend.config.phonemizer_lang, utterance.language_id) == (
        backend, lang, language_id)
    assert utterance.symbols


def test_galician_is_not_read_by_the_global_phonemizer():
    """The global phoneme_type is tugaphone, which serves no Galician."""
    voice = _voice()
    assert type(voice.phonemizer).__name__ == "TugaphonePhonemizer"
    assert next(voice.prepare("O can corre pola rúa", SynthesisConfig(language="gl"))).ids


def test_und_reads_ipa_with_no_phonemizer():
    voice = _voice()
    utterance = next(voice.prepare("kasa", SynthesisConfig(language="und")))
    assert (utterance.symbols, utterance.language_id, voice._languages.encoders) == (tuple("kasa"), 0, {})


def test_one_phonemizer_serves_every_call_of_an_entry():
    voice = _voice()
    list(voice.prepare("O can corre", SynthesisConfig(language="gl")))
    first = voice._languages.encoders["gl"]
    list(voice.prepare("A casa é grande", SynthesisConfig(language="gl")))
    assert voice._languages.encoders["gl"] is first and list(voice._languages.encoders) == ["gl"]


def test_a_language_with_no_entry_keeps_the_global_phonemizer():
    by_lang = {k: v for k, v in BY_LANG.items() if k != "pt-BR"}
    voice = _voice(by_lang)
    utterance = next(voice.prepare("O cão corre pela rua", SynthesisConfig(language="pt-BR")))
    assert (voice._languages.encoders, utterance.language_id) == ({}, 2)
    assert _frontend_of(voice, "pt-BR").backend.__class__ is voice.frontend.backend.__class__


def test_the_default_language_uses_its_entry():
    voice = _voice()
    utterance = next(voice.prepare("O cão corre pela rua"))
    assert (utterance.language_id, list(voice._languages.encoders)) == (1, ["pt-PT"])


def test_a_voice_with_no_map_reads_as_before():
    voice = _voice({})
    list(voice.prepare("O cão corre pela rua", SynthesisConfig(language="pt-BR")))
    assert voice._languages.encoders == {}


def test_a_dropped_character_warns_once_for_the_voice(caplog):
    voice = _voice()
    with caplog.at_level(logging.WARNING):
        for language, text in (("gl", "O can corre"), ("es-CO", "El perro corre"), ("gl", "O can corre")):
            list(voice.prepare(text, SynthesisConfig(language=language, input_alphabet=Alphabet.GRAPHEMES)))
        list(voice.prepare("t͡ʃa", SynthesisConfig(language="und")))
        list(voice.prepare("t͡ʃa", SynthesisConfig(language="und")))
    warnings = [r.message for r in caplog.records if "0x361" in r.message]
    assert len(warnings) == 1



def test_a_backend_that_is_no_phonemizer_fails_at_load():
    with pytest.raises(ValueError) as error:
        _voice({"gl": _entry("nonsense", "gl-ES")})
    assert str(error.value) == "phonemizer_identity_by_lang['gl'] has no valid backend: 'nonsense'"


@pytest.mark.parametrize("entry", ["orthography2ipa", {"backend": "orthography2ipa"},
                                   {"backend": "orthography2ipa", "lang": None}], ids=["string", "no lang", "null lang"])
def test_a_language_entry_that_cannot_be_read_fails_at_load_and_names_its_key(entry):
    with pytest.raises(ValueError) as error:
        _voice({"gl": entry})
    assert str(error.value) == (
        f"phonemizer_identity_by_lang['gl'] must be an object with a backend and a lang: {entry!r}")


def test_a_key_outside_the_language_map_warns_once():
    with patch("phoonnx.config.LOG.warning") as warning:
        _voice({"xx": _entry("orthography2ipa", "gl-ES")})
    warning.assert_called_once_with("phonemizer_identity_by_lang key %r is not in lang_id_map", "xx")


@pytest.mark.parametrize("language,expected", [
    ("gl", [["ˈ", "k", "a", "s", "a"]]),
    ("pt-BR", [["ˈ", "k", "a", "z", "ɐ"]]),
])
def test_phonemize_reads_a_language_through_its_entry(language, expected):
    assert _voice().phonemize("casa", language) == expected


@pytest.mark.parametrize("code,entry,expected", [
    ("gl-ES", "gl", ["ˈ", "k", "a", "s", "a"]),
    ("GL", "gl", ["ˈ", "k", "a", "s", "a"]),
    ("es-MX", "es-CO", ["ˈ", "k", "a", "s", "a"]),
    ("pt-AO", "pt-PT", ["ˈ", "k", "a", "z", "ɐ"]),
])
def test_phonemize_and_prepare_read_a_near_code_through_the_same_entry(code, entry, expected):
    phonemized, prepared = _voice(), _voice()
    assert phonemized.phonemize("casa", code) == [expected]
    utterance, = prepared.prepare("casa", SynthesisConfig(language=code))
    assert [s for s in utterance.symbols if s in expected] == expected
    assert list(phonemized._languages.encoders) == list(prepared._languages.encoders) == [entry]


def test_phonemize_in_a_language_that_the_voice_lacks_keeps_the_global_phonemizer():
    """A cloning reference can be in a language that the voice does not speak."""
    voice = _voice()
    with patch.object(voice.frontend, "phonemize", return_value=[["x"]]) as phonemize:
        assert voice.phonemize("maison", "fr-FR") == [["x"]]
    assert phonemize.call_args.args[1].lang == "fr-FR" and voice._languages.encoders == {}


def test_the_load_compares_the_entry_that_reads_a_regional_voice_language():
    """The voice's own language pt-AO reads through the pt-PT entry, so the load checks it, one time."""
    running = asdict(get_phonemizer(PhonemeType.TUGAPHONE).identity("pt-PT"))
    with patch("phoonnx.provenance.LOG") as log:
        voice = _voice(dict(BY_LANG, **{"pt-PT": dict(running, revision="tugaphone==0.0.1")}), lang_code="pt-AO")
        voice.phonemize("casa")
    warnings = [str(call.args[0]) for call in log.warning.call_args_list if "trained with" in str(call.args[0])]
    assert len(warnings) == 1 and "another phonemizer for pt-PT: revision: trained 'tugaphone==0.0.1'" in warnings[0]
    assert (list(voice._languages.encoders), voice._languages.checks) == (["pt-PT"], {})


def test_phonemize_without_a_language_reads_the_default_language_through_its_entry():
    assert _voice().phonemize("casa") == [["ˈ", "k", "a", "z", "ɐ"]]


def test_phonemize_of_a_voice_with_no_map_keeps_the_global_phonemizer():
    assert _voice({}).phonemize("casa", "pt-BR") == [["ˈ", "k", "a", "z", "ɐ"]]


def _mwl_warnings(mwl_entry):
    """The provenance warnings that two reads of mwl text log, after the load check ended."""
    voice = _voice(dict(BY_LANG, mwl=mwl_entry))
    with patch("phoonnx.provenance.LOG") as log:
        for _ in range(2):
            list(voice.prepare("L sol queima", SynthesisConfig(language="mwl")))
            voice._languages.checks["mwl"].join(timeout=30)
    return [str(call.args[0]) for call in log.warning.call_args_list if "trained with" in str(call.args[0])]


def _running_mwl_identity():
    return asdict(get_phonemizer(PhonemeType.ORTHOGRAPHY2IPA).identity("mwl"))


def test_the_first_read_of_a_language_compares_its_entry_once():
    """IberianVITS labelled mwl with orthography2ipa 9.1.15a2: a newer release warns at the first mwl read."""
    running = _running_mwl_identity()
    trained = dict(running, version="9.1.15a2", revision="orthography2ipa==9.1.15a2")
    assert _mwl_warnings(trained) == [
        f"Voice <voice> was trained with another phonemizer for mwl: revision: trained "
        f"'orthography2ipa==9.1.15a2', running {running['revision']!r}; version: trained '9.1.15a2', "
        f"running {running['version']!r}. The voice loads, but its pronunciation can differ from training."]


def test_a_language_entry_that_matches_the_running_phonemizer_gives_no_warning():
    assert _mwl_warnings(_running_mwl_identity()) == []


def test_the_first_read_of_a_language_names_its_unreadable_entry():
    """The warning names the language that is read, not the voice's own language."""
    entry = {"backend": "orthography2ipa", "lang": "mwl"}
    voice = _voice(dict(BY_LANG, mwl=entry))
    with patch("phoonnx.provenance.LOG") as log:
        for _ in range(2):
            list(voice.prepare("L sol queima", SynthesisConfig(language="mwl")))
            voice._languages.checks["mwl"].join(timeout=30)
    warnings = [str(call.args[0]) for call in log.warning.call_args_list if "cannot compare" in str(call.args[0])]
    assert len(warnings) == 1
    assert f"cannot compare phonemizer_identity_by_lang['mwl'] {entry!r} with the running phonemizer" in warnings[0]


@pytest.mark.parametrize("read", [
    lambda voice: voice.phonemize("casa", "gl"),
    lambda voice: list(voice.prepare("O can corre", SynthesisConfig(language="gl"))),
], ids=["phonemize", "prepare"])
def test_a_changed_lexicon_of_galician_warns_for_galician(read):
    """Only the o2i-lexicons part of the ``gl`` entry differs; the entry of the voice's own language is not named."""
    running = asdict(get_phonemizer(PhonemeType.ORTHOGRAPHY2IPA).identity("gl-ES"))
    trained = dict(running, revision=re.sub("o2i-lexicons==[^;]+", "o2i-lexicons==0.0.1", running["revision"]))
    assert trained != running
    voice = _voice(dict(BY_LANG, gl=trained))
    with patch("phoonnx.provenance.LOG") as log:
        read(voice)
        voice._languages.checks["gl"].join(timeout=30)
    warnings = [str(call.args[0]) for call in log.warning.call_args_list if "trained with" in str(call.args[0])]
    assert warnings == [
        f"Voice <voice> was trained with another phonemizer for gl: revision: trained {trained['revision']!r}, "
        f"running {running['revision']!r}. The voice loads, but its pronunciation can differ from training."]


@pytest.mark.parametrize("code, expected", [("gl", True), ("gl-ES", True), ("es-CO", True), ("es-MX", True), ("fr-FR", False), (None, False), (3, True), (99, False)])
def test_a_voice_with_a_language_map_takes_the_codes_of_its_map(code, expected):
    """The OVOS plugin passes ``language`` only when ``takes_language`` is True."""
    assert _voice().takes_language(code) is expected


def test_ssml_with_a_numeric_language_id_reads_through_its_entry():
    voice = _voice()
    list(voice.synthesize_ssml("<speak>casa</speak>", syn_config=SynthesisConfig(language=3)))
    assert int(voice.feeds[-1]["langid"][0]) == 3


@pytest.mark.skipif(not hasattr(scriptconv_frontend, "espeak_corrections"),
                    reason="needs a scriptconv with espeak_corrections")
@pytest.mark.parametrize("first", [False, True])
def test_correct_readings_reaches_a_language_already_read(first):
    voice = _voice({"pt-PT": _entry("espeak", "fr-FR")})
    config = SynthesisConfig(language="pt-PT")
    seen = []
    with patch("phoonnx.language_readers._voice_phonemizer", side_effect=lambda *a, **k: _Echo()):
        for voice.correct_readings in (first, not first, first):
            phonemes = "".join(map("".join, voice.phonemize("allez-y", "pt-PT")))
            assert "".join(next(voice.prepare("allez-y", config)).symbols) == phonemes
            seen.append((voice.correct_readings, phonemes))
            built = voice._languages.encoders["pt-PT"]
            list(voice.prepare("allez-y", config))
            assert voice._languages.encoders["pt-PT"] is built
    assert seen == [(on, "allez-zy" if on else "allez-y") for on in (first, not first, first)]


def test_correct_readings_keeps_the_phonemizer_of_another_engine():
    voice = _voice()
    list(voice.prepare("O can corre", SynthesisConfig(language="gl")))
    first = voice._languages.encoders["gl"]
    voice.correct_readings = True
    list(voice.prepare("O can corre", SynthesisConfig(language="gl")))
    assert voice._languages.encoders["gl"] is first


def test_a_dropped_voice_is_freed_at_once():
    """Nothing that a voice owns points back at it, so its session does not wait for the cycle collector."""
    import gc
    import weakref

    voice = _voice()
    list(voice.prepare("casa", SynthesisConfig(language="gl")))
    for check in voice._languages.checks.values():
        check.join(timeout=30)
    assert list(voice._languages.encoders) == ["gl"]
    seen = weakref.ref(voice)
    gc.collect()
    gc.disable()
    try:
        del voice
        assert seen() is None
    finally:
        gc.enable()
