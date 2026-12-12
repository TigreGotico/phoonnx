"""A voice with ``phonemizer_identity_by_lang`` reads each language through the phonemizer of its entry."""
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from phoonnx.config import Alphabet, SynthesisConfig, VoiceConfig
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
    return voice


def _frontend_of(voice, language):
    """The frontend that *language* uses: the voice's own, or that of its entry."""
    return voice._lang_encoders.get(language, voice.encoder).frontend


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
    assert (utterance.symbols, utterance.language_id, voice._lang_encoders) == (tuple("kasa"), 0, {})


def test_one_phonemizer_serves_every_call_of_an_entry():
    voice = _voice()
    list(voice.prepare("O can corre", SynthesisConfig(language="gl")))
    first = voice._lang_encoders["gl"]
    list(voice.prepare("A casa é grande", SynthesisConfig(language="gl")))
    assert voice._lang_encoders["gl"] is first and list(voice._lang_encoders) == ["gl"]


def test_a_language_with_no_entry_keeps_the_global_phonemizer():
    by_lang = {k: v for k, v in BY_LANG.items() if k != "pt-BR"}
    voice = _voice(by_lang)
    utterance = next(voice.prepare("O cão corre pela rua", SynthesisConfig(language="pt-BR")))
    assert (voice._lang_encoders, utterance.language_id) == ({}, 2)
    assert _frontend_of(voice, "pt-BR").backend.__class__ is voice.frontend.backend.__class__


def test_the_default_language_uses_its_entry():
    voice = _voice()
    utterance = next(voice.prepare("O cão corre pela rua"))
    assert (utterance.language_id, list(voice._lang_encoders)) == (1, ["pt-PT"])


def test_a_voice_with_no_map_reads_as_before():
    voice = _voice({})
    list(voice.prepare("O cão corre pela rua", SynthesisConfig(language="pt-BR")))
    assert voice._lang_encoders == {}


def test_a_dropped_character_warns_once_for_the_voice(caplog):
    voice = _voice()
    with caplog.at_level(logging.WARNING):
        for language, text in (("gl", "O can corre"), ("es-CO", "El perro corre"), ("gl", "O can corre")):
            list(voice.prepare(text, SynthesisConfig(language=language, input_alphabet=Alphabet.GRAPHEMES)))
        list(voice.prepare("t͡ʃa", SynthesisConfig(language="und")))
        list(voice.prepare("t͡ʃa", SynthesisConfig(language="und")))
    warnings = [r.message for r in caplog.records if "0x361" in r.message]
    assert len(warnings) == 1


IBERIAN = "TigreGotico/IberianVITS_dii_o2i"
IBERIAN_REVISION = "674bc8270d45cdd2dd8a1c70911ff1df1a073474"


def test_the_index_pins_the_iberian_voice_to_one_revision():
    from phoonnx.model_manager import TTSModelManager
    manager = TTSModelManager()
    manager.merge_default_voices()
    base = f"https://huggingface.co/{IBERIAN}/resolve/{IBERIAN_REVISION}/"
    voice = manager.voices[IBERIAN]
    assert (voice.model_url, voice.config_url) == (base + "model.onnx", base + "config.json")


def test_the_plugin_resolves_the_iberian_voice_from_the_index():
    from unittest.mock import patch
    from phoonnx.opm import PhoonnxTTSPlugin
    with patch("phoonnx.model_manager.hf_hub_download") as download:
        plugin = PhoonnxTTSPlugin(config={"voice": IBERIAN})
        info = plugin.get_voice_info(IBERIAN)
    assert (info.voice_id, info.engine.value, str(info.phoneme_type)) == (IBERIAN, "phoonnx", "Phonemizer.TUGAPHONE")
    download.assert_not_called()
