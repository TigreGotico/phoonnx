"""A multi-language voice: its index entry lists each language in ``langs``.

A lookup finds the voice under every language of the list. At an equal
distance, the voices made for the language come first.
"""
import pytest

from phoonnx.cli import voices_for_lang
from phoonnx.model_manager import TTSModelInfo, TTSModelManager

URL = "https://example.invalid/model.onnx"


@pytest.fixture
def make_manager(tmp_path):
    def make(*voices):
        manager = TTSModelManager(cache_path=str(tmp_path / "voices.json"))
        manager.voices = {v.voice_id: v for v in voices}
        return manager
    return make


def _voice(voice_id, lang, langs=None):
    return TTSModelInfo(voice_id=voice_id, lang=lang, model_url=URL, langs=langs)


MULTI = _voice("multi", "pt-PT", ["pt-PT", "gl", "es-CO", "ca-x-valencia", "mwl"])
GALICIAN = _voice("galician", "gl")
SPANISH = _voice("spanish", "es-ES")
COLOMBIAN = _voice("colombian", "es-CO")
CATALAN = _voice("catalan", "ca")


def _ids(voices):
    return [v.voice_id for v in voices]


def test_a_language_of_langs_finds_the_voice(make_manager):
    manager = make_manager(GALICIAN, MULTI)
    assert _ids(manager.get_lang_voices("mwl")) == ["multi"]


def test_a_voice_without_langs_is_found_only_under_lang(make_manager):
    manager = make_manager(_voice("single", "pt-PT"))
    assert _ids(manager.get_lang_voices("mwl")) == []


def test_the_voice_made_for_the_language_comes_first(make_manager):
    # index order puts the multi-language voice first; the distance tie goes to "galician"
    manager = make_manager(MULTI, GALICIAN)
    assert _ids(manager.get_lang_voices("gl")) == ["galician", "multi"]


def test_an_exact_language_of_langs_comes_before_a_nearby_form(make_manager):
    manager = make_manager(SPANISH, COLOMBIAN, MULTI)
    assert _ids(manager.get_lang_voices("es-CO")) == ["colombian", "multi", "spanish"]


def test_a_private_use_variant_keeps_the_voice_of_its_language_first(make_manager):
    # linguatag puts "ca" and "ca-x-valencia" at distance 0, so the tie goes to "catalan"
    manager = make_manager(MULTI, CATALAN)
    assert _ids(manager.get_lang_voices("ca-x-valencia")) == ["catalan", "multi"]


def test_the_main_language_keeps_its_rank(make_manager):
    manager = make_manager(_voice("portuguese", "pt-PT"), MULTI)
    assert _ids(manager.get_lang_voices("pt-PT")) == ["portuguese", "multi"]


def test_supported_langs_holds_every_language_of_langs(make_manager):
    manager = make_manager(GALICIAN, MULTI)
    assert manager.supported_langs == ["ca-x-valencia", "es-CO", "gl", "mwl", "pt-PT"]


def test_cli_region_filter_reads_langs(make_manager):
    manager = make_manager(SPANISH, COLOMBIAN, MULTI)
    assert _ids(voices_for_lang(manager, "es-CO")) == ["colombian", "multi"]
