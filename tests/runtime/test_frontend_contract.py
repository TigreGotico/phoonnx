"""The text-frontend contract: the names phoonnx calls in scriptconv, text2spoken and the pt phonemizers.

A change upstream that renames, adds or removes one of these names fails here, before a
voice config or a synthesis call meets it. The owners agreed the pinned names:

* scriptconv and text2spoken (domain ``textnorm``): ``TextFrontend``, the ``Phonemizer``
  enum and its registry, ``PhonemizerIdentity``; ``normalize(text, lang, params)``,
  ``supports(lang)``, ``distributions(lang)`` and ``revision(lang)``. For pt, tugaphone
  normalises the text itself, so text2spoken reaches the frontend revision only through
  ``tugaphone.revision``.
* tugaphone, bifonia and stressonnx (domain ``phonemizers``): the pt entry points that
  scriptconv reaches and the Russian stress call of ``phoonnx.lang_preprocess``.
* numtag and chronologia (domain ``textnorm``), which text2spoken calls for numbers and
  dates: ``numtag.revision`` with ``numtag.UnsupportedLanguageError``, and
  ``chronologia.spoken.writes``. For each lect tag of the voices, the test records the
  requested tag, the canonical tag and the language code that text2spoken resolves. A lect tag that falls back to a
  base variety must show it in the frontend identity or stop in strict mode; until
  text2spoken does that (board card t_c4138723), that test is a strict xfail.

The file imports only the public names of each package (``__all__``; ``chronologia.spoken``
has no ``__all__``, so the test reads its names directly) and no test fixture. It reads
``phoonnx/config.schema.json`` and calls ``phoonnx.config.voice_frontend``, so it runs
against an installed phoonnx. A new ``Phonemizer``
value changes the phoonnx config schema: add it to ``phoonnx/config.schema.json`` and to
``docs/phonemizers.md`` in the same change that raises the scriptconv floor.
"""
import dataclasses
import inspect
import json
from pathlib import Path

import pytest

import phoonnx

SCHEMA = json.loads((Path(phoonnx.__file__).parent / "config.schema.json").read_text(encoding="utf-8"))

# The Phonemizer members that phoonnx code names, with the value that a config.json stores.
MEMBERS_PHOONNX_NAMES = {
    "DIZIONE": "dizione", "ESPEAK": "espeak", "GORUUT": "goruut", "GRAPHEMES": "graphemes",
    "GRUUT": "gruut", "TINY_VANYA": "tiny_vanya", "UNICODE": "unicode", "VOSK": "vosk",
}

# The fields of a phonemizer_identity block in config.json. scriptconv can add a field after them.
IDENTITY_FIELDS = ("backend", "distribution", "version", "lang", "revision", "frontend")

# The Stages fields and the TextFrontend methods that phoonnx reads.
STAGES_FIELDS = {"normalize", "diacritize", "diacritizer_model", "lang", "casing", "chunk"}
FRONTEND_METHODS = ("identity", "phonemize", "phonemize_flat", "prepare", "say_as", "segments", "with_backend")

# The languages of the leader voices (phoonnx roadmap, epic 2).
LEADER_LANGS = ("pt-PT", "pt-BR", "es-CO", "fr-FR", "it-IT", "de-DE", "nl-NL", "da-DK",
                "kab", "hi-IN", "bn-IN", "mwr")

# The lect tags of the Iberian voices, with the canonical tag (``Support.tag``) and the
# language code (``Support.code``) that text2spoken gives for each.
LECT_TAGS = {
    "gl": ("gl-ES", "gl"), "gl-ES": ("gl-ES", "gl"), "gl-ES-x-reintegr": ("gl-ES-x-reintegr", "gl"),
    "mwl": ("mwl-PT", "mwl"), "mwl-x-sendim": ("mwl-PT-x-sendim", "mwl"),
    "ext-PT-x-barranco": ("ext-PT-x-barranco", "ext"),
}

# A lect tag with no sourced variety of its own, its base variety, and a sentence in the lect
# without digits (so an unread-digit error in strict mode cannot pass as a fallback signal).
LECT_FALLBACKS = [
    ("gl-ES-x-reintegr", "gl-ES", "A casa tem uma janela."),
    ("mwl-x-sendim", "mwl-PT", "La casa ten ua jinela."),
    ("ext-PT-x-barranco", "ext-ES", "Barrancos tem casas."),
]


def _public(module, *names):
    missing = [name for name in names if name not in module.__all__]
    assert missing == [], f"{module.__name__}.__all__ lacks {missing}"
    return [getattr(module, name) for name in names]


# ---------------------------------------------------------------------------
# scriptconv: the Phonemizer enum and its registry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key, enum_name", [("phoneme_type", "Phonemizer"), ("alphabet", "Alphabet")])
def test_the_schema_lists_each_enum_value_of_scriptconv_and_no_other(key, enum_name):
    import scriptconv.phonemizers as sc
    enum, = _public(sc, enum_name)
    installed = [member.value for member in enum]
    listed = SCHEMA["properties"][key]["enum"]
    added = sorted(set(installed) - set(listed))
    removed = sorted(set(listed) - set(installed))
    assert (added, removed) == ([], []), (
        f"scriptconv {enum_name} differs from config.schema.json {key}: "
        f"new in scriptconv {added}, gone from scriptconv {removed}")


def test_the_member_names_that_phoonnx_code_uses_keep_their_values():
    import scriptconv.phonemizers as sc
    Phonemizer, = _public(sc, "Phonemizer")
    assert {name: Phonemizer[name].value for name in MEMBERS_PHOONNX_NAMES} == MEMBERS_PHOONNX_NAMES


def test_each_phonemizer_has_a_registry_entry_and_a_first_version():
    import scriptconv.phonemizers as sc
    Phonemizer, registry, since = _public(sc, "Phonemizer", "PHONEMIZER_REGISTRY", "PHONEMIZER_SINCE")
    assert [p.value for p in Phonemizer if p not in registry] == []
    assert [p.value for p in Phonemizer if p not in since] == []


def test_the_registry_calls_take_the_arguments_phoonnx_passes():
    import scriptconv.phonemizers as sc
    Alphabet, Phonemizer, BasePhonemizer, PhonemizerIdentity, get_phonemizer, get_phonemizer_class = _public(
        sc, "Alphabet", "Phonemizer", "BasePhonemizer", "PhonemizerIdentity", "get_phonemizer",
        "get_phonemizer_class")
    # phoonnx.config._voice_phonemizer; dizione and tiny_vanya get tokens=True
    inspect.signature(get_phonemizer).bind(Phonemizer.DIZIONE, alphabet=Alphabet.IPA, model=None, tokens=True)
    # phoonnx.config.check_lang_supported
    cls = get_phonemizer_class(Phonemizer.UNICODE)
    assert issubclass(cls, BasePhonemizer)
    assert cls.get_lang("pt-PT") == "pt-PT"

    phonemizer = get_phonemizer(Phonemizer.UNICODE, alphabet=Alphabet.UNICODE, model=None)
    phonemizer.normalizer = None
    phonemizer.keep_punctuation = False
    assert "normalize" not in phonemizer.owned_stages
    assert isinstance(phonemizer.identity("pt-PT"), PhonemizerIdentity)


def test_the_identity_has_the_fields_that_a_config_records():
    import scriptconv.phonemizers as sc
    PhonemizerIdentity, = _public(sc, "PhonemizerIdentity")
    fields = dataclasses.fields(PhonemizerIdentity)
    assert tuple(field.name for field in fields[:len(IDENTITY_FIELDS)]) == IDENTITY_FIELDS
    # a recorded block holds these names only, so a later field must have a default
    assert PhonemizerIdentity(**dict.fromkeys(IDENTITY_FIELDS, "x")).backend == "x"


# ---------------------------------------------------------------------------
# scriptconv: the text frontend
# ---------------------------------------------------------------------------

def test_the_frontend_takes_the_config_and_stages_phoonnx_builds():
    import scriptconv.frontend as fe
    FrontendConfig, Stages, TextFrontend = _public(fe, "FrontendConfig", "Stages", "TextFrontend")
    assert STAGES_FIELDS <= {field.name for field in dataclasses.fields(Stages)}
    # phoonnx.config.voice_frontend
    inspect.signature(FrontendConfig).bind(lang="pt-PT", normalizer=None, keep_punctuation=False,
                                           stages=Stages(), strict=False, phonemizer_lang=None)
    inspect.signature(TextFrontend).bind(FrontendConfig(lang="pt-PT"), backend=None)
    assert [name for name in FRONTEND_METHODS if not callable(getattr(TextFrontend, name, None))] == []


def test_the_spoken_normalizer_is_text2spoken_normalize():
    import scriptconv.frontend as fe
    import text2spoken
    spoken_normalizer, = _public(fe, "spoken_normalizer")
    assert spoken_normalizer() is text2spoken.normalize


def test_the_frontend_revision_names_scriptconv_and_text2spoken():
    # the voice QA records store this string, so a frontend change shows in the WER history
    import scriptconv.frontend as fe
    import scriptconv.phonemizers as sc
    import text2spoken
    FrontendConfig, TextFrontend = _public(fe, "FrontendConfig", "TextFrontend")
    backend = sc.get_phonemizer(sc.Phonemizer.UNICODE, alphabet=sc.Alphabet.UNICODE)
    frontend = TextFrontend(FrontendConfig(lang="pt-PT", normalizer=text2spoken.normalize), backend=backend)
    revision = frontend.identity().revision
    assert isinstance(revision, str)
    assert "scriptconv==" in revision and "text2spoken==" in revision


# ---------------------------------------------------------------------------
# text2spoken: the normaliser of each voice
# ---------------------------------------------------------------------------

def test_normalize_takes_the_arguments_the_frontend_passes():
    import text2spoken
    normalize, = _public(text2spoken, "normalize")
    signature = inspect.signature(normalize)
    assert list(signature.parameters)[:3] == ["text", "lang", "params"]
    signature.bind("2", "pt-PT", None, say_as=None)


@pytest.mark.parametrize("lang", LEADER_LANGS)
def test_each_leader_language_reads_a_number_and_names_its_revision(lang):
    import text2spoken
    normalize, supports, distributions, revision = _public(
        text2spoken, "normalize", "supports", "distributions", "revision")
    assert supports(lang).forms
    spoken = normalize("2", lang)
    assert isinstance(spoken, str) and spoken.strip() and "2" not in spoken
    assert distributions(lang)[0] == "text2spoken"
    assert revision(lang).startswith("t2s2:text2spoken==")


def test_a_tugaphone_frontend_revision_carries_text2spoken_through_tugaphone():
    # tugaphone normalises pt itself, so scriptconv skips its normalize stage and
    # text2spoken reaches the revision only through tugaphone.revision
    import scriptconv.frontend as fe
    import scriptconv.phonemizers as sc
    import text2spoken
    backend = sc.get_phonemizer(sc.Phonemizer.TUGAPHONE)
    assert "normalize" in backend.owned_stages
    frontend = fe.TextFrontend(fe.FrontendConfig(lang="pt-PT", normalizer=text2spoken.normalize), backend=backend)
    revision = frontend.identity().revision
    assert revision.startswith("scriptconv==")
    assert "tugaphone==" in revision and "text2spoken==" in revision


# ---------------------------------------------------------------------------
# phonemizers: tugaphone, bifonia, stressonnx
# ---------------------------------------------------------------------------

def test_the_tugaphone_names_that_scriptconv_calls():
    import tugaphone
    from tugaphone import text_normalization
    TugaPhonemizer, list_dialects, revision = _public(tugaphone, "TugaPhonemizer", "list_dialects", "revision")
    inspect.signature(TugaPhonemizer.phonemize_sentence).bind(None, "texto", "pt-PT", contact="none")
    assert {"pt-PT", "pt-BR"} <= set(list_dialects())
    assert isinstance(revision("pt-PT"), str) and revision("pt-PT")
    inspect.signature(text_normalization.expand_abbreviations).bind("texto", "pt-PT")


def test_the_bifonia_name_that_scriptconv_calls():
    import bifonia
    add_extra_diacritics, = _public(bifonia, "add_extra_diacritics")
    inspect.signature(add_extra_diacritics).bind("texto", "pt-PT")


def test_the_stressonnx_names_that_phoonnx_and_scriptconv_call():
    import stressonnx
    stress, resolve_lang, UnsupportedLanguageError = _public(
        stressonnx, "stress", "resolve_lang", "UnsupportedLanguageError")
    # phoonnx.lang_preprocess.russian_add_stress
    inspect.signature(stress).bind("текст", "ru")
    assert callable(resolve_lang)
    assert issubclass(UnsupportedLanguageError, Exception)

# ---------------------------------------------------------------------------
# numtag, chronologia and the lect tags: what the normaliser resolves for each tag
# ---------------------------------------------------------------------------

def _lect_record(tag):
    """The record of one requested tag: what text2spoken resolves and what numtag and chronologia do."""
    import chronologia.spoken
    import numtag
    import text2spoken
    supports, = _public(text2spoken, "supports")
    numtag_revision, UnsupportedLanguageError = _public(numtag, "revision", "UnsupportedLanguageError")
    support = supports(tag)
    try:
        numbers = numtag_revision(tag)
    except UnsupportedLanguageError:
        numbers = None
    return {"requested": tag, "tag": support.tag, "code": support.code, "forms": bool(support.forms),
            "numtag": numbers, "chronologia": chronologia.spoken.writes(tag)}


@pytest.mark.parametrize("tag", LECT_TAGS)
def test_each_lect_tag_record_names_the_canonical_tag_and_the_resolved_code(tag):
    record = _lect_record(tag)
    assert (record["tag"], record["code"]) == LECT_TAGS[tag]
    assert record["forms"]
    assert record["numtag"] is None or isinstance(record["numtag"], str)
    assert isinstance(record["chronologia"], bool)


def test_the_chronologia_and_numtag_names_that_text2spoken_calls():
    import chronologia.spoken
    import numtag
    _public(numtag, "revision", "spell", "UnsupportedLanguageError")
    missing = [name for name in ("writes", "spoken_date", "spoken_time", "spoken_year", "UnsupportedForm")
               if not hasattr(chronologia.spoken, name)]
    assert missing == [], f"chronologia.spoken lacks {missing}"
    inspect.signature(numtag.spell).bind("2", "pt-PT")


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="t_c4138723: text2spoken resolves the lect tag to its base variety "
                          "and the frontend identity does not show it")
@pytest.mark.parametrize("tag, base, sentence", LECT_FALLBACKS)
def test_a_lect_tag_that_falls_back_is_recorded_or_refused(tag, base, sentence):
    import scriptconv.phonemizers as sc
    import text2spoken
    from phoonnx.config import voice_frontend
    phonemizer = sc.get_phonemizer(sc.Phonemizer.UNICODE, alphabet=sc.Alphabet.UNICODE)
    phonemizer.normalizer = text2spoken.normalize
    frontend = voice_frontend(phonemizer, tag, strict=True)
    try:
        frontend.phonemize(sentence)
    except Exception:  # strict mode refused the fallback: the contract holds
        return
    base_frontend = voice_frontend(phonemizer, base, strict=True)
    assert frontend.identity().revision != base_frontend.identity().revision, (
        f"{tag} reads through {base} and the frontend identity does not show the fallback")
