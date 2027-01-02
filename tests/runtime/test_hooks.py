"""The ``text`` and ``symbols`` hooks of a call. The voices come from the real constructor. No model runs."""
from collections import namedtuple
from dataclasses import replace
from functools import partial
from importlib.metadata import EntryPoint

import numpy as np
import pytest

from scriptconv.frontend import Stages, TextFrontend
from scriptconv.phonemizers.base import BasePhonemizer

from phoonnx.config import Alphabet, PhonemeType, SynthesisConfig, VoiceConfig, _voice_phonemizer, voice_frontend
from phoonnx.engines.base import AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.errors import HookError
from phoonnx.hooks import HookContext, load_hook, resolve_hooks, run_symbol_hooks
from phoonnx.reading import phoneme_type_of, with_voice_defaults
from phoonnx.spellings import PhoneticSpellings
from phoonnx.voice import TTSVoice
from tests.runtime.test_phonemizer_by_lang import BY_LANG, _entry as by_lang_entry, _voice as multilingual_voice

LETTERS = " abcdefghijklmnopqrstuvwxyz.!"
CONFIG = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode", "alphabet": "unicode",
          "lang_code": "en-US", "audio": {"sample_rate": 16000}, "num_symbols": 64,
          "phoneme_id_map": {"_": [0], "^": [1], "$": [2], **{c: [i + 3] for i, c in enumerate(LETTERS)}}}


class Engine(VitsAdapter):
    def __init__(self):
        super().__init__()
        self.requests = []

    def synthesize(self, request, session):
        self.requests.append(request)
        return AdapterSynthesisResult(audio=np.zeros(160, dtype=np.float32))


class TextEngine(Engine):
    def encode_text(self, text, voice, config):
        return [[3]]


class Reader(Engine):
    READS_TEXT = True

    def read_text(self, text, voice, config, stages):
        yield from ()


def voice(adapter=None, **config):
    return TTSVoice(config=VoiceConfig.from_dict({**CONFIG, **config}), session=object(),
                    adapter=adapter or Engine(), model_path="/models/demo.onnx")


def said(spoken, text, *hooks, **config):
    """The symbols of each utterance of *text*, as strings."""
    return ["".join(u.symbols) for u in spoken.prepare(text, SynthesisConfig(hooks=hooks, **config))]


def hook(point, function):
    function.point = point
    return function


def suffix(text, context, mark="q"):
    return text + mark


suffix.point = "text"


def upper_a(symbols, context, to="z"):
    return [to if s == "a" else s for s in symbols]


upper_a.point = "symbols"


@pytest.fixture
def installed(monkeypatch):
    """``suffix`` and ``swap`` as installed packages register them; gives the groups that were read."""
    entries = [EntryPoint("suffix", f"{__name__}:suffix", "phoonnx.hooks"),
               EntryPoint("swap", f"{__name__}:upper_a", "phoonnx.hooks")]
    groups = []

    def entry_points(group):
        groups.append(group)
        return [e for e in entries if e.group == group]

    monkeypatch.setattr("phoonnx.hooks.entry_points", entry_points)
    load_hook.cache_clear()
    yield groups
    load_hook.cache_clear()


def test_a_callable_text_hook_and_symbols_hook_change_the_input():
    spoken = voice()
    assert said(spoken, "banana.", suffix, upper_a) == ["bznznzq"]
    (utterance,) = spoken.prepare("a", SynthesisConfig(hooks=[upper_a]))
    assert list(utterance.ids) == spoken.tokenizer.tokenize(["z"])


def test_a_name_resolves_through_the_entry_point_group(installed):
    assert said(voice(), "banana", "suffix", "swap") == ["bznznzq"]
    assert set(installed) == {"phoonnx.hooks"}


def test_the_options_reach_the_hook(installed):
    assert said(voice(), "banana", {"name": "suffix", "options": {"mark": "y"}},
                {"name": "swap", "options": {"to": "o"}}) == ["bononoy"]


def test_the_entry_points_are_read_once_for_each_name(installed):
    spoken = voice()
    for _ in range(3):
        said(spoken, "a. b.", "swap")
    assert installed == ["phoonnx.hooks"]


def test_no_hook_reads_no_entry_point_and_gives_the_same_ids(installed):
    spoken = voice()
    ids = [u.ids for u in spoken.prepare("banana. cab.")]
    assert ids == [u.ids for u in spoken.prepare("banana. cab.", SynthesisConfig(hooks=()))]
    assert ids == [tuple(spoken.tokenizer.tokenize(list(s))) for s in ("banana", "cab")]
    assert installed == []


@pytest.mark.parametrize("marks, expected", [("12", "a12"), ("21", "a21")])
def test_the_text_hooks_run_in_the_order_of_the_list(marks, expected):
    seen = []
    hooks = [hook("text", lambda text, context, mark=mark: text + mark) for mark in marks]
    hooks.append(hook("text", lambda text, context: seen.append(text) or "b"))
    assert said(voice(), "a", *hooks) == ["b"]
    assert seen == [expected]


def test_the_symbols_hooks_run_in_the_order_of_the_list():
    to_b = hook("symbols", lambda symbols, context: ["b" if s == "a" else s for s in symbols])
    to_c = hook("symbols", lambda symbols, context: ["c" if s == "b" else s for s in symbols])
    assert said(voice(), "ab", to_b, to_c) == ["cc"]
    assert said(voice(), "ab", to_c, to_b) == ["bc"]


def test_the_text_of_the_utterance_is_the_text_that_the_hook_returns():
    (utterance,) = voice().prepare("ab", SynthesisConfig(hooks=[suffix]))
    assert utterance.text == "abq"


@pytest.mark.parametrize("alphabet, expected", [(None, "a taxi"), (Alphabet.UNICODE, "a cab")])
def test_the_phonetic_spellings_rewrite_plain_text_only(alphabet, expected):
    spoken = voice()
    spoken.phonetic_spellings = PhoneticSpellings({"cab": "taxi"})
    assert ["".join(u.symbols) for u in spoken.prepare("a cab", SynthesisConfig(input_alphabet=alphabet))] == [expected]


def test_a_text_hook_runs_before_the_phonetic_spellings():
    spoken = voice()
    spoken.phonetic_spellings = PhoneticSpellings({"cab": "taxi"})
    seen = []
    first = hook("text", lambda text, context: seen.append(text) or text.replace("car", "cab"))
    assert said(spoken, "car", first) == ["taxi"]
    assert said(spoken, "cab", first) == ["taxi"]
    assert seen == ["car", "cab"]


def test_the_context_names_the_call():
    seen = []
    text = hook("text", lambda value, context: seen.append(context) or value)
    symbols = hook("symbols", lambda value, context: seen.append(context) or value)
    list(voice().prepare("ab. cd.", SynthesisConfig(hooks=[text, symbols], language="pt-PT")))
    assert [(c.lang, c.voice_name, c.engine, c.alphabet, c.sample_rate, c.text) for c in seen] == [
        ("pt-PT", "demo", "phoonnx", "unicode", 16000, None),
        ("pt-PT", "demo", "phoonnx", "unicode", 16000, "ab."),
        ("pt-PT", "demo", "phoonnx", "unicode", 16000, "cd.")]
    seen.clear()
    list(voice().prepare("ab", SynthesisConfig(hooks=[text])))
    assert seen[0].lang == "en-US"


def contexts_and_calls(monkeypatch, spoken, **config):
    """The contexts that a text hook and a symbols hook get, and ``(backend class, lang)`` of each phonemizer call."""
    seen, calls = [], []
    frontends = [spoken.frontend] + [encoder.frontend for encoder in spoken._languages.encoders.values()]
    for backend in {type(frontend.backend) for frontend in frontends}:
        monkeypatch.setattr(backend, "phonemize_segments", lambda self, text, lang, read=backend.phonemize_segments:
                            calls.append((type(self), lang)) or read(self, text, lang))
    record = [hook(point, lambda value, context: seen.append(context) or value) for point in ("text", "symbols")]
    list(spoken.prepare("ab.", SynthesisConfig(hooks=record, **config)))
    return seen, calls


@pytest.mark.parametrize("config,language", [
    ({}, None), ({}, "pt-PT"), ({"phonemizer_lang": "lfn"}, None), ({"phonemizer_lang": "lfn"}, "EN_us"),
    ({"phonemizer_lang": "lfn"}, "pt-PT")])
def test_the_context_names_the_phonemizer_and_the_language_that_it_gets(monkeypatch, config, language):
    seen, calls = contexts_and_calls(monkeypatch, voice(**config), language=language)
    assert len(calls) == 1
    assert [(c.lang, c.phonemizer, c.phonemizer_lang) for c in seen] == [(language or "en-US", "unicode", calls[0][1])] * 2
    assert type(seen[0].phonemizer) is str


def graphemes_frontend(spoken, **config):
    backend = _voice_phonemizer(PhonemeType.GRAPHEMES, spoken.config.alphabet, None,
                                keep_punctuation=spoken.config.keep_punctuation)
    return voice_frontend(backend, "en-US", **config)


@pytest.mark.parametrize("make,language,phonemizer,lang", [
    (lambda v: v.with_frontend(TextFrontend(replace(v.frontend.config, phonemizer_lang="lfn"),
                                            backend=v.frontend.backend)), None, "unicode", "lfn"),
    (lambda v: v.with_frontend(TextFrontend(replace(v.frontend.config, lang="pt-PT"), backend=v.frontend.backend)),
     None, "unicode", "pt-PT"),
    (lambda v: v.with_frontend(TextFrontend(replace(v.frontend.config, stages=Stages(lang="pt-PT")),
                                            backend=v.frontend.backend)), None, "unicode", "pt-PT"),
    (lambda v: v.with_frontend(graphemes_frontend(v)), None, "graphemes", "en-US"),
    (lambda v: v.with_frontend(graphemes_frontend(v, phonemizer_lang="lfn")), None, "graphemes", "lfn"),
    (lambda v: v.with_frontend(graphemes_frontend(v, phonemizer_lang="lfn")), "pt-PT", "graphemes", "pt-PT"),
    (lambda v: setattr(v, "phonemizer", graphemes_frontend(v).backend) or v, None, "graphemes", "en-US")])
def test_the_context_names_the_phonemizer_of_the_frontend_that_reads(monkeypatch, make, language, phonemizer, lang):
    spoken = make(voice())
    seen, calls = contexts_and_calls(monkeypatch, spoken, language=language)
    assert calls == [(type(spoken.frontend.backend), lang)]
    assert [(c.phonemizer, c.phonemizer_lang) for c in seen] == [(phonemizer, lang)] * 2
    # the language of the call, or else of the voice: not the language of the phonemizer
    assert seen[0].lang == (language or "en-US")


@pytest.mark.parametrize("by_lang,config,phonemizer,lang", [
    (BY_LANG, {"language": "gl"}, "orthography2ipa", "gl-ES"),
    (BY_LANG, {"language": "es-CO"}, "orthography2ipa", "es-419"),
    (BY_LANG, {}, "tugaphone", "pt-PT"),
    # the own language has no entry, so the phonemizer of the voice reads the stage language
    ({"pt-BR": by_lang_entry("orthography2ipa", "pt-BR")}, {"stages": Stages(lang="pt-BR")}, "tugaphone", "pt-BR")])
def test_the_context_names_the_phonemizer_of_the_language_of_a_multilingual_voice(monkeypatch, by_lang, config,
                                                                                phonemizer, lang):
    spoken = multilingual_voice(by_lang)
    list(spoken.prepare("a casa", SynthesisConfig(**config)))  # builds the encoder of the language
    seen, calls = contexts_and_calls(monkeypatch, spoken, **config)
    assert len(calls) == 1 and calls[0][1] == lang
    assert [(c.phonemizer, c.phonemizer_lang) for c in seen] == [(phonemizer, lang)] * 2
    assert phoneme_type_of(calls[0][0]) == phonemizer


@pytest.mark.parametrize("adapter", [TextEngine, Reader])
def test_an_engine_that_reads_the_text_itself_names_no_phonemizer(adapter):
    seen = []
    record = hook("text", lambda value, context: seen.append(context) or value)
    list(voice(adapter(), phonemizer_lang="lfn").prepare("ab", SynthesisConfig(hooks=[record])))
    assert [(c.phonemizer, c.phonemizer_lang) for c in seen] == [(None, None)]


def test_a_phonemizer_outside_the_registry_has_the_name_of_its_class():
    backend = type(voice().frontend.backend)
    assert phoneme_type_of(type("Mine", (backend,), {})) == "unicode"
    assert phoneme_type_of(type("Other", (BasePhonemizer,), {})) == "Other"


def test_the_older_fields_of_the_context_keep_their_places():
    context = HookContext("en", "demo", "phoonnx", "unicode", 16000, "the text")
    assert (context.text, context.phonemizer, context.phonemizer_lang) == ("the text", None, None)
    assert context.symbol_values == {}


def test_phonemic_input_names_no_phonemizer():
    seen = []
    record = hook("symbols", lambda value, context: seen.append(context) or value)
    list(voice(phonemizer_lang="lfn").prepare("ab", SynthesisConfig(hooks=[record], input_alphabet=Alphabet.UNICODE)))
    assert [(c.phonemizer, c.phonemizer_lang) for c in seen] == [(None, None)]


@pytest.mark.parametrize("method", ["synthesize", "stream", "synthesize_ssml"])
def test_each_way_to_speak_runs_both_points(method):
    spoken = voice()
    list(getattr(spoken, method)("banana", SynthesisConfig(hooks=[suffix, upper_a])))
    (request,) = spoken.adapter.requests
    assert request.phoneme_ids[0].tolist() == spoken.tokenizer.tokenize(list("bznznzq"))


def test_stream_runs_the_symbols_hook_as_the_utterance_is_read():
    seen = []
    record = hook("symbols", lambda symbols, context: seen.append(context.text) or symbols)
    parts = voice().stream("ab. cd.", SynthesisConfig(hooks=[record]))
    next(parts)
    assert seen == ["ab."]


def test_phonemic_input_runs_the_symbols_hook_and_no_text_hook():
    assert said(voice(), "aba", suffix, upper_a, input_alphabet=Alphabet.UNICODE) == ["zbz"]


def test_an_unknown_name_lists_the_installed_names(installed):
    with pytest.raises(HookError, match=r"unknown hook 'nope'.*\['suffix', 'swap'\]"):
        said(voice(), "a", "nope")


@pytest.mark.parametrize("item, message", [
    (len, "point attribute is None"),
    (hook("audio", lambda value, context: value), "point attribute is 'audio'"),
    ({"name": "suffix", "option": {}}, "keys 'name' and 'options'"),
    ({"options": {}}, "keys 'name' and 'options'"),
    ({"name": ["suffix"]}, "a str 'name'"),
    ({"name": "suffix", "options": 3}, "a mapping 'options'"),
    ({"name": "suffix", "options": None}, "a mapping 'options'"),
    (3, "not 3"),
])
def test_an_item_that_is_no_hook_is_refused(installed, item, message):
    with pytest.raises(HookError, match=message):
        said(voice(), "a", item)


def test_a_text_hook_returns_str():
    with pytest.raises(HookError, match="returns str, not NoneType"):
        said(voice(), "a", hook("text", lambda text, context: None))


def test_a_symbol_outside_the_map_names_the_hook_and_the_symbol(installed):
    with pytest.raises(HookError, match="hook swap: symbol 'Q' is not in the symbol map"):
        said(voice(), "banana", {"name": "swap", "options": {"to": "Q"}})


def test_the_map_check_comes_before_the_closest_phone():
    phones = {"phoneme_type": "espeak", "alphabet": "ipa",
              "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3], "p": [4]}}
    spoken = voice(**phones)
    # without a hook the voice reads b as its closest phone
    (utterance,) = spoken.prepare("b", SynthesisConfig(input_alphabet=Alphabet.IPA))
    assert 4 in utterance.ids
    add_b = hook("symbols", lambda symbols, context: symbols + ["b"])
    with pytest.raises(HookError, match="symbol 'b'"):
        said(spoken, "a", add_b, input_alphabet=Alphabet.IPA)


def test_a_symbol_that_the_hook_got_can_be_outside_the_map():
    keep = hook("symbols", lambda symbols, context: symbols)
    assert said(voice(), "a9", keep) == ["a9"]


def values_after(symbols, stress, *hooks):
    """``(symbols, stress)`` after *hooks*, for an utterance with one stress value for each symbol."""
    _, resolved = resolve_hooks(hooks)
    context = HookContext("en", "demo", "phoonnx", "unicode", 16000)
    symbols, values = run_symbol_hooks(resolved, context, voice().encoder.tokenizer, list(symbols), symbols,
                                       {"stress": stress})
    return "".join(symbols), values["stress"]


@pytest.mark.parametrize("given, stress, returned, expected", [
    ("ab", [1, 2], "zb", [1, 2]),  # a symbol changes in its place
    ("abc", [1, 2, 3], "xyz", [1, 2, 3]),  # each symbol changes in its place
    ("ab", [1, 2], "b", [2]),  # the first symbol goes
    ("ab", [1, 2], "aba", [1, 2, 0]),  # a symbol comes at the end
    ("ab", [1, 2], "a.b", [1, 0, 2]),  # a symbol comes between two
    ("abc", [1, 2, 3], "azzc", [1, 0, 0, 3]),  # two symbols come for one
    ("abc", [1, 2, 3], "ac", [1, 3]),  # a symbol between two goes
    ("abc", [1, 2, 3], "zbcd", [1, 2, 3, 0]),  # a symbol changes in its place and another comes
    ("abcd", [1, 2, 3, 4], "xyd", [0, 0, 4]),  # two symbols come for three: they are new
    ("aab", [1, 2, 3], "abb", [1, 2, 3]),  # a change in its place beside an equal symbol
    ("ab", [1, 2], "ba", [1, 2]),  # the values belong to the places
    ("aab", [1, 2, 3], "ab", [2, 3]),  # one of two equal symbols goes: the longest equal run decides which
    ("ab", [1, 2], "", []),
])
def test_the_value_of_a_symbol_stays_with_it(given, stress, returned, expected):
    change = hook("symbols", lambda symbols, context: list(returned))
    assert values_after(given, stress, change) == (returned, expected)


def test_the_values_of_a_long_utterance_stay_with_their_symbols():
    symbols = "ab" * 150
    stress = list(range(1, 301))
    drop_first = hook("symbols", lambda symbols, context: symbols[1:])
    assert values_after(symbols, stress, drop_first) == (symbols[1:], stress[1:])


def test_a_tuple_of_two_symbols_is_a_list_of_symbols():
    pair = hook("symbols", lambda symbols, context: ("z", "b"))
    assert values_after("ab", [1, 2], pair) == ("zb", [1, 2])


def test_a_context_is_a_key_of_a_cache():
    context = HookContext("en", "demo", "phoonnx", "unicode", 16000, symbol_values={"stress": (1, 2)})
    assert {context: 1}[replace(context)] == 1
    assert replace(context, symbol_values={}) != context


def test_a_symbols_hook_sees_the_values_of_the_symbols_that_it_gets():
    seen = []
    record = hook("symbols", lambda symbols, context: seen.append(context.symbol_values) or symbols)
    drop_first = hook("symbols", lambda symbols, context: symbols[1:])
    values_after("ab", [1, 2], record, drop_first, record)
    assert seen == [{"stress": (1, 2)}, {"stress": (2,)}]


def test_a_symbols_hook_can_give_the_values_of_its_symbols():
    stressed = hook("symbols", lambda symbols, context: (symbols + ["a"], {"stress": [*context.symbol_values["stress"], 5]}))
    assert values_after("ab", [1, 2], stressed) == ("aba", [1, 2, 5])


@pytest.mark.parametrize("values", [{"stress": [1]}, {}, {"stress": [1, 2], "language_ids": [0, 0]}, {"tone": [1, 2]}])
def test_values_that_do_not_fit_the_symbols_are_refused(values):
    wrong = hook("symbols", lambda symbols, context: (symbols, values))
    with pytest.raises(HookError, match=r"its values must hold 2 of each of \['stress'\]"):
        values_after("ab", [1, 2], wrong)


def test_a_voice_with_no_value_for_each_symbol_shows_none():
    seen = []
    record = hook("symbols", lambda symbols, context: seen.append(context.symbol_values) or (symbols, {}))
    assert said(voice(), "ab", record) == ["ab"]
    assert said(voice(), "ab", record, input_alphabet=Alphabet.UNICODE) == ["ab"]
    assert seen == [{}, {}]


@pytest.mark.parametrize("returned, stress", [("zb", [1, 2]), ("b", [2]), ("ab.", [1, 2, 0])])
def test_the_values_of_the_ids_follow_the_symbols_of_the_hook(returned, stress):
    class Segment:
        phonemes, text, streams, ends_paragraph = ("a", "b"), "ab", {"stress": [1, 2]}, False

    class Frontend:
        def segments(self, text, stages, join_sentences):
            return [Segment()]

    own = voice().encoder
    _, resolved = resolve_hooks([hook("symbols", lambda symbols, context: list(returned))])
    context = HookContext("en", "demo", "phoonnx", "unicode", 16000)
    encoder = replace(own, frontend=Frontend(), rewrite=partial(run_symbol_hooks, resolved, context, own.tokenizer))
    (utterance,) = encoder.encode("ab", SynthesisConfig())
    ids, streams = own.tokenizer.tokenize_with_streams(list(returned), {"stress": stress})
    assert utterance.symbols == tuple(returned)
    assert (utterance.ids, utterance.streams) == (tuple(ids), streams)
    # the tokenizer puts a blank with the value 0 at each side of a symbol
    assert [value for value in utterance.streams["stress"] if value] == [value for value in stress if value]


def test_an_utterance_with_no_symbols_left_is_not_read():
    drop_b = hook("symbols", lambda symbols, context: [] if "b" in symbols else symbols)
    assert said(voice(), "ab. cd.", drop_b) == ["cd"]
    assert said(voice(), "ab", drop_b, input_alphabet=Alphabet.UNICODE) == []


@pytest.mark.parametrize("adapter", [TextEngine, Reader])
def test_an_engine_that_takes_no_symbols_refuses_a_symbols_hook(adapter):
    with pytest.raises(HookError, match="hook .*upper_a.*takes no symbols"):
        said(voice(adapter()), "a", upper_a)


def test_an_engine_that_takes_no_symbols_runs_a_text_hook():
    seen = []
    record = hook("text", lambda text, context: seen.append(text) or text)
    for adapter in (TextEngine(), Reader()):
        list(voice(adapter).prepare("a", SynthesisConfig(hooks=[record])))
    assert seen == ["a", "a"]


def test_to_dict_and_from_dict_keep_names_and_options():
    config = SynthesisConfig(hooks=["suffix", {"name": "swap", "options": {"to": "o"}}])
    data = config.to_dict()
    assert data["hooks"] == ["suffix", {"name": "swap", "options": {"to": "o"}}]
    assert SynthesisConfig.from_dict(data) == config
    assert SynthesisConfig.from_dict(data).hooks == ("suffix", {"name": "swap", "options": {"to": "o"}})
    assert "hooks" not in SynthesisConfig().to_dict()


def test_to_dict_refuses_a_callable():
    with pytest.raises(ValueError, match="callable and has no plain-data form"):
        SynthesisConfig(hooks=[suffix]).to_dict()


def test_the_schema_reads_the_hooks_that_to_dict_writes():
    import json
    from pathlib import Path

    import jsonschema

    import phoonnx.config

    schema = json.loads((Path(phoonnx.config.__file__).parent / "synthesis_config.schema.json").read_text())
    jsonschema.validate(SynthesisConfig(hooks=["a", {"name": "b", "options": {"x": 1}}]).to_dict(), schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"hooks": [{"options": {}}]}, schema)


def test_a_second_hook_cannot_add_a_symbol_outside_the_map():
    keep = hook("symbols", lambda symbols, context: symbols)
    add = hook("symbols", lambda symbols, context: symbols + ["Q"])
    with pytest.raises(HookError, match="symbol 'Q'"):
        said(voice(), "a", keep, add)


def test_a_hook_adds_a_space_only_on_a_voice_with_a_word_blank():
    letters = {"_": [0], "^": [1], "$": [2], "a": [3], "#": [4]}
    add_space = hook("symbols", lambda symbols, context: symbols + [" ", "a"])
    spoken = voice(phoneme_id_map=letters, add_blank_word=True, blank_word="#")
    (utterance,) = spoken.prepare("a", SynthesisConfig(hooks=[add_space]))
    assert utterance.symbols == ("a", " ", "a")
    assert 4 in utterance.ids
    with pytest.raises(HookError, match="symbol ' '"):
        said(voice(phoneme_id_map=letters), "a", add_space)


@pytest.mark.parametrize("returned, kind", [(None, "NoneType"), ("ab", "str")])
def test_a_symbols_hook_returns_a_list(returned, kind):
    # None is what a hook gives that edits its list in place and returns nothing
    with pytest.raises(HookError, match=f"returns a list of symbols, not {kind}"):
        said(voice(), "a", hook("symbols", lambda symbols, context: returned))


@pytest.mark.parametrize("hooks", ["suffix", {"name": "suffix"}, suffix, None])
def test_hooks_is_a_list(hooks):
    with pytest.raises(HookError, match=r"hooks is a list: give \[hook\]"):
        SynthesisConfig(hooks=hooks)


@pytest.mark.parametrize("hooks", [[], (), iter(())])
def test_no_hook_is_an_empty_tuple(hooks):
    assert SynthesisConfig(hooks=hooks).hooks == ()


def test_a_tuple_subclass_becomes_a_tuple():
    names = namedtuple("names", "first second")("suffix", "swap")
    assert type(SynthesisConfig(hooks=names).hooks) is tuple


def test_hooks_can_be_an_array_of_names():
    assert SynthesisConfig(hooks=np.array(["suffix", "swap"])).hooks == ("suffix", "swap")
    assert SynthesisConfig(hooks=np.array([])).hooks == ()


def test_phonemic_input_gives_the_symbols_hook_no_text():
    seen = []
    record = hook("symbols", lambda symbols, context: seen.append(context.text) or symbols)
    said(voice(), "ab", record, input_alphabet=Alphabet.UNICODE)
    assert seen == [None]


def test_an_engine_that_reads_text_runs_a_symbols_hook_on_phonemic_input():
    assert said(voice(Reader()), "aba", upper_a, input_alphabet=Alphabet.UNICODE) == ["zbz"]


def test_the_voice_name_is_the_stem_of_the_model_file():
    seen = []
    record = hook("text", lambda text, context: seen.append(context.voice_name) or text)
    said(voice(), "a", record)
    unnamed = TTSVoice(config=VoiceConfig.from_dict(dict(CONFIG)), session=object(), adapter=Engine())
    said(unnamed, "a", record)
    assert seen == ["demo", "<voice>"]


def test_each_language_of_a_multilingual_voice_runs_the_hooks():
    spoken = multilingual_voice()
    texts = []
    record = hook("text", lambda text, context: texts.append(text) or text)
    keep = hook("symbols", lambda symbols, context: symbols)
    text = "O can corre pola rúa"
    plain = said(spoken, text, language="gl")
    assert plain != said(spoken, text)
    assert said(spoken, text, record, keep, language="gl") == plain
    assert texts == [text]


@pytest.mark.parametrize("language", [0, "und"])
def test_a_text_hook_is_refused_where_plain_text_reads_as_ipa(language):
    spoken = multilingual_voice()
    with pytest.raises(HookError, match="suffix.*reads plain text as IPA"):
        said(spoken, "a", suffix, language=language)
    # a symbols hook runs there, and phonemic input that the caller names is not plain text
    assert said(spoken, "a", upper_a, language=language) == ["z"]
    assert said(spoken, "a", suffix, language=language, input_alphabet=Alphabet.IPA) == ["a"]


@pytest.mark.parametrize("change, language", [
    ({"lang_code": "fr-FR"}, None),  # the language of the voice is not in its map
    ({"phonemizer_identity_by_lang": {}}, 0),  # one phonemizer reads each language
    ({}, 3),
    ({}, "gl"),
])
def test_a_text_hook_is_not_refused_where_a_phonemizer_reads_the_text(change, language):
    config = replace(multilingual_voice().config, **change)
    asked = SynthesisConfig(hooks=[suffix], language=language)
    assert with_voice_defaults(config, asked).hooks == (suffix,)


def test_a_text_hook_is_refused_for_a_voice_whose_own_language_is_id_0():
    spoken = multilingual_voice()
    spoken.config.lang_id_map = {"pt-PT": 0, "gl": 3}
    with pytest.raises(HookError, match="reads plain text as IPA"):
        said(spoken, "a", suffix)
