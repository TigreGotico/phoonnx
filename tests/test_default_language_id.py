"""The language id that a VITS voice gets when the call names no language."""
from types import SimpleNamespace

import numpy as np
import pytest

from phoonnx.config import Alphabet, AudioPost, Stages, SynthesisConfig, VoiceConfig
from phoonnx.engines import get_adapter
from phoonnx.voice import TTSVoice, Utterance

LETTERS = "abcdefghijklmnopqrstuvwxyz"
MULTI = {"und": 0, "pt-PT": 1, "pt-BR": 2}


class _Session:
    """A session that records the feed of each run."""

    def __init__(self):
        self.feeds = []

    def get_inputs(self):
        return [SimpleNamespace(name=n, shape=[1]) for n in ("input", "input_lengths", "scales", "langid")]

    def get_outputs(self):
        return [SimpleNamespace(name="output")]

    def run(self, outputs, feed):
        self.feeds.append(feed)
        return [np.zeros((1, 1, 64), np.float32)]


def _voice(lang_code="pt-PT", lang_id_map=None):
    """A VITS voice on a fake session that records the feed of each run."""
    config = {"phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode",
              "alphabet": "unicode", "lang_code": lang_code, "audio": {"sample_rate": 16000},
              "phoneme_id_map": {"_": [0], "^": [1], "$": [2], **{c: [i + 3] for i, c in enumerate(LETTERS)}}}
    if lang_id_map is not None:
        config["lang_id_map"] = lang_id_map
    session = _Session()
    voice = TTSVoice(session=session, config=VoiceConfig.from_dict(config), adapter=get_adapter("vits"))
    voice.feeds = session.feeds
    return voice


def _requests(voice):
    """The language_id of each adapter request of one run."""
    ids = []
    build = voice.adapter.build_feed_dict

    def spy(request, session):
        ids.append(request.language_id)
        return build(request, session)

    voice.adapter.build_feed_dict = spy
    return ids


def _fed(voice):
    return [int(feed["langid"][0]) for feed in voice.feeds]


def test_plain_text_with_no_language_gets_the_id_of_the_voice_language():
    voice = _voice(lang_id_map=MULTI)
    ids = _requests(voice)
    list(voice.synthesize("abc"))
    assert (ids, _fed(voice)) == ([1], [1])


def test_the_other_entry_points_agree():
    for call in (lambda v: list(v.stream("abc")),
                 lambda v: [v.render(u, SynthesisConfig()) for u in v.prepare("abc")]):
        voice = _voice(lang_id_map=MULTI)
        call(voice)
        assert _fed(voice) == [1]


def test_phonemic_input_with_no_language_keeps_id_0():
    voice = _voice(lang_id_map=MULTI)
    ids = _requests(voice)
    list(voice.synthesize("abc", SynthesisConfig(input_alphabet=Alphabet.IPA)))
    assert (ids, _fed(voice)) == ([None], [0])


@pytest.mark.parametrize("language,expected", [("pt-BR", 2), ("und", 0), (1, 1)])
def test_a_named_language_gives_its_id(language, expected):
    voice = _voice(lang_id_map=MULTI)
    list(voice.synthesize("abc", SynthesisConfig(language=language)))
    assert _fed(voice) == [expected]


def test_a_code_that_the_map_lacks_still_raises():
    voice = _voice(lang_id_map=MULTI)
    with pytest.raises(ValueError, match="has no language 'pt'"):
        list(voice.synthesize("abc", SynthesisConfig(language="pt")))


@pytest.mark.parametrize("lang_code,expected", [("pt-PT", 0), ("en-US", 1)])
def test_the_primary_subtag_of_the_voice_language_gives_the_id(lang_code, expected):
    voice = _voice(lang_code=lang_code, lang_id_map={"pt": 0, "en": 1})
    list(voice.synthesize("abc"))
    assert _fed(voice) == [expected]


def test_a_map_without_the_voice_language_gives_no_id_and_no_error():
    voice = _voice(lang_code="pt-PT", lang_id_map={"en": 5, "fr": 6})
    ids = _requests(voice)
    list(voice.synthesize("abc"))
    assert (ids, _fed(voice)) == ([None], [0])


def test_a_voice_with_no_map_gets_no_id():
    voice = _voice()
    ids = _requests(voice)
    list(voice.synthesize("abc"))
    assert (ids, _fed(voice)) == ([None], [0])


def test_ssml_pieces_take_their_own_language_or_the_voice_one():
    voice = _voice(lang_id_map=MULTI)
    list(voice.synthesize_ssml('<speak><lang xml:lang="pt-BR">abc</lang> <lang xml:lang="">def</lang></speak>'))
    assert _fed(voice) == [2, 1]


def test_graphemes_named_as_the_input_alphabet_are_plain_text():
    voice = _voice(lang_id_map=MULTI)
    list(voice.synthesize("abc", SynthesisConfig(input_alphabet=Alphabet.GRAPHEMES)))
    assert _fed(voice) == [1]


def test_phonemic_input_prepared_then_rendered_with_a_default_config_feeds_0():
    voice = _voice(lang_id_map=MULTI)
    for utterance in voice.prepare("abc", SynthesisConfig(input_alphabet=Alphabet.IPA)):
        voice.render(utterance)
    assert _fed(voice) == [0]


def test_an_utterance_built_by_the_caller_feeds_0():
    voice = _voice(lang_id_map=MULTI)
    voice.render(Utterance(text="", symbols=None, ids=(1, 5, 6, 2)))
    assert _fed(voice) == [0]


def test_plain_text_prepared_then_rendered_with_no_config_feeds_the_voice_id():
    voice = _voice(lang_id_map=MULTI)
    for utterance in voice.prepare("abc"):
        assert utterance.language_id == 1
        voice.render(utterance)
    assert _fed(voice) == [1]


def test_a_language_named_to_render_wins_over_the_utterance():
    voice = _voice(lang_id_map=MULTI)
    for utterance in voice.prepare("abc"):
        voice.render(utterance, SynthesisConfig(language="pt-BR"))
    assert _fed(voice) == [2]


def test_a_language_named_to_prepare_stays_on_the_utterance():
    voice = _voice(lang_id_map=MULTI)
    for utterance in voice.prepare("abc", SynthesisConfig(language="pt-BR")):
        voice.render(utterance)
    assert _fed(voice) == [2]


def test_a_text_language_that_the_map_lacks_keeps_the_voice_id():
    voice = _voice(lang_id_map=MULTI)
    list(voice.synthesize_ssml('<speak><lang xml:lang="fr-FR">abc</lang></speak>'))
    list(voice.synthesize("abc", SynthesisConfig(stages=Stages(lang="fr-FR"))))
    assert _fed(voice) == [1, 1]


def test_the_direct_stream_path_gives_plain_text_the_voice_id():
    voice = _voice(lang_id_map=MULTI)
    list(voice.stream("abc", SynthesisConfig(audio=AudioPost(normalize=False))))
    assert _fed(voice) == [1]


def test_an_explicit_language_id_0_wins_over_the_utterance():
    voice = _voice(lang_id_map=MULTI)
    for utterance in voice.prepare("abc"):
        voice.render(utterance, SynthesisConfig(language=0))
    assert _fed(voice) == [0]
