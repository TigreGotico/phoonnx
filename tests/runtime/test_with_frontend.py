"""A voice takes another text frontend only when it gives the symbols the voice was trained on.

The voice reads graphemes, so every frontend here needs no model files. Its
vocabulary holds the letters a to p and the space, with ids that do not equal
their positions.
"""
import json
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from scriptconv.frontend import FrontendConfig, TextFrontend
from scriptconv.phonemizers.enums import Alphabet, Phonemizer

from phoonnx.config import AudioPost, SpeakerReference, SynthesisConfig, VoiceConfig
from phoonnx.engines import get_adapter
from phoonnx.errors import FrontendMismatchError
from phoonnx.voice import TTSVoice

LETTERS = "abcdefghijklmnop "
CONFIG = {"phoonnx_version": "1.0.0", "engine": "vits", "phoneme_type": "graphemes", "alphabet": "unicode", "lang_code": "en-US",
          "audio": {"sample_rate": 22050},
          "phoneme_id_map": {c: [100 + 3 * i] for i, c in enumerate(LETTERS)}}


def ids_of(text):
    return [100 + 3 * LETTERS.index(c) for c in text]


@pytest.fixture
def voice():
    return TTSVoice(session=MagicMock(), config=VoiceConfig.from_dict(dict(CONFIG)), adapter=get_adapter("vits"))


def frontend(voice, **changes):
    """A grapheme frontend with the voice's own settings, except *changes*."""
    settings = dict(lang="en-US", phonemizer=Phonemizer.GRAPHEMES, alphabet=Alphabet.UNICODE,
                    keep_punctuation=voice.frontend.config.keep_punctuation)
    settings.update(changes)
    return FrontendConfig(**settings)


def test_a_frontend_with_another_alphabet_is_refused(voice):
    with pytest.raises(FrontendMismatchError, match="alphabet"):
        voice.with_frontend(frontend(voice, alphabet=Alphabet.IPA))


def test_a_frontend_that_treats_punctuation_otherwise_is_refused(voice):
    keep = voice.frontend.config.keep_punctuation
    with pytest.raises(FrontendMismatchError, match="keep_punctuation"):
        voice.with_frontend(frontend(voice, keep_punctuation=not keep))


def test_a_probe_symbol_outside_the_vocabulary_is_refused(voice):
    with pytest.raises(FrontendMismatchError, match=r"\['q', 'u'\]"):
        voice.with_frontend(frontend(voice), probe_text="a quick")
    # the same frontend passes a probe that stays inside the vocabulary
    voice.with_frontend(frontend(voice), probe_text="hello")


def test_the_new_voice_reads_through_the_given_frontend_and_keeps_it(voice):
    given = TextFrontend(frontend(voice))
    own = voice.frontend
    new = voice.with_frontend(given)
    assert new.frontend is given
    assert voice.frontend is own
    assert (new.session, new.tokenizer, new.adapter) == (voice.session, voice.tokenizer, voice.adapter)
    assert [list(u.ids) for u in new.prepare("bad", SynthesisConfig())] == [ids_of("bad")]
    # a later phonemizer change does not reach the frozen frontend
    new.phonemizer = voice.phonemizer
    assert new.frontend is given


def test_the_new_voice_keeps_its_own_last_converted_reference(voice, monkeypatch):
    """A conversion of the new voice does not push the reference of the first voice out of its cache."""
    module = types.ModuleType("voiceclonnx")
    module.VoiceCloner = MagicMock(return_value=MagicMock(sample_rate=22050))
    monkeypatch.setitem(sys.modules, "voiceclonnx", module)

    def towards(level):
        clip = np.full(16000, level, dtype=np.float32)
        return SynthesisConfig(audio=AudioPost(voice_conversion=SpeakerReference(audio=(clip, 16000))))

    new = voice.with_frontend(frontend(voice))
    assert new._post._sr_engines is voice._post._sr_engines
    voice._post.voice_conversion(towards(0.1))
    new._post.voice_conversion(towards(0.2))
    voice._post.voice_conversion(towards(0.1))
    assert module.VoiceCloner.call_count == 2


def test_load_takes_a_frontend_and_checks_it(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"onnx")
    (tmp_path / "model.onnx.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    ipa = FrontendConfig(lang="en-US", phonemizer=Phonemizer.GRAPHEMES, alphabet=Alphabet.IPA)
    with patch("phoonnx.loading.make_session", return_value=MagicMock()):
        with pytest.raises(FrontendMismatchError, match="alphabet"):
            TTSVoice.load(str(model), frontend=ipa)
        plain = TTSVoice.load(str(model))
        given = TextFrontend(frontend(plain))
        assert TTSVoice.load(str(model), frontend=given).frontend is given
