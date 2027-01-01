"""The voice hands the steps of ``phoonnx.reading`` its own config, frontend, encoder and
phonemizer. The voices come from the real constructor. No model runs."""
import numpy as np
import pytest
from scriptconv.frontend import FrontendConfig

from phoonnx.config import Alphabet, AudioPost, SpeakerReference, SynthesisConfig, VoiceConfig
from phoonnx.engines.base import AdapterSynthesisResult
from phoonnx.engines.vits import VitsAdapter
from phoonnx.errors import FrontendMismatchError
from phoonnx.voice import TTSVoice

LETTERS = " abcdefghijklmnopqrstuvwxyz.,?!"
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


def voice():
    return TTSVoice(config=VoiceConfig.from_dict(dict(CONFIG)), session=object(), adapter=Engine())


@pytest.mark.parametrize("method", ["synthesize", "stream", "render", "synthesize_ssml"])
def test_a_cloning_reference_is_read_with_the_voice(method):
    spoken = voice()
    config = SynthesisConfig(reference=SpeakerReference(text="abc"), audio=AudioPost(normalize=False))
    if method == "render":
        spoken.render(next(spoken.prepare("hi.")), config)
    else:
        list(getattr(spoken, method)("hi.", config))
    params = spoken.adapter.requests[0].params
    assert params["speaker_reference_text"] == "abc"
    assert params["prompt_tokens"] == spoken.tokenizer.tokenize(list("abc"))


def test_the_voice_settings_reach_the_text_stages():
    class Reader(Engine):
        READS_TEXT = True

        def read_text(self, text, voice, config, stages):
            seen.append((stages.diacritize, stages.diacritizer_model))
            yield from ()

    seen = []
    spoken = voice()
    spoken.adapter = Reader()
    spoken.config.add_diacritics = True
    spoken.config.diacritizer_model = "voice-model"
    list(spoken.prepare("hi."))
    assert seen == [(True, "voice-model")]


def test_a_setting_that_changes_on_the_voice_builds_the_frontend_again():
    spoken = voice()
    first = spoken.frontend
    assert spoken.frontend is first
    spoken.config.text_casing = "upper"
    assert spoken.frontend is not first
    assert spoken.frontend.config.stages.casing is not None


def test_the_probe_reads_through_the_adapter_of_the_voice():
    spoken = voice()
    with pytest.raises(FrontendMismatchError, match="☃"):
        spoken.with_frontend(FrontendConfig(phonemizer="unicode", lang="en"), probe_text="a ☃")


def test_phonetic_input_is_converted_to_the_alphabet_of_the_voice():
    spoken = voice()
    spoken.config.alphabet = Alphabet.IPA
    (utterance,) = spoken.prepare("@", SynthesisConfig(input_alphabet=Alphabet.XSAMPA))
    assert utterance.symbols == ("ə",)


def _counting_phonemize(spoken):
    """The ``(text, lang)`` of each ``spoken.phonemize`` call."""
    calls = []
    phonemize = spoken.phonemize
    spoken.phonemize = lambda text, lang=None: calls.append((text, lang)) or phonemize(text, lang)
    return calls


def test_an_ssml_document_reads_its_reference_once():
    spoken = voice()
    calls = _counting_phonemize(spoken)
    list(spoken.synthesize_ssml('<speak>hi.<break time="10ms"/>ho.</speak>',
                                SynthesisConfig(reference=SpeakerReference(text="abc"))))
    assert len(spoken.adapter.requests) == 2
    assert calls == [("abc", None)]


def test_the_language_of_the_reference_reaches_its_phonemizer():
    spoken = voice()
    calls = _counting_phonemize(spoken)
    spoken.render(next(spoken.prepare("hi.")), SynthesisConfig(reference=SpeakerReference(text="abc", lang="pt-BR")))
    assert calls == [("abc", "pt-BR")]
