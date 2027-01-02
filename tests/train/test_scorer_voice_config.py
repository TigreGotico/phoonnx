"""The checkpoint scorer reads a voice config as synthesis reads it, so both feed a model the same ids.

The tests run the real eSpeak phonemizer (the binary in CI, the espyak port where it is missing).
"""
import copy
from unittest.mock import MagicMock

import pytest

from phoonnx.config import SynthesisConfig, VoiceConfig
from phoonnx.tokenizer import DEFAULT_IPA_PHONEME_ID_MAP
from phoonnx.voice import TTSVoice
from phoonnx_train.evaluation.scorer import build_encoder, text_to_ids
from tests.train import train_roundtrip as rt
from tests.harness.fake_engine import FakeAdapter

TEXT = "Yes, I find 25 old US houses by the river."

# The keys that Piper 1.0 and Piper 1.5 write. Neither has lang_code or keep_punctuation.
PIPER = {
    "piper_version": "1.0.0", "phoneme_type": "espeak", "espeak": {"voice": "en-us"},
    "language": {"code": "en_US"}, "audio": {"sample_rate": 22050}, "num_symbols": 256, "num_speakers": 1,
    "inference": {"noise_scale": 0.333, "length_scale": 1, "noise_w": 0.333},
    "phoneme_id_map": {symbol: list(ids) for symbol, ids in DEFAULT_IPA_PHONEME_ID_MAP.items()},
}
DIPHTHONGS = {"aɪ": [161], "aʊ": [162], "ɔɪ": [163], "eɪ": [164], "oʊ": [165]}
PIPER_1_5 = {
    **{key: value for key, value in PIPER.items() if key != "language"}, "piper_version": "1.5.0",
    "phoneme_id_map": {**PIPER["phoneme_id_map"], **DIPHTHONGS},
    "vowel_clusters": [["a", "ɪ"], ["a", "ʊ"], ["e", "ɪ"], ["o", "ʊ"], ["ɔ", "ɪ"]],
}
PHOONNX = {
    "phoonnx_version": "1.0.0", "phoneme_type": "espeak", "alphabet": "ipa", "lang_code": "en-us",
    "audio": {"sample_rate": 22050}, "num_symbols": 256, "num_speakers": 1,
    "phoneme_id_map": {symbol: ids[0] for symbol, ids in DEFAULT_IPA_PHONEME_ID_MAP.items()},
}


def _scorer_ids(config, text=TEXT):
    frontend, tokenizer, lang, _, _ = build_encoder(config)
    return text_to_ids(text, frontend, tokenizer, lang)[1]


def _synthesis_ids(config):
    voice = TTSVoice(session=MagicMock(), config=VoiceConfig.from_dict(copy.deepcopy(config)), adapter=FakeAdapter())
    [utterance] = voice.prepare(TEXT, SynthesisConfig(phonetic_spellings=False))
    return list(utterance.ids)


@pytest.mark.parametrize("config", [
    pytest.param(PIPER, id="piper-1.0"),
    pytest.param(PIPER_1_5, id="piper-1.5"),
    # Piper reads the diphthongs of a map with no vowel_clusters as two vowels
    pytest.param({**PIPER, "phoneme_id_map": PIPER_1_5["phoneme_id_map"]}, id="piper-split-diphthongs"),
    # the eSpeak voice is not the language of the text
    pytest.param({**PIPER, "espeak": {"voice": "en-gb"}}, id="piper-espeak-voice"),
    # eSpeak spells "US" and reads "us" as a word
    pytest.param({**PHOONNX, "text_casing": "lower"}, id="phoonnx-text-casing"),
    # a Piper voice of characters, not of eSpeak phonemes
    pytest.param({**PIPER, "phoneme_type": "text", "phoneme_id_map": {
        symbol: [i] for i, symbol in enumerate("_^$ ,.abcdefghijklmnopqrstuvwxyz")}}, id="piper-text"),
])
def test_the_scorer_gives_the_ids_of_synthesis(config):
    assert _scorer_ids(config) == _synthesis_ids(config)


@pytest.mark.parametrize("keep", [False, True])
def test_the_scorer_gives_the_ids_of_synthesis_for_a_phoonnx_config(keep):
    config = {**PHOONNX, "keep_punctuation": keep}
    assert _scorer_ids(config) == _synthesis_ids(config)


def test_the_scorer_gives_the_ids_of_preprocess_for_a_raw_language_tag(tmp_path):
    """eSpeak reads ``en_GB`` and ``en-GB`` as two voices; preprocess keeps the tag it was given."""
    data = rt.preprocess(tmp_path, 22050, language="en_GB",
                         extra_args=["--phoneme-type", "espeak", "--alphabet", "ipa"])
    config = rt.dataset_config(data)

    assert [_scorer_ids(config, text) for text in rt.TEXTS] == [rt.dataset_ids(data, text) for text in rt.TEXTS]
