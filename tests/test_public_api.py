"""The names and call signatures that a user of phoonnx imports.

A move of code between modules must leave every value here as it is. A name
that leaves the API on purpose is removed from this file in the same change.
"""
import dataclasses
import importlib
import inspect

import pytest

import phoonnx
from phoonnx.voice import TTSVoice

ROOT = ["TTSVoice", "AudioChunk", "Utterance", "VoiceConfig", "SynthesisConfig", "AudioPost",
        "SpeakerReference", "TTSModelManager", "Stages", "FrontendConfig", "Chunk"]

# Names that code outside the module imports from it.
MODULE_NAMES = {
    "phoonnx.voice": ["TTSVoice", "AudioChunk", "Utterance", "PhonemeAlignment", "PhoneticSpellings",
                      "level_audio", "streaming_graphs", "splits_to_stream", "config_files",
                      "check_num_symbols"],
    "phoonnx.config": ["VoiceConfig", "SynthesisConfig", "AudioPost", "SpeakerReference", "Engine",
                       "PhonemeType", "Alphabet"],
    "phoonnx.model_manager": ["TTSModelManager", "TTSModelInfo"],
    "phoonnx.ssml": ["parse_ssml", "strip_ssml", "looks_like_ssml", "SUPPORTED_TAGS", "Piece"],
    "phoonnx.opm": ["PhoonnxTTSPlugin"],
}

VOICE_MEMBERS = ["adapter", "encoder", "frontend", "load", "model_path", "phonemize", "phonemizer",
                 "phonetic_spellings", "prepare", "render", "stream", "synthesize", "synthesize_ssml",
                 "synthesize_ssml_wav", "synthesize_wav", "takes_language", "tokenizer", "warmup",
                 "with_frontend"]

SIGNATURES = {
    "load": ["model_path", "config_path", "vocab_path", "tokenizer_config_path", "phonemes_txt",
             "phoneme_map", "lang_code", "phoneme_type_str", "alphabet_str", "engine_params",
             "providers", "warmup", "phonemizer_lang", "threads", "frontend"],
    "phonemize": ["self", "text", "lang"],
    "prepare": ["self", "text", "config"],
    "render": ["self", "utterance", "config", "alignments"],
    "stream": ["self", "text", "config"],
    "synthesize": ["self", "text", "syn_config", "include_alignments"],
    "synthesize_ssml": ["self", "ssml", "syn_config", "lang", "include_alignments", "on_mark", "seed"],
    "synthesize_ssml_wav": ["self", "ssml", "wav_file", "syn_config", "set_wav_format", "lang",
                            "on_mark", "seed"],
    "synthesize_wav": ["self", "text", "wav_file", "syn_config", "set_wav_format"],
    "takes_language": ["self", "code"],
    "warmup": ["self"],
    "with_frontend": ["self", "frontend", "probe_text"],
}

CHUNK_FIELDS = ["sample_rate", "sample_width", "sample_channels", "audio_float_array", "phonemes",
                "phoneme_ids", "phoneme_id_samples", "phoneme_alignments"]


def test_the_root_package_exports_these_names():
    assert phoonnx.__all__ == ROOT
    for name in ROOT:
        assert getattr(phoonnx, name).__name__ == name


@pytest.mark.parametrize("module", sorted(MODULE_NAMES))
def test_a_module_gives_the_names_that_callers_import(module):
    loaded = importlib.import_module(module)
    assert [name for name in MODULE_NAMES[module] if not hasattr(loaded, name)] == []


def test_the_root_names_are_the_objects_of_their_modules():
    assert phoonnx.TTSVoice is TTSVoice
    assert phoonnx.AudioChunk is importlib.import_module("phoonnx.voice").AudioChunk
    assert phoonnx.SynthesisConfig is importlib.import_module("phoonnx.config").SynthesisConfig


def test_a_voice_has_these_public_members():
    assert sorted(name for name in vars(TTSVoice) if not name.startswith("_")) == VOICE_MEMBERS


@pytest.mark.parametrize("method", sorted(SIGNATURES))
def test_a_voice_method_takes_these_parameters(method):
    parameters = inspect.signature(getattr(TTSVoice, method)).parameters
    assert [name for name in parameters if not name.startswith("_")] == SIGNATURES[method]


def test_a_voice_is_built_from_these_fields():
    public = [field.name for field in dataclasses.fields(TTSVoice) if field.init and not field.name.startswith("_")]
    assert public == ["session", "config", "phonetic_spellings", "phonemizer", "adapter", "model_path"]


def test_an_audio_chunk_has_these_fields():
    chunk = importlib.import_module("phoonnx.voice").AudioChunk
    assert [field.name for field in dataclasses.fields(chunk) if not field.name.startswith("_")] == CHUNK_FIELDS
