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

FORMATS = ["CanonicalLoader", "ChatterboxLoader", "ConfigLoader", "CoquiLoader", "LOADERS", "LoadRequest",
           "LoadedFields", "Mimic3Loader", "PINYIN_GROUP_END", "PIPER_DIPHTHONGS", "PIPER_GRAPH_INPUTS",
           "PIPER_PHONEMIZERS", "PawpLoader", "PhoonnxLoader", "PiperLoader", "RawTextLoader",
           "TinyVanyaLoader", "TokensTxtLoader", "TransformersLoader", "VoskLoader", "build_voice_config",
           "convert_config", "export_piper", "export_sherpa", "from_coqui_config", "from_mimic3_config",
           "from_piper_config", "from_tokens_txt", "from_vosk_config", "load_voice_fields",
           "resolve_overrides", "to_piper_config", "to_sherpa_tokens", "vocabulary_from_coqui_config",
           "vocabulary_from_mimic3_config", "vocabulary_from_piper_config", "vocabulary_from_tokens_txt"]

# Names that code outside the module imports from it.
MODULE_NAMES = {
    "phoonnx.voice": ["TTSVoice", "AudioChunk", "Utterance", "PhonemeAlignment", "PhoneticSpellings",
                      "level_audio", "streaming_graphs", "check_num_symbols", "voice_frontend"],
    "phoonnx.loading": ["streaming_graphs", "splits_to_stream", "config_files", "check_num_symbols"],
    "phoonnx.hooks": ["HookContext", "GROUP"],
    "phoonnx.errors": ["HookError"],
    "phoonnx.spellings": ["PhoneticSpellings", "USER_SPELLINGS_DIR_ENV"],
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

# The public parameters of each method, written as in a ``def`` line. A private
# parameter (leading underscore) is not part of the API.
SIGNATURES = {
    "load": "(model_path, config_path=None, vocab_path=None, tokenizer_config_path=None, phonemes_txt=None, "
            "phoneme_map=None, lang_code=None, phoneme_type_str=None, alphabet_str=None, engine_params=None, "
            "providers=None, warmup=False, phonemizer_lang=None, threads=None, frontend=None)",
    "phonemize": "(self, text, lang=None)",
    "prepare": "(self, text, config=None)",
    "render": "(self, utterance, config=None, *, alignments=False)",
    "stream": "(self, text, config=None)",
    "synthesize": "(self, text, syn_config=None, include_alignments=False)",
    "synthesize_ssml": "(self, ssml, syn_config=None, lang=None, include_alignments=False, on_mark=None, seed=None)",
    "synthesize_ssml_wav": "(self, ssml, wav_file, syn_config=None, set_wav_format=True, lang=None, on_mark=None, "
                           "seed=None)",
    "synthesize_wav": "(self, text, wav_file, syn_config=None, set_wav_format=True)",
    "takes_language": "(self, code)",
    "warmup": "(self)",
    "with_frontend": "(self, frontend, probe_text=None)",
}

CHUNK_FIELDS = ["sample_rate", "sample_width", "sample_channels", "audio_float_array", "phonemes",
                "phoneme_ids", "phoneme_id_samples", "phoneme_alignments"]

CHUNK_PROPERTIES = ["audio_int16_array", "audio_int16_bytes"]


def test_the_root_package_exports_these_names():
    assert phoonnx.__all__ == ROOT
    for name in ROOT:
        assert getattr(phoonnx, name).__name__ == name


@pytest.mark.parametrize("module", sorted(MODULE_NAMES))
def test_a_module_gives_the_names_that_callers_import(module):
    loaded = importlib.import_module(module)
    assert [name for name in MODULE_NAMES[module] if getattr(loaded, name, None) is None] == []


def test_the_formats_package_exports_these_names():
    formats = importlib.import_module("phoonnx.formats")
    assert sorted(formats.__all__) == FORMATS
    assert [name for name in FORMATS if getattr(formats, name, None) is None] == []


def test_the_root_names_are_the_objects_of_their_modules():
    assert phoonnx.TTSVoice is TTSVoice
    assert phoonnx.AudioChunk is importlib.import_module("phoonnx.voice").AudioChunk
    assert phoonnx.SynthesisConfig is importlib.import_module("phoonnx.config").SynthesisConfig


def test_a_voice_has_these_public_members():
    assert sorted(name for name in vars(TTSVoice) if not name.startswith("_")) == VOICE_MEMBERS


def _public_signature(function) -> str:
    """The signature of *function* without its private parameters and its annotations."""
    public = [parameter.replace(annotation=inspect.Parameter.empty)
              for name, parameter in inspect.signature(function).parameters.items() if not name.startswith("_")]
    return str(inspect.Signature(public))


@pytest.mark.parametrize("method", sorted(SIGNATURES))
def test_a_voice_method_takes_these_parameters(method):
    assert _public_signature(getattr(TTSVoice, method)) == SIGNATURES[method]


def test_a_voice_is_built_from_these_fields():
    public = [field.name for field in dataclasses.fields(TTSVoice) if field.init and not field.name.startswith("_")]
    assert public == ["session", "config", "phonetic_spellings", "phonemizer", "adapter", "model_path"]


def test_an_audio_chunk_has_these_fields():
    chunk = importlib.import_module("phoonnx.voice").AudioChunk
    assert [field.name for field in dataclasses.fields(chunk) if not field.name.startswith("_")] == CHUNK_FIELDS


def test_an_audio_chunk_gives_its_audio_as_16_bit_samples():
    chunk = importlib.import_module("phoonnx.voice").AudioChunk
    assert [name for name, member in vars(chunk).items() if isinstance(member, property)] == CHUNK_PROPERTIES
