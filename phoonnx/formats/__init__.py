"""Voice config formats: the reader of each one, and the conversion to the native ``config.json``.

phoonnx reads one format, its own: ``phoneme_id_map``, the special tokens and the
text keys of :meth:`phoonnx.config.VoiceConfig.to_dict`. A voice can arrive in
another shape: a piper, mimic3 or Coqui checkpoint, a transformers vocabulary, a
sherpa-onnx ``tokens.txt``, or the config of an engine with no phoneme vocabulary.
:func:`convert_config` turns each of them into a native config, and
:meth:`~phoonnx.config.VoiceConfig.from_dict` loads them through the same loaders.

A loader recognises its format (:meth:`ConfigLoader.detect`) and gives the fields
that differ between formats (:meth:`ConfigLoader.load`).
:mod:`phoonnx.formats.registry` holds their order.
"""
from phoonnx.formats.base import LoadRequest, LoadedFields, resolve_overrides, ConfigLoader
from phoonnx.formats.canonical import CanonicalLoader
from phoonnx.formats.chatterbox import ChatterboxLoader
from phoonnx.formats.coqui import vocabulary_from_coqui_config, from_coqui_config, CoquiLoader
from phoonnx.formats.export import (to_piper_config, to_sherpa_tokens, PIPER_GRAPH_INPUTS,
                                    export_piper, export_sherpa)
from phoonnx.formats.mimic3 import vocabulary_from_mimic3_config, from_mimic3_config, Mimic3Loader
from phoonnx.formats.native import PhoonnxLoader
from phoonnx.formats.pawp import PawpLoader
from phoonnx.formats.piper import (vocabulary_from_piper_config, from_piper_config,
                                   PIPER_PHONEMIZERS, PINYIN_GROUP_END, PIPER_DIPHTHONGS,
                                   PiperLoader)
from phoonnx.formats.raw_text import RawTextLoader
from phoonnx.formats.registry import (LOADERS, load_voice_fields, build_voice_config,
                                      convert_config)
from phoonnx.formats.tiny_vanya import TinyVanyaLoader
from phoonnx.formats.tokens_txt import (vocabulary_from_tokens_txt, from_tokens_txt,
                                        TokensTxtLoader)
from phoonnx.formats.transformers import TransformersLoader
from phoonnx.formats.vosk import from_vosk_config, VoskLoader

__all__ = ["LoadRequest", "LoadedFields", "resolve_overrides", "ConfigLoader", "CanonicalLoader",
           "ChatterboxLoader", "vocabulary_from_coqui_config", "from_coqui_config", "CoquiLoader",
           "to_piper_config", "to_sherpa_tokens", "PIPER_GRAPH_INPUTS", "export_piper",
           "export_sherpa", "vocabulary_from_mimic3_config", "from_mimic3_config", "Mimic3Loader",
           "PhoonnxLoader", "PawpLoader", "vocabulary_from_piper_config", "from_piper_config",
           "PIPER_PHONEMIZERS", "PINYIN_GROUP_END", "PIPER_DIPHTHONGS", "PiperLoader",
           "RawTextLoader", "LOADERS", "load_voice_fields", "build_voice_config", "convert_config",
           "TinyVanyaLoader", "vocabulary_from_tokens_txt", "from_tokens_txt", "TokensTxtLoader",
           "TransformersLoader", "from_vosk_config", "VoskLoader"]
