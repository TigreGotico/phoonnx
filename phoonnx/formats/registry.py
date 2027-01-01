"""The loaders in their order, and the conversion to a native config.

:func:`load_voice_fields` walks :data:`LOADERS` and uses the first loader that
accepts the request. The order decides:

* the raw-text loaders key off a declared engine name, so they win before any
  loader reads the shape of the config;
* ``phoonnx`` precedes ``piper``: a native config that phonemizes with espeak
  has a piper-shaped ``phoneme_id_map``;
* ``vosk`` precedes ``piper``: a config that names ``engine: vosk`` and has
  ``piper_version`` is a vosk voice;
* ``vocab`` (transformers) and ``tokens_txt`` (sherpa) come after every config
  shape, because the companion files of the caller decide them.

A loader may read the caller's values, but :func:`resolve_overrides` alone
decides between them and the values of the config.
"""
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

from scriptconv.phonemizers.enums import Alphabet, Phonemizer as PhonemeType

from phoonnx.config import Engine
from phoonnx.tokenizer import TTSTokenizer
from phoonnx.formats.base import ConfigLoader, LoadedFields, LoadRequest, resolve_overrides
from phoonnx.formats.canonical import CanonicalLoader
from phoonnx.formats.chatterbox import ChatterboxLoader
from phoonnx.formats.coqui import CoquiLoader
from phoonnx.formats.mimic3 import Mimic3Loader
from phoonnx.formats.native import PhoonnxLoader
from phoonnx.formats.pawp import PawpLoader
from phoonnx.formats.piper import PiperLoader
from phoonnx.formats.raw_text import RawTextLoader
from phoonnx.formats.tiny_vanya import TinyVanyaLoader
from phoonnx.formats.tokens_txt import TokensTxtLoader
from phoonnx.formats.transformers import TransformersLoader
from phoonnx.formats.vosk import VoskLoader
from phoonnx.tokenizer import BlankBetween
from phoonnx.util import LOG


def _raw_text_loader(engine: Engine, sample_rate: int) -> Type[RawTextLoader]:
    """A :class:`RawTextLoader` for an engine that differs only in sample rate."""
    return type(f"{engine.name.title()}Loader", (RawTextLoader,),
                {"ENGINE": engine, "SAMPLE_RATE": sample_rate,
                 "__doc__": RawTextLoader.__doc__})


LOADERS: List[Type[ConfigLoader]] = [
    ChatterboxLoader,
    _raw_text_loader(Engine.LLASA, 16000),
    _raw_text_loader(Engine.NEUTTS, 24000),
    _raw_text_loader(Engine.ORPHEUS, 24000),
    _raw_text_loader(Engine.MOSSTTS, 48000),
    _raw_text_loader(Engine.SUPERTONIC, 44100),
    _raw_text_loader(Engine.POCKETTTS, 24000),
    _raw_text_loader(Engine.SPARKTTS, 16000),
    _raw_text_loader(Engine.INDIC_PARLER, 44100),
    _raw_text_loader(Engine.OMNIVOICE, 24000),
    _raw_text_loader(Engine.MAGPIE, 22050),
    _raw_text_loader(Engine.ARKTTS, 44100),
    _raw_text_loader(Engine.QWEN3TTS, 24000),
    _raw_text_loader(Engine.LIBRATTS, 24000),
    _raw_text_loader(Engine.OUTETTS, 24000),
    PawpLoader,
    TinyVanyaLoader,
    PhoonnxLoader,
    VoskLoader,
    PiperLoader,
    Mimic3Loader,
    CoquiLoader,
    TransformersLoader,
    TokensTxtLoader,
    CanonicalLoader,
]


def load_voice_fields(request: LoadRequest) -> LoadedFields:
    """Detect *request*'s format, load it, and apply the caller's overrides."""
    for loader in LOADERS:
        if loader.detect(request):
            return resolve_overrides(loader.load(request), request)
    keys = sorted(request.config)
    raise ValueError("Unknown voice config format: no loader accepts a config "
                     f"with the keys {keys[:10]}{' ...' if len(keys) > 10 else ''} "
                     "and no phoneme_id_map, engine or phoneme_type")


def _default_if_null(value, default):
    return default if value is None else value


def build_voice_config(config: Dict[str, Any],
                       vocab: Optional[Dict[str, Any]] = None,
                       tokenizer_config: Optional[Dict[str, Any]] = None,
                       tokens_txt: Optional[str] = None,
                       lang_code: Optional[str] = None,
                       phoneme_type: Optional[Union[str, PhonemeType]] = None,
                       alphabet: Optional[Union[str, Alphabet]] = None,
                       engine: Optional[Union[str, Engine]] = None,
                       engine_params: Optional[Dict[str, Any]] = None,
                       phonemizer_lang: Optional[str] = None,
                       bpe_tokenizer_json: Optional[str] = None,
                       lang_tokens: Optional[Dict[str, str]] = None):
    """Build a :class:`~phoonnx.config.VoiceConfig` from a config of any format and its companion files.

    Loaders may normalise *config* in place. The overrides win over the config's
    own values, except where the format pins them; ``engine_params`` win over the
    config's ``engine_params``. Raises ``ValueError`` when the format needs a
    companion file that was not given, or when neither the config nor its format
    gives a sample rate.
    """
    from phoonnx.config import DEFAULT_HOP_LENGTH, PHONEVITS_KEYS, VoiceConfig

    # before the loaders, which write a sample rate into this section
    if config.get("audio", {}) is None:
        raise ValueError("config field audio is null")
    loaded = load_voice_fields(LoadRequest(
        config=config,
        vocab=vocab,
        tokenizer_config=tokenizer_config,
        tokens_txt=tokens_txt,
        bpe_tokenizer_json=bpe_tokenizer_json,
        lang_code=lang_code or config.get("lang_code"),
        phonemizer_lang=phonemizer_lang or config.get("phonemizer_lang"),
        phoneme_type=phoneme_type or config.get("phoneme_type"),
        alphabet=alphabet or config.get("alphabet"),
        engine=engine,
    ))
    LOG.debug(f"phonemizer: {loaded.phoneme_type}")

    inference = config.get("inference") or {}
    audio = config.get("audio", {})
    if "sample_rate" in audio:
        rate_key, sample_rate = "audio.sample_rate", audio["sample_rate"]
    elif "sampling_rate" in config:  # the key of transformers
        rate_key, sample_rate = "sampling_rate", config["sampling_rate"]
    else:
        raise ValueError("config has no audio.sample_rate")
    if sample_rate is None:
        raise ValueError(f"config field {rate_key} is null")
    num_speakers = config.get("num_speakers", 1)
    if num_speakers is None:
        raise ValueError("config field num_speakers is null")
    if isinstance(loaded.tokenizer, TTSTokenizer):
        loaded.tokenizer.vocabulary.counts = config.get("phoneme_counts") or {}
    return VoiceConfig(
        tokenizer=loaded.tokenizer,
        num_langs=_default_if_null(config.get("num_langs"), 1),
        num_symbols=_default_if_null(config.get("num_symbols"), 256),
        num_speakers=num_speakers,
        sample_rate=sample_rate,
        noise_scale=inference.get("noise_scale"),
        length_scale=inference.get("length_scale"),
        noise_w_scale=inference.get("noise_w"),
        add_diacritics=loaded.add_diacritics,
        diacritizer_model=loaded.diacritizer_model,
        hop_length=config.get("hop_length", DEFAULT_HOP_LENGTH),
        lang_code=loaded.lang_code,
        phonemizer_lang=loaded.phonemizer_lang,
        alphabet=loaded.alphabet,
        engine=loaded.engine,
        phonemizer_model=config.get("phonemizer_model"),
        keep_punctuation=bool(config.get("keep_punctuation", loaded.keep_punctuation)),
        text_casing=config.get("text_casing", "ignore"),
        phonevits={key: config[key] for key in PHONEVITS_KEYS
                   if key in config and loaded.engine == Engine.PHONEVITS},
        phonemizer_identity=config.get("phonemizer_identity"),
        phonemizer_identity_by_lang=config.get("phonemizer_identity_by_lang") or {},
        phoneme_type=loaded.phoneme_type,
        speaker_id_map=config.get("speaker_id_map") or {},
        default_speaker_id=config.get("default_speaker_id"),
        blank_between=BlankBetween(loaded.blank_between),
        blank_at_start=config.get("blank_at_start", True),
        blank_at_end=config.get("blank_at_end", True),
        pad_token=config.get("pad"),
        blank_token=config.get("blank"),
        bos_token=config.get("bos"),
        eos_token=config.get("eos"),
        word_sep_token=config.get("word_sep_token") or config.get("blank_word", " "),
        # config's own engine_params (e.g. a baked YourTTS d-vector) merged with
        # any locally-resolved paths the manager passes in (the latter win).
        engine_params={**(config.get("engine_params") or {}), **(engine_params or {})},
        lang_tokens=lang_tokens or config.get("lang_tokens") or {},
        lang_id_map=config.get("lang_id_map") or {},
    )


def _read_json(source: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """A copy of a dict, or the parsed JSON file at a path."""
    if isinstance(source, dict):
        return copy.deepcopy(source)
    return json.loads(Path(source).read_text(encoding="utf-8"))


def convert_config(path_or_dict: Union[str, Path, Dict[str, Any]], *,
                   vocab: Optional[Union[str, Path, Dict[str, Any]]] = None,
                   tokens: Optional[Union[str, Path]] = None,
                   tokenizer_config: Optional[Union[str, Path, Dict[str, Any]]] = None,
                   **overrides: Any) -> Dict[str, Any]:
    """Turn a voice config of any format into a native phoonnx ``config.json`` dict.

    The result loads through :meth:`~phoonnx.config.VoiceConfig.from_dict` with no companion
    file and gives the same token ids. A Chatterbox config still needs ``bpe_tokenizer_json``
    at load, and a native config comes back in normal form. ``vocab`` and
    ``tokenizer_config`` are the files of a transformers export; ``tokens`` is a
    ``tokens.txt`` or ``.json`` token map (mimic3, sherpa-onnx). ``overrides`` are the other
    keyword arguments of ``from_dict``. Raises ``ValueError`` when the format needs a
    companion file that was not given.
    """
    return build_voice_config(
        _read_json(path_or_dict),
        vocab=_read_json(vocab) if vocab else None,
        tokenizer_config=_read_json(tokenizer_config) if tokenizer_config else None,
        tokens_txt=str(tokens) if tokens else None,
        **overrides,
    ).to_dict()
