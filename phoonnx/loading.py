"""The steps of a voice load: its files, the adapter name, the graph to open, and the session."""
import json
import os
from typing import Any, Optional, Sequence, Tuple

import onnxruntime

from phoonnx.config import VoiceConfig
from phoonnx.engines import detect_engine, get_adapter, list_engines
# config_files is a public name of this module
from phoonnx.engines.base import BaseOnnxAdapter, config_files as config_files
from phoonnx.errors import VoiceLoadError
from phoonnx.providers import ProviderSpec, make_session, resolve_providers, resolve_threads
from phoonnx.sounds import sounds_folder
from phoonnx.tokenizer import TTSTokenizer

# config formats whose voices are single VITS graphs, read by the vits adapter
_VITS_FORMATS = ("piper", "mimic3", "coqui", "phoonnx", "transformers")


def read_voice_files(config_path, vocab_path, tokenizer_config_path) -> Tuple[dict, dict, dict]:
    """Read the config, the vocabulary and the tokenizer config; the last is read only with a vocabulary."""
    if not os.path.isfile(config_path):
        raise VoiceLoadError(f"No voice config at {config_path}; pass config_path to TTSVoice.load")
    with open(config_path, "r", encoding="utf-8") as config_file:
        config_dict = json.load(config_file)

    vocab_dict = {}
    tokenizer_dict = {}
    if vocab_path and os.path.isfile(vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as vocab_file:
            vocab_dict = json.load(vocab_file)
        if tokenizer_config_path and os.path.isfile(tokenizer_config_path):
            with open(tokenizer_config_path, "r", encoding="utf-8") as tokenizer_file:
                tokenizer_dict = json.load(tokenizer_file)
    return config_dict, vocab_dict, tokenizer_dict


def read_sounds_folder(config_dict: dict, config_path: Any) -> Optional[str]:
    """The absolute path of the folder that ``inference.sounds`` names, or ``None`` without the key.

    :raises VoiceLoadError: When the value is not the name of a folder in the folder of *config_path*.
    """
    inference = config_dict.get("inference")
    if not isinstance(inference, dict) or inference.get("sounds") is None:
        return None
    try:
        return sounds_folder(inference["sounds"], os.path.dirname(os.path.abspath(config_path)))
    except ValueError as error:
        raise VoiceLoadError(f"{config_path}: {error}") from error


def adapter_name(engine) -> str:
    """Give the registered adapter name for the ``engine`` value of a voice config.

    The VITS config formats and an unset engine give ``"vits"``.
    """
    name = (engine or "vits").lower()  # an Engine member is a str
    return "vits" if name in _VITS_FORMATS else name


def splits_to_stream(engine) -> bool:
    """Whether a voice of *engine* streams through another adapter once its graph is split."""
    name = adapter_name(engine)
    return name in list_engines() and get_adapter(name).streaming_adapter() is not None


def streaming_graphs(model_path, config_dict: dict, config_dir: str,
                     engine_params: Optional[dict] = None) -> Tuple[Any, dict, Optional[str]]:
    """Give the graph to open, the config ``engine_params`` of a voice, and the adapter that must read it.

    The adapter of the config's engine answers:
    see :meth:`~phoonnx.engines.base.BaseOnnxAdapter.graphs_to_open`.
    """
    engine = config_dict.get("engine")
    # a config can hold any JSON value here
    name = adapter_name(engine) if isinstance(engine, str) or not engine else None
    adapter = get_adapter(name) if name in list_engines() else BaseOnnxAdapter
    return adapter.graphs_to_open(model_path, config_dict, config_dir, engine_params)


def open_session(model_path, config_path, config_dict: dict, engine_params: Optional[dict],
                 providers: Optional[Sequence[ProviderSpec]],
                 threads: Optional[int]) -> Tuple[onnxruntime.InferenceSession, BaseOnnxAdapter, Any, dict]:
    """Open the graph of a voice: session, adapter, graph path, engine params. Sets the graph paths in *config_dict*."""
    resolved_providers = resolve_providers(providers)
    resolved_threads = resolve_threads(threads)

    model_path, config_params, streaming = streaming_graphs(
        model_path, config_dict, os.path.dirname(os.path.abspath(config_path)), engine_params)
    if config_params:
        config_dict["engine_params"] = config_params

    session = make_session(model_path, providers=resolved_providers, threads=resolved_threads)

    # Auto-detect engine adapter from config + session
    adapter = get_adapter(streaming) if streaming else detect_engine(config=config_dict, session=session)

    # Engines load auxiliary graphs of their own (vocoders, speaker encoders, text encoders) on
    # these providers and threads. A caller key wins over them; they win over a config key.
    engine_params = dict(engine_params or {})
    engine_params.setdefault("providers", resolved_providers)
    if resolved_threads is not None:
        engine_params.setdefault("threads", resolved_threads)
    return session, adapter, model_path, engine_params


def reads_tokenizer_json(engine: Optional[str]) -> bool:
    """Whether a voice of *engine* is tokenized by its ``tokenizer.json``, with no vocab or tokens file."""
    return engine in list_engines() and get_adapter(engine).READS_TOKENIZER_JSON


def check_num_symbols(config: VoiceConfig, adapter: BaseOnnxAdapter, source: object) -> None:
    """Raise VoiceLoadError when a VITS-family vocabulary uses an id the embedding does not have.

    num_symbols sizes the embedding of a VITS-family graph only; other engines
    carry the field without using it.
    """
    if not adapter.VITS_GRAPH or not isinstance(config.tokenizer, TTSTokenizer):
        return
    ids = [i for value in config.tokenizer.vocabulary.char2idx.values()
           for i in (value if isinstance(value, list) else [value])]
    if ids and max(ids) >= config.num_symbols:
        raise VoiceLoadError(f"{source}: the vocabulary uses id {max(ids)}, but the model "
                             f"has num_symbols={config.num_symbols}")
