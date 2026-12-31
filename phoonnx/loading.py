"""The steps of a voice load: its files, the adapter name, the graph to open, and the session."""
import json
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import onnxruntime

from phoonnx.config import VoiceConfig
from phoonnx.engines import detect_engine, get_adapter, list_engines
from phoonnx.engines.base import BaseOnnxAdapter
from phoonnx.engines.vits import VitsAdapter
from phoonnx.engines.vits_streaming import VitsStreamingAdapter
from phoonnx.errors import VoiceLoadError
from phoonnx.providers import ProviderSpec, make_session, resolve_providers, resolve_threads
from phoonnx.tokenizer import TTSTokenizer
from phoonnx.util import LOG

# config formats whose voices are single VITS graphs, read by the vits adapter
_VITS_FORMATS = ("piper", "mimic3", "coqui", "phoonnx", "transformers")


def read_voice_files(config_path, vocab_path, tokenizer_config_path) -> Tuple[dict, dict, dict]:
    """Read the config, the vocabulary and the tokenizer config; the last is read only with a vocabulary."""
    if not os.path.isfile(config_path):
        raise VoiceLoadError(f"No voice config at {config_path}; pass config_path to TTSVoice.load")
    with open(config_path, "r", encoding="utf-8") as config_file:
        config_dict = json.load(config_file)
    if config_dict.get("sounds"):  # a relative folder is one beside the config
        config_dict["sounds"] = os.path.join(os.path.dirname(os.path.abspath(config_path)), config_dict["sounds"])

    vocab_dict = {}
    tokenizer_dict = {}
    if vocab_path and os.path.isfile(vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as vocab_file:
            vocab_dict = json.load(vocab_file)
        if tokenizer_config_path and os.path.isfile(tokenizer_config_path):
            with open(tokenizer_config_path, "r", encoding="utf-8") as tokenizer_file:
                tokenizer_dict = json.load(tokenizer_file)
    return config_dict, vocab_dict, tokenizer_dict


def adapter_name(engine) -> str:
    """Give the registered adapter name for the ``engine`` value of a voice config.

    The VITS config formats and an unset engine give ``"vits"``.
    """
    name = (engine or "vits").lower()  # an Engine member is a str
    return "vits" if name in _VITS_FORMATS else name


def splits_to_stream(engine) -> bool:
    """Whether a voice of *engine* streams through the ``vits_streaming`` adapter once its graph is split.

    Only a plain VITS graph splits at the flow/HiFiGAN boundary. Other VITS-family
    adapters (shami, yourtts, xvits) take inputs the streaming encoder does not, and a
    VitsAdapter subclass such as vits_prior_split reads other graphs, so it does not qualify.
    """
    name = adapter_name(engine)
    return name in list_engines() and type(get_adapter(name)) in (VitsAdapter, VitsStreamingAdapter)


def config_files(engine_params: dict) -> Dict[str, str]:
    """The ``*_path`` values of a config's ``engine_params`` that are relative to the config folder."""
    return {key: value for key, value in engine_params.items()
            if key.endswith("_path") and isinstance(value, str) and value and not os.path.isabs(value)}


def streaming_graphs(model_path, config_dict: dict, config_dir: str,
                     engine_params: Optional[dict] = None) -> Tuple[Any, dict, bool]:
    """Give the graph to open, the config ``engine_params`` of a voice, and whether it streams.

    A config names its files (each ``*_path``) relative to its own folder. A voice whose
    config sets ``"streaming": true`` and names no decoder graph gets one: its
    single VITS graph is split into an encoder and a decoder, cached next to
    it, so it can stream with no re-export. A graph that does not split loads
    as a normal voice. The voice streams when its config sets ``"streaming": true``,
    it has a decoder graph, and :func:`splits_to_stream` accepts its engine; it then reads
    the encoder graph through the ``vits_streaming`` adapter.
    """
    params = config_dict.get("engine_params") or {}
    params = {**params, **{key: os.path.join(config_dir, name) for key, name in config_files(params).items()}}
    has_decoder = bool(params.get("decoder_path") or (engine_params or {}).get("decoder_path"))
    if config_dict.get("streaming") and not has_decoder:
        try:
            from phoonnx.engines.vits_split import ensure_split_vits
            model_path, decoder_path = ensure_split_vits(str(model_path))
            params = {**params, "decoder_path": decoder_path}
            has_decoder = True
        except Exception as e:
            LOG.warning(f"Streaming requested but auto-split of '{model_path}' failed ({e}); "
                        f"loading as a normal single-graph voice.")
    streams = bool(config_dict.get("streaming")) and has_decoder and splits_to_stream(config_dict.get("engine"))
    return model_path, params, streams


def open_session(model_path, config_path, config_dict: dict, engine_params: Optional[dict],
                 providers: Optional[Sequence[ProviderSpec]],
                 threads: Optional[int]) -> Tuple[onnxruntime.InferenceSession, BaseOnnxAdapter, Any, dict]:
    """Open the graph of a voice: session, adapter, graph path, engine params. Sets the graph paths in *config_dict*."""
    resolved_providers = resolve_providers(providers)
    resolved_threads = resolve_threads(threads)

    model_path, config_params, streams = streaming_graphs(
        model_path, config_dict, os.path.dirname(os.path.abspath(config_path)), engine_params)
    if config_params:
        config_dict["engine_params"] = config_params

    session = make_session(model_path, providers=resolved_providers, threads=resolved_threads)

    # Auto-detect engine adapter from config + session
    adapter = get_adapter("vits_streaming") if streams else detect_engine(config=config_dict, session=session)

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
