"""What a voice load settles before the session opens: the adapter name, the files of the config, and the graph to open."""
import os
from typing import Any, Dict, Optional, Tuple

from phoonnx.config import VoiceConfig
from phoonnx.engines import get_adapter, list_engines
from phoonnx.engines.base import BaseOnnxAdapter
from phoonnx.engines.vits import VitsAdapter
from phoonnx.engines.vits_streaming import VitsStreamingAdapter
from phoonnx.errors import VoiceLoadError
from phoonnx.tokenizer import TTSTokenizer
from phoonnx.util import LOG

# config formats whose voices are single VITS graphs, read by the vits adapter
_VITS_FORMATS = ("piper", "mimic3", "coqui", "phoonnx", "transformers")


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
