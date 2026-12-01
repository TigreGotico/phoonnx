"""
Inference engine registry.

New architectures register themselves here so that TTSVoice can
auto-select the right ONNX adapter at load time.

Usage::

    from phoonnx.engines import get_adapter, detect_engine

    # Auto-detect from config + session
    adapter = detect_engine(config=cfg, session=sess)

    # Or look up by name
    adapter = get_adapter("vits")
"""
import logging
from typing import Any, Dict, List, Optional, Type

import onnxruntime

from phoonnx.engines.base import BaseOnnxAdapter

LOG = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Registry
# ------------------------------------------------------------------

_REGISTRY: Dict[str, Type[BaseOnnxAdapter]] = {}
_DETECT_ORDER: List[str] = []
_PRIORITIES: Dict[str, int] = {}
# Engines that a config can name but that have no adapter: never fall back to VITS.
_TRAINING_ONLY = {"phonevits"}


def register_engine(
    name: str,
    adapter_cls: Type[BaseOnnxAdapter],
    *,
    detect_priority: int = 100,
) -> None:
    """
    Register an inference adapter class under *name*.

    Parameters
    ----------
    name : str
        Short identifier (e.g. ``"vits"``, ``"optispeech"``).
    adapter_cls : Type[BaseOnnxAdapter]
        The adapter class (not an instance).
    detect_priority : int
        Lower = checked first during auto-detection.  Default 100.
    """
    _REGISTRY[name] = adapter_cls
    _PRIORITIES[name] = detect_priority
    _DETECT_ORDER.clear()
    _DETECT_ORDER.extend(
        sorted(_REGISTRY, key=lambda n: _PRIORITIES.get(n, 100))
    )
    LOG.debug("Registered inference engine %r (priority %d)", name, detect_priority)


def get_adapter(name: str) -> BaseOnnxAdapter:
    """
    Return a *new instance* of the adapter registered under *name*.

    Raises ``KeyError`` if the name is unknown.
    """
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown inference engine {name!r}. "
            f"Registered engines: {list(_REGISTRY)}"
        )
    return _REGISTRY[name]()


def detect_engine(
    config: Optional[Dict[str, Any]] = None,
    session: Optional[onnxruntime.InferenceSession] = None,
) -> BaseOnnxAdapter:
    """
    Probe registered adapters and return the first one whose
    ``detect()`` returns ``True``.

    Falls back to the VITS adapter if nothing matches (since it is the
    most common engine in the phoonnx ecosystem).
    """
    # A voice that names its engine is authoritative. The heuristic probes below
    # exist to identify a voice that does *not* name one, and must never override
    # a config that does: several adapters share incidental traits (a vocoder
    # path, a language-id input), so a lower-priority adapter can otherwise claim
    # a voice that explicitly asked for another engine.
    named = (config or {}).get("engine")
    named = getattr(named, "value", named)
    if isinstance(named, str) and named.strip().lower() in _REGISTRY:
        name = named.strip().lower()
        LOG.debug("Using the engine named by the voice config: %s", name)
        return _REGISTRY[name]()
    if isinstance(named, str) and named.strip().lower() in _TRAINING_ONLY:
        raise ValueError(f"The {named!r} engine has no inference adapter: "
                         "phoonnx cannot synthesise this voice")

    for name in _DETECT_ORDER:
        cls = _REGISTRY[name]
        try:
            if cls.detect(config=config, session=session):
                LOG.debug("Auto-detected inference engine: %s", name)
                return cls()
        except Exception:
            LOG.debug("detect() failed for %s, skipping", name, exc_info=True)

    # Fallback
    if "vits" in _REGISTRY:
        LOG.warning("No engine matched — falling back to VITS adapter")
        return _REGISTRY["vits"]()

    raise RuntimeError(
        "Could not detect ONNX engine and no fallback available. "
        f"Registered engines: {list(_REGISTRY)}"
    )


def list_engines() -> List[str]:
    """Return the names of all registered inference engines."""
    return list(_REGISTRY)


# ------------------------------------------------------------------
# Built-in registrations
# ------------------------------------------------------------------

def _register_builtins() -> None:
    from phoonnx.engines.vits import VitsAdapter, VitsPriorSplitAdapter
    from phoonnx.engines.vits_streaming import VitsStreamingAdapter
    from phoonnx.engines.shami import ShamiAdapter
    from phoonnx.engines.matcha import MatchaAdapter
    from phoonnx.engines.optispeech import OptiSpeechAdapter
    from phoonnx.engines.glowtts import GlowTTSAdapter
    from phoonnx.engines.mixertts import MixerTTSAdapter
    from phoonnx.engines.fastpitch import FastPitchAdapter
    from phoonnx.engines.styletts2 import StyleTTS2Adapter
    from phoonnx.engines.yourtts import YourTTSAdapter
    from phoonnx.engines.zipvoice import ZipVoiceAdapter
    from phoonnx.engines.f5tts import F5TTSAdapter
    from phoonnx.engines.chatterbox import ChatterboxAdapter
    from phoonnx.engines.supertonic import SuperTonicAdapter
    from phoonnx.engines.neutts import NeuTTSAdapter
    from phoonnx.engines.pockettts import PocketTTSAdapter
    from phoonnx.engines.sparktts import SparkTTSAdapter
    from phoonnx.engines.qwen3tts import Qwen3TTSAdapter
    from phoonnx.engines.libratts import LibraTTSAdapter
    from phoonnx.engines.outetts import OuteTTSAdapter
    from phoonnx.engines.arktts import ArkTTSAdapter
    from phoonnx.engines.omnivoice import OmniVoiceAdapter
    from phoonnx.engines.indic_parler import IndicParlerAdapter
    from phoonnx.engines.llasa import LlasaAdapter
    from phoonnx.engines.orpheus import OrpheusAdapter
    from phoonnx.engines.magpie import MagpieAdapter
    from phoonnx.engines.mosstts import MossTTSNanoAdapter
    from phoonnx.engines.rapido import RapidoAdapter
    from phoonnx.engines.tinyvoca import TinyVocaAdapter
    from phoonnx.engines.xvits import XVitsAdapter
    from phoonnx.engines.pawp import PawpAdapter

    # OptiSpeech shares VITS-like x/x_lengths/scales inputs with Matcha, but has
    # a distinctive metadata + wav/durations output signature — check it first.
    register_engine("optispeech", OptiSpeechAdapter, detect_priority=35)
    register_engine("shami", ShamiAdapter, detect_priority=45)
    # Streaming VITS must be probed *before* the plain VITS adapter: it only
    # matches split models (streaming:true + decoder_path), so it never steals a
    # normal single-graph voice, but a normal VITS voice must not steal a split one.
    register_engine("vits_streaming", VitsStreamingAdapter, detect_priority=48)
    # Prior-split VITS (e.g. Inflect-v2's official duration.onnx/decode.onnx):
    # detected purely by the duration graph's output signature, so it must be
    # probed before the plain single-graph vits adapter.
    register_engine("vits_prior_split", VitsPriorSplitAdapter, detect_priority=49)
    register_engine("vits", VitsAdapter, detect_priority=50)
    # alphacep vosk-tts voices are plain VITS exports (input/input_lengths/
    # scales[/sid]) - VitsAdapter.detect() matches them the same as any other
    # VITS graph. The config loader always names the engine explicitly, so in
    # practice this entry is reached through the named-engine lookup; the
    # priority is still set *after* "vits" (not tied with it) so an anonymous
    # VITS voice's auto-detect is never claimed under the "vosk" name instead.
    register_engine("vosk", VitsAdapter, detect_priority=51)
    register_engine("matcha", MatchaAdapter, detect_priority=40)
    register_engine("glowtts", GlowTTSAdapter, detect_priority=42)
    register_engine("mixertts", MixerTTSAdapter, detect_priority=36)
    register_engine("fastpitch", FastPitchAdapter, detect_priority=34)
    register_engine("styletts2", StyleTTS2Adapter, detect_priority=33)
    register_engine("yourtts", YourTTSAdapter, detect_priority=32)
    register_engine("zipvoice", ZipVoiceAdapter, detect_priority=31)
    register_engine("f5tts", F5TTSAdapter, detect_priority=30)
    register_engine("chatterbox", ChatterboxAdapter, detect_priority=29)
    register_engine("supertonic", SuperTonicAdapter, detect_priority=28)
    # Indic Parler is the only encoder-decoder engine: its prefill graph is the
    # only one that takes codec_input_ids + prompt_input_ids + encoder_hidden_states
    # together, so it is probed early and can never steal another engine's model.
    register_engine("indic_parler", IndicParlerAdapter, detect_priority=18)
    register_engine("neutts", NeuTTSAdapter, detect_priority=27)
    register_engine("pockettts", PocketTTSAdapter, detect_priority=26)
    register_engine("sparktts", SparkTTSAdapter, detect_priority=25)
    register_engine("qwen3tts", Qwen3TTSAdapter, detect_priority=24)
    # authoritative-only: detect() requires engine="libratts"
    register_engine("libratts", LibraTTSAdapter, detect_priority=24)
    register_engine("outetts", OuteTTSAdapter, detect_priority=23)
    register_engine("arktts", ArkTTSAdapter, detect_priority=22)
    register_engine("omnivoice", OmniVoiceAdapter, detect_priority=21)
    register_engine("llasa", LlasaAdapter, detect_priority=15)
    register_engine("orpheus", OrpheusAdapter, detect_priority=14)
    register_engine("magpie", MagpieAdapter, detect_priority=19)
    # tiny-voca is the only graph that takes a stress input beside its tokens.
    register_engine("tinyvoca", TinyVocaAdapter, detect_priority=20)
    # MOSS-TTS-Nano is authoritative-only: detect() requires an explicit
    # engine="mosstts" in the voice config, so its priority among the
    # heuristic-probed engines above is irrelevant.
    register_engine("mosstts", MossTTSNanoAdapter, detect_priority=20)
    # Rápido is authoritative-only too: detect() requires engine="rapido".
    register_engine("rapido", RapidoAdapter, detect_priority=37)
    # x-vits is the only voice whose primary graph is an encoder taking ids + lengths and
    # giving x + x_mask; its other four graphs load from engine_params.
    register_engine("xvits", XVitsAdapter, detect_priority=38)
    # PAWP-TTS is the only encoder with the inputs lang_ids, stress_ids and boundary_flags.
    register_engine("pawp", PawpAdapter, detect_priority=39)


_register_builtins()
