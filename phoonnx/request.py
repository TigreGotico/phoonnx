"""The engine request of one id sequence: what ``BaseOnnxAdapter.synthesize`` reads.

Later layers of the parameters win: the adapter's defaults, the config's ``inference`` block,
``engine_params``, the call's scales, then its ``extra``. An unset scale is skipped, and a
``None`` in ``engine_params`` or ``extra`` wins. The speed keys of the engine, the reference
clip, ``exaggeration``, ``temperature`` and ``top_p`` are set on top of that. ``defaults`` is ``adapter.default_params()``, which the voice reads once. ``model_path``
names the voice in an error.
"""
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import onnxruntime

from phoonnx.config import SpeakerReference, SynthesisConfig, VoiceConfig, spoken_lang_id
from phoonnx.engines.base import AdapterSynthesisRequest, BaseOnnxAdapter
from phoonnx.reference_audio import load_reference_audio
from phoonnx.ssml.pieces import Piece


def _voice_name(model_path: Optional[str]) -> str:
    return Path(model_path).stem if model_path else "<voice>"


def voice_params(config: VoiceConfig, defaults: Mapping[str, Any]) -> Dict[str, Any]:
    """The voice's own engine parameters before a call: the adapter's defaults, then the
    config's ``inference`` block, then ``engine_params``. An unset ``inference`` scale is
    skipped; a ``None`` in ``engine_params`` wins."""
    inference = {"noise_scale": config.noise_scale,
                 "length_scale": config.length_scale,
                 "noise_w_scale": config.noise_w_scale}
    return {**defaults,
            **{key: value for key, value in inference.items() if value is not None},
            **config.engine_params}


def call_params(config: VoiceConfig, defaults: Mapping[str, Any],
                syn_config: SynthesisConfig) -> Dict[str, Any]:
    """:func:`voice_params`, then the call's scales, then its ``extra``. An unset scale is
    skipped; a ``None`` in ``extra`` wins."""
    scales = {"noise_scale": syn_config.noise_scale,
              "length_scale": syn_config.length_scale,
              "noise_w_scale": syn_config.noise_w_scale}
    return {**voice_params(config, defaults),
            **{key: value for key, value in scales.items() if value is not None},
            **syn_config.extra}


def speaker_id(config: VoiceConfig, adapter: BaseOnnxAdapter, speaker: Optional[Union[int, str]],
               model_path: Optional[str] = None) -> Optional[Union[int, str]]:
    """The speaker that the engine gets: the id of a name in the voice's
    ``speaker_id_map``, or else *speaker* as it is. An engine with its own
    speaker names, such as Magpie, reads a name that the map lacks.

    Raises:
        ValueError: If *speaker* is a name that the map lacks and the engine has no
            speaker names of its own.
    """
    if isinstance(speaker, str):
        if speaker in config.speaker_id_map:
            return int(config.speaker_id_map[speaker])
        # A digit string is an id, which the engine reads with int().
        if not adapter.SPEAKER_NAMES and not speaker.isdigit():
            raise ValueError(f"voice {_voice_name(model_path)} has no speaker {speaker!r}. "
                             f"Its speakers are: {sorted(config.speaker_id_map)}")
    return speaker


def language_id(config: VoiceConfig, language: Optional[Union[int, str]],
                model_path: Optional[str] = None) -> Optional[Union[int, str]]:
    """The language that the engine gets: the id of a code in the voice's
    ``lang_id_map``, or else *language* as it is. A code on a voice with no map
    gives ``None``, because the code then only sets the text-stage language.

    Raises:
        ValueError: If *language* is a code that a multilingual voice does not speak.
    """
    if not isinstance(language, str):
        return language
    language_id = spoken_lang_id(config.lang_id_map, language)
    if language_id is None and config.lang_id_map:
        raise ValueError(f"voice {_voice_name(model_path)} has no language {language!r}. "
                         f"Its languages are: {sorted(config.lang_id_map)}")
    return language_id


def _pitch_speaker(config: VoiceConfig, adapter: BaseOnnxAdapter,
                   syn_config: SynthesisConfig) -> Optional[int]:
    """The speaker id a call resolves to, as :func:`build_request` resolves it: the call's
    speaker (a name through the voice's ``speaker_id_map``), else the voice's default on a
    multi-speaker voice. ``None`` when there is none, which the engine reads as speaker 0:
    a single-speaker voice, a multi-speaker voice without a default, or a name only the
    engine knows."""
    try:
        speaker = speaker_id(config, adapter, syn_config.speaker)
    except ValueError:
        return None
    if speaker is None and config.num_speakers > 1:
        speaker = config.default_speaker_id
    try:
        return None if speaker is None else int(speaker)
    except (TypeError, ValueError):
        return None


def native_pitch(config: VoiceConfig, adapter: BaseOnnxAdapter, session: onnxruntime.InferenceSession,
                 piece: Piece, base: SynthesisConfig,
                 defaults: Mapping[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """The engine's own pitch keys for a piece's ``<prosody pitch>`` and ``range``, and
    whether they make the pitch shift (else it is left to the finished audio).

    The keys build on the engine's defaults, the voice's ``engine_params``, then the call's
    ``extra``. The range is applied first, then
    the shift. The part of the pitch that ``vocal-tract-length`` asks for is never sent to
    the engine: it moves the formants too, which only the audio shift does.
    """
    # pitch and tract are each within +-12 st, so their difference can reach 24
    semitones = max(-12.0, min(12.0, piece.pitch - piece.tract))
    pitch_range = piece.pitch_range
    if not semitones and pitch_range == 1.0:
        return {}, False
    # Not call_params(): the pitch hooks get no inference block and no call scales.
    params = {**defaults,
              **config.engine_params, **base.extra}
    speaker = _pitch_speaker(config, adapter, base)
    keys: Dict[str, Any] = {}
    if pitch_range != 1.0:
        ranged = adapter.pitch_range_params(pitch_range, params, session, speaker)
        if isinstance(ranged, Mapping):
            keys.update(ranged)
            params.update(ranged)
    shifted = False
    if semitones:
        shift = adapter.pitch_shift_params(semitones, params, session, speaker)
        if isinstance(shift, Mapping) and shift:
            keys.update(shift)
            shifted = True
    return keys, shifted


def _set_speed_keys(config: VoiceConfig, adapter: BaseOnnxAdapter, params: Dict[str, Any],
                    voice_length: Any, syn_config: SynthesisConfig) -> None:
    """Set the engine's own speed keys in *params* from its length scale."""
    # An engine with a speed key of its own gets it from the length scale,
    # unless the voice config or the call names that key itself. A call that
    # changes the length scale (an SSML rate, or a length_scale of its own)
    # still scales a speed the voice config names: the configured speed is the
    # voice's normal pace, and the call's change is relative to the voice's own
    # length scale. A speed the call names wins outright.
    if "length_scale" in params:
        named, extra = config.engine_params, syn_config.extra
        own = adapter.length_scale_params(params["length_scale"])
        params.update({key: value for key, value in own.items()
                       if key not in named and key not in extra})
        base = 1.0 if voice_length is None else voice_length
        if params["length_scale"] != base:
            normal = adapter.length_scale_params(base)
            params.update({key: float(named[key]) * value / normal[key]
                           for key, value in own.items()
                           if key in named and key not in extra and normal.get(key)
                           and isinstance(named[key], (int, float))
                           and not isinstance(named[key], bool)})


def build_request(
        config: VoiceConfig, adapter: BaseOnnxAdapter, phoneme_ids: Sequence[int],
        syn_config: SynthesisConfig, streams: Optional[Mapping[str, Sequence[int]]] = None,
        text: Optional[str] = None, *, defaults: Mapping[str, Any], model_path: Optional[str] = None,
) -> AdapterSynthesisRequest:
    """The engine request for one id sequence, with the parameters merged from the
    adapter, the voice config and *syn_config*."""
    phoneme_ids_array = np.expand_dims(
        np.array(phoneme_ids, dtype=np.int64), 0
    )
    phoneme_ids_lengths = np.array(
        [phoneme_ids_array.shape[1]], dtype=np.int64
    )
    # The voice's own length scale, before the call changes it
    voice_length = voice_params(config, defaults).get("length_scale")
    params = call_params(config, defaults, syn_config)
    _set_speed_keys(config, adapter, params, voice_length, syn_config)
    # Voice cloning: hand the cloning adapter the reference clip and — for
    # in-context engines (ZipVoice) — the prompt tokens of its transcription.
    reference = syn_config.reference or SpeakerReference()
    if reference.audio is not None:
        params["reference_audio"] = load_reference_audio(reference.audio)
    if syn_config.exaggeration is not None:
        params["exaggeration"] = syn_config.exaggeration
    if syn_config.temperature is not None:
        params["temperature"] = syn_config.temperature
    if syn_config.top_p is not None:
        params["top_p"] = syn_config.top_p

    side_streams = {}
    for name, values in (streams or {}).items():
        if len(values) != len(phoneme_ids):
            raise ValueError(f"side stream {name!r} has {len(values)} values for {len(phoneme_ids)} phoneme ids")
        side_streams[name] = np.array([values], dtype=np.int64)

    speaker = speaker_id(config, adapter, syn_config.speaker, model_path)
    if speaker is None and config.num_speakers > 1:
        speaker = config.default_speaker_id
    language = language_id(config, syn_config.language, model_path)

    return AdapterSynthesisRequest(
        phoneme_ids=phoneme_ids_array,
        phoneme_lengths=phoneme_ids_lengths,
        speaker_id=speaker,
        language_id=language,
        params=params,
        text=text,
        **side_streams,
    )
