"""The lines that open an ONNX graph and feed it, and the synthesis parameters."""
from typing import Any, Dict, Optional, Tuple

from .common import UnsupportedExample


def feed(name: str, value: str) -> str:
    return f'    "{name}": {value},'


def speaker(config: Dict[str, Any]) -> str:
    speakers = int(config.get("num_speakers") or 1)
    names = list(config.get("speaker_id_map") or {})
    named = f" ({', '.join(names[:3])}{', ...' if len(names) > 3 else ''})" if names else ""
    return f"speaker 0 of {speakers}{named}" if speakers > 1 else "the only speaker"


def inputs(files: Dict[str, Any], key: str = "inputs") -> Dict[str, int]:
    names = files.get(key)
    if not names:
        raise UnsupportedExample(f"files[{key!r}] does not name the graph's inputs")
    return names


def check(inputs: Dict[str, int], known: Tuple[str, ...], engine: str) -> None:
    unknown = sorted(set(inputs) - set(known))
    if unknown:
        raise UnsupportedExample(f"{engine} graph inputs {unknown} have no template")


def params(config: Dict[str, Any], defaults: Dict[str, Any], speed_key: str = "",
            speed_is_rate: bool = False) -> Dict[str, Any]:
    """The synthesis parameters phoonnx gives an engine: its *defaults*, the config's scales, then ``engine_params``.

    An engine with a speed key of its own (``speed_key``) gets it from the config's ``length_scale``:
    ``1 / length_scale`` when the engine reads a rate, else ``length_scale``. ``engine_params`` wins.
    """
    inference = config.get("inference") or {}
    engine_params = {key: value for key, value in (config.get("engine_params") or {}).items() if value is not None}
    scales = {"noise_scale": inference.get("noise_scale"), "length_scale": inference.get("length_scale"),
              "noise_w_scale": inference.get("noise_w")}
    params = {**defaults, **{k: v for k, v in scales.items() if v is not None}, **engine_params}
    length_scale = scales["length_scale"]
    if speed_key and length_scale is not None and speed_key not in engine_params:
        params[speed_key] = 1.0 / length_scale if speed_is_rate else length_scale
    return params


def session(name: str, file: str, repo: Optional[str] = None) -> str:
    source = f'"{repo}"' if repo else "repo"
    return f'{name} = onnxruntime.InferenceSession(hf_hub_download({source}, "{file}"))'
