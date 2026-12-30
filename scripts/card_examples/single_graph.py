"""The run lines of the voices that a voice config describes: VITS and StyleTTS2, and the dispatch."""
from typing import Any, Dict, Optional

from phoonnx.engines import get_adapter

from . import graph, mel
from .common import UnsupportedExample


def run(engine: str, config: Dict[str, Any], files: Dict[str, Any], pad: Optional[str]) -> str:
    """The lines that run the graphs and leave the waveform in ``audio``."""
    model = files.get("model", "model.onnx")
    if files.get("decode"):
        return _vits_prior_split(config, files)
    inputs = graph.inputs(files)
    if engine in ("piper", "coqui", "phoonnx", "transformers"):
        return _vits(config, model, inputs, engine)
    if engine == "shami":
        graph.check(inputs, ("phoneme_ids", "phoneme_lengths", "language_ids", "speaker_id"), engine)
        feeds = [graph.feed("phoneme_ids", "np.array([ids], dtype=np.int64)"),
                 graph.feed("phoneme_lengths", "np.array([len(ids)], dtype=np.int64)"),
                 graph.feed("language_ids", "np.array([language_ids], dtype=np.int64)")]
        if "speaker_id" in inputs:
            feeds.append(graph.feed("speaker_id", "np.array([0], dtype=np.int64)") + f"  # {graph.speaker(config)}")
        return "\n".join([graph.session("session", model), "# the noise and speed scales are fixed in this graph",
                          "audio = session.run(None, {", *feeds, "})[0].squeeze()"])
    if engine == "optispeech":
        graph.check(inputs, ("x", "x_lengths", "scales", "sids", "lids"), engine)
        params = graph.params(config, {"d_factor": 1.0, "p_factor": 1.0, "e_factor": 1.0}, "d_factor")
        factors = [params[k] for k in ("d_factor", "p_factor", "e_factor")]
        feeds = [graph.feed("x", "np.array([ids], dtype=np.int64)"),
                 graph.feed("x_lengths", "np.array([len(ids)], dtype=np.int64)"),
                 graph.feed("scales", f"np.array({factors}, dtype=np.float32)") + "  # duration, pitch and energy"]
        if "sids" in inputs:
            feeds.append(graph.feed("sids", "np.array([0], dtype=np.int64)") + f"  # {graph.speaker(config)}")
        if "lids" in inputs:
            feeds.append(graph.feed("lids", "np.array([0], dtype=np.int64)"))
        return "\n".join([graph.session("session", model), "audio = session.run(None, {", *feeds, "})[0].squeeze()"])
    if engine == "styletts2":
        return _styletts2(config, files, model, inputs, pad)
    if engine == "glowtts":
        return mel.glowtts(config, model, inputs) + "\n\n" + mel.vocoder(files.get("vocoder"), mel.denoise(config, False))
    if engine == "matcha":
        return mel.matcha(config, files, model, inputs)
    if engine in ("mixertts", "fastpitch"):
        return mel.mixertts(config, model, inputs) + "\n\n" + mel.vocoder(files.get("vocoder"), mel.denoise(config, False))
    raise UnsupportedExample(f"no template for the {engine} engine")


def _vits(config: Dict[str, Any], model: str, inputs: Dict[str, int], engine: str) -> str:
    graph.check(inputs, ("input", "input_lengths", "scales", "sid", "langid", "x", "x_length", "noise_scale",
                    "length_scale", "noise_scale_w", "input_ids", "attention_mask"), engine)
    params = graph.params(config, get_adapter("vits").default_params())
    noise, length, noise_w = params["noise_scale"], params["length_scale"], params["noise_w_scale"]
    lines = [graph.session("session", model)]
    if "scales" in inputs or "noise_scale" in inputs:
        lines.append(f'noise_scale, length_scale, noise_w = {noise}, {length}, {noise_w}  # config.json "inference"')
    else:
        lines.append("# the noise and speed scales are fixed in this graph")
    lines.append("audio = session.run(None, {")
    if "input" in inputs:
        lines += [graph.feed("input", "np.array([ids], dtype=np.int64)"),
                  graph.feed("input_lengths", "np.array([len(ids)], dtype=np.int64)")]
    elif "x" in inputs:
        lines += [graph.feed("x", "np.array([ids], dtype=np.int64)"), graph.feed("x_length", "np.array([len(ids)], dtype=np.int64)")]
    else:
        lines.append(graph.feed("input_ids", "np.array([ids], dtype=np.int64)"))
        if "attention_mask" in inputs:
            lines.append(graph.feed("attention_mask", "np.ones((1, len(ids)), dtype=np.int64)"))
    if "scales" in inputs:
        scales = "[noise_scale, length_scale, noise_w]"
        lines.append(graph.feed("scales", f"np.array({f'[{scales}]' if inputs['scales'] >= 2 else scales}, dtype=np.float32)"))
    for name, value in (("noise_scale", "noise_scale"), ("length_scale", "length_scale"), ("noise_scale_w", "noise_w")):
        if name in inputs:
            lines.append(graph.feed(name, f"np.array([{value}], dtype=np.float32)"))
    if "sid" in inputs:
        lines.append(graph.feed("sid", "np.array([0], dtype=np.int64)") + f"  # {graph.speaker(config)}")
    if "langid" in inputs:
        lines.append(graph.feed("langid", "np.array([0], dtype=np.int64)") + "  # language 0")
    lines.append("})[0].squeeze()")
    return "\n".join(lines)


def _vits_prior_split(config: Dict[str, Any], files: Dict[str, Any]) -> str:
    params = graph.params(config, get_adapter("vits_prior_split").default_params())
    noise, length = params["noise_scale"], params["length_scale"]
    return "\n".join([
        graph.session("duration", files.get("model", "duration.onnx")),
        graph.session("decode", files["decode"]),
        f"noise_scale, length_scale = {noise}, {length}",
        'm_p_exp, logs_p_exp, y_mask = duration.run(["m_p_exp", "logs_p_exp", "y_mask"], {',
        graph.feed("tokens", "np.array([ids], dtype=np.int64)"),
        graph.feed("lengths", "np.array([len(ids)], dtype=np.int64)"),
        graph.feed("length_scale", "np.array(length_scale, dtype=np.float32)"),
        "})",
        "# the prior noise is drawn outside the graph: a fixed seed gives the same audio each run",
        "zp_noise = np.random.default_rng(0).standard_normal(m_p_exp.shape).astype(np.float32)",
        'audio = decode.run(["waveform"], {',
        '    "m_p_exp": m_p_exp, "logs_p_exp": logs_p_exp, "y_mask": y_mask, "zp_noise": zp_noise,',
        graph.feed("noise_scale", "np.array(noise_scale, dtype=np.float32)"),
        "})[0].reshape(-1)"])


def _styletts2(config: Dict[str, Any], files: Dict[str, Any], model: str, inputs: Dict[str, int],
               pad: Optional[str]) -> str:
    graph.check(inputs, ("input_ids", "tokens", "attention_mask", "style", "speed"), "styletts2")
    lines = [graph.session("session", model)]
    if "style" in inputs:
        if not files.get("style"):
            raise UnsupportedExample("a StyleTTS2 graph with a style input, and no style file")
        source = f'"{files["style"]["repo"]}"' if files["style"].get("repo") else "repo"
        lines += [f'style = np.fromfile(hf_hub_download({source}, "{files["style"]["file"]}"), dtype=np.float32)'
                  ".reshape(-1, 256)",
                  "style_row = style[min(len(ids), len(style) - 1)][None]  # the row for this many ids"]
    lines.append(f'pad = id_map["{pad}"]' if pad else "pad = 0")
    if "style" in inputs:
        lines.append("padded = [pad] + ids + [pad] * (len(style) > 1)  # a pack of several style rows pads both ends")
    else:
        lines.append("padded = [pad] + ids")
    name = "input_ids" if "input_ids" in inputs else "tokens"
    lines += ["audio = session.run(None, {", graph.feed(name, "np.array([padded], dtype=np.int64)")]
    if "attention_mask" in inputs:
        lines.append(graph.feed("attention_mask", "np.ones((1, len(padded)), dtype=np.int32)"))
    if "style" in inputs:
        lines.append(graph.feed("style", "style_row"))
    lines += [graph.feed("speed", f'np.array([{graph.params(config, {"speed": 1.0}, "speed", True)["speed"]}], dtype=np.float32)'),
              "})[0].squeeze()"]
    return "\n".join(lines)
