"""The run lines of the spectrogram models and their vocoders."""
from typing import Any, Dict, Optional

from phoonnx.engines import get_adapter

from . import graph
from .common import UnsupportedExample


VOCODER_TYPES = ("hifigan", "melgan", "wavenext", "raw", "vocos")


def glowtts(config: Dict[str, Any], model: str, inputs: Dict[str, int]) -> str:
    graph.check(inputs, ("input", "input_lengths", "scales", "sid"), "glowtts")
    params = graph.params(config, get_adapter("glowtts").default_params())
    noise, length = params["noise_scale"], params["length_scale"]
    lines = [graph.session("session", model), f"noise_scale, length_scale = {noise}, {length}",
             "mel = session.run(None, {", graph.feed("input", "np.array([ids], dtype=np.int64)"),
             graph.feed("input_lengths", "np.array([len(ids)], dtype=np.int64)"),
             graph.feed("scales", "np.array([noise_scale, length_scale], dtype=np.float32)")]
    if "sid" in inputs:
        lines.append(graph.feed("sid", "np.array([0], dtype=np.int64)") + f"  # {graph.speaker(config)}")
    lines += ["})[0]",
              "if mel.min() >= -0.5:",
              "    # a Larynx mel is normalised: undo it as Larynx does before its vocoder",
              "    mel = (np.clip(mel, -1.0, 1.0) + 1.0) * 100.0 / 2.0 - 100.0 + 20.0",
              "    mel = np.log(np.clip(np.power(10.0, mel), 1e-5, None))"]
    return "\n".join(lines)


def matcha(config: Dict[str, Any], files: Dict[str, Any], model: str, inputs: Dict[str, int]) -> str:
    graph.check(inputs, ("x", "x_lengths", "scales", "spks"), "matcha")
    outputs = list(files.get("outputs") or [])
    signal = [name for name in outputs if name != "mel_lengths"]
    if len(outputs) != 2 or len(signal) != 1:
        raise UnsupportedExample(f"Matcha outputs {outputs}")
    feeds = [graph.feed("x", "np.array([ids], dtype=np.int64)"), graph.feed("x_lengths", "np.array([len(ids)], dtype=np.int64)"),
             graph.feed("scales", "np.array([temperature, length_scale], dtype=np.float32)")]
    if "spks" in inputs:
        feeds.append(graph.feed("spks", "np.array([0], dtype=np.int64)") + f"  # {graph.speaker(config)}")
    names = ", ".join({"mel_lengths": "mel_lengths", "mel": "mel"}.get(name, "audio") for name in outputs)
    params = graph.params(config, {"temperature": 0.667, "length_scale": 1.0})
    lines = [graph.session("session", model), f"temperature, length_scale = {params['temperature']}, {params['length_scale']}",
             f"{names} = session.run(None, {{", *feeds, "})"]
    if signal[0] != "mel":
        return "\n".join(lines + ["audio = audio.squeeze()  # this export holds its vocoder"])
    lines.append("mel = mel[..., :mel_lengths[0]]")
    return "\n".join(lines) + "\n\n" + vocoder(files.get("vocoder"), denoise(config, True))


def denoise(config: Dict[str, Any], default: bool) -> bool:
    """Whether phoonnx asks the vocoder to denoise; only a Vocos vocoder does it."""
    return bool(graph.params(config, {}).get("denoise", default))


def mixertts(config: Dict[str, Any], model: str, inputs: Dict[str, int]) -> str:
    graph.check(inputs, ("token_ids", "pace", "speaker", "emotion", "pitch_mul", "pitch_add"), "mixertts")
    values = {"pace": "np.array([1.0], dtype=np.float32)", "speaker": "np.array([0], dtype=np.int32)",
              "emotion": "np.array([0], dtype=np.int32)", "pitch_mul": "np.array([1.0], dtype=np.float32)",
              "pitch_add": "np.array([0.0], dtype=np.float32)"}
    feeds = [graph.feed("token_ids", "np.array([ids], dtype=np.int64)")]
    feeds += [graph.feed(name, value) + (f"  # {graph.speaker(config)}" if name == "speaker" else "")
              for name, value in values.items() if name in inputs]
    return "\n".join([graph.session("session", model), "mel = session.run(None, {", *feeds, "})[0]"])


def vocoder(vocoder: Optional[Dict[str, Any]], denoise: bool) -> str:
    if not vocoder:
        raise UnsupportedExample("a spectrogram model with no vocoder")
    kind = vocoder.get("type")
    if kind not in VOCODER_TYPES:
        raise UnsupportedExample(f"no template for the {kind} vocoder")
    names = list(graph.inputs(vocoder))
    config = vocoder.get("config") or {}
    lines = ["# the vocoder turns the spectrogram into audio", graph.session("vocoder", vocoder["file"], vocoder.get("repo"))]
    if config.get("stats_norm") and config.get("mel_mean") is not None:
        config_file = vocoder["file"].rsplit("/", 1)[0] + "/vocoder.json" if "/" in vocoder["file"] else "vocoder.json"
        source = f'"{vocoder["repo"]}"' if vocoder.get("repo") else "repo"
        lines += [f'vocoder_config = json.load(open(hf_hub_download({source}, "{config_file}")))',
                  'mean, std = (np.array(vocoder_config[k], dtype=np.float32)[None, :, None] for k in ("mel_mean", "mel_std"))',
                  "mel = (mel - mean) / std  # this vocoder reads a standardised mel"]
    if kind != "vocos":
        # a vocoder that gives the waveform does not denoise: phoonnx feeds 0 to each input after the mel
        feeds = ", ".join([f'"{names[0]}": mel'] + [f'"{n}": np.array([0.0], dtype=np.float32)' for n in names[1:]])
        return "\n".join(lines + [f"audio = vocoder.run(None, {{{feeds}}})[0].squeeze()"])
    init = (config.get("feature_extractor") or {}).get("init_args") or {}
    n_fft, hop = config.get("n_fft", init.get("n_fft", 1024)), config.get("hop_length", init.get("hop_length", 256))
    lines += [f'mag, x, y = vocoder.run(None, {{"{names[0]}": mel}})',
              "spectrum = (mag * (x + 1j * y))[0]  # Vocos gives the STFT, not the waveform"]
    if denoise:
        lines += ["# take away a little of the spectrum the vocoder gives for silence",
                  f'mag, x, y = vocoder.run(None, {{"{names[0]}": np.zeros_like(mel)}})',
                  "bias = np.abs(mag * (x + 1j * y))[0]",
                  "spectrum = np.clip(np.abs(spectrum) - bias * 0.0025, 0.0, None) * np.exp(1j * np.angle(spectrum))"]
    lines += [f"n_fft, hop = {n_fft}, {hop}",
              "window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)",
              "frames = np.fft.irfft(spectrum, n=n_fft, axis=0) * window[:, None]",
              "audio = np.zeros((frames.shape[1] - 1) * hop + n_fft)",
              "envelope = np.zeros_like(audio)",
              "for t in range(frames.shape[1]):  # overlap-add inverse STFT",
              "    audio[t * hop:t * hop + n_fft] += frames[:, t]",
              "    envelope[t * hop:t * hop + n_fft] += window ** 2",
              "audio = (audio / np.maximum(envelope, 1e-11))[n_fft // 2:-(n_fft // 2)]"]
    return "\n".join(lines)
