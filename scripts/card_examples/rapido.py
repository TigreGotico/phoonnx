"""The Rápido example."""
import json
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


_RAPIDO_IO = {"model": ({"x", "condition", "t", "guidance"}, {"velocity"}),
              "text_encoder_path": ({"ids"}, {"features", "durations"}),
              "aligner_path": ({"features", "durations", "word", "word_start", "frame_word", "frame_pos", "speaker"},
                               {"condition"}),
              "decoder_path": ({"latents"}, {"audio"})}


def rapido(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    for key, (inputs, outputs) in _RAPIDO_IO.items():
        if key not in files:
            raise UnsupportedExample(f"a Rápido voice with no {key}")
        if "inputs" in files[key] and (set(files[key]["inputs"]) != inputs or set(files[key]["outputs"]) != outputs):
            raise UnsupportedExample(f"Rápido {key} names {sorted(files[key]['inputs'])}")
    if "config" not in files:
        raise UnsupportedExample("a Rápido voice with no config.json")
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {config.get("lang")}'
    return "\n".join([
        "# pip install onnxruntime numpy huggingface_hub",
        "import json",
        "import unicodedata",
        "import wave",
        "",
        "import numpy as np",
        "import onnxruntime",
        "from huggingface_hub import hf_hub_download",
        "",
        f'repo = "{repo_id}"',
        f"config = json.load(open({hub(files['config'], repo_id)}, encoding=\"utf-8\"))",
        "text_encoder, aligner, model, decoder = (onnxruntime.InferenceSession(hf_hub_download(repo, f)) for f in (",
        f'    "{files["text_encoder_path"]["file"]}", "{files["aligner_path"]["file"]}", '
        f'"{files["model"]["file"]}", "{files["decoder_path"]["file"]}"))',
        "",
        f"text = {sentence}",
        "id_map = config[\"phoneme_id_map\"]  # one id per letter, space and punctuation mark",
        'ids = [id_map[c] for c in unicodedata.normalize("NFC", " ".join(text.lower().split())) if c in id_map]',
        "features, durations = text_encoder.run(None, {\"ids\": np.array([ids], dtype=np.int64)})",
        "",
        "# each letter belongs to a word; a space or a clause mark ends the word",
        'is_boundary = np.isin(ids, [id_map[c] for c in " .?!,:;" if c in id_map])',
        "starts = ~is_boundary & np.concatenate([[True], is_boundary[:-1]])",
        "word = np.maximum(np.cumsum(starts) - 1, 0)",
        "word_start = np.concatenate([[0], np.flatnonzero(starts)[1:]])[word]",
        "totals = np.zeros(word.max() + 1, dtype=np.float32)",
        "np.add.at(totals, word, durations[0])",
        "counts = np.clip(np.round(totals), 1, 250).astype(np.int64)  # frames per word, at 25 frames a second",
        "frame_word = np.repeat(np.arange(len(counts)), counts)",
        "frame_pos = (np.arange(len(frame_word)) - (np.cumsum(counts) - counts)[frame_word]) / counts[frame_word]",
        "condition = aligner.run(None, {",
        '    "features": features, "durations": durations, "word": word[None], "word_start": word_start[None],',
        '    "frame_word": frame_word[None], "frame_pos": frame_pos[None].astype(np.float32),',
        f'    "speaker": np.array([0], dtype=np.int64),  # speaker 0 of {config.get("num_speakers", 42)}'
        ' in config.json "speaker_id_map"',
        "})[0]",
        "",
        "# flow matching: 8 midpoint steps from noise (t=0) to the latents (t=1)",
        "steps, guidance, seed = 8, 4.0, 0",
        "mean, std = (np.array(config[\"engine_params\"][k], dtype=np.float32) for k in (\"latent_mean\", \"latent_std\"))",
        "x = np.random.default_rng(seed).standard_normal((1, len(frame_word), len(mean))).astype(np.float32)",
        "",
        "",
        "def velocity(x, t):",
        "    return model.run(None, {\"x\": x, \"condition\": condition, \"t\": np.array([t], dtype=np.float32),",
        "                            \"guidance\": np.array([guidance], dtype=np.float32)})[0]",
        "",
        "",
        "times = np.linspace(0.0, 1.0, steps + 1).astype(np.float32)",
        "for a, b in zip(times[:-1], times[1:]):",
        "    x = x + (b - a) * velocity(x + (b - a) / 2 * velocity(x, a), (a + b) / 2)",
        "",
        "latents = (x[0] * std + mean).T[None].astype(np.float32)",
        "audio = decoder.run(None, {\"latents\": latents})[0].reshape(-1)",
        "",
        write_wav('config["audio"]["sample_rate"]')])
