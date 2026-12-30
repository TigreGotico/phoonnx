"""The SuperTonic example."""
import json
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


_SUPERTONIC_IO = {"duration_predictor_path": ({"text_ids", "style_dp", "text_mask"}, None),
                  "text_encoder_path": ({"text_ids", "style_ttl", "text_mask"}, None),
                  "model": ({"noisy_latent", "text_emb", "style_ttl", "text_mask", "latent_mask", "current_step",
                             "total_step"}, None),
                  "vocoder_path": ({"latent"}, None)}


_SUPERTONIC_LANGS = ("en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
                     "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na")


def supertonic(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    for key, (inputs, _) in _SUPERTONIC_IO.items():
        if key not in files:
            raise UnsupportedExample(f"a SuperTonic voice with no {key}")
        if "inputs" in files[key] and set(files[key]["inputs"]) != inputs:
            raise UnsupportedExample(f"SuperTonic {key} names {sorted(files[key]['inputs'])}")
    for key in ("tts_config_path", "unicode_indexer_path", "style_path"):
        if key not in files:
            raise UnsupportedExample(f"a SuperTonic voice with no {key}")
    lang = (config.get("lang") or "en").split("-")[0].lower()
    if lang not in _SUPERTONIC_LANGS:
        raise UnsupportedExample(f"SuperTonic was not trained on {lang}")
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {lang}'
    graphs = ",\n    ".join(f'"{files[k]["file"]}"' for k in ("duration_predictor_path", "text_encoder_path", "model",
                                                          "vocoder_path"))
    return "\n".join([
        "# pip install onnxruntime numpy huggingface_hub",
        "import json",
        "import re",
        "import unicodedata",
        "import wave",
        "",
        "import numpy as np",
        "import onnxruntime",
        "from huggingface_hub import hf_hub_download",
        "",
        f'repo = "{repo_id}"',
        f"tts = json.load(open({hub(files['tts_config_path'], repo_id)}))",
        f"indexer = json.load(open({hub(files['unicode_indexer_path'], repo_id)}))"
        "  # the token id of each codepoint, -1 for none",
        "# the speaker is a fixed style; voice_styles/ holds the others (F1-F5, M1-M5)",
        f"style = json.load(open({hub(files['style_path'], repo_id)}))",
        "style_ttl, style_dp = (np.array(style[k][\"data\"], dtype=np.float32).reshape(1, *style[k][\"dims\"][1:])",
        "                       for k in (\"style_ttl\", \"style_dp\"))",
        "duration_predictor, text_encoder, vector_estimator, vocoder = (",
        "    onnxruntime.InferenceSession(hf_hub_download(repo, f)) for f in (",
        f"    {graphs}))",
        "",
        f"text = {sentence}",
        f'lang = "{lang}"',
        "# phoonnx also drops emoji and maps dashes and curly quotes; a plain sentence has none",
        'text = re.sub(r"\\s+", " ", unicodedata.normalize("NFKD", text)).strip()',
        "if not re.search(r\"[.!?;:,'\\\")\\]}…。』】〉》›»]$\", text):",
        '    text += "."',
        'ids = [indexer[ord(c)] for c in f"<{lang}>{text}</{lang}>" if ord(c) < len(indexer) and indexer[ord(c)] >= 0]',
        "text_ids, text_mask = np.array([ids], dtype=np.int64), np.ones((1, 1, len(ids)), dtype=np.float32)",
        "",
        "speed, total_step, seed = 1.05, 8, 0",
        'duration = duration_predictor.run(None, {"text_ids": text_ids, "style_dp": style_dp, "text_mask": text_mask})[0]',
        "seconds = float((duration / speed).reshape(-1)[0])",
        'text_emb = text_encoder.run(None, {"text_ids": text_ids, "style_ttl": style_ttl, "text_mask": text_mask})[0]',
        "",
        "# flow matching: start from noise as long as the predicted duration, then 8 steps",
        'rate, chunk = tts["ae"]["sample_rate"], tts["ae"]["base_chunk_size"] * tts["ttl"]["chunk_compress_factor"]',
        "frames = max((max(int(seconds * rate), 1) + chunk - 1) // chunk, 1)",
        'channels = tts["ttl"]["latent_dim"] * tts["ttl"]["chunk_compress_factor"]',
        "latent = np.random.default_rng(seed).standard_normal((1, channels, frames)).astype(np.float32)",
        "for step in range(total_step):",
        "    latent = vector_estimator.run(None, {",
        '        "noisy_latent": latent, "text_emb": text_emb, "style_ttl": style_ttl, "text_mask": text_mask,',
        '        "latent_mask": np.ones((1, 1, frames), dtype=np.float32),',
        '        "current_step": np.array([step], dtype=np.float32), "total_step": np.array([total_step], dtype=np.float32),',
        "    })[0]",
        'audio = vocoder.run(None, {"latent": latent})[0].reshape(-1)',
        "",
        write_wav("rate")])
