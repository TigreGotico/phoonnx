"""The Indic Parler example."""
import json
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


_PARLER_FEEDS = {"text_encoder_path": {"input_ids", "attention_mask"},
                 "model": {"codec_input_ids", "prompt_input_ids", "encoder_hidden_states", "encoder_attention_mask"},
                 "decoder_decode_path": {"codec_input_ids", "encoder_attention_mask"},
                 "dac_decoder_path": {"audio_codes"}}


def indic_parler(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    for key, names in _PARLER_FEEDS.items():
        if key not in files:
            raise UnsupportedExample(f"an Indic Parler voice with no {key}")
        if "inputs" in files[key] and not names <= set(files[key]["inputs"]):
            raise UnsupportedExample(f"Indic Parler {files[key]['file']} has inputs {sorted(files[key]['inputs'])}")
    if "inputs" in files["decoder_decode_path"]:
        past = {n for n in files["decoder_decode_path"]["inputs"] if n.startswith("past_key_values.")}
        if set(files["decoder_decode_path"]["inputs"]) - past - _PARLER_FEEDS["decoder_decode_path"]:
            raise UnsupportedExample("the Indic Parler decode graph takes inputs the example does not feed")
    for key in ("prompt_tokenizer_path", "description_tokenizer_path"):
        if key not in files:
            raise UnsupportedExample(f"an Indic Parler voice with no {key}")
    options = config.get("engine_options") or {}
    if not options.get("description"):
        raise UnsupportedExample("an Indic Parler voice with no description")
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {config.get("lang")}'
    return "\n".join([
        '# pip install onnxruntime numpy huggingface_hub "tokenizers>=1.0"',
        "import wave",
        "",
        "import numpy as np",
        "import onnxruntime",
        "from huggingface_hub import hf_hub_download",
        "from tokenizers import Tokenizer",
        "",
        f'repo = "{repo_id}"',
        f"prompt_tokenizer = Tokenizer.from_file({hub(files['prompt_tokenizer_path'], repo_id)}).compile()",
        f"description_tokenizer = Tokenizer.from_file({hub(files['description_tokenizer_path'], repo_id)}).compile()",
        f"text_encoder = onnxruntime.InferenceSession({hub(files['text_encoder_path'], repo_id)})",
        f"prefill = onnxruntime.InferenceSession({hub(files['model'], repo_id)})",
        f"decode = onnxruntime.InferenceSession({hub(files['decoder_decode_path'], repo_id)})",
        f"dac = onnxruntime.InferenceSession({hub(files['dac_decoder_path'], repo_id)})",
        "",
        "# the voice is a description in words; write your own to get another voice",
        f"description = {json.dumps(options['description'], ensure_ascii=False)}",
        f"text = {sentence}",
        "ids = prompt_tokenizer.encode(text).ids",
        "description_ids = np.array([description_tokenizer.encode(description).ids])",
        "mask = np.ones_like(description_ids)",
        'hidden = text_encoder.run(None, {"input_ids": description_ids, "attention_mask": mask})[0]',
        "",
        "# 9 DAC codebooks under a delay pattern: codebook k runs k steps behind codebook 0",
        "max_length, column, book = 1501, np.arange(1501), np.arange(9)[:, None]",
        "pattern = np.where(column <= book, 1025, np.where(column >= max_length - 8 + book, 1024, -1))  # BOS, PAD, predict",
        "raw = np.full((9, 1), 1025)",
        "out = dict(zip([o.name for o in prefill.get_outputs()], prefill.run(None, {",
        '    "codec_input_ids": raw[None], "prompt_input_ids": np.array([ids]),',
        '    "encoder_hidden_states": hidden, "encoder_attention_mask": mask})))',
        "",
        "temperature, top_k = 1.0, 50  # as phoonnx and upstream; greedy decoding talks on past the sentence",
        "rng = np.random.default_rng()",
        "decode_names = [o.name for o in decode.get_outputs()]",
        "first, unfinished, cache = 0, np.ones(9, bool), {}",
        "for _ in range(max_length - 1):",
        "    # the prefill gives the self- and cross-attention cache; each step renews the self-attention part",
        '    cache.update({k.replace("present", "past_key_values"): v for k, v in out.items() if k != "logits"})',
        '    scores = out["logits"].reshape(9, -1).astype(np.float32)',
        "    # end of speech (1024) moves one codebook at a time, in order",
        "    if (raw[first] == 1024).any() and first < 8:",
        "        first += 1",
        "    scores[np.arange(9) > first, 1024] = -np.inf",
        "    x = scores.astype(np.float64) / temperature",
        "    x = np.where(x < np.partition(x, -top_k)[:, -top_k, None], -np.inf, x)",
        "    probs = np.exp(x - x.max(axis=1, keepdims=True))",
        "    probs /= probs.sum(axis=1, keepdims=True)",
        "    step = np.array([rng.choice(probs.shape[1], p=row) for row in probs])",
        "    step = np.where(unfinished, step, 1024)",
        "    raw = np.concatenate([raw, step[:, None]], axis=1)",
        "    unfinished &= step != 1024",
        "    if not unfinished.any() or raw.shape[1] >= max_length:",
        "        break",
        "    forced = np.where(pattern[:, raw.shape[1] - 1] == -1, raw[:, -1], pattern[:, raw.shape[1] - 1])",
        "    out = dict(zip(decode_names, decode.run(None, {",
        '        "codec_input_ids": forced[None, :, None], "encoder_attention_mask": mask, **cache})))',
        "",
        "# undo the delay: codebook k keeps columns k + 1 to n - 9 + k; stop at the first end of speech",
        "codes = np.stack([raw[k, k + 1:raw.shape[1] - 8 + k] for k in range(9)])",
        "end = np.nonzero((codes >= 1024).any(axis=0))[0]",
        "codes = codes[:, :end[0] if len(end) else None]",
        'audio = dac.run(None, {"audio_codes": codes[None]})[0].reshape(-1)',
        "",
        write_wav("44100"),
    ])
