"""The OmniVoice example."""
import json
import re
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


_OMNIVOICE_IO = {"model": ({"input_ids", "audio_mask"}, {"logits"}), "decoder_path": ({"codes"}, {"waveform_24k"})}


def omnivoice(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    for key, (inputs, outputs) in _OMNIVOICE_IO.items():
        if key not in files:
            raise UnsupportedExample(f"an OmniVoice voice with no {key}")
        if "inputs" in files[key] and not (set(files[key]["inputs"]) == inputs and outputs <= set(files[key]["outputs"])):
            raise UnsupportedExample(f"OmniVoice {files[key]['file']} has inputs {sorted(files[key]['inputs'])}")
    if "bpe_tokenizer_path" not in files:
        raise UnsupportedExample("an OmniVoice voice with no tokenizer")
    lang = (config.get("engine_options") or {}).get("lang") or config.get("lang") or ""
    if not re.fullmatch(r"[a-z]{2,3}", lang):
        raise UnsupportedExample(f"OmniVoice language {lang!r} is not a language id of the model")
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {lang}'
    return f'''# pip install onnxruntime numpy huggingface_hub "tokenizers>=1.0" pydub "audioop-lts; python_version >= '3.13'"
import bisect
import math
import re
import unicodedata
import wave

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from pydub import AudioSegment
from pydub.silence import detect_leading_silence, split_on_silence
from tokenizers import Tokenizer

repo = "{repo_id}"
tokenizer = Tokenizer.from_file({hub(files["bpe_tokenizer_path"], repo_id)}).compile()
backbone = onnxruntime.InferenceSession({hub(files["model"], repo_id)})
decoder = onnxruntime.InferenceSession({hub(files["decoder_path"], repo_id)})

lang, text = "{lang}", {sentence}

# OmniVoice writes a fixed number of codec frames (25 a second), estimated from the text:
# each character weighs its speaking time against a Latin letter, by Unicode category or by script
ENDS = [0x58F, 0x8FF, 0xDFF, 0xEFF, 0x109F, 0x10FF, 0x11FF, 0x139F, 0x177F, 0x17FF, 0x18FF, 0x1C7F, 0x1CBF, 0x1CFF,
        0x1EFF, 0x30FF, 0x312F, 0x318F, 0xA4CF, 0xA7FF, 0xA82F, 0xA87F, 0xA95F, 0xA97F, 0xAAFF, 0xAB2F, 0xABBF, 0xABFF,
        0xD7AF, 0xFAFF, 0xFDFF, 0xFE6F, 0xFEFF, 0xFFEF]  # the last code point of each run of scripts
WEIGHTS = [1, 1.5, 1.8, 1.5, 1.8, 1, 2.5, 3, 1, 1.8, 1, 1.8, 1, 1.8, 1, 2.2, 3, 2.5, 3, 1, 1.8, 1, 1.8, 2.5, 1.8, 3, 1,
           1.8, 2.5, 3, 1.5, 1, 1.5, 1]


def weight(char):
    category = unicodedata.category(char)[0]
    if "A" <= char <= "Z" or "a" <= char <= "z":
        return 1.0
    if char == " " or category == "Z":
        return 0.2
    if char == "\\u0640" or category == "M":  # marks and the Arabic tatweel are silent
        return 0.0
    if category in "PS":
        return 0.5
    if category == "N":
        return 3.5
    i = bisect.bisect_left(ENDS, ord(char))
    return WEIGHTS[i] if i < len(ENDS) else 3.0 if ord(char) > 0x20000 else 1.0


frames = sum(map(weight, text)) / (sum(map(weight, "Nice to meet you.")) / 25)  # "Nice to meet you." takes 25 frames
if frames < 50:
    frames = 50 * (frames / 50) ** (1 / 3)  # a short text gets more time
length = max(1, int(frames))

text = re.sub(r"[ \\t]+", " ", re.sub(r"[\\r\\n]+", "", text.strip()).replace("（", "(").replace("）", ")"))
text = re.sub(r"(?<=[一-鿿])\\s+|\\s+(?=[一-鿿])", "", text)  # no spaces beside Chinese characters
tags = r"(\\[(?:laughter|sigh|confirmation-en|question-(?:en|ah|oh|ei|yi)|surprise-(?:ah|oh|wa|yo)|dissatisfaction-hnn)\\])"
ids = tokenizer.encode(f"<|lang_start|>{{lang}}<|lang_end|><|instruct_start|>None<|instruct_end|>").ids
ids += [i for part in re.split(tags, f"<|text_start|>{{text}}<|text_end|>") if part
        for i in tokenizer.encode(part).ids]  # a non-verbal tag such as [laughter] is encoded on its own

# masked diffusion: all 8 codebooks of every frame start as the mask token 1024, and 32 steps fill them in
cond = np.array([[ids + [1024] * length] * 8], np.int64)  # the text, copied to the 8 codebook rows, then the frames
cond_mask = np.arange(cond.shape[2])[None] >= len(ids)
uncond, uncond_mask = cond[:, :, len(ids):].copy(), cond_mask[:, len(ids):]  # the frames alone, for guidance
tokens = np.full((8, length), 1024)
t = np.linspace(0, 1, 33)
t = 0.1 * t / (1 - 0.9 * t)  # most slots stay masked until the late steps
remaining = 8 * length
rng = np.random.default_rng()


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


for step in range(32):
    take = remaining if step == 31 else min(math.ceil(8 * length * (t[step + 1] - t[step])), remaining)
    remaining -= take
    if take <= 0:
        continue
    c = log_softmax(backbone.run(None, {{"input_ids": cond, "audio_mask": cond_mask}})[0][0, :, len(ids):].astype(np.float32))
    u = log_softmax(backbone.run(None, {{"input_ids": uncond, "audio_mask": uncond_mask}})[0][0].astype(np.float32))
    log_probs = log_softmax(c + 2.0 * (c - u))  # classifier-free guidance, scale 2
    log_probs[..., 1024] = -np.inf
    predicted = log_probs.argmax(-1)
    # fill the most confident slots, the low codebooks first, with Gumbel noise at temperature 5
    scores = log_probs.max(-1) - np.arange(8, dtype=np.float32)[:, None] * 5.0
    scores = scores / 5.0 - np.log(-np.log(rng.random(scores.shape) + 1e-10) + 1e-10)
    scores[tokens != 1024] = -np.inf
    chosen = np.argpartition(-scores.ravel(), take - 1)[:take]
    tokens.flat[chosen] = predicted.flat[chosen]
    cond[0, :, len(ids):] = tokens
    uncond[0] = tokens

audio = decoder.run(None, {{"codes": tokens[:, None, :]}})[0].reshape(-1)

# as phoonnx: cut silences longer than 0.5 s, keep 0.1 s at each edge, scale the peak to 0.5, fade and pad 0.1 s
segment = AudioSegment(data=(audio * 32768).clip(-32768, 32767).astype(np.int16).tobytes(), sample_width=2,
                       frame_rate=24000, channels=1)
segment = sum(split_on_silence(segment, min_silence_len=500, silence_thresh=-50, keep_silence=500, seek_step=10),
              AudioSegment.silent(duration=0, frame_rate=24000))
for _ in range(2):  # the start, then the end
    segment = segment[max(0, detect_leading_silence(segment, silence_threshold=-50) - 100):].reverse()
trimmed = np.array(segment.get_array_of_samples()).astype(np.float32) / 32768
audio = trimmed if trimmed.size else audio
audio = audio / np.abs(audio).max() * 0.5
fade = min(2400, audio.size // 2)
audio[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
audio[audio.size - fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
audio = np.concatenate([np.zeros(2400, np.float32), audio, np.zeros(2400, np.float32)])

{write_wav("24000")}'''
