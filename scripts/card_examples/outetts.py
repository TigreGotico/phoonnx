"""The OuteTTS example."""
import json
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


OUTETTS_LM_INPUTS = {"input_ids", "attention_mask", "position_ids"}


def outetts(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    for key in ("model", "tokenizer_path", "speakers_path", "codec_decoder_path"):
        if key not in files:
            raise UnsupportedExample(f"an OuteTTS voice with no {key}")
    model, codec = files["model"], files["codec_decoder_path"]
    if "inputs" in model and not OUTETTS_LM_INPUTS <= set(model["inputs"]):
        raise UnsupportedExample(f"OuteTTS LM inputs {sorted(model['inputs'])}")
    if "outputs" in model and "logits" not in model["outputs"]:
        raise UnsupportedExample(f"OuteTTS LM outputs {sorted(model['outputs'])}")
    if "inputs" in codec and list(codec["inputs"]) != ["audio_codes"]:
        raise UnsupportedExample(f"DAC decoder inputs {sorted(codec['inputs'])}")
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {config.get("lang") or "the voice language"}'
    data = dict(model, file=model["file"] + "_data")
    return f'''# pip install onnxruntime numpy huggingface_hub "tokenizers>=1.0"
import json
import unicodedata
import wave

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

repo = "{repo_id}"
tokenizer = Tokenizer.from_file({hub(files["tokenizer_path"], repo_id)}).compile()
# The speaker profile: the words of a short clip with their DAC codes. The model goes on in that voice.
# To use your own voice, build a profile in the same format with the outetts package (Whisper and the DAC encoder).
speaker = json.load(open({hub(files["speakers_path"], repo_id)}, encoding="utf-8"))

text = {sentence}
text = " ".join(unicodedata.normalize("NFKC", text).replace('"', "").split())  # phoonnx also folds quotes and dashes
# The profile's audio is the start of the utterance, so its transcript comes first.
# (A profile in Chinese or Japanese joins with "。" instead.)
joiner = " " if speaker["text"].strip()[-1] in ".?!" else ". "
words = [dict(w) for w in speaker["words"]]
words[-1]["word"] += joiner.strip()
lines = [f"<|word_start|>{{w['word']}}<|features|><|t_{{w['duration']:.2f}}|>"
         + "".join(f"<|{{k}}_{{(w.get('features') or {{}}).get(k, 0)}}|>" for k in ("energy", "spectral_centroid", "pitch"))
         + "<|code|>" + "".join(f"<|c1_{{a}}|><|c2_{{b}}|>" for a, b in zip(w["c1"], w["c2"])) + "<|word_end|>"
         for w in words]
prompt = (f"<|im_start|>\\n<|text_start|>{{speaker['text'].strip()}}{{joiner}}{{text}}<|text_end|>\\n<|audio_start|>\\n"
          + "\\n".join(lines) + "\\n<|word_start|>")
ids = tokenizer.encode(prompt, add_special_tokens=False).ids

{hub(data, repo_id)}  # the weights, beside the graph
session = onnxruntime.InferenceSession({hub(model, repo_id)})
cache = {{i.name: np.zeros((1, i.shape[1], 0, i.shape[3]), np.float32)
         for i in session.get_inputs() if i.name.startswith("past_key_values.")}}
names = [o.name for o in session.get_outputs()]
stop = {{tokenizer.token_to_id("<|audio_end|>"), tokenizer.token_to_id("<|im_end|>")}}


def softmax(x):
    e = np.exp(np.asarray(x, np.float64) - np.max(x))
    return e / e.sum()


temperature, top_k, top_p, min_p, repetition_penalty = 0.4, 40, 0.9, 0.05, 1.1  # as phoonnx and upstream
rng = np.random.default_rng()
history, generated, step_ids = list(ids), [], ids
for _ in range(4096):  # about 44 s of speech
    past = len(history) - len(step_ids)
    out = dict(zip(names, session.run(None, {{
        "input_ids": np.array([step_ids], np.int64),
        "attention_mask": np.ones((1, len(history)), np.int64),
        "position_ids": np.arange(past, len(history), dtype=np.int64)[None],
        **cache,
    }})))
    cache = {{name: out[name.replace("past_key_values", "present")] for name in cache}}
    logits = np.array(out["logits"][0, -1], np.float32)
    seen = np.unique(history[-64:])  # the repetition penalty looks back 64 tokens
    logits[seen] = np.where(logits[seen] <= 0, logits[seen] * repetition_penalty, logits[seen] / repetition_penalty)
    if temperature > 0:  # temperature, then top-k, top-p and min-p, in Hugging Face's order
        logits = logits / temperature
        logits[logits < np.partition(logits, -top_k)[-top_k]] = -np.inf
        order = np.argsort(logits)[::-1]
        drop = np.ones(len(order), bool)
        drop[1:] = np.cumsum(softmax(logits[order]))[:-1] >= top_p
        drop[0] = False
        logits[order[drop]] = -np.inf
        probs = softmax(logits)
        logits[probs < min_p * probs.max()] = -np.inf
        token = int(rng.choice(len(logits), p=softmax(logits)))
    else:
        token = int(np.argmax(logits))
    if token in stop:
        break
    generated.append(token)
    history.append(token)
    step_ids = [token]

# each frame is a pair of tokens, one per DAC codebook
c1 = [tokenizer.id_to_token(t) for t in generated if tokenizer.id_to_token(t).startswith("<|c1_")]
c2 = [tokenizer.id_to_token(t) for t in generated if tokenizer.id_to_token(t).startswith("<|c2_")]
n = min(len(c1), len(c2))
codes = np.array([[[int(t[5:-2]) for t in c1[:n]], [int(t[5:-2]) for t in c2[:n]]]], np.int64)
codec = onnxruntime.InferenceSession({hub(codec, repo_id)})
audio = codec.run(None, {{"audio_codes": codes}})[0].reshape(-1)
fade = min(360, len(audio) // 2)  # 15 ms in and out
audio[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
audio[len(audio) - fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
audio = audio * 0.9 / np.abs(audio).max()  # phoonnx sets the level to -18 LUFS instead

{write_wav("24000")}'''
