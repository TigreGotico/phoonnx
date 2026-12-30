"""The Orpheus example."""
import json
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


_ORPHEUS_IO = {"model": ({"input_ids", "attention_mask"}, {"logits"}), "snac_decoder_path": (set(), {"audio_values"})}


def orpheus(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    for key, (inputs, outputs) in _ORPHEUS_IO.items():
        if key not in files:
            raise UnsupportedExample(f"an Orpheus voice with no {key}")
        if "inputs" in files[key] and not (inputs <= set(files[key]["inputs"]) and outputs <= set(files[key]["outputs"])):
            raise UnsupportedExample(f"Orpheus {files[key]['file']} has inputs {sorted(files[key]['inputs'])}")
    if {n for n in files["model"].get("inputs", ()) if not n.startswith("past_key_values.")} - _ORPHEUS_IO["model"][0]:
        raise UnsupportedExample(f"Orpheus {files['model']['file']} takes inputs the example does not feed")
    if "inputs" in files["snac_decoder_path"] and len(files["snac_decoder_path"]["inputs"]) != 3:
        raise UnsupportedExample("an Orpheus SNAC decoder that does not read three code streams")
    if "tokenizer_path" not in files:
        raise UnsupportedExample("an Orpheus voice with no tokenizer")
    weights = [f for key, f in files.items() if key.startswith("lm_weights_path")]
    if not weights or any(f["repo"] != repo_id for f in weights):
        raise UnsupportedExample("an Orpheus voice whose weights are not in its repo")
    names = sorted((f["file"] for f in weights), key=lambda name: (len(name), name))
    base = files["model"]["file"] + "_data"
    if names == [base] + [f"{base}_{i}" for i in range(1, len(names))]:  # model.onnx_data, model.onnx_data_1, ...
        weight_names = f'["{base}"] + [f"{base}_{{i}}" for i in range(1, {len(names)})]'
    else:
        weight_names = "[" + ",\n             ".join(f'"{name}"' for name in names) + "]"
    voice = (config.get("engine_options") or {}).get("voice")
    if not voice:
        raise UnsupportedExample("an Orpheus voice with no voice name")
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {config.get("lang")}'
    return f'''# pip install onnxruntime numpy huggingface_hub "tokenizers>=1.0"
import wave

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

repo = "{repo_id}"
tokenizer = Tokenizer.from_file({hub(files["tokenizer_path"], repo_id)}).compile()
for name in {weight_names}:
    hf_hub_download(repo, name)  # the weights, beside the graph: a 3B model in fp32 needs about 14 GB of memory
lm = onnxruntime.InferenceSession({hub(files["model"], repo_id)})
snac = onnxruntime.InferenceSession({hub(files["snac_decoder_path"], repo_id)})

voice, text = "{voice}", {sentence}
# the prompt as upstream's server reads it: <|begin_of_text|> (128000) twice, the start of the human turn between,
# then the end of the turn, the start of the AI turn and the start of speech
ids = [128000, 128259] + tokenizer.encode(f"{{voice}}: {{text}}").ids + [128009, 128260, 128261, 128257]

temperature, top_p, repetition_penalty = 0.6, 0.8, 1.3  # upstream's serving settings, as phoonnx
rng = np.random.default_rng()
past = {{i.name: np.zeros((1, i.shape[1], 0, i.shape[3]), np.float32) for i in lm.get_inputs() if i.name.startswith("past")}}
history, tokens, step_ids = list(ids), [], ids
for _ in range(1200):  # about 82 tokens a second: 14.6 s
    logits, *present = lm.run(None, {{"input_ids": np.array([step_ids], np.int64),
                                     "attention_mask": np.ones((1, len(history)), np.int64), **past}})
    past = dict(zip(past, present))
    scores = logits[0, -1].astype(np.float32)
    seen = np.unique(history)  # the prompt and every token so far, as vLLM penalises
    scores[seen] = np.where(scores[seen] < 0, scores[seen] * repetition_penalty, scores[seen] / repetition_penalty)
    if temperature > 0:  # temperature, then top-p, in vLLM's order
        x = (scores / temperature).astype(np.float64)
        probs = np.exp(x - x.max())
        probs /= probs.sum()
        order = np.argsort(probs)[::-1]
        keep = order[:np.searchsorted(np.cumsum(probs[order]), top_p) + 1]
        p = np.zeros_like(probs)
        p[keep] = probs[keep]
        token = int(rng.choice(p.size, p=p / p.sum()))
    else:
        token = int(scores.argmax())
    if not 128266 <= token <= 156937:  # end of speech, end of turn, or a text token
        break
    tokens.append(token)
    history.append(token)
    step_ids = [token]

# 7 tokens a frame, each from its own 4096-code table, into the 3 SNAC streams at rates 1, 2 and 4
codes = [t - 128266 - i % 7 * 4096 for i, t in enumerate(tokens)]
frames = [codes[i:i + 7] for i in range(0, len(codes) - 6, 7)]
frames = [f for f in frames if all(0 <= c < 4096 for c in f)]  # a code outside its table makes the frame corrupt
streams = [[f[0] for f in frames], [c for f in frames for c in (f[1], f[4])],
           [c for f in frames for c in (f[2], f[3], f[5], f[6])]]
audio = snac.run(None, {{i.name: np.array([s], np.int64) for i, s in zip(snac.get_inputs(), streams)}})[0].reshape(-1)

{write_wav("24000")}'''
