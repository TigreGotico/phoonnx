"""The Llasa example."""
import json
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


_LLASA_LM_IO = ({"input_ids", "attention_mask", "position_ids"}, {"logits"})


def llasa(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    for key in ("model", "lm_weights_path", "tokenizer_path", "voices_path", "codec_decoder_path"):
        if key not in files:
            raise UnsupportedExample(f"a Llasa voice with no {key}")
    model = files["model"]
    if "inputs" in model and not (_LLASA_LM_IO[0] <= set(model["inputs"]) and _LLASA_LM_IO[1] <= set(model["outputs"])):
        raise UnsupportedExample(f"Llasa LM inputs {sorted(model['inputs'])}")
    if "inputs" in files["codec_decoder_path"] and list(files["codec_decoder_path"]["inputs"]) != ["codes"]:
        raise UnsupportedExample(f"XCodec2 decoder inputs {sorted(files['codec_decoder_path']['inputs'])}")
    voice = (config.get("engine_options") or {}).get("voice")
    preset = f'voices["presets"]["{voice}"]' if voice else 'voices["presets"][voices["default_voice"]]'
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {config.get("lang")}'
    return f'''# pip install onnxruntime numpy huggingface_hub "tokenizers>=1.0"
import json
import wave

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

repo = "{repo_id}"
tokenizer = Tokenizer.from_file({hub(files["tokenizer_path"], repo_id)}).compile()
# A preset is the transcript of a short clip and the XCodec2 codes of that clip. The model goes on in its voice.
# For your own voice, add a preset with your clip's transcript and its XCodec2 codes (xcodec2 package).
voices = json.load(open({hub(files["voices_path"], repo_id)}, encoding="utf-8"))
preset = {preset}

text = {sentence}
# the Llama 3.2 chat template the model was trained on, with a fixed date
prompt = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\\n\\n"
          "Cutting Knowledge Date: December 2023\\nToday Date: 26 Jul 2024\\n\\n"
          "<|eot_id|><|start_header_id|>user<|end_header_id|>\\n\\nConvert the text to speech:"
          f"<|TEXT_UNDERSTANDING_START|>{{preset['text'].strip()}} {{text.strip()}}<|TEXT_UNDERSTANDING_END|>"
          "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n\\n<|SPEECH_GENERATION_START|>")
speech = tokenizer.token_to_id("<|s_0|>")  # <|s_0|> .. <|s_65535|> are the XCodec2 codes
ids = tokenizer.encode(prompt, add_special_tokens=False).ids + [speech + c for c in preset["codes"][:500]]

{hub(files["lm_weights_path"], repo_id)}  # the weights, beside the graph
session = onnxruntime.InferenceSession({hub(files["model"], repo_id)})
cache = {{i.name: np.zeros((1, i.shape[1], 0, i.shape[3]), np.float32)
         for i in session.get_inputs() if i.name.startswith("past_key_values.")}}
names = [o.name for o in session.get_outputs()]
end = tokenizer.token_to_id("<|SPEECH_GENERATION_END|>")

temperature, top_p = 0.9, 0.95  # as phoonnx and the upstream model card
rng = np.random.default_rng()
history, generated, step_ids = list(ids), [], ids
for _ in range(1000):  # 50 codes a second: 20 s
    past = len(history) - len(step_ids)
    out = dict(zip(names, session.run(None, {{
        "input_ids": np.array([step_ids], np.int64),
        "attention_mask": np.ones((1, len(history)), np.int64),
        "position_ids": np.arange(past, len(history), dtype=np.int64)[None],
        **cache,
    }})))
    cache = {{name: out[name.replace("past_key_values", "present")] for name in cache}}
    logits = np.full(out["logits"].size, -np.inf)
    logits[speech:speech + 65536] = out["logits"].reshape(-1)[speech:speech + 65536]  # speech tokens only,
    if generated:  # and the end marker once the speech has started
        logits[end] = out["logits"].reshape(-1)[end]
    if temperature > 0:  # temperature, then top-p, in Hugging Face's order
        scores = logits / temperature
        probs = np.exp(scores - scores.max())
        probs /= probs.sum()
        order = np.argsort(probs)[::-1]
        keep = order[np.concatenate([[True], np.cumsum(probs[order])[:-1] < top_p])]
        token = int(rng.choice(keep, p=probs[keep] / probs[keep].sum()))
    else:
        token = int(np.argmax(logits))
    if token == end:
        break
    generated.append(token)
    history.append(token)
    step_ids = [token]

codes = [t - speech for t in generated]
codec = onnxruntime.InferenceSession({hub(files["codec_decoder_path"], repo_id)})
audio = codec.run(None, {{"codes": np.array(codes, np.int64).reshape(1, 1, -1)}})[0].reshape(-1)

{write_wav("16000")}'''
