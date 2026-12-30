"""The NeuTTS example."""
import json
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


NEUTTS_LM_INPUTS = {"input_ids", "attention_mask", "position_ids"}


def neutts(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    for key in ("model", "lm_weights_path", "tokenizer_path", "voices_path", "codec_decoder_path"):
        if key not in files:
            raise UnsupportedExample(f"a NeuTTS voice with no {key}")
    if not (config.get("lang") or "").startswith("tw"):
        # phoonnx reads every NeuTTS voice with espeak-ng's lfn voice, which only Akiti-TTS (Twi) was trained on
        raise UnsupportedExample(f"a NeuTTS voice in {config.get('lang')!r}: the lfn espeak voice fits Twi only")
    model, codec = files["model"], files["codec_decoder_path"]
    if "inputs" in model and not NEUTTS_LM_INPUTS <= set(model["inputs"]):
        raise UnsupportedExample(f"NeuTTS LM inputs {sorted(model['inputs'])}")
    if "outputs" in model and "logits" not in model["outputs"]:
        raise UnsupportedExample(f"NeuTTS LM outputs {sorted(model['outputs'])}")
    if "inputs" in codec and list(codec["inputs"]) != ["codes"]:
        raise UnsupportedExample(f"NeuCodec decoder inputs {sorted(codec['inputs'])}")
    voice = (config.get("engine_options") or {}).get("voice")
    preset = f'voices["presets"]["{voice}"]' if voice else 'voices["presets"][voices["default_voice"]]'
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {config.get("lang")}'
    return f'''# pip install onnxruntime numpy huggingface_hub "tokenizers>=1.0" "scriptconv[espeak]"  # and the espeak-ng program
import json
import re
import wave

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from scriptconv.phonemizers import get_phonemizer
from tokenizers import Tokenizer

repo = "{repo_id}"
tokenizer = Tokenizer.from_file({hub(files["tokenizer_path"], repo_id)}).compile()
# A preset is the transcript of a short clip and the NeuCodec codes of that clip. The model goes on in its voice.
# For your own voice, add a preset with your clip's transcript and its NeuCodec codes (neucodec package).
voices = json.load(open({hub(files["voices_path"], repo_id)}, encoding="utf-8"))
preset = {preset}

phonemizer = get_phonemizer("espeak")
marks = '[;:,.!?¡¿—…"«»“”]+'


def phonemize(text):
    """espeak-ng with its lfn voice, as in training; espeak drops punctuation, so it goes back in."""
    phones = ""
    for part in re.split(f"({{marks}})", text):
        if re.fullmatch(marks, part):
            phones += part
        elif part.strip() and (said := phonemizer.phonemize_string(part.strip(), "lfn").strip()):
            phones += (" " if phones else "") + said
    return phones


text = {sentence}
reference = "".join(f"<|speech_{{c}}|>" for c in preset["codes"][:200])
prompt = (f"<|TEXT_PROMPT_START|>{{phonemize(preset['text'])}} {{phonemize(text)}}<|TEXT_PROMPT_END|>"
          f"<|SPEECH_GENERATION_START|>{{reference}}")
ids = tokenizer.encode(prompt, add_special_tokens=False).ids

{hub(files["lm_weights_path"], repo_id)}  # the weights, beside the graph
session = onnxruntime.InferenceSession({hub(model, repo_id)})
cache = {{i.name: np.zeros((1, i.shape[1], 0, i.shape[3]), np.float32)
         for i in session.get_inputs() if i.name.startswith("past_")}}
names = [o.name for o in session.get_outputs()]
stop = {{tokenizer.token_to_id("<|SPEECH_GENERATION_END|>"), tokenizer.token_to_id("<|endoftext|>")}}


def softmax(x):
    e = np.exp(np.asarray(x, np.float64) - np.max(x))
    return e / e.sum()


temperature, top_k, top_p, repetition_penalty = 0.4, 50, 0.8, 1.3  # as phoonnx and upstream
rng = np.random.default_rng()
history, generated, step_ids = list(ids), [], ids
for _ in range(600):  # 50 codes a second: 12 s
    past = len(history) - len(step_ids)
    out = dict(zip(names, session.run(None, {{
        "input_ids": np.array([step_ids], np.int64),
        "attention_mask": np.ones((1, len(history)), np.int64),
        "position_ids": np.arange(past, len(history), dtype=np.int64)[None],
        **cache,
    }})))
    cache = {{name: out[name.replace("past_", "present_")] for name in cache}}
    logits = np.array(out["logits"], np.float32).reshape(-1)
    seen = np.unique(history[-64:])  # the repetition penalty looks back 64 tokens, as llama.cpp does
    logits[seen] = np.where(logits[seen] < 0, logits[seen] * repetition_penalty, logits[seen] / repetition_penalty)
    if temperature > 0:  # top-k and top-p on the raw scores, then temperature, in llama.cpp's order
        logits[logits < np.partition(logits, -top_k)[-top_k]] = -np.inf
        order = np.argsort(logits)[::-1]
        drop = np.ones(len(order), bool)
        drop[1:] = np.cumsum(softmax(logits[order]))[:-1] >= top_p
        drop[0] = False
        logits[order[drop]] = -np.inf
        token = int(rng.choice(len(logits), p=softmax(logits / temperature)))
    else:
        token = int(np.argmax(logits))
    if token in stop:
        break
    generated.append(token)
    history.append(token)
    step_ids = [token]

codes = [int(m.group(1)) for t in generated if (m := re.fullmatch(r"<\\|speech_(\\d+)\\|>", tokenizer.id_to_token(t)))]
codec = onnxruntime.InferenceSession({hub(codec, repo_id)})
audio = codec.run(None, {{"codes": np.array(codes, np.int32).reshape(1, 1, -1)}})[0].reshape(-1)

{write_wav("24000")}'''
