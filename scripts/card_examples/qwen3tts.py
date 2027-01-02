"""The Qwen3-TTS example."""
import json
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


_QWEN3TTS_IO = {"model": ({"inputs_embeds", "position_ids", "past_key_values.0.key"}, {"logits", "last_hidden", "present.0.key"}),
                "text_embed_path": ({"input_ids"}, {"hidden"}),
                "codec_embed_path": ({"input_ids"}, {"hidden"}),
                "code_predictor_prefill_path": ({"inputs_embeds"}, {"logits", "present.0.key"}),
                "code_predictor_step_path": ({"inputs_embeds", "step", "position_ids", "past_key_values.0.key"},
                                             {"logits", "present.0.key"}),
                "sub_codec_embed_path": ({"input_ids", "tables"}, {"hidden"}),
                "codec_decoder_path": ({"codes"}, {"wav"})}


# phoonnx.engines.qwen3tts: the talker tokens of the speakers and the languages
_QWEN3TTS_SPEAKERS = {"vivian": 3065, "serena": 3066, "uncle_fu": 3010, "dylan": 2878, "eric": 2875, "ryan": 3061,
                      "aiden": 2861, "ono_anna": 2873, "sohee": 2864}


_QWEN3TTS_LANGUAGES = {"chinese": 2055, "english": 2050, "german": 2053, "italian": 2070, "portuguese": 2071,
                       "spanish": 2054, "japanese": 2058, "korean": 2064, "french": 2061, "russian": 2069,
                       "beijing_dialect": 2074, "sichuan_dialect": 2062}


_QWEN3TTS_CODES = {"zh": "chinese", "en": "english", "de": "german", "it": "italian", "pt": "portuguese",
                   "es": "spanish", "ja": "japanese", "ko": "korean", "fr": "french", "ru": "russian"}


_QWEN3TTS_DIALECTS = {"eric": "sichuan_dialect", "dylan": "beijing_dialect"}


def qwen3tts(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    for key, (inputs, outputs) in _QWEN3TTS_IO.items():
        if key not in files:
            raise UnsupportedExample(f"the Qwen3-TTS entry names no {key}")
        if "inputs" in files[key] and not (inputs <= set(files[key]["inputs"]) and outputs <= set(files[key]["outputs"])):
            raise UnsupportedExample(f"Qwen3-TTS graph {files[key]['file']} has other inputs or outputs")
    options = config.get("engine_options") or {}
    speaker = str(options.get("speaker", "")).lower()
    if speaker not in _QWEN3TTS_SPEAKERS:
        raise UnsupportedExample(f"Qwen3-TTS has no speaker {speaker!r}")
    tag = str(options.get("language") or config.get("lang") or "auto").lower().replace("-", "_")
    language = tag if tag in _QWEN3TTS_LANGUAGES or tag == "auto" else _QWEN3TTS_CODES.get(tag.split("_")[0], "auto")
    if language in ("chinese", "auto") and speaker in _QWEN3TTS_DIALECTS:
        language = _QWEN3TTS_DIALECTS[speaker]  # this voice always speaks its dialect
    if language == "auto":
        think = "[2155, 2156, 2157]  # no language: the model finds it in the text"
    else:
        think = f"[2154, 2156, {_QWEN3TTS_LANGUAGES[language]}, 2157]  # think, then the language: {language}"
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {config.get("lang") or "the voice language"}'
    voices = ", ".join(_QWEN3TTS_SPEAKERS)
    return f'''# pip install onnxruntime numpy huggingface_hub "tokenizers>=1.0"
import wave

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

repo = "{repo_id}"
text = {sentence}
speaker = {_QWEN3TTS_SPEAKERS[speaker]}  # {speaker}; the nine voices: {voices}

talker, text_embed, codec_embed, predictor_prefill, predictor_step, sub_codec_embed, decoder = (
    onnxruntime.InferenceSession(hf_hub_download(repo, name)) for name in (
        "{files["model"]["file"]}", "{files["text_embed_path"]["file"]}", "{files["codec_embed_path"]["file"]}",
        "{files["code_predictor_prefill_path"]["file"]}", "{files["code_predictor_step_path"]["file"]}",
        "{files["sub_codec_embed_path"]["file"]}", "{files["codec_decoder_path"]["file"]}"))
tokenizer = Tokenizer.from_file({hub(files["bpe_tokenizer_path"], repo_id)}).compile()
ids = tokenizer.encode(f"<|im_start|>assistant\\n{{text}}<|im_end|>\\n<|im_start|>assistant\\n").ids


def embed(session, ids):  # token ids to hidden states (1, n, 1024)
    return session.run(None, {{"input_ids": np.array([ids], np.int64)}})[0]


def sub_embed(tokens, tables):  # code group tokens to hidden states, each through its group's table
    return sub_codec_embed.run(None, {{"input_ids": np.array(tokens, np.int64).reshape(-1),
                                      "tables": np.array(tables, np.int64).reshape(-1)}})[0]


# The talker reads embeddings: at each place a text hidden state plus a codec hidden state.
hidden = embed(text_embed, ids)
specials = embed(text_embed, [151672, 151673, 151671])
tts_bos, tts_eos, tts_pad = specials[:, 0:1], specials[:, 1:2], specials[:, 2:3]
think = {think}
codec_prefix = np.concatenate([embed(codec_embed, think),
                               embed(codec_embed, [speaker]),
                               embed(codec_embed, [2148, 2149])], axis=1)  # codec pad, codec start
head = np.concatenate([np.repeat(tts_pad, codec_prefix.shape[1] - 2, axis=1), tts_bos], axis=1) + codec_prefix[:, :-1]
body = hidden[:, 3:-5]  # the text, without "<|im_start|>assistant\\n" and the closing tokens
body = np.concatenate([body, tts_eos], axis=1) + embed(codec_embed, [2148] * (body.shape[1] + 1))
tail = tts_pad + embed(codec_embed, [2149])  # the audio starts here
step_embeds = np.concatenate([hidden[:, :3], head, body, tail], axis=1).astype(np.float32)

temperature, top_k, repetition_penalty = 0.9, 50, 1.05  # as phoonnx, for the talker and the code predictor
rng = np.random.default_rng()


def sample(logits):  # temperature, then top-k, as Hugging Face generate does
    x = np.asarray(logits, np.float64).reshape(-1) / temperature
    x = np.where(x < np.partition(x, -top_k)[-top_k], -np.inf, x)
    p = np.exp(x - x.max())
    return int(rng.choice(p.size, p=p / p.sum()))


def next_past(out, layers):
    return {{f"past_key_values.{{i}}.{{kind}}": out[f"present.{{i}}.{{kind}}"] for i in range(layers) for kind in ("key", "value")}}


past = {{f"past_key_values.{{i}}.{{kind}}": np.zeros((1, 8, 0, 128), np.float32) for i in range(28) for kind in ("key", "value")}}
talker_names = [o.name for o in talker.get_outputs()]
prefill_names = [o.name for o in predictor_prefill.get_outputs()]
step_names = [o.name for o in predictor_step.get_outputs()]
position, codes, generated = 0, [], []
for step in range(4096):  # one frame (80 ms) a step, until the end-of-speech token 2150
    width = step_embeds.shape[1]
    out = dict(zip(talker_names, talker.run(None, {{
        "inputs_embeds": step_embeds, "position_ids": np.arange(position, position + width)[None], **past}})))
    position, past = position + width, next_past(out, 28)
    logits = out["logits"][0, -1].astype(np.float64)
    if generated:  # the repetition penalty over the tokens so far
        seen = np.unique(generated)
        logits[seen] = np.where(logits[seen] < 0, logits[seen] * repetition_penalty, logits[seen] / repetition_penalty)
    end = logits[2150]
    logits[2048:] = -np.inf  # control tokens are never sampled, except the end of speech after 2 frames
    logits[2150] = end if step >= 2 else -np.inf
    token = sample(logits)
    generated.append(token)
    if token == 2150:
        break
    # the code predictor writes code groups 1 to 15 of this frame, one group a step
    group0 = embed(codec_embed, [token])
    sub = dict(zip(prefill_names, predictor_prefill.run(None, {{
        "inputs_embeds": np.concatenate([out["last_hidden"], group0], axis=1).astype(np.float32)}})))
    groups = [sample(sub["logits"][0])]
    for group in range(1, 15):
        sub = dict(zip(step_names, predictor_step.run(None, {{
            "inputs_embeds": sub_embed(groups[-1], group - 1).astype(np.float32), "step": np.array(group, np.int64),
            "position_ids": np.array([[group + 1]], np.int64), **next_past(sub, 5)}})))
        groups.append(sample(sub["logits"][0]))
    codes.append([token] + groups)
    step_embeds = (group0 + sub_embed(groups, range(15)).sum(axis=1, keepdims=True) + tts_pad).astype(np.float32)

# 12.5 frames a second; phoonnx decodes 300 frames (24 s) at a time, and one sentence fits in one call
audio = decoder.run(None, {{"codes": np.array(codes, np.int64).T[None]}})[0].reshape(-1)

{write_wav("24000")}'''
