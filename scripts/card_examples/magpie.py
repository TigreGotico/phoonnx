"""The Magpie example."""
import json
from typing import Any, Dict, Optional

from phoonnx.engines.magpie import IPA_PHONEMIZERS as MAGPIE_IPA_PHONEMIZERS

from .common import UnsupportedExample, write_wav


_MAGPIE_GRAPHS = ("model", "text_encoder_path", "cross_kv_path", "local_step_path", "audio_embed_path", "lt_embed_path",
                  "codec_decoder_path")


_MAGPIE_IO = {"model": ({"x", "pos", "self_k", "self_v", "cross_k", "cross_v", "cond_mask", "attn_prior"},
                        {"logits", "dec_out", "cross_attn_probs"}),
              "text_encoder_path": ({"text", "text_mask"}, {"encoder_out"}),
              "cross_kv_path": ({"cond"}, {"cross_k", "cross_v"}),
              "local_step_path": ({"h", "pos", "cache_k", "cache_v", "cb"}, {"logits"}),
              "audio_embed_path": ({"codes"}, {"emb"}),
              "lt_embed_path": ({"tok", "cb"}, {"emb"}),
              "codec_decoder_path": ({"codes"}, {"audio"})}


# phoonnx.engines.magpie: the languages whose sub-tokenizer is a byte or a character table
_MAGPIE_BYTES, _MAGPIE_CHARS = ("fr", "it", "vi", "ko"), ("ar",)


# and the languages whose IPA sub-tokenizer a scriptconv phonemizer reads, by language
_MAGPIE_IPA = {lang.split("-")[0]: (phoneme_type, lang) for phoneme_type, lang in MAGPIE_IPA_PHONEMIZERS.values()}


def magpie(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    options = config.get("engine_options") or {}
    lang = str(options.get("lang") or config.get("lang") or "")
    base = lang.split("-")[0].split("_")[0].lower()
    if base not in _MAGPIE_BYTES + _MAGPIE_CHARS + tuple(_MAGPIE_IPA):
        raise UnsupportedExample(f"Magpie reads {lang!r} through a NeMo IPA G2P that scriptconv does not run")
    if not options.get("exact_decode", True):
        raise UnsupportedExample("Magpie with a KV cache (exact_decode false) has no template")
    for key in _MAGPIE_GRAPHS + ("tokenizer_path", "context_embeddings_path", "magpie_config_path"):
        if key not in files or files[key]["repo"] != files["model"]["repo"]:
            raise UnsupportedExample(f"the Magpie entry has no {key} in the voice's repo")
    for key, (inputs, outputs) in _MAGPIE_IO.items():
        if "inputs" in files[key] and not (inputs <= set(files[key]["inputs"]) and outputs <= set(files[key]["outputs"])):
            raise UnsupportedExample(f"Magpie graph {files[key]['file']} has other inputs or outputs")
    speaker = int(options.get("speaker_id", 0))
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {lang}'
    graphs = ", ".join(f'"{files[k]["file"]}"' for k in _MAGPIE_GRAPHS)
    install, imports = "onnxruntime numpy huggingface_hub", ""
    if base in _MAGPIE_IPA:
        phoneme_type, phoneme_lang = _MAGPIE_IPA[base]
        install += ' "scriptconv[phonemizers]"'
        imports = "from scriptconv.phonemizers import get_phonemizer\n"
        tokens = ("offset, count = tokens[\"tokenizer_offsets\"][tokenizer], tokens[\"num_tokens_per_tokenizer\"][tokenizer]\n"
                  "symbols = {s: offset + i for i, s in enumerate(tokens[\"tokens\"][offset:offset + count])}\n"
                  f"phonemes = get_phonemizer(\"{phoneme_type}\").phonemize_string(text, \"{phoneme_lang}\")"
                  "  # NeMo's IPA G2P, as scriptconv runs it\n"
                  "ids = [symbols[c] for c in phonemes] + [tokens[\"eos_id\"]]  # one id a symbol")
    elif base in _MAGPIE_BYTES:
        tokens = ("offset = tokens[\"tokenizer_offsets\"][tokenizer]\n"
                  "ids = [offset + 3 + b for b in text.encode()] + [tokens[\"eos_id\"]]"
                  "  # byt5: pad, end, unknown, then the 256 bytes")
    else:
        tokens = ("offset, count = tokens[\"tokenizer_offsets\"][tokenizer], tokens[\"num_tokens_per_tokenizer\"][tokenizer]\n"
                  "symbols = {s: offset + i for i, s in enumerate(tokens[\"tokens\"][offset:offset + count])}\n"
                  "ids = [symbols[c] for c in text if c in symbols] + [tokens[\"eos_id\"]]  # one id a character")
    return f'''# pip install {install}
import json
import wave

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
{imports}
repo = "{repo_id}"
text = {sentence}
speaker = {speaker}  # {options.get("speaker") or "the voice"}; assets/speakers.json names the five voices of the model

config = json.load(open(hf_hub_download(repo, "{files["magpie_config_path"]["file"]}")))
inference = config.get("inference", {{}})
graphs = ({graphs})
for name in graphs:
    hf_hub_download(repo, name + "_data")  # the weights, read from beside each graph
decoder, encoder, cross_kv, local, audio_embed, lt_embed, codec = (
    onnxruntime.InferenceSession(hf_hub_download(repo, name)) for name in graphs)

# the {lang} sub-tokenizer of the model's aggregated tokenizer
tokens = json.load(open(hf_hub_download(repo, "{files["tokenizer_path"]["file"]}")))
tokenizer = next(names[0] for key, names in config["language_to_tokenizer"].items() if key.split("-")[0].lower() == "{base}")
{tokens}

n_cb, stack = config.get("num_audio_codebooks", 8), config.get("frame_stacking_factor", 2)  # 8 codebooks, 2 frames a step
vocab, size = config.get("num_all_tokens_per_codebook", 2024), config.get("codebook_size", 2016)
bos, eos = size, size + 1  # the 8 special tokens follow the codec tokens
heads, head_dim = config.get("sa_n_heads", 12), config.get("sa_d_head", 64)
epsilon, window = inference.get("attention_prior_epsilon", 0.1), inference.get("attention_prior_lookahead_window", 6)
sink = inference.get("attention_sink_threshold", 4)

# classifier-free guidance: row 0 reads the text, row 1 a zeroed text that keeps only its first place
cond = encoder.run(None, {{"text": np.array([ids], np.int64), "text_mask": np.ones((1, len(ids)), np.float32)}})[0]
cond = np.concatenate([cond, np.zeros_like(cond)])
cond_mask = np.zeros((2, len(ids)), np.float32)
cond_mask[0, :], cond_mask[1, 0] = 1.0, 1.0
cross_k, cross_v = cross_kv.run(None, {{"cond": cond}})
context = np.load(hf_hub_download(repo, "{files["context_embeddings_path"]["file"]}"))[speaker][None].astype(np.float32)
start = audio_embed.run(None, {{"codes": np.full((2, n_cb * stack), bos, np.int64)}})[0]
x = np.concatenate([np.concatenate([context, np.zeros_like(context)]), start], axis=1)  # the voice, then audio start

temperature, top_k, cfg_scale = 0.6, 80, 2.5  # as phoonnx
rng = np.random.default_rng(0)  # a fixed seed gives the same audio each run


def sample(logits, forbid_eos, temperature, top_k):
    logits = logits.astype(np.float64).copy()
    logits[[size + i for i in range(8) if forbid_eos or i != 1]] = -np.inf  # special tokens; the end only when allowed
    logits[logits < np.partition(logits, -top_k)[-top_k]] = -np.inf
    if temperature <= 0:
        return int(np.argmax(logits))
    p = np.exp(logits / temperature - np.max(logits / temperature))
    return int(rng.choice(p.size, p=p / p.sum()))


empty = np.zeros((config.get("decoder_n_layers", 12), 2, 0, heads, head_dim), np.float32)
prior = np.ones((2, 1, len(ids)), np.float32)
frames, counter, last, end_frame, finished = [], {{}}, 1, None, 0
for step in range(inference.get("max_decoder_steps", 500) // stack):
    # no KV cache: the attention prior changes every step, and phoonnx re-applies it over the whole history
    logits, dec_out, _, _, attention = decoder.run(None, {{
        "x": x, "pos": np.arange(x.shape[1]), "self_k": empty, "self_v": empty, "cross_k": cross_k,
        "cross_v": cross_v, "cond_mask": cond_mask, "attn_prior": prior}})
    guided = cfg_scale * logits[0, -1] + (1.0 - cfg_scale) * logits[1, -1]

    # the attention prior: find the text place being spoken, and keep the next step near it
    layers = [layer for layer in range(len(attention))  # the layers whose attention tracks the text
              if layer in (config.get("estimate_alignment_from_layers") or [layer])
              and layer in (config.get("transcript_decoder_layers") or [layer])]
    alignment = np.stack([attention[layer].mean(axis=1) for layer in layers], axis=1).mean(axis=1)[0, -1]
    if counter.get(last, 0) >= sink:  # a place attended too often is a sink: step past it
        last += 1
    scores = alignment[last:min(last + window, len(ids) - 3)]
    last = int(np.argmax(scores)) + last if scores.size else len(ids) - 1
    counter[last] = counter.get(last, 0) + 1
    prior = np.full((2, 1, len(ids)), epsilon, np.float32)
    if len(ids) <= 5:
        prior[:] = 1.0
    else:
        prior[0, 0, [max(1, last - 1), last] + [min(last + k, len(ids) - 1) for k in range(1, window + 1)]] = 1.0
        for place, count in counter.items():
            if count >= sink:
                prior[0, 0, :place + 1] = epsilon
        prior[1] = prior[0]

    # the end of speech is forbidden until the text runs out
    if last >= len(ids) - 2 or end_frame is not None:
        finished += 1
    forbid_eos = step * stack < inference.get("min_generated_frames", 0) or (
        last < len(ids) - 3 and end_frame is None and finished <= 5)

    # the local transformer writes the 16 tokens of the step one by one
    hidden = dec_out[:, -1:, :].astype(np.float32)
    cache_k = cache_v = np.zeros((config.get("local_transformer_n_layers", 2), 2, 0, heads, head_dim), np.float32)
    picks = []
    for cb in range(n_cb * stack):
        lt_logits, cache_k, cache_v = local.run(None, {{
            "h": hidden, "pos": np.array([cb]), "cache_k": cache_k, "cache_v": cache_v, "cb": np.array(cb)}})
        picks.append(sample(cfg_scale * lt_logits[0] + (1.0 - cfg_scale) * lt_logits[1], forbid_eos, temperature, top_k))
        hidden = lt_embed.run(None, {{"tok": np.full(2, picks[-1]), "cb": np.array(cb)}})[0]
    frame = np.array(picks).reshape(stack, n_cb).T
    greedy = np.array([[sample(guided[(cb + n_cb * fs) * vocab:(cb + n_cb * fs + 1) * vocab], forbid_eos, 0, 1)
                        for fs in range(stack)] for cb in range(n_cb)])
    if end_frame is None:  # the first frame where the greedy read or the sampled tokens end
        ends = [np.flatnonzero((codes == eos).any(axis=0)) for codes in (greedy, frame)]
        if any(e.size for e in ends):
            end_frame = step * stack + min(int(e[0]) for e in ends if e.size)
    frames.append(frame)
    if end_frame is not None and len(frames) >= 4:
        break
    x = np.concatenate([x, audio_embed.run(None, {{"codes": np.repeat(frame.T.reshape(1, -1), 2, axis=0)}})[0]], axis=1)

codes = np.concatenate(frames, axis=-1)
codes = codes[:, :max(4, end_frame if end_frame is not None else codes.shape[-1])]
audio = codec.run(None, {{"codes": codes[None]}})[0].reshape(-1)

{write_wav("22050")}'''
