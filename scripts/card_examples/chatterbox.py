"""The Chatterbox example."""
import json
from typing import Any, Dict, Optional

from . import frontend
from .common import UnsupportedExample, write_wav


_CHATTERBOX_GRAPHS = ("speech_encoder", "embed_tokens", "model", "conditional_decoder")


# Languages whose text phoonnx changes before the multilingual tokenizer with a tool the example
# cannot use: Arabic and Hebrew get their vowel marks restored, and the script transform of
# Japanese (pykakasi), Russian (stress marks) and Chinese (Cangjie) needs a package of its own.
_CHATTERBOX_REFUSED = {"ar": "phoonnx restores the Arabic vowel marks with a diacritizer model",
                       "he": "phoonnx restores the Hebrew vowel marks with a diacritizer model",
                       "ja": "phoonnx writes Japanese in hiragana with pykakasi",
                       "ru": "phoonnx adds Russian stress marks with a stress model",
                       "zh": "phoonnx writes Chinese in Cangjie codes with a table package"}


def chatterbox(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    variant = config["voice_id"].split("/")[1]
    lang = config.get("lang") or ""
    language = lang.replace("_", "-").split("-")[0].lower()
    multilingual = variant in ("multilingual", "lahgtna")
    if multilingual and frontend.is_arabic(lang):
        # an Arabic dialect tag (arz, apc, ...) gets the vowel marks too
        raise UnsupportedExample(_CHATTERBOX_REFUSED["ar"])
    if multilingual and language in _CHATTERBOX_REFUSED:
        raise UnsupportedExample(_CHATTERBOX_REFUSED[language])
    for key in (*_CHATTERBOX_GRAPHS, "tokenizer_config"):
        if key not in files or files[key]["repo"] != repo_id:
            raise UnsupportedExample(f"a Chatterbox voice with no {key} in its repo")
    embed_inputs = set(files["embed_tokens"].get("inputs") or
                       (["input_ids"] if variant == "turbo" else ["input_ids", "position_ids", "exaggeration"]))
    lm_inputs = set(files["model"].get("inputs") or
                    (["inputs_embeds", "attention_mask", "position_ids"] if variant == "turbo"
                     else ["inputs_embeds", "attention_mask"]))
    if not {"input_ids"} <= embed_inputs <= {"input_ids", "position_ids", "exaggeration"}:
        raise UnsupportedExample(f"Chatterbox embed_tokens inputs {sorted(embed_inputs)}")
    if not {"inputs_embeds", "attention_mask"} <= lm_inputs or \
            {n for n in lm_inputs if not n.startswith("past_key_values")} - {"inputs_embeds", "attention_mask", "position_ids"}:
        raise UnsupportedExample(f"Chatterbox language model inputs {sorted(lm_inputs)}")
    positions = "position_ids" in lm_inputs
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {lang}'
    graphs = ", ".join(f'"{files[k]["file"]}"' for k in _CHATTERBOX_GRAPHS)
    if multilingual:
        tokens = [f"# the multilingual model reads lowercase NFKD text after a [{language}] language token, "
                  "with [SPACE] for each space",
                  f'ids = tokenizer.encode("[{language}]" + unicodedata.normalize("NFKD", text.lower())'
                  '.replace(" ", "[SPACE]")).ids']
    else:
        tokens = ["ids = tokenizer.encode(text).ids"]

    def embed_feed(ids, position):
        feed = [f'"input_ids": {ids}']
        if "position_ids" in embed_inputs:
            feed.append(f'"position_ids": {position}')
        if "exaggeration" in embed_inputs:
            feed.append('"exaggeration": np.array([exaggeration], np.float32)')
        return ", ".join(feed)

    lm_feed = '"inputs_embeds": embeds, "attention_mask": np.ones((1, length), np.int64)'
    if positions:
        lm_feed += ', "position_ids": np.arange(length - embeds.shape[1], length)[None]'
    return "\n".join([
        '# pip install onnxruntime numpy huggingface_hub "tokenizers>=1.0"',
        *(["import unicodedata"] if multilingual else []),
        "import wave",
        "",
        "import numpy as np",
        "import onnxruntime",
        "from huggingface_hub import hf_hub_download",
        "from tokenizers import Tokenizer",
        "",
        f'repo = "{repo_id}"',
        f'tokenizer = Tokenizer.from_file(hf_hub_download(repo, "{files["tokenizer_config"]["file"]}")).compile()',
        "graphs = []",
        f"for name in ({graphs}):",
        '    hf_hub_download(repo, name + "_data")  # the weights, beside the graph',
        "    graphs.append(onnxruntime.InferenceSession(hf_hub_download(repo, name)))",
        "encoder, embed, lm, decoder = graphs",
        "",
        "# Chatterbox clones the voice of a reference clip, and no clip ships with the model:",
        "# give a WAV of a few seconds of one speaker (mono, 16 bit)",
        'with wave.open("reference.wav", "rb") as clip:',
        "    rate = clip.getframerate()",
        '    reference = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2").astype(np.float32) / 32768',
        "if rate != 24000:  # the speech encoder reads 24 kHz",
        "    reference = np.interp(np.linspace(0, len(reference) - 1, round(len(reference) * 24000 / rate)),",
        "                          np.arange(len(reference)), reference).astype(np.float32)",
        'cond_emb, prompt_token, x_vector, prompt_feat = encoder.run(None, {"audio_values": reference[None]})',
        "",
        f"text = {sentence}",
        *tokens,
        "",
        "exaggeration, temperature, top_p, repetition_penalty = 0.5, 0.8, 0.95, 1.2  # as phoonnx; temperature 0 is greedy",
        "rng = np.random.default_rng()",
        "start, stop = 6561, 6562  # the speech tokens that open and close the speech",
        "text_ids = np.array([ids])",
        f"embeds = embed.run(None, {{{embed_feed('text_ids', 'np.where(text_ids >= start, 0, np.arange(len(ids)) - 1)')}}})[0]",
        "embeds = np.concatenate((cond_emb, embeds), axis=1)  # the speaker conditioning comes first",
        'past = {i.name: np.zeros((1, i.shape[1], 0, i.shape[3]), np.float32) for i in lm.get_inputs() if i.name.startswith("past")}',
        "generated, length = [start], embeds.shape[1]",
        "for step in range(1, 1001):",
        f"    logits, *present = lm.run(None, {{{lm_feed}, **past}})",
        "    scores = logits[0, -1]",
        "    seen = scores[generated]  # every token said so far is penalised, not only the last",
        "    scores[generated] = np.where(seen < 0, seen * repetition_penalty, seen / repetition_penalty)",
        "    if temperature > 0:",
        "        x = scores.astype(np.float64) / temperature",
        "        probs = np.exp(x - x.max())",
        "        probs /= probs.sum()",
        "        order = np.argsort(probs)[::-1]",
        "        keep = order[:np.searchsorted(np.cumsum(probs[order]), top_p) + 1]",
        "        token = int(rng.choice(keep, p=probs[keep] / probs[keep].sum()))",
        "    else:",
        "        token = int(scores.argmax())",
        "    generated.append(token)",
        "    if token == stop:",
        "        break",
        "    past = dict(zip(past, present))",
        f"    embeds = embed.run(None, {{{embed_feed('np.array([[token]])', 'np.array([[step]])')}}})[0]",
        "    length += 1",
        "",
        "codes = generated[1:-1]  # the speech tokens, without the start and the end",
        "# the reference's own tokens go first, and three silence tokens last",
        "tokens = np.concatenate([prompt_token, np.array([codes + [4299] * 3])], axis=1)",
        "audio = decoder.run(None, {",
        '    "speech_tokens": tokens, "speaker_embeddings": x_vector, "speaker_features": prompt_feat,',
        "})[0].reshape(-1)",
        "",
        write_wav("24000"),
    ])
