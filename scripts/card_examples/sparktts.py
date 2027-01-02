"""The Spark-TTS example."""
import json
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


_SPARKTTS_FEEDS = {"model": ({"input_ids", "attention_mask", "position_ids"}, {"logits"}),
                   "vocoder_path": ({"semantic_tokens", "global_tokens"}, set())}


def sparktts(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    for key, (inputs, outputs) in _SPARKTTS_FEEDS.items():
        if key not in files:
            raise UnsupportedExample(f"a Spark-TTS voice with no {key}")
        if "inputs" in files[key] and not (inputs <= set(files[key]["inputs"]) and outputs <= set(files[key]["outputs"])):
            raise UnsupportedExample(f"Spark-TTS {files[key]['file']} has inputs {sorted(files[key]['inputs'])}")
    if "speaker_tokens_path" not in files:
        raise UnsupportedExample("a Spark-TTS voice with no preset speaker tokens")
    model = files["model"]
    weights = {"repo": model["repo"], "file": model["file"] + "_data"}
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {config.get("lang")}'
    return "\n".join([
        '# pip install onnxruntime numpy huggingface_hub "tokenizers>=1.0"',
        "import json",
        "import wave",
        "",
        "import numpy as np",
        "import onnxruntime",
        "from huggingface_hub import hf_hub_download",
        "from tokenizers import Tokenizer",
        "",
        f'repo = "{repo_id}"',
        f"tokenizer = Tokenizer.from_file({hub(files['bpe_tokenizer_path'], repo_id)}).compile()",
        "token = tokenizer.token_to_id",
        f"{hub(weights, repo_id)}  # the weights, beside the graph",
        f"lm = onnxruntime.InferenceSession({hub(model, repo_id)})",
        f"vocoder = onnxruntime.InferenceSession({hub(files['vocoder_path'], repo_id)})",
        "# the speaker is 32 BiCodec global tokens; for your own voice, phoonnx turns 6 s of audio into them",
        "# with the repo's speaker_encoder_tokenizer.onnx (phoonnx.engines.sparktts.tokenize_reference)",
        f"global_tokens = json.load(open({hub(files['speaker_tokens_path'], repo_id)}))[\"global_tokens\"]",
        "",
        f"text = {sentence}",
        'ids = [token("<|task_tts|>"), token("<|start_content|>")] + tokenizer.encode(text).ids',
        'ids += [token("<|end_content|>"), token("<|start_global_token|>")]',
        'ids += [token("<|bicodec_global_0|>") + t for t in global_tokens] + [token("<|end_global_token|>")]',
        "",
        "temperature, top_k, top_p = 0.8, 50, 0.95  # as Spark-TTS samples; temperature 0 is greedy",
        "rng = np.random.default_rng()",
        'past = {i.name: np.zeros((1, i.shape[1], 0, i.shape[3]), np.float32) for i in lm.get_inputs() if i.name.startswith("past")}',
        "names = [o.name for o in lm.get_outputs()]",
        'feed = {"input_ids": np.array([ids]), "attention_mask": np.ones((1, len(ids)), np.int64),',
        '        "position_ids": np.arange(len(ids))[None]}',
        "codes = []",
        "for step in range(3000):  # about 60 s of audio at 50 tokens a second",
        "    out = dict(zip(names, lm.run(None, {**feed, **past})))",
        '    logits = out["logits"][0, -1].astype(np.float64)',
        "    if temperature == 0:",
        "        next_token = int(logits.argmax())",
        "    else:  # temperature, then top-k, then top-p, as Hugging Face generate",
        "        logits /= temperature",
        "        logits[logits < np.sort(logits)[-top_k]] = -np.inf",
        "        probs = np.exp(logits - logits.max())",
        "        probs /= probs.sum()",
        "        order = np.argsort(probs)[::-1]",
        "        keep = order[:np.searchsorted(np.cumsum(probs[order]), top_p) + 1]",
        "        next_token = int(rng.choice(keep, p=probs[keep] / probs[keep].sum()))",
        '    if next_token == token("<|im_end|>"):',
        "        break",
        "    codes.append(next_token)",
        '    past = {name: out[name.replace("past_key_values", "present")] for name in past}',
        '    feed = {"input_ids": np.array([[next_token]]), "attention_mask": np.ones((1, len(ids) + step + 1), np.int64),',
        '            "position_ids": np.array([[len(ids) + step]])}',
        "",
        'semantic = [c - token("<|bicodec_semantic_0|>") for c in codes if 0 <= c - token("<|bicodec_semantic_0|>") < 8192]',
        "audio = vocoder.run(None, {",
        '    "semantic_tokens": np.array([semantic], dtype=np.int64),',
        '    "global_tokens": np.array(global_tokens, dtype=np.int64).reshape(1, 1, -1),',
        "})[0].reshape(-1)",
        "",
        write_wav("16000"),
    ])
