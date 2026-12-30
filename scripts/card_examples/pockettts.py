"""The Pocket TTS example."""
import json
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


_POCKET_KEYS = ("model", "bundle_path", "tokenizer_path", "text_conditioner_path", "flow_lm_flow_path",
                "mimi_decoder_path", "voice_state_path")


_POCKET_IO = {"text_conditioner_path": {"token_ids"}, "flow_lm_flow_path": {"c", "s", "t", "x"},
              "mimi_decoder_path": {"latent"}, "model": {"sequence", "text_embeddings"}}


_POCKET_LANGS = ("en", "fr", "de", "it", "pt", "es")


def pockettts(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    for key in _POCKET_KEYS:
        if key not in files:
            raise UnsupportedExample(f"a Pocket TTS voice with no {key}")
    for key, needed in _POCKET_IO.items():
        if "inputs" in files[key] and not needed <= {n for n in files[key]["inputs"] if not n.startswith("state_")}:
            raise UnsupportedExample(f"Pocket TTS {key} names {sorted(files[key]['inputs'])}")
    lang = (config.get("lang") or "en").split("-")[0]
    if lang not in _POCKET_LANGS:
        raise UnsupportedExample(f"Pocket TTS was not trained on {lang}")
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {lang}'
    graphs = ",\n    ".join(f'"{files[k]["file"]}"' for k in ("text_conditioner_path", "model", "flow_lm_flow_path",
                                                              "mimi_decoder_path"))
    return "\n".join([
        '# pip install onnxruntime numpy huggingface_hub "tokenizers>=1.0"',
        "import json",
        "import math",
        "import struct",
        "import wave",
        "",
        "import numpy as np",
        "import onnxruntime",
        "from huggingface_hub import hf_hub_download",
        "from tokenizers import Tokenizer, models",
        "",
        f'repo = "{repo_id}"',
        f"bundle = json.load(open({hub(files['bundle_path'], repo_id)}))  # sizes and the graphs' state tensors",
        "text_conditioner, flow_lm_main, flow_lm_flow, mimi_decoder = (",
        "    onnxruntime.InferenceSession(hf_hub_download(repo, f)) for f in (",
        f"    {graphs}))",
        "",
        "",
        "def fields(data):  # the (number, value) fields of a protobuf message",
        "    i = 0",
        "    while i < len(data):",
        "        key, i = varint(data, i)",
        "        if key & 7 == 0:",
        "            value, i = varint(data, i)",
        "        elif key & 7 == 5:",
        '            value, i = struct.unpack("<f", data[i:i + 4])[0], i + 4',
        "        else:",
        "            size, i = varint(data, i)",
        "            value, i = data[i:i + size], i + size",
        "        yield key >> 3, value",
        "",
        "",
        "def varint(data, i):",
        "    value = shift = 0",
        "    while data[i] & 128:",
        "        value, shift, i = value | (data[i] & 127) << shift, shift + 7, i + 1",
        "    return value | data[i] << shift, i + 1",
        "",
        "",
        "# tokenizer.model is a SentencePiece unigram model: its pieces and scores give the same ids",
        f"pieces = [dict(fields(p)) for n, p in fields(open({hub(files['tokenizer_path'], repo_id)}, \"rb\").read()) if n == 1]",
        "unk = next(i for i, p in enumerate(pieces) if p.get(3) == 2)",
        "tokenizer = Tokenizer(models.Unigram([(p[1].decode(), p.get(2, 0.0)) for p in pieces], unk)).compile()",
        "",
        f"text = {sentence}",
        "# the model was trained on sentences that start with a capital and end with a mark",
        'text = text.strip().replace("\\n", " ").replace("  ", " ")',
        'if bundle.get("remove_semicolons"):',
        '    text = text.replace(";", ",")',
        "frames_after_eos = 3 if len(text.split()) <= 4 else 1",
        "text = text[0].upper() + text[1:] + (\".\" if text[-1].isalnum() else \"\")",
        'if bundle.get("pad_with_spaces_for_short_inputs") and len(text.split()) < 5:',
        '    text = " " * 8 + text',
        'ids = tokenizer.encode(("▁" + text).replace(" ", "▁")).ids  # SentencePiece writes a space as "▁", one in front',
        "",
        "# the voice is the main transformer's state after it heard the speaker; voices/ holds the other speakers.",
        "# To clone a clip instead, run it through mimi_encoder.onnx, put bos_before_voice.npy in front, and",
        "# feed that to flow_lm_main as text_embeddings with an empty sequence, from the start state.",
        f"data = open({hub(files['voice_state_path'], repo_id)}, \"rb\").read()",
        'size = int.from_bytes(data[:8], "little")',
        "saved = {name: np.frombuffer(data[8 + size + a:8 + size + b], dtype={\"F32\": np.float32, \"I64\": np.int64,",
        '                                                                  "BOOL": np.bool_}[t["dtype"]]).reshape(t["shape"])',
        '         for name, t in json.loads(data[8:8 + size]).items() if name != "__metadata__" for a, b in [t["data_offsets"]]}',
        'dtypes = {"float32": np.float32, "float16": np.float16, "int64": np.int64, "bool": np.bool_}',
        "",
        "",
        "def start(entry):  # a state tensor at the start of a stream",
        '    return np.full(entry["shape"], {"nan": np.nan, "ones": 1}.get(entry["fill"], 0), dtype=dtypes[entry["dtype"]])',
        "",
        "",
        "voice_state = {}",
        'for entry in bundle["flow_lm_state_manifest"]:',
        "    tensor = start(entry)",
        "    source = saved.get(f\"{entry['module']}/{entry['key']}\")",
        '    if source is None and entry["key"] == "step":  # a saved voice names its step count "offset"',
        "        source = saved.get(f\"{entry['module']}/offset\")",
        "    if source is not None:  # a saved cache shorter than the graph's goes at the start",
        "        source = source.astype(tensor.dtype).reshape(tensor.shape if source.size == tensor.size else source.shape)",
        "        tensor[tuple(slice(0, n) for n in source.shape)] = source[tuple(slice(0, n) for n in tensor.shape)]",
        '    voice_state[entry["input_name"]] = tensor',
        "",
        "",
        "def step(session, manifest, offset, **feeds):  # run a graph and carry its state to the next call",
        "    outputs = session.run(None, {**feeds, **state[manifest]})",
        "    for entry in bundle[manifest]:",
        '        state[manifest][entry["input_name"]] = outputs[offset + entry["index"]]',
        "    return outputs",
        "",
        "",
        "state = {\"flow_lm_state_manifest\": voice_state,",
        "         \"mimi_state_manifest\": {e[\"input_name\"]: start(e) for e in bundle[\"mimi_state_manifest\"]}}",
        "temperature, steps, eos_threshold, seed = 0.7, 1, -4.0, 0",
        "dt = 1 / steps",
        "rng = np.random.default_rng(seed)",
        'latent_dim = bundle["latent_dim"]',
        'embeddings = text_conditioner.run(None, {"token_ids": np.array([ids], dtype=np.int64)})[0]',
        'step(flow_lm_main, "flow_lm_state_manifest", 2, sequence=np.zeros((1, 0, latent_dim), dtype=np.float32),',
        "     text_embeddings=embeddings.reshape(1, -1, embeddings.shape[-1]))",
        "after_eos = bundle.get(\"model_recommended_frames_after_eos\")",
        "after_eos = frames_after_eos + 2 if after_eos is None else after_eos  # frames to make once the end logit fires",
        "frame, codes, eos = np.full((1, 1, latent_dim), np.nan, dtype=np.float32), [], None",
        'for n in range(math.ceil((len(ids) / 3 + 2) * bundle["frame_rate"])):  # about 3 tokens a second, and 2 s more',
        '    conditioning, eos_logit = step(flow_lm_main, "flow_lm_state_manifest", 2, sequence=frame,',
        '                                   text_embeddings=np.zeros((1, 0, bundle["conditioning_dim"]), dtype=np.float32))[:2]',
        "    if eos is None and float(eos_logit.squeeze()) > eos_threshold:",
        "        eos = n",
        "    if eos is not None and n >= eos + after_eos:",
        "        break",
        "    x = rng.normal(0.0, math.sqrt(temperature), (1, latent_dim)).astype(np.float32)",
        "    for j in range(steps):  # Euler steps of the flow from noise to the next latent frame",
        '        x = x + flow_lm_flow.run(None, {"c": conditioning, "s": np.array([[j / steps]], dtype=np.float32),',
        '                                        "t": np.array([[j / steps + dt]], dtype=np.float32), "x": x})[0] * dt',
        "    frame = x.reshape(1, 1, latent_dim)",
        "    codes.append(frame)",
        "",
        "codes = np.concatenate(codes, axis=1)",
        'audio = np.concatenate([step(mimi_decoder, "mimi_state_manifest", 1, latent=codes[:, i:i + 15])[0].reshape(-1)',
        "                        for i in range(0, codes.shape[1], 15)])",
        "",
        write_wav('bundle["sample_rate"]')])
