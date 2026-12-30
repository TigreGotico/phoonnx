"""The MOSS-TTS-Nano example."""
import json
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


_MOSSTTS_FILES = ("model", "decode_step_path", "local_fixed_frame_path", "sp_model_path", "codec_encode_path",
                  "codec_decode_path", "global_weights_path", "local_weights_path", "codec_encode_weights_path",
                  "codec_decode_weights_path")


_MOSSTTS_IO = {"model": ({"input_ids", "attention_mask"}, {"global_hidden"}),
               "decode_step_path": ({"input_ids", "past_valid_lengths"}, {"global_hidden"}),
               "local_fixed_frame_path": ({"global_hidden", "repetition_seen_mask", "assistant_random_u",
                                           "audio_random_u"}, {"should_continue", "frame_token_ids"}),
               "codec_encode_path": ({"waveform", "input_lengths"}, {"audio_codes", "audio_code_lengths"}),
               "codec_decode_path": ({"audio_codes", "audio_code_lengths"}, {"audio", "audio_lengths"})}


# the chat prompt MOSS-TTS-Nano was trained with, as SentencePiece ids (phoonnx.engines.mosstts)
_MOSSTTS_USER_PREFIX = [600, 289, 10356, 13, 10356, 10425, 1860, 4546, 12907, 10363, 13325, 11492]


_MOSSTTS_AFTER_REFERENCE = [10356, 10425, 3965, 7738, 11492, 505, 587, 10356, 10425, 352, 500, 856, 11492, 505, 587,
                            10356, 10425, 2128, 1247, 594, 11492, 505, 587, 10356, 10425, 348, 909, 561, 3648, 11492,
                            505, 587, 10356, 10425, 2818, 1305, 355, 348, 909, 11492, 505, 587, 10356, 10425, 484,
                            339, 10367, 783, 11492, 505, 587, 10356, 10425, 2427, 980, 11492]


_MOSSTTS_ASSISTANT_PREFIX = [10356, 14, 5, 4, 8165, 430]


def mosstts(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    missing = [key for key in _MOSSTTS_FILES if key not in files]
    if missing:
        raise UnsupportedExample(f"the MOSS-TTS-Nano entry names no {', '.join(missing)}")
    for key, (inputs, outputs) in _MOSSTTS_IO.items():
        if "inputs" in files[key] and not (inputs <= set(files[key]["inputs"]) and outputs <= set(files[key]["outputs"])):
            raise UnsupportedExample(f"MOSS-TTS-Nano graph {files[key]['file']} has other inputs or outputs")
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {config.get("lang") or "the voice language"}'
    weights = ",\n             ".join(f'"{files[k]["file"]}"' for k in _MOSSTTS_FILES[6:])
    return f'''# pip install onnxruntime numpy huggingface_hub phoonnx
import wave

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from phoonnx._sentencepiece import SentencePieceProcessor

repo = "{repo_id}"
text = {sentence}
# MOSS-TTS-Nano has no built-in voices: it speaks in the voice of a reference clip.
# Give a WAV file of one speaker, about 5 to 15 seconds long.
reference = "reference.wav"

for name in ({weights}):
    hf_hub_download(repo, name)  # the graphs read their weights from these files beside them
prefill, decode_step, local_frame, codec_encode, codec_decode = (onnxruntime.InferenceSession(path) for path in (
    {hub(files["model"], repo_id)}, {hub(files["decode_step_path"], repo_id)},
    {hub(files["local_fixed_frame_path"], repo_id)}, {hub(files["codec_encode_path"], repo_id)},
    {hub(files["codec_decode_path"], repo_id)}))


# the SentencePiece tokenizer (BPE with byte fallback and the nmt_nfkc normaliser)
ids = SentencePieceProcessor({hub(files["sp_model_path"], repo_id)}).Encode(text)

with wave.open(reference) as wav:
    rate, channels = wav.getframerate(), wav.getnchannels()
    clip = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").reshape(-1, channels).mean(axis=1) / 32768
if rate != 48000:  # phoonnx resamples with scipy's polyphase filter when scipy is installed
    clip = np.interp(np.linspace(0, len(clip) - 1, round(len(clip) * 48000 / rate)), np.arange(len(clip)), clip)
stereo = np.repeat(clip[None, None, :], 2, axis=1).astype(np.float32)  # the codec reads 48 kHz stereo
reference_codes, n = codec_encode.run(None, {{"waveform": stereo, "input_lengths": np.array([stereo.shape[-1]], np.int32)}})

# each row is 17 wide: a text or slot token, then the 16 codebook tokens (1024 pads a text row)
pad = [1024] * 16
rows = ([[t] + pad for t in {_MOSSTTS_USER_PREFIX} + [6]]  # 6 starts audio
        + [[8] + [int(c) for c in frame] for frame in reference_codes[0, :int(n[0])]]  # 8: the user's audio
        + [[t] + pad for t in [7] + {_MOSSTTS_AFTER_REFERENCE}  # 7 ends audio
           + ids + {_MOSSTTS_ASSISTANT_PREFIX} + [6]])

out = prefill.run(None, {{"input_ids": np.array([rows], np.int32), "attention_mask": np.ones((1, len(rows)), np.int32)}})
names = [o.name for o in prefill.get_outputs()]
# the sampling (temperature 0.8, top-p 0.95, top-k 25, repetition penalty 1.2) is inside the local graph;
# the graph takes its random draws as inputs, so a fixed seed gives the same audio each run
rng = np.random.default_rng(0)
seen = np.zeros((1, 16, 1024), np.int32)  # the tokens each codebook used so far, for the repetition penalty
codes = []
for step in range(375):  # at most 30 seconds: 12.5 frames a second
    state = dict(zip(names, out))
    hidden = state["global_hidden"][:, -1]
    past = {{k.replace("present_", "past_"): v for k, v in state.items() if k.startswith("present_")}}
    draws = {{"assistant_random_u": np.array([min(0.99999994, rng.random())], np.float32),
             "audio_random_u": np.array([[min(0.99999994, rng.random()) for _ in range(16)]], np.float32)}}
    should_continue, frame = local_frame.run(["should_continue", "frame_token_ids"], {{
        "global_hidden": hidden, "repetition_seen_mask": seen, **draws}})
    if not should_continue.reshape(-1)[0]:
        break
    frame = [int(t) for t in frame.reshape(-1)]
    seen[0, np.arange(16), frame] = 1
    codes.append(frame)
    out = decode_step.run(None, {{"input_ids": np.array([[[9] + frame]], np.int32),  # 9: the assistant's audio
                                 "past_valid_lengths": np.array([len(rows) + step], np.int32), **past}})
    names = [o.name for o in decode_step.get_outputs()]

audio, lengths = codec_decode.run(None, {{"audio_codes": np.array([codes], np.int32),
                                         "audio_code_lengths": np.array([len(codes)], np.int32)}})
audio = audio[0, :, :lengths[0]].mean(axis=0)  # stereo to mono

{write_wav("48000")}'''
