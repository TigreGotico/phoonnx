#!/usr/bin/env python3
"""Compare an exported Pocket TTS directory with the pocket-tts PyTorch model.

Both sides get the same text tokens, the same speaker state and the same noise for
each frame. The ONNX side runs through ``phoonnx.engines.pockettts.PocketTTSAdapter``.
The script prints the maximum absolute difference of:

* the latent frames that the generation loop produces;
* the audio that the Mimi decoder makes from the same latent frames;
* the audio of the full pipeline (ONNX latents and ONNX decoder against PyTorch);
* the voice-cloning embeddings that the Mimi encoder makes from one clip.

Usage::

    python parity.py --bundle velvet_mini.pt --onnx-dir ./pocket-export-7m
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import load_from_bundle, load_from_kyutai  # noqa: E402

from phoonnx.engines.pockettts import DECODE_CHUNK_FRAMES, PocketTTSAdapter  # noqa: E402


class FixedNoise:
    """Stands in for ``numpy.random.Generator``: returns preset unit-variance rows."""

    def __init__(self, rows):
        self.rows, self.index = rows, 0

    def normal(self, mean, std, shape):
        row = self.rows[self.index].reshape(shape) * std + mean
        self.index += 1
        return row


class _Cfg:
    def __init__(self, **engine_params):
        self.engine_params = engine_params


def make_adapter(onnx_dir, voice):
    d = Path(onnx_dir)
    adapter = PocketTTSAdapter()
    adapter.configure(_Cfg(
        bundle_path=str(d / "bundle.json"),
        text_conditioner_path=str(d / "text_conditioner.onnx"),
        flow_lm_flow_path=str(d / "flow_lm_flow.onnx"),
        mimi_decoder_path=str(d / "mimi_decoder.onnx"),
        mimi_encoder_path=str(d / "mimi_encoder.onnx"),
        tokenizer_path=str(d / "tokenizer.model"),
        bos_path=str(d / "bos_before_voice.npy"),
        voice_state_path=str(d / "voices" / f"{voice}.safetensors")))
    session = onnxruntime.InferenceSession(str(d / "flow_lm_main.onnx"),
                                           providers=["CPUExecutionProvider"])
    return adapter, session


@torch.no_grad()
def torch_latents(tts, state, tokens, noise, frames_after_eos, frame_limit):
    from pocket_tts.modules.stateful_module import increment_steps  # noqa: F401

    queue = []
    original = torch.nn.init.normal_

    def fixed_normal(tensor, mean=0.0, std=1.0):
        row = queue.pop(0) if queue else torch.zeros(tensor.shape)
        return tensor.copy_(row.reshape(tensor.shape) * std + mean)

    torch.nn.init.normal_ = fixed_normal
    try:
        state = copy.deepcopy(state)
        current = tts._flow_lm_current_end(state)
        tts._expand_kv_cache(state, sequence_length=current + tokens.shape[1] + frame_limit)
        tts._run_flow_lm_and_increment_step(model_state=state, text_tokens=tokens)
        latent = torch.full((1, 1, tts.flow_lm.ldim), float("nan"))
        latents, eos_step = [], None
        for step in range(frame_limit):
            queue.append(torch.from_numpy(noise[step]))
            nxt, is_eos = tts._run_flow_lm_and_increment_step(
                model_state=state, backbone_input_latents=latent)
            if is_eos.item() and eos_step is None and step >= tts._MIN_FRAMES_BEFORE_EOS:
                eos_step = step
            if eos_step is not None and step >= eos_step + frames_after_eos:
                break
            latents.append(nxt)
            latent = nxt
    finally:
        torch.nn.init.normal_ = original
    return torch.cat(latents, dim=1).numpy()


@torch.no_grad()
def torch_decode(tts, latents):
    from pocket_tts.modules.stateful_module import increment_steps, init_states

    per_latent = int(tts.mimi.encoder_frame_rate / tts.mimi.frame_rate)
    state = init_states(tts.mimi, batch_size=1, sequence_length=latents.shape[1] * per_latent + 64)
    lm = tts.flow_lm
    out = []
    for i in range(0, latents.shape[1], DECODE_CHUNK_FRAMES):
        chunk = torch.from_numpy(latents[:, i:i + DECODE_CHUNK_FRAMES])
        out.append(tts.mimi.decode_from_latent(chunk * lm.emb_std + lm.emb_mean, state).reshape(-1))
        increment_steps(tts.mimi, state, increment=per_latent * chunk.shape[1])
    return torch.cat(out).numpy()


def onnx_decode(adapter, latents):
    state = adapter.init_state(adapter.mimi_state_manifest)
    out = []
    for i in range(0, latents.shape[1], DECODE_CHUNK_FRAMES):
        outputs = adapter.mimi_decoder.run(
            None, {"latent": latents[:, i:i + DECODE_CHUNK_FRAMES], **state})
        adapter._update_state(state, outputs, adapter.mimi_state_manifest, output_offset=1)
        out.append(np.asarray(outputs[0]).reshape(-1))
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--bundle")
    src.add_argument("--kyutai-variant")
    parser.add_argument("--onnx-dir", required=True)
    parser.add_argument("--voice", default="alba")
    parser.add_argument("--text", default="The quick brown fox jumps over the lazy dog.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--flow-gain", type=float, default=1.0,
                        help="scale the PyTorch cond_embed weight and pass the same gain to the adapter")
    args = parser.parse_args()

    tts, _, _, voices, _ = (load_from_bundle(args.bundle) if args.bundle
                            else load_from_kyutai(args.kyutai_variant))
    with torch.no_grad():
        tts.flow_lm.flow_net.cond_embed.weight.mul_(args.flow_gain)
    adapter, session = make_adapter(args.onnx_dir, args.voice)
    ids = adapter.encode_text(args.text, None, None)[0]
    tokens = np.asarray(ids, np.int64).reshape(1, -1)
    frames_after_eos = adapter._frames_after_eos(tokens)
    frame_limit = adapter._max_frames(tokens.shape[1])
    noise = np.random.default_rng(args.seed).standard_normal(
        (frame_limit, adapter.latent_dim)).astype(np.float32)

    ref = torch_latents(tts, voices[args.voice], torch.from_numpy(tokens), noise,
                        frames_after_eos, frame_limit)
    got = np.concatenate(list(adapter.iter_latents(
        tokens, adapter.voice_state, session, adapter.temperature, adapter.lsd_steps,
        adapter.eos_threshold, FixedNoise(noise), args.flow_gain)), axis=1)
    print(f"frames: torch {ref.shape[1]}, onnx {got.shape[1]}")
    n = min(ref.shape[1], got.shape[1])
    print(f"latents max abs diff: {np.abs(ref[:, :n] - got[:, :n]).max():.3e}")

    ref_audio = torch_decode(tts, ref)
    dec_audio = onnx_decode(adapter, ref)
    print(f"decoder max abs diff (same latents): {np.abs(ref_audio - dec_audio).max():.3e}"
          f" over {ref_audio.size} samples, torch peak {np.abs(ref_audio).max():.3f}")
    full = onnx_decode(adapter, got)
    m = min(full.size, ref_audio.size)
    print(f"pipeline audio max abs diff: {np.abs(full[:m] - ref_audio[:m]).max():.3e}")

    # A length that is not a whole number of frames, so the graph's padding runs.
    clip = ref_audio[: 1920 * 20 + 777]
    with torch.no_grad():
        ref_emb = tts._encode_audio(torch.from_numpy(clip).reshape(1, 1, -1)).numpy()
    got_emb = adapter.encode_reference(clip)
    print(f"encoder frames: torch {ref_emb.shape[1]}, onnx {got_emb.shape[1]}; "
          f"max abs diff {np.abs(ref_emb - got_emb).max():.3e}, "
          f"torch peak {np.abs(ref_emb).max():.3f}")


if __name__ == "__main__":
    main()
