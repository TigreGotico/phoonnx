#!/usr/bin/env python3
"""Export a Kyutai Pocket TTS checkpoint to the five ONNX graphs that
``phoonnx.engines.pockettts.PocketTTSAdapter`` reads.

Graphs::

    text_conditioner : token_ids [1, N] int64                  -> text_embeddings [1, N, d_model]
    flow_lm_main     : sequence [1, S, 32], text_embeddings [1, N, d_model], state_*
                                                               -> conditioning [1, z], eos_logit [1, 1], out_state_*
    flow_lm_flow     : c [1, z], s [1, 1], t [1, 1], x [1, 32] -> flow [1, 32]
    mimi_decoder     : latent [1, F, 32], state_*              -> audio [1, 1, 1920 F], out_state_*
    mimi_encoder     : audio [1, 1, samples]                   -> embeddings [1, ceil(samples / 1920), d_model]

``flow_lm_main`` keeps one key/value cache and one position counter per transformer
layer. The cache holds ``num_kv_heads`` heads, so a grouped-query model (7m) has a
smaller cache than its query head count suggests. ``mimi_decoder`` keeps the
convolution tails and a sliding key/value window of ``context`` steps per decoder
transformer layer, so a stream of any length decodes with a fixed state size.

The 2026-10 English models use a "drifting" flow head: one evaluation of the head
gives the next latent frame, with no time inputs. ``flow_lm_flow`` returns
``head(c, x) - x``, so the adapter's Euler step ``x + flow * 1`` with one step gives
the head's output. The graph accepts ``s`` and ``t`` and does not use them.

Usage::

    python export.py --bundle velvet_mini.pt --out ./pocket-export-7m
    python export.py --kyutai-variant english_18m_2026-10 --out ./pocket-export-18m
"""
import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
from torch import nn

FLOW_CACHE_LENGTH = 1000


# ----------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------

def load_from_bundle(path):
    """Build a TTSModel from a VelvetVoice "pocket-hybrid" bundle.

    The bundle holds the pocket-tts config, the full state dict (with the Mimi
    encoder weights that voice cloning needs), the tokenizer and the speaker states.
    """
    from pocket_tts import TTSModel
    from pocket_tts.models.mimi import build_mimi
    from pocket_tts.models.tts_model import stamp_state_names
    from pocket_tts.utils.config import Config

    data = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
    if data.get("format") != "pocket-hybrid" or data.get("format_version") != 1:
        raise ValueError(f"{path} is not a pocket-hybrid v1 bundle")
    tok_name = "tokenizer.json" if data["tokenizer_kind"] == "tokenizers" else "tokenizer.model"
    tok_path = Path(tempfile.mkdtemp(prefix="pocket-tokenizer-")) / tok_name
    tok_path.write_bytes(data["tokenizer"])
    config = Config.model_validate(data["config"])
    config.flow_lm.lookup_table.tokenizer_path = str(tok_path)
    model = TTSModel._from_pydantic_config(
        config, config.default_temperature, 1, None, config.default_eos_threshold, origin=None)
    model.flow_lm.speaker_proj_weight = nn.Parameter(torch.zeros(
        config.flow_lm.transformer.d_model, config.mimi.inner_dim or config.mimi.seanet.dimension))
    model.mimi = build_mimi(config.mimi)
    model.load_state_dict(data["weights"], strict=True)
    stamp_state_names(model)
    return model.eval(), config, tok_path, data["voices"], f"english_{data['model']}_2026-10"


def load_from_kyutai(variant):
    """Load a released pocket-tts variant and its published speaker states."""
    from huggingface_hub import HfApi, hf_hub_download
    from pocket_tts import TTSModel
    from pocket_tts.utils.utils import download_if_necessary

    model = TTSModel.load_model(language=variant).eval()
    config = model.config
    tok_path = Path(download_if_necessary(str(config.flow_lm.lookup_table.tokenizer_path)))
    repo, revision = "kyutai/pocket-tts-without-voice-cloning", None
    weights = str(config.weights_path_without_voice_cloning)
    if "@" in weights:
        revision = weights.rsplit("@", 1)[1]
    prefix = f"languages/{variant}/embeddings/"
    voices = {}
    for name in HfApi().list_repo_files(repo, revision=revision):
        if name.startswith(prefix) and name.endswith(".safetensors"):
            local = hf_hub_download(repo, name, revision=revision)
            voices[Path(name).stem] = model.get_state_for_audio_prompt(Path(local))
    return model, config, tok_path, voices, variant


# ----------------------------------------------------------------------------
# Export-friendly attention
# ----------------------------------------------------------------------------

def rope(q, k, offset, max_period):
    """Rotary embedding with a tensor offset. Same maths as pocket_tts.modules.rope."""
    d = q.shape[-1]
    ds = torch.arange(d // 2, dtype=torch.float32)
    freqs = torch.exp(ds * (-math.log(max_period) * 2 / d))
    ts = torch.ones_like(q[0, :, 0, 0]).cumsum(0) - 1 + offset.to(torch.float32)
    ang = freqs[None, :] * ts[:, None]
    rotr, roti = torch.cos(ang)[None, :, None, :], torch.sin(ang)[None, :, None, :]

    def rot(x):
        x = x.reshape(x.shape[0], x.shape[1], x.shape[2], d // 2, 2)
        xr, xi = x[..., 0], x[..., 1]
        return torch.stack([xr * rotr - xi * roti, xr * roti + xi * rotr], dim=-1).flatten(-2)
    return rot(q), rot(k)


def attend(attn, q, keys, values, mask):
    """Softmax attention of q [1, t, H, d] over keys/values [1, T, Hkv, d]."""
    groups = attn.num_heads // attn.num_kv_heads
    q = q.transpose(1, 2)

    def heads(x):
        x = x.masked_fill(torch.isnan(x), 0.0).transpose(1, 2)
        if groups == 1:
            return x
        b, h, t, d = x.shape
        return x[:, :, None].expand(b, h, groups, t, d).reshape(b, h * groups, t, d)
    k, v = heads(keys), heads(values)
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(~mask[None, None], float("-inf"))
    x = torch.softmax(scores, dim=-1) @ v
    x = x.transpose(1, 2).flatten(2)
    return attn.out_proj(x)


def project_qkv(attn, x):
    p = attn.in_proj(x)
    b, t, _ = p.shape
    d = attn.dim_per_head
    q = p[..., : attn.attn_dim].reshape(b, t, attn.num_heads, d)
    kv = p[..., attn.attn_dim:].reshape(b, t, 2, attn.num_kv_heads, d)
    return q, kv[:, :, 0], kv[:, :, 1]


def linear_cache_attention(attn, x, cache, offset):
    """FlowLM attention over a fixed-capacity linear cache.

    The new keys go to positions ``offset .. offset + t - 1``. The write is a scatter,
    so the graph has no data-dependent slicing.
    """
    q, k, v = project_qkv(attn, x)
    q, k = rope(q, k, offset, attn.rope.max_period)
    capacity = cache.shape[2]
    pos = torch.arange(capacity, dtype=torch.int64)
    pos_q = offset + torch.ones_like(k[0, :, 0, 0]).cumsum(0).to(torch.int64) - 1
    index = pos_q.view(1, -1, 1, 1).expand(k.shape)
    new_k = torch.scatter(cache[0], 1, index, k)
    new_v = torch.scatter(cache[1], 1, index, v)
    t = torch.ones_like(k[0, :, 0, 0]).sum().to(torch.int64).reshape(1)
    mask = pos[None, :] <= pos_q[:, None]
    out = attend(attn, q, new_k, new_v, mask)
    return out, torch.stack([new_k, new_v]), offset + t


def window_attention(attn, x, cache, offset):
    """Mimi attention over a sliding window of ``context`` past steps.

    ``cache`` holds the keys and values of positions ``offset - C .. offset - 1``.
    """
    q, k, v = project_qkv(attn, x)
    q, k = rope(q, k, offset, attn.rope.max_period)
    window = cache.shape[2]
    keys = torch.cat([cache[0], k], 1)
    values = torch.cat([cache[1], v], 1)
    pos_k = offset - window + torch.ones_like(keys[0, :, 0, 0]).cumsum(0).to(torch.int64) - 1
    pos_q = offset + torch.ones_like(k[0, :, 0, 0]).cumsum(0).to(torch.int64) - 1
    delta = pos_q[:, None] - pos_k[None, :]
    mask = (pos_k[None, :] >= 0) & (delta >= 0) & (delta < attn.context)
    out = attend(attn, q, keys, values, mask)
    t = torch.ones_like(k[0, :, 0, 0]).sum().to(torch.int64).reshape(1)
    return out, torch.stack([keys[:, -window:], values[:, -window:]]), offset + t


def run_layer(layer, x, cache, offset, attention):
    update, cache, offset = attention(layer.self_attn, layer.norm1(x), cache, offset)
    x = x + layer.layer_scale_1(update)
    h = layer.norm2(x)
    x = x + layer.layer_scale_2(layer.linear2(nn.functional.gelu(layer.linear1(h), approximate="tanh")))
    return x, cache, offset


# ----------------------------------------------------------------------------
# Graph wrappers
# ----------------------------------------------------------------------------

class TextConditioner(nn.Module):
    def __init__(self, flow_lm):
        super().__init__()
        self.conditioner = flow_lm.conditioner

    def forward(self, token_ids):
        return self.conditioner(token_ids)


class FlowLMMain(nn.Module):
    def __init__(self, flow_lm):
        super().__init__()
        self.lm = flow_lm

    def forward(self, sequence, text_embeddings, *state):
        lm = self.lm
        sequence = torch.where(torch.isnan(sequence), lm.bos_emb, sequence)
        x = torch.cat([text_embeddings, lm.input_linear(sequence)], dim=1)
        new_state = []
        for i, layer in enumerate(lm.transformer.layers):
            x, cache, offset = run_layer(layer, x, state[2 * i], state[2 * i + 1],
                                         linear_cache_attention)
            new_state += [cache, offset]
        x = lm.out_norm(x)[:, -1]
        if lm.z_proj is not None:
            x = lm.z_proj(x)
        return (x, lm.out_eos(x), *new_state)


class FlowLMFlow(nn.Module):
    def __init__(self, flow_lm):
        super().__init__()
        self.net = flow_lm.flow_net
        self.flow_type = flow_lm.flow_type

    def forward(self, c, s, t, x):
        if self.flow_type == "lsd":
            return self.net(c, s, t, x)
        unused = (s + t).sum() * 0.0
        if self.flow_type == "drifting":
            return self.net(c, x) - x + unused
        if self.flow_type == "pointwise":
            return self.net(c, x) + unused
        raise ValueError(f"flow type {self.flow_type} has no ONNX export")


def mimi_conv_modules(mimi):
    """Every stateful conv on the decoder path, and the subset whose state is non-empty.

    A conv with kernel size equal to its stride keeps an empty tail; it needs a state
    entry for the pocket-tts code but no graph input.
    """
    from pocket_tts.modules.conv import StreamingConv1d, StreamingConvTranspose1d

    every, carried = [], []
    for root in ("upsample", "decoder"):
        for name, module in getattr(mimi, root).named_modules():
            full = f"{root}.{name}" if name else root
            if isinstance(module, StreamingConv1d):
                every.append(module)
                if module._effective_kernel_size - module._stride > 0:
                    carried.append((module, full, "previous"))
            elif isinstance(module, StreamingConvTranspose1d):
                every.append(module)
                if module._kernel_size - module._stride > 0:
                    carried.append((module, full, "partial"))
    return every, carried


class MimiDecoder(nn.Module):
    def __init__(self, tts):
        super().__init__()
        self.mimi = tts.mimi
        self.flow_lm = tts.flow_lm
        self.conv_modules, self.conv_states = mimi_conv_modules(self.mimi)

    def forward(self, latent, *state):
        mimi = self.mimi
        latent = latent * self.flow_lm.emb_std + self.flow_lm.emb_mean
        model_state = {m._module_absolute_name: m.init_state(1, 0) for m in self.conv_modules}
        for (module, _, key), tensor in zip(self.conv_states, state):
            model_state[module._module_absolute_name] = {key: tensor.clone()}
        x = mimi.quantizer(latent.transpose(-1, -2))
        x = mimi.upsample(x, model_state)
        proj = mimi.decoder_transformer
        x = x.transpose(1, 2)
        if proj.input_proj is not None:
            x = proj.input_proj(x)
        rest = state[len(self.conv_states):]
        new_attn = []
        for i, layer in enumerate(proj.transformer.layers):
            x, cache, offset = run_layer(layer, x, rest[2 * i], rest[2 * i + 1], window_attention)
            new_attn += [cache, offset]
        x = proj.output_projs[0](x).transpose(1, 2)
        audio = mimi.decoder(x, model_state)
        new_conv = [model_state[m._module_absolute_name][k] for m, _, k in self.conv_states]
        return (audio, *new_conv, *new_attn)


class MimiEncoder(nn.Module):
    def __init__(self, tts):
        super().__init__()
        self.mimi = tts.mimi
        self.speaker_proj = tts.flow_lm.speaker_proj_weight

    def forward(self, audio):
        mimi = self.mimi
        # Pad the end with silence to whole frames, as pocket-tts does before encoding.
        frame = mimi.frame_size
        count = torch.ones_like(audio[0, 0]).sum()
        keep = torch.arange(torch.ceil(count / frame).to(torch.int64) * frame)
        audio = torch.cat([audio, torch.zeros(1, 1, frame - 1)], -1).index_select(-1, keep)
        x = mimi.encoder(audio, model_state=None)
        proj = mimi.encoder_transformer
        x = x.transpose(1, 2)
        if proj.input_proj is not None:
            x = proj.input_proj(x)
        for layer in proj.transformer.layers:
            attn = layer.self_attn
            empty = torch.zeros(2, 1, 1, attn.num_kv_heads, attn.dim_per_head)
            x, _, _ = run_layer(layer, x, empty, torch.zeros(1, dtype=torch.int64),
                                window_attention)
        x = proj.output_projs[0](x).transpose(1, 2)
        x = mimi._to_framerate(x).transpose(1, 2)
        return nn.functional.linear(x, self.speaker_proj)


# ----------------------------------------------------------------------------
# Manifests
# ----------------------------------------------------------------------------

def _entry(index, module, key, shape, dtype, fill):
    return {"index": index, "input_name": f"state_{index}", "output_name": f"out_state_{index}",
            "module": module, "key": key, "path": f"{module}/{key}",
            "shape": list(shape), "dtype": dtype, "fill": fill}


def flow_manifest(flow_lm):
    entries = []
    for i, layer in enumerate(flow_lm.transformer.layers):
        attn = layer.self_attn
        module = f"transformer.layers.{i}.self_attn"
        shape = (2, 1, FLOW_CACHE_LENGTH, attn.num_kv_heads, attn.dim_per_head)
        entries.append(_entry(len(entries), module, "cache", shape, "float32", "zeros"))
        entries.append(_entry(len(entries), module, "offset", (1,), "int64", "zeros"))
    return entries


def mimi_manifest(decoder):
    entries = []
    for module, name, key in decoder.conv_states:
        if key == "previous":
            k, s = module._effective_kernel_size, module._stride
            shape = (1, module.conv.in_channels, k - s)
        else:
            shape = (1, module.convtr.out_channels, module._kernel_size - module._stride)
        entries.append(_entry(len(entries), name, key, shape, "float32", "zeros"))
    for i, layer in enumerate(decoder.mimi.decoder_transformer.transformer.layers):
        attn = layer.self_attn
        module = f"decoder_transformer.transformer.layers.{i}.self_attn"
        shape = (2, 1, attn.context, attn.num_kv_heads, attn.dim_per_head)
        entries.append(_entry(len(entries), module, "cache", shape, "float32", "zeros"))
        entries.append(_entry(len(entries), module, "offset", (1,), "int64", "zeros"))
    return entries


def state_tensors(manifest):
    dtypes = {"float32": torch.float32, "int64": torch.int64}
    return [torch.zeros(e["shape"], dtype=dtypes[e["dtype"]]) for e in manifest]


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------

def export_graph(module, args, path, input_names, output_names, dynamic_axes):
    torch.onnx.export(module, tuple(args), str(path), input_names=input_names,
                      output_names=output_names, dynamic_axes=dynamic_axes,
                      opset_version=17, do_constant_folding=True, dynamo=False)


def export(tts, config, tok_path, voices, bundle_name, out, flow_gain=1.0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lm = tts.flow_lm
    d_model, latent_dim = lm.dim, lm.ldim
    z_dim = lm.z_proj.out_features if lm.z_proj is not None else d_model
    frame = int(config.mimi.sample_rate / config.mimi.frame_rate)

    with torch.no_grad():
        export_graph(TextConditioner(lm), [torch.zeros(1, 5, dtype=torch.int64)],
                     out / "text_conditioner.onnx", ["token_ids"], ["text_embeddings"],
                     {"token_ids": {1: "n"}, "text_embeddings": {1: "n"}})

        fman = flow_manifest(lm)
        names_in = [e["input_name"] for e in fman]
        names_out = [e["output_name"] for e in fman]
        export_graph(FlowLMMain(lm),
                     [torch.zeros(1, 1, latent_dim), torch.zeros(1, 3, d_model), *state_tensors(fman)],
                     out / "flow_lm_main.onnx", ["sequence", "text_embeddings", *names_in],
                     ["conditioning", "eos_logit", *names_out],
                     {"sequence": {1: "s"}, "text_embeddings": {1: "n"}})

        export_graph(FlowLMFlow(lm), [torch.zeros(1, z_dim), torch.zeros(1, 1), torch.ones(1, 1),
                                      torch.zeros(1, latent_dim)],
                     out / "flow_lm_flow.onnx", ["c", "s", "t", "x"], ["flow"], None)

        decoder = MimiDecoder(tts)
        mman = mimi_manifest(decoder)
        export_graph(decoder, [torch.zeros(1, 2, latent_dim), *state_tensors(mman)],
                     out / "mimi_decoder.onnx", ["latent", *[e["input_name"] for e in mman]],
                     ["audio", *[e["output_name"] for e in mman]],
                     {"latent": {1: "f"}, "audio": {2: "samples"}})

        export_graph(MimiEncoder(tts), [torch.zeros(1, 1, frame * 3)],
                     out / "mimi_encoder.onnx", ["audio"], ["embeddings"],
                     {"audio": {2: "samples"}, "embeddings": {1: "frames"}})

    shutil.copyfile(tok_path, out / "tokenizer.model")
    np.save(out / "bos_before_voice.npy", lm.bos_before_voice.detach().numpy().astype(np.float32))

    voice_dir = out / "voices"
    voice_dir.mkdir(exist_ok=True)
    for name, state in sorted(voices.items()):
        flat = {f"{module}/{key}": tensor.contiguous()
                for module, tensors in state.items() for key, tensor in tensors.items()}
        safetensors.torch.save_file(flat, str(voice_dir / f"{name}.safetensors"))

    bundle = {
        "schema_version": 2,
        "bundle_name": bundle_name,
        "language": bundle_name,
        "sample_rate": int(config.mimi.sample_rate),
        "frame_rate": float(config.mimi.frame_rate),
        "samples_per_frame": frame,
        "latent_dim": latent_dim,
        "conditioning_dim": d_model,
        "flow_conditioning_dim": z_dim,
        "max_token_per_chunk": 50,
        "insert_bos_before_voice": bool(lm.insert_bos_before_voice),
        "remove_semicolons": False,
        "pad_with_spaces_for_short_inputs": False,
        "model_recommended_frames_after_eos": config.model_recommended_frames_after_eos,
        "min_frames_before_eos": int(tts._MIN_FRAMES_BEFORE_EOS),
        "flow_type": lm.flow_type,
        "sampler_decode_steps": 1,
        "temperature": float(config.default_temperature),
        "eos_threshold": float(config.default_eos_threshold),
        "noise_clamp": None,
        "flow_gain": float(flow_gain),
        "tokenizer_file": "tokenizer.model",
        "bos_before_voice_file": "bos_before_voice.npy",
        "predefined_voices": sorted(voices),
        "flow_lm_state_manifest": fman,
        "mimi_state_manifest": mman,
    }
    (out / "bundle.json").write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n")
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--bundle", help="VelvetVoice pocket-hybrid .pt bundle")
    src.add_argument("--kyutai-variant", help="pocket-tts language config, e.g. english_7m_2026-10")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--flow-gain", type=float, default=1.0,
                        help="default flow_gain written to bundle.json")
    args = parser.parse_args()
    if args.bundle:
        loaded = load_from_bundle(args.bundle)
    else:
        loaded = load_from_kyutai(args.kyutai_variant)
    bundle = export(*loaded, out=args.out, flow_gain=args.flow_gain)
    for path in sorted(Path(args.out).glob("*.onnx")):
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")
    print(f"voices: {len(bundle['predefined_voices'])}")


if __name__ == "__main__":
    main()
