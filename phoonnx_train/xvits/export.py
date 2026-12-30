"""An x-vits bundle as ONNX graphs, ``runtime.json`` and a voice ``config.json``.

Ported from x-vits by Flavio De Melo (MIT, https://github.com/femelo/x-vits, commit ae1afdf,
``src/xvits/export.py``).

Graphs (all batch 1, dynamic length; noise is an input so runs are reproducible):

  encoder.onnx     phoneme ids -> text hidden states x, mask
  prominence.onnx  x -> per-token prominence logits
  predictor.onnx   one velocity evaluation of the flow-matching predictor;
                   the runtime runs the ODE (and the guidance) around it
  durations.onnx   stochastic duration predictor, reverse pass (style conditioning
                   given as an additive tensor)
  acoustic.onnx    x, prosody, frame durations, noise -> waveform
                   (prosody prior, length regulation, frame-level prosody, flow, decoder)

The folder loads with ``TTSVoice.load(out / "encoder.onnx", out / "config.json")``.

    python -m phoonnx_train.xvits.export xvits.json --out voice --verify
"""

import json
import logging
import math
import shutil
from pathlib import Path
from typing import Optional

import click
import numpy as np
import torch
from torch import nn

from phoonnx.config import AudioPost, SynthesisConfig
from phoonnx.voice import TTSVoice

from ..alignment_search import sequence_mask
from ..torch_compat import onnx_export_kwargs, trusting_torch_load
from ..vits import commons
from ..vits import models as vits_models
from .bundle import Bundle
from .predictor import ProsodyPredictor
from .prominence import ProminenceHead
from .synthesize import load_model
from .text import VoiceText
from .train_dp_style import load_style_dp

_LOG = logging.getLogger("xvits.export")
OPSET = 17
TRACE_TEXT = "Hello there, this is a quick test of the exported voice."


def interp_prosody_frames_onnx(prosody, w, n_frames):
    """Vectorised, export-friendly equivalent of
    ``phoonnx_train.vits.models.interp_prosody_frames`` (same values)."""
    b, c, t = prosody.shape
    d = w[:, 0].to(prosody.dtype)                         # [b, t]
    centres = torch.cumsum(d, -1) - d / 2                 # [b, t]
    frames = torch.arange(n_frames, device=w.device, dtype=prosody.dtype) + 0.5
    tok = torch.arange(t, device=w.device)
    outs = []
    for ch in range(c):
        knot = d > 0
        if ch == 0 and c >= 2:
            knot = knot & (prosody[:, 1] > 0.5)
        le = (centres[:, None, :] <= frames[None, :, None]) & knot[:, None, :]       # [b, F, t]
        gt = (centres[:, None, :] > frames[None, :, None]) & knot[:, None, :]
        prev = torch.where(le, tok, torch.full_like(tok, -1)).amax(-1)                # [b, F]
        nxt = torch.where(gt, tok, torch.full_like(tok, t)).amin(-1)
        has_prev, has_next = prev >= 0, nxt < t
        p_i = torch.where(has_prev, prev, nxt).clamp(0, t - 1)
        n_i = torch.where(has_next, nxt, prev).clamp(0, t - 1)
        xp, xn = torch.gather(centres, 1, p_i), torch.gather(centres, 1, n_i)
        vals = prosody[:, ch]
        yp, yn = torch.gather(vals, 1, p_i), torch.gather(vals, 1, n_i)
        a = ((frames[None] - xp) / (xn - xp).clamp_min(1e-6)).clamp(0.0, 1.0)
        a = torch.where(p_i == n_i, torch.zeros_like(a), a)
        y = yp + a * (yn - yp)
        y = torch.where(has_prev | has_next, y, torch.zeros_like(y))
        outs.append(y)
    return torch.stack(outs, 1)


class Encoder(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.enc_p = g.enc_p

    def forward(self, ids, lengths):
        x, _, _, x_mask = self.enc_p(ids, lengths)
        return x, x_mask


class Acoustic(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.g = g

    def forward(self, x, x_mask, prosody, w_ceil, noise, spk=None):
        """spk: the speaker (style) embedding [1, gin, 1] of a multi-speaker voice, else None."""
        g = self.g
        m_p, logs_p = g._prosody_prior(x, x, x, x_mask, prosody)
        n_frames = noise.size(2)
        y_lengths = torch.sum(w_ceil, [1, 2]).long()
        y_mask = sequence_mask(y_lengths, n_frames).unsqueeze(1).to(x.dtype)
        attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
        attn = commons.generate_path(w_ceil, attn_mask)
        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)
        if g.prosody_frame is not None:
            pf = interp_prosody_frames_onnx(prosody, w_ceil, n_frames)
            m_p = m_p + g.prosody_frame(pf * y_mask) * y_mask
        z_p = m_p + noise * torch.exp(logs_p)
        z = g.flow(z_p, y_mask, g=spk, reverse=True)
        return g.dec(z * y_mask, g=spk)


class Durations(nn.Module):
    """SDP reverse pass with the noise ``z`` [b, 2, t] given (already x noise_scale_w)."""

    def __init__(self, g):
        super().__init__()
        self.dp = g.dp

    def forward(self, x, x_mask, z, h_add):
        dp = self.dp
        h = dp.pre(torch.detach(x)) + h_add
        h = dp.convs(h, x_mask)
        h = dp.proj(h) * x_mask
        flows = list(reversed(dp.flows))
        flows = flows[:-2] + [flows[-1]]
        for flow in flows:
            z = flow(z, x_mask, g=h, reverse=True)
        return z[:, :1]


class OnnxEncoderLayer(nn.Module):
    """Export-friendly re-implementation of ``nn.TransformerEncoderLayer``
    (norm_first, batch_first, eval mode) with the same weights.

    The stock layer traces the sequence length into Reshape nodes as a
    constant, so the exported graph would only accept the traced length."""

    def __init__(self, layer: nn.TransformerEncoderLayer):
        super().__init__()
        assert layer.norm_first and layer.self_attn.batch_first
        self.l = layer
        self.h = layer.self_attn.num_heads

    def forward(self, x, src_key_padding_mask=None):
        l, h = self.l, self.h
        y = l.norm1(x)
        b, e = y.size(0), y.size(2)
        d = e // h
        qkv = torch.nn.functional.linear(y, l.self_attn.in_proj_weight, l.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(b, -1, h, d).transpose(1, 2)
        k = k.reshape(b, -1, h, d).transpose(1, 2)
        v = v.reshape(b, -1, h, d).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d)
        if src_key_padding_mask is not None:
            att = att.masked_fill(src_key_padding_mask[:, None, None, :], -1e9)
        o = torch.matmul(torch.softmax(att, -1), v).transpose(1, 2).reshape(b, -1, e)
        x = x + l.self_attn.out_proj(o)
        y = l.norm2(x)
        return x + l.linear2(l.activation(l.linear1(y)))


def onnx_safe(m: nn.Module) -> nn.Module:
    """Swap every TransformerEncoderLayer for OnnxEncoderLayer, in place (use on
    a freshly loaded, export-only copy: weight-normed modules can't be deep-copied)."""
    for name, child in list(m.named_modules()):
        for cname, c in list(child.named_children()):
            if isinstance(c, nn.TransformerEncoderLayer):
                setattr(child, cname, OnnxEncoderLayer(c))
    return m


class PredictorStep(nn.Module):
    def __init__(self, est):
        super().__init__()
        self.est = est

    def forward(self, x_t, mask, cond, t, style):
        # XVitsAdapter feeds ``style`` to every voice, and the tracer drops an input that nothing reads
        unread = (style * 0).view(-1, 1, 1).to(x_t.dtype)
        return self.est(x_t, mask, cond, t, g=style) * mask + unread


def _voice_generator(b: Bundle) -> nn.Module:
    """The generator of the bundle's voice, ready for tracing."""
    g = load_model(Path(b.voice)).model_g.eval()
    g.enc_p.bake_input()
    with torch.no_grad():
        g.dec.remove_weight_norm()
    return g


def _prominence_head(path: str) -> ProminenceHead:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    head = ProminenceHead(**ck["kw"]).eval()
    head.load_state_dict(ck["state_dict"])
    return head


def _export(module, args, path, inputs, outputs, axes):
    torch.onnx.export(module, args, str(path), input_names=inputs, output_names=outputs,
                      dynamic_axes=axes, opset_version=OPSET, do_constant_folding=True,
                      **onnx_export_kwargs())
    _LOG.info("wrote %s (%.1f MB)", path.name, path.stat().st_size / 1e6)


def export(bundle_path: Path, out: Path, verify: bool = False, text: Optional[str] = None) -> Path:
    """Write the voice folder of *bundle_path* into *out*."""
    b = Bundle.load(bundle_path)
    out.mkdir(parents=True, exist_ok=True)
    g = _voice_generator(b)
    assert g.use_sdp, "needs the stochastic duration predictor"
    with trusting_torch_load():
        pred = ProsodyPredictor.load(b.predictor, "cpu").eval()
    text = text or TRACE_TEXT
    ids = torch.LongTensor(VoiceText(b.config).ids(text))[None]
    L = torch.LongTensor([ids.size(1)])
    T = "phonemes"

    with torch.no_grad():
        x, x_mask = Encoder(g)(ids, L)
    C = x.size(1)
    _export(Encoder(g), (ids, L), out / "encoder.onnx", ["ids", "lengths"], ["x", "x_mask"],
            {"ids": {1: T}, "x": {2: T}, "x_mask": {2: T}})

    z = torch.randn(1, 2, ids.size(1))
    h_add = torch.zeros(1, g.dp.pre.out_channels, ids.size(1))
    durations_args = ((x, x_mask, z, h_add), out / "durations.onnx", ["x", "x_mask", "z", "h_add"], ["logw"],
                      {"x": {2: T}, "x_mask": {2: T}, "z": {2: T}, "h_add": {2: T}, "logw": {2: T}})
    styles_dp, cond_m, g_durations = [], None, g
    if b.durations:
        # the style SDP replaces the voice's SDP weights
        g_durations = _voice_generator(b)
        cond_m, styles_dp = load_style_dp(b.durations, g_durations, "cpu")
    _export(Durations(g_durations), *durations_args)

    w_ceil = torch.full((1, 1, ids.size(1)), 3.0) * x_mask
    n_frames = int(w_ceil.sum())
    pros = torch.zeros(1, g.prosody_channels, ids.size(1))
    pros[:, 1] = 1.0
    noise = torch.randn(1, g.inter_channels, n_frames) * 0.667
    multi = bool(b.speakers) and g.n_speakers > 1
    ac_in, ac_names = (x, x_mask, pros, w_ceil, noise), ["x", "x_mask", "prosody", "w_ceil", "noise"]
    if multi:  # the style's speaker embedding enters the flow and the vocoder
        ac_in, ac_names = ac_in + (g.emb_g.weight[:1].detach().unsqueeze(-1),), ac_names + ["spk"]
    _export(Acoustic(g), ac_in, out / "acoustic.onnx", ac_names, ["audio"],
            {"x": {2: T}, "x_mask": {2: T}, "prosody": {2: T}, "w_ceil": {2: T}, "noise": {2: "frames"},
             "audio": {2: "samples"}})

    est = onnx_safe(pred.cfm.estimator).eval()
    cond = pred._cond(x, None)
    x_t = torch.randn(1, pred.n_targets, ids.size(1))
    t = torch.tensor([0.3])
    style = torch.LongTensor([0])
    _export(PredictorStep(est), (x_t, x_mask, cond, t, style), out / "predictor.onnx",
            ["x_t", "mask", "cond", "t", "style"], ["v"], {"x_t": {2: T}, "mask": {2: T}, "cond": {2: T}, "v": {2: T}})

    files = {"encoder": "encoder.onnx", "durations": "durations.onnx", "acoustic": "acoustic.onnx",
             "predictor": "predictor.onnx"}
    if b.prominence:
        head = onnx_safe(_prominence_head(b.prominence)).eval()
        _export(head, (x, x_mask), out / "prominence.onnx", ["x", "x_mask"], ["logits"],
                {"x": {2: T}, "x_mask": {2: T}, "logits": {1: T}})
        files["prominence"] = "prominence.onnx"

    # style conditioning of the duration predictor: tiny, kept as arrays
    if cond_m is not None:
        arrs = {"style": cond_m.style.weight.detach().numpy()}
        if cond_m.emph is not None:
            arrs["emph_w"] = cond_m.emph.weight.detach().numpy()
            arrs["emph_b"] = cond_m.emph.bias.detach().numpy()
        np.savez(out / "dp_cond.npz", **arrs)
        files["dp_cond"] = "dp_cond.npz"
    if multi:
        # speaker embeddings for the acoustic graph, and their (constant) contribution to the
        # duration predictor, which the runtime adds to h_add
        with torch.no_grad():
            emb = g.emb_g.weight.detach()
            dp_g = g_durations.dp.cond(emb.unsqueeze(-1))[:, :, 0]
        np.savez(out / "speakers.npz", g=emb.numpy(), dp_g=dp_g.numpy())
        files["speakers"] = "speakers.npz"
    if b.template:
        shutil.copy(b.template, out / "emphasis_template.json")
        files["template"] = "emphasis_template.json"

    config = json.loads(Path(b.config).read_text(encoding="utf-8"))
    engine_params = {f"{key}_path": files[key] for key in
                     ("durations", "acoustic", "predictor", "prominence", "dp_cond", "speakers") if key in files}
    if b.template:
        engine_params["emphasis_template_path"] = files["template"]
    engine_params["runtime_path"] = "runtime.json"
    config.update(engine="xvits", engine_params=engine_params)
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "name": b.name, "files": files, "config": "config.json",
        "sample_rate": config["audio"]["sample_rate"],
        "hop_length": pred.stats["hop"],
        "inter_channels": g.inter_channels, "text_channels": C,
        "predictor": {"stats": pred.stats, "styles": pred.styles, "token_feats": pred.token_feats,
                      "n_targets": pred.n_targets},
        "durations_styles": styles_dp,
        "frame_prosody": g.prosody_frame is not None, "defaults": b.defaults,
        "speakers": b.speakers if multi else None,
    }
    (out / "runtime.json").write_text(json.dumps(manifest, indent=1))
    _LOG.info("runtime manifest: %s", out / "runtime.json")
    if verify:
        verify_export(out, b, text)
    return out


class _TorchGraph:
    """The PyTorch module behind an ONNX session, with the session's ``run``.

    Each call also runs the session on the same feeds and records the largest difference.
    """

    def __init__(self, module, session):
        self.module, self.session, self.diff = module, session, 0.0

    def run(self, output_names, feeds):
        with torch.no_grad():
            out = self.module(*(torch.from_numpy(np.array(v)) for v in feeds.values()))
        out = [o.numpy() for o in (out if isinstance(out, tuple) else (out,))]
        for ref, got in zip(out, self.session.run(output_names, feeds)):
            self.diff = max(self.diff, float(np.abs(ref - got).max()))
        return out


def _load(out: Path) -> TTSVoice:
    return TTSVoice.load(out / "encoder.onnx", out / "config.json")


def _check_arrays(path: Path, expected: dict) -> None:
    with np.load(path) as arrays:
        for name, value in expected.items():
            got, value = arrays[name], value.detach().numpy()
            assert got.shape == value.shape and np.allclose(got, value, rtol=1e-5, atol=1e-6), \
                f"{path.name}: {name} does not match the checkpoint"


def verify_export(out: Path, b: Bundle, text: str, tol: float = 5e-2) -> None:
    """The exported folder against PyTorch, through ``XVitsAdapter``.

    Each sentence runs twice with one seed: on the ONNX graphs, and on a second voice whose
    graphs are the PyTorch modules. The two waveforms must have the same length and differ by
    less than *tol*. The arrays of the folder are compared with the checkpoints: both voices
    read the same ``style``, ``g`` and ``dp_g``, and neither reads ``emph_w`` or ``emph_b``.
    """
    g = _voice_generator(b)
    g_durations, cond_m = g, None
    if b.durations:
        g_durations = _voice_generator(b)
        cond_m, _ = load_style_dp(b.durations, g_durations, "cpu")
    with trusting_torch_load():
        pred = ProsodyPredictor.load(b.predictor, "cpu").eval()
    ids = torch.LongTensor(VoiceText(b.config).ids(text))[None]
    L = torch.LongTensor([ids.size(1)])
    with torch.no_grad():
        x, x_mask = Encoder(g)(ids, L)

    # frame interpolation: vectorised vs reference
    pros = torch.randn(1, g.prosody_channels, ids.size(1))
    pros[:, 1] = (torch.rand(1, ids.size(1)) > 0.3).float()
    w = torch.randint(0, 6, (1, 1, ids.size(1))).float()
    nf = int(w.sum())
    ref = vits_models.interp_prosody_frames(pros, w, nf)
    vec = interp_prosody_frames_onnx(pros, w, nf)
    assert torch.allclose(ref, vec, atol=1e-5), "frame interpolation mismatch"

    # the two re-implemented passes against the model's own, with the noise at zero
    multi = bool(b.speakers) and g.n_speakers > 1
    sid = torch.LongTensor([g.n_speakers - 1]) if multi else None
    if cond_m is not None:
        arrays = {"style": cond_m.style.weight}
        if cond_m.emph is not None:
            arrays.update(emph_w=cond_m.emph.weight, emph_b=cond_m.emph.bias)
        _check_arrays(out / "dp_cond.npz", arrays)
    if multi:
        with torch.no_grad():
            emb = g.emb_g.weight
            _check_arrays(out / "speakers.npz", {"g": emb, "dp_g": g_durations.dp.cond(emb.unsqueeze(-1))[:, :, 0]})
    with torch.no_grad():
        spk = g.emb_g(sid).unsqueeze(-1) if multi else None
        h_add = torch.zeros(1, g.dp.pre.out_channels, ids.size(1))
        own = g_durations.dp(x, x_mask, g=spk, reverse=True, noise_scale=0.0)
        ours = Durations(g_durations)(x, x_mask, torch.zeros(1, 2, ids.size(1)),
                                      h_add + g_durations.dp.cond(spk) if multi else h_add)
        assert torch.allclose(own, ours, atol=1e-4), "duration predictor mismatch"
        frames = torch.full((1, ids.size(1)), 3.0)
        own = g.infer(ids, L, sid=sid, noise_scale=0.0, prosody=pros.clamp(-3, 3), durations=frames)[0]
        ours = Acoustic(g)(x, x_mask, pros.clamp(-3, 3), frames[:, None],
                           torch.zeros(1, g.inter_channels, int(frames.sum())), spk)
        assert torch.allclose(own, ours, atol=1e-4), "acoustic mismatch"

    voice, reference = _load(out), _load(out)
    graphs = {"encoder": _TorchGraph(Encoder(g), reference.session),
              "predictor": _TorchGraph(PredictorStep(pred.cfm.estimator), reference.adapter.predictor),
              "durations": _TorchGraph(Durations(g_durations), reference.adapter.durations),
              "acoustic": _TorchGraph(Acoustic(g), reference.adapter.acoustic)}
    reference.session = graphs["encoder"]
    for name in ("predictor", "durations", "acoustic"):
        setattr(reference.adapter, name, graphs[name])
    if b.prominence:
        graphs["prominence"] = _TorchGraph(_prominence_head(b.prominence), reference.adapter.prominence)
        reference.adapter.prominence = graphs["prominence"]

    style = b.styles[0] if b.styles else None
    # several lengths: dynamic shapes must not depend on the traced sentence
    for k, sentence in enumerate([text, "Yes.", "Well, that was a *much* longer sentence than the one "
                                                "we used for tracing, wasn't it?"]):
        config = SynthesisConfig(audio=AudioPost(normalize=False),
                                 extra={"seed": 1234 + k, **({"style": style} if style else {})})
        got, ref = (np.concatenate([c.audio_float_array for c in v.synthesize(sentence, config)])
                    for v in (voice, reference))
        assert len(got) == len(ref), f"length mismatch: {len(got)} vs {len(ref)} samples"
        diff = float(np.abs(got - ref).max())
        _LOG.info("verify end-to-end: %d samples, max |diff| %.2e", len(got), diff)
        assert diff < tol, f"end-to-end mismatch {diff}"
    for name, graph in graphs.items():
        _LOG.info("verify %s: max |diff| %.2e", name, graph.diff)
    if b.prominence:
        assert graphs["prominence"].diff < 1e-3, "prominence mismatch"
    _LOG.info("verification passed")


@click.command()
@click.argument("bundle", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--verify", is_flag=True, help="compare the folder with PyTorch after the export")
@click.option("--text", help="sentence used for tracing and verification")
def main(bundle: Path, out: Path, verify: bool, text: Optional[str]):
    """Export the x-vits voice of BUNDLE (xvits.json)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    export(bundle, out, verify, text)


if __name__ == "__main__":
    main()
