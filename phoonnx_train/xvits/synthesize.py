"""Synthesize an eval set from a training checkpoint, with the prosody models.

Ported from x-vits by Flavio De Melo (MIT, https://github.com/femelo/x-vits, commit ae1afdf).

Defaults to CPU; pass ``--device cuda`` explicitly to use a GPU.

Example::

    python -m phoonnx_train.xvits.synthesize --checkpoint voice.ckpt \\
        --eval-set dev_set.jsonl --out-dir out/baseline
"""
import functools
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import click
import numpy as np
import torch

from phoonnx.engines.xvits import (apply_template, cap_stress_frames, fix_voicing, parse_marked, per_channel,
                                   soft_pitch_ceiling, template_offset, tonic_offsets)

from ..engines.vits import VitsTrainingEngine
from ..torch_compat import allowing_numpy_arrays
from ..vits import wavfile
from .text import VoiceText


def load_model(checkpoint: Path, device: str = "cpu"):
    """The VitsModel of a checkpoint, ready for synthesis."""
    return VitsTrainingEngine.checkpoint_model(checkpoint).eval().to(device)


@click.command()
@click.option("--checkpoint", type=click.Path(path_type=Path), required=True)
@click.option("--eval-set", type=click.Path(path_type=Path), required=True)
@click.option("--out-dir", type=click.Path(path_type=Path), required=True)
@click.option("--device", default="cpu")
@click.option("--noise-scale", type=float, default=0.667, help="VITS noise")
@click.option("--length-scale", type=float, default=1.0)
@click.option("--noise-scale-w", type=float, default=0.8)
@click.option("--limit", type=int)
@click.option("--seed", type=int, default=1234)
@click.option("--prosody", type=click.Path(path_type=Path),
              help="prosody.pt with real per-token features: feed the real recording's "
              "pitch/energy (rows need 'utt'; model needs prosody conditioning)")
@click.option("--gt-durations", is_flag=True,
              help="with --prosody: also use the real recording's token durations")
@click.option("--no-prosody-input", is_flag=True,
              help="with --prosody: do not feed pitch/energy (e.g. only --gt-durations)")
@click.option("--prosody-predictor", type=click.Path(path_type=Path),
              help="stage 3 predictor (best.pt): sample durations + pitch/energy from it")
@click.option("--pp-temperature", default="1.0",
              help="predictor noise temperature: one value, or 'DUR,PROSODY' to set "
              "duration and pitch/voicing/energy separately")
@click.option("--pp-steps", type=int, default=16)
@click.option("--pp-solver", default="midpoint")
@click.option("--pp-style",
              help="style label for a style-conditioned predictor; 'label' (alias 'auto') "
              "= each eval row's recorded 'category', for scoring against the recording "
              "(unknown labels are an error). Omit for the unspecified style.")
@click.option("--pp-guidance", default="1.0",
              help="classifier-free guidance on the style (>1 exaggerates): one "
              "value, or 'DUR,PROSODY' to exaggerate timing and pitch/energy separately")
@click.option("--pp-durations", type=click.Choice(["predictor", "sdp"]), default="predictor",
              help="sdp: keep the voice's own duration predictor, use the stage 3 "
              "predictor only for pitch/voicing/energy")
@click.option("--pp-voiceless-fix", is_flag=True,
              help="keep voiceless consonants (f, s, t, ...) unvoiced in the predicted prosody")
@click.option("--pp-voicing-fix", is_flag=True,
              help="voicing by phoneme type: voiceless consonants unvoiced, vowels and "
              "sonorants voiced (pitch interpolated); use with --pp-durations sdp")
@click.option("--style-speakers", default="",
              help="comma-separated styles in speaker-id order: the style also selects that speaker "
              "embedding (multi-speaker x-vits voice); no style -> 'neutral' if listed, else speaker 0")
@click.option("--pitch-ceiling", default="", help='per style soft pitch limit (std units), e.g. "laughing=2.6"')
@click.option("--stress-max-frames", type=float, help="cap for stress-mark token durations (frames)")
@click.option("--style-gain", default="", help='output level per style in dB, e.g. "whisper=-8,sleepy=-4"')
@click.option("--pp-unvoiced-styles", default="",
              help="comma-separated styles rendered fully unvoiced (vfrac 0, no pitch), e.g. whisper")
@click.option("--dp-style-ckpt", type=click.Path(path_type=Path),
              help="style-conditioned duration predictor (train_dp_style best.pt); "
              "the style comes from --pp-style (none = unspecified)")
@click.option("--emphasis", type=click.Path(path_type=Path),
              help="emphasis.pt (per-token word emphasis by 'utt'); rows with a "
              "'marked' field (*word* markup) are converted on the fly instead")
@click.option("--emphasis-dur-scale", type=float, default=1.0,
              help="scale the emphasis signal given to the style duration predictor "
              "(>1 lengthens emphasised words more; ~3 brings ex02 close to the recordings)")
@click.option("--emphasis-guidance", type=float, default=1.0,
              help="classifier-free guidance on the emphasis input of the pitch/energy "
              "predictor (>1 exaggerates the learned emphasis contour)")
@click.option("--emphasis-template", type=click.Path(path_type=Path),
              help="emphasis_template.json: apply this pitch/duration shape to marked words "
              "(on top of the emphasis-free prediction; needs --pp-durations sdp)")
@click.option("--emphasis-template-scale", type=float, default=1.0)
@click.option("--prominence-student", type=click.Path(path_type=Path),
              help="stage 4b student (train_prominence best.pt): predict word prominence "
              "from the text and apply --emphasis-template to it (no marks needed)")
@click.option("--prominence-threshold", type=float, default=0.5,
              help="probability below which a word gets no emphasis; above it the "
              "template strength ramps linearly up to --emphasis-template-scale")
@click.option("--no-emphasis", is_flag=True, help="feed zero emphasis even when a row has marks")
@click.option("--pp-max-dur", type=float, help="cap (frames) on non-pause tokens, e.g. the data's 99.5th pct")
@click.option("--pp-final-stretch", type=float, default=1.0,
              help="duration multiplier for the last word (phrase-final lengthening)")
@click.option("--config", type=click.Path(path_type=Path), help="voice config.json of the dataset; default: <eval-set dir>/config.json")
def main(**options):
    """Synthesize the eval set, with real or predicted prosody."""
    args = SimpleNamespace(**options)

    @functools.cache
    def voice_text() -> VoiceText:
        return VoiceText(args.config or args.eval_set.parent / "config.json")

    model = load_model(args.checkpoint, args.device)
    sample_rate = model.hparams.sample_rate
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in open(args.eval_set, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    pros = None
    if args.prosody:
        from .features import feature_matrix

        with allowing_numpy_arrays():
            pros = torch.load(args.prosody, weights_only=True)

    predictor = None
    if args.prosody_predictor:
        from .predictor import ProsodyPredictor, fix_voiceless, shape_durations, text_hidden

        predictor = ProsodyPredictor.load(args.prosody_predictor, args.device)
        pp_temp = torch.tensor(per_channel(args.pp_temperature, predictor.n_targets),
                               device=args.device).view(1, -1, 1)
        g = per_channel(args.pp_guidance, predictor.n_targets)
        pp_guid = g[0] if len(set(g)) == 1 else g

    emph_db = None
    if args.emphasis:
        with allowing_numpy_arrays():
            emph_db = torch.load(args.emphasis, weights_only=True)["emphasis"]

    def row_emphasis(row, n_tok, n_ch):
        """[1, n_ch, T] per-token emphasis features for this row, or None."""
        if n_ch == 0:
            return None
        if args.no_emphasis:
            return torch.zeros(1, n_ch, n_tok, device=args.device)
        if emph_db is not None and row.get("utt") in emph_db:
            e = emph_db[row["utt"]]
        elif row.get("marked"):
            from .emphasis import emphasis_features, emphasis_vector

            e_ids, e = (emphasis_features if n_ch > 1 else emphasis_vector)(row["marked"], voice_text())
            assert e_ids == row["phoneme_ids"], row["id"]
        else:
            return None
        e = torch.from_numpy(e).reshape(1, -1, n_tok).to(args.device)
        assert e.size(1) == n_ch, f"emphasis has {e.size(1)} channels, model expects {n_ch}"
        return e

    template = json.load(open(args.emphasis_template)) if args.emphasis_template else None
    student = None
    if args.prominence_student:
        from .prominence import ProminenceHead, pool_words

        assert template is not None and "anchor" in template, "--prominence-student needs a stress-anchored --emphasis-template"
        _ck = torch.load(args.prominence_student, map_location=args.device, weights_only=True)
        student = ProminenceHead(**_ck["kw"]).to(args.device).eval()
        student.load_state_dict(_ck["state_dict"])
    dp_emb = None
    if args.dp_style_ckpt:
        from .train_dp_style import load_style_dp, style_cond

        dp_emb, dp_styles = load_style_dp(args.dp_style_ckpt, model.model_g, args.device)

    torch.manual_seed(args.seed)
    manifest, total_audio, total_wall = [], 0.0, 0.0
    scales = [args.noise_scale, args.length_scale, args.noise_scale_w]
    for row in rows:
        ids = torch.LongTensor(row["phoneme_ids"]).unsqueeze(0).to(args.device)
        lengths = torch.LongTensor([ids.size(1)]).to(args.device)
        kw = {}
        if args.style_speakers:
            spk_list = args.style_speakers.split(",")
            sname0 = (row.get("category") if args.pp_style in ("auto", "label") else args.pp_style) if args.pp_style else None
            sid = spk_list.index(sname0) if sname0 in spk_list else (spk_list.index("neutral") if "neutral" in spk_list else 0)
            kw["sid"] = torch.LongTensor([sid]).to(args.device)
        if pros is not None:
            utt = pros["utts"][row["utt"]]
            assert len(utt["dur"]) == ids.size(1), row["id"]
            if model.hparams.prosody_channels > 0 and not args.no_prosody_input:
                feats = feature_matrix(utt, pros["stats"])
                kw["prosody"] = torch.from_numpy(feats).t().unsqueeze(0).to(args.device)
            if args.gt_durations:
                kw["durations"] = torch.from_numpy(utt["dur"].astype("float32")).unsqueeze(0).to(args.device)
        t0 = time.perf_counter()
        n_ch = max(predictor.token_feats if predictor is not None else 0,
                   dp_emb.n_emph if dp_emb is not None else 0)
        emph = row_emphasis(row, ids.size(1), n_ch)
        if dp_emb is not None:
            name = None
            if args.pp_style:
                name = row.get("category") if args.pp_style in ("auto", "label") else args.pp_style
            with torch.no_grad():
                kw["dp_cond"] = style_cond(
                    dp_emb, dp_styles, name, args.device,
                    None if (emph is None or template is not None) else emph * args.emphasis_dur_scale,
                )
        if predictor is not None:
            x, x_mask = text_hidden(model.model_g, ids, lengths)
            style = None
            if args.pp_style:
                name = row.get("category") if args.pp_style in ("auto", "label") else args.pp_style
                style = torch.LongTensor([predictor.style_index(name)]).to(args.device)
            y = predictor.sample(
                x, x_mask, n_steps=args.pp_steps, temperature=pp_temp,
                solver=args.pp_solver, style=style, guidance=pp_guid,
                feats=emph if (predictor.token_feats and template is None) else None,
                feats_guidance=args.emphasis_guidance,
            )
            kw["durations"], kw["prosody"] = predictor.decode(y, x_mask)
            if args.pp_voicing_fix:
                symbols = [voice_text().id_to_symbol.get(int(t), "?") for t in ids[0]]
                fixed = fix_voicing(kw["prosody"][0].cpu().numpy(), symbols)
                kw["prosody"] = predictor.bridge_effort(
                    torch.from_numpy(fixed).to(kw["prosody"])[None], torch.ones_like(ids[:, None]).float())
            elif args.pp_voiceless_fix:
                kw["prosody"] = fix_voiceless(kw["prosody"], ids.tolist(), voice_text().id_to_symbol)
            if template is not None and (emph is not None or student is not None):
                if "anchor" in template:  # stress-anchored parametric template
                    inv_ = voice_text().id_to_symbol
                    sname = row.get("category") if args.pp_style in ("auto", "label") else args.pp_style
                    if student is not None:  # stage 4b: prominence predicted from the text
                        plain, _ = parse_marked(row.get("marked") or row["text"])
                        t_ids, tok_w = voice_text().read(plain)
                        assert t_ids == row["phoneme_ids"], row["id"]
                        with torch.no_grad():
                            tl = student(x, x_mask)[0]
                            n_w = max(tok_w) + 1
                            prob = torch.sigmoid(pool_words(tl, torch.LongTensor(tok_w).to(tl.device), n_w)).cpu().numpy()
                        thr = args.prominence_threshold
                        strength = np.clip((prob - thr) / max(1e-6, 1 - thr), 0.0, 1.0)
                        flags = (strength > 0).tolist()
                        row["_prominence"] = [round(float(v), 3) for v in prob]
                    else:
                        assert row.get("marked"), "the stress-anchored template needs a 'marked' text field"
                        plain, flags = parse_marked(row["marked"])
                        t_ids, tok_w = voice_text().read(plain)
                        strength = np.ones(len(flags))
                    offs = tonic_offsets(t_ids, tok_w, inv_, flags)
                    p_st, d_mul = apply_template(
                        offs, template, args.emphasis_template_scale, sname,
                        [inv_.get(int(t), "?") for t in t_ids],
                    )
                    tok_s = np.array([strength[w] if w >= 0 else 0.0 for w in tok_w], np.float32)
                    p_st = p_st * tok_s
                    d_mul = np.power(d_mul, tok_s).astype(np.float32)
                    scale = args.emphasis_template_scale
                    e_log = template_offset(offs, template, scale, sname, "energy") * tok_s
                    t_log = template_offset(offs, template, scale, sname, "tilt") * tok_s
                else:
                    from .emphasis import apply_bin_template, word_runs

                    e_np = emph[0].cpu().numpy()
                    rel = word_runs(e_np[0], e_np[1] if e_np.shape[0] > 1 else None)
                    p_st, d_mul = apply_bin_template(rel, template, args.emphasis_template_scale)
                    e_log = t_log = None
                st_ = predictor.stats
                lf0, vf = kw["prosody"][:, 0], kw["prosody"][:, 1]
                shift = torch.from_numpy(p_st).to(lf0) * (math.log(2) / 12) / st_["lf0_std"]
                kw["prosody"][:, 0] = torch.where(vf > 0.5, lf0 + shift, lf0)
                if e_log is not None:  # louder on the emphasised word, peaking with the pitch
                    kw["prosody"][:, 2] += torch.from_numpy(e_log).to(lf0) / st_["energy_std"]
                if t_log is not None and kw["prosody"].size(1) > 3 and "tilt_std" in st_:  # more effort
                    kw["prosody"][:, 3] += torch.from_numpy(t_log).to(lf0) / st_["tilt_std"]
                with torch.no_grad():
                    g_spk = model.model_g.emb_g(kw["sid"]).unsqueeze(-1) if "sid" in kw else None
                    logw = model.model_g.dp(x, x_mask, g=g_spk, reverse=True, noise_scale=args.noise_scale_w,
                                            h_add=kw.pop("dp_cond", None))
                # infer() does round(durations * length_scale); the normal SDP path
                # does ceil(w * length_scale).  Pre-apply ceil so both agree
                # (otherwise every token loses ~half a frame on average).
                ls = args.length_scale
                w = (torch.exp(logw) * x_mask)[:, 0] * torch.from_numpy(d_mul).to(logw)
                frames = torch.ceil(w * ls) * x_mask[:, 0]
                if args.stress_max_frames:
                    syms = [voice_text().id_to_symbol.get(int(t), "?") for t in ids[0]]
                    frames[0] = torch.from_numpy(cap_stress_frames(frames[0].cpu().numpy(), syms,
                                                                   float(math.ceil(args.stress_max_frames * ls)))).to(frames)
                kw["durations"] = frames / ls
            elif args.pp_durations == "sdp":
                del kw["durations"]
            elif args.pp_max_dur or args.pp_final_stretch != 1.0:
                kw["durations"] = shape_durations(
                    kw["durations"], ids.tolist(), voice_text().id_to_symbol,
                    args.pp_max_dur, args.pp_final_stretch,
                )
        if "prosody" in kw and args.pitch_ceiling:
            ceil_ = {k: float(v) for k, v in (kv.split("=") for kv in args.pitch_ceiling.split(","))}
            sname_c = row.get("category") if args.pp_style in ("auto", "label") else args.pp_style
            if sname_c in ceil_:
                pr = kw["prosody"][0].cpu().numpy()
                kw["prosody"][0, 0] = torch.from_numpy(soft_pitch_ceiling(pr[0], pr[1], ceil_[sname_c])).to(kw["prosody"])
        if "prosody" in kw and args.pp_unvoiced_styles:
            sname_ = row.get("category") if args.pp_style in ("auto", "label") else args.pp_style
            if sname_ in args.pp_unvoiced_styles.split(","):
                kw["prosody"][:, 0] = 0.0  # lf0: 0 = unvoiced
                kw["prosody"][:, 1] = 0.0  # vfrac
        with torch.no_grad():
            audio = model(ids, lengths, scales, **kw).squeeze().float().cpu().numpy()
        if args.style_gain:
            gains = {k: float(v) for k, v in (kv.split("=") for kv in args.style_gain.split(","))}
            sname_g = row.get("category") if args.pp_style in ("auto", "label") else args.pp_style
            if sname_g in gains:
                audio = audio * (10 ** (gains[sname_g] / 20))
        wall = time.perf_counter() - t0
        wav = args.out_dir / f"{row['id']}.wav"
        wavfile.write(wav, sample_rate, (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16))
        dur = len(audio) / sample_rate
        total_audio += dur
        total_wall += wall
        manifest.append({"id": row["id"], "text": row["text"], "wav": wav.name, "duration": dur})

    with open(args.out_dir / "manifest.jsonl", "w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"{len(manifest)} utterances, RTF={total_wall / max(total_audio, 1e-9):.3f}")


if __name__ == "__main__":
    main()
