# Pocket TTS (Kyutai) to the phoonnx five-graph format

`export.py` converts a Kyutai Pocket TTS checkpoint into the files that
`phoonnx.engines.pockettts.PocketTTSAdapter` reads. `parity.py` compares the
exported graphs with the pocket-tts PyTorch model.

The scripts support the English 2026-10 models: `english_7m_2026-10` and
`english_18m_2026-10`. They take the weights from a VelvetVoice bundle or from the
Kyutai release.

## Install

Use a separate virtual environment. Do not install these packages into the
phoonnx environment.

```bash
uv venv .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python pocket-tts onnx onnxruntime onnxscript
uv pip install --python .venv/bin/python -e <path to phoonnx>   # parity.py only
```

The scripts were tested with pocket-tts 4.0.1 and torch 2.15.

## Export

From a VelvetVoice bundle (`YatharthS/VelvetVoice`, files
`tts_backbone/velvet_mini.pt` for 7m and `tts_backbone/velvet_small.pt` for 18m):

```bash
python -I export.py --bundle velvet_mini.pt --out pocket-export-7m
```

From the Kyutai release:

```bash
python -I export.py --kyutai-variant english_18m_2026-10 --out pocket-export-18m
```

Use the VelvetVoice bundle when you need voice cloning. The Kyutai repository
`kyutai/pocket-tts-without-voice-cloning` stores zeros for the 42 Mimi encoder
tensors. The VelvetVoice bundle stores the trained values, so `mimi_encoder.onnx`
works only from that bundle.

The bundle loads with `torch.load(weights_only=True)`, which runs no pickled code.

## Output

| File | Content |
| --- | --- |
| `text_conditioner.onnx` | `token_ids` to `text_embeddings` |
| `flow_lm_main.onnx` | `sequence`, `text_embeddings`, `state_*` to `conditioning`, `eos_logit`, `out_state_*` |
| `flow_lm_flow.onnx` | `c`, `s`, `t`, `x` to `flow` |
| `mimi_decoder.onnx` | `latent`, `state_*` to `audio`, `out_state_*` |
| `mimi_encoder.onnx` | `audio` to `embeddings` |
| `bundle.json` | geometry, sampling defaults and the two state manifests |
| `tokenizer.model` | SentencePiece model, 4000 pieces |
| `bos_before_voice.npy` | the embedding that goes before a cloned voice |
| `voices/<name>.safetensors` | 27 speaker states |

The input and output names, the manifest format and the file names are the same
as in `OpenVoiceOS-Model-Exports/pockettts-en-kyutai-2026_04-unicode`.

### Differences from the 2026-04 export

- **State keys.** Each flow-LM layer keeps a `cache` and an `offset` (the next
  write position). pocket-tts 4.x uses these names. The 2026-04 export uses
  `cache`, `current_end` and `step`. The speaker states store `cache` and
  `offset`, so the adapter maps them through the manifest.
- **Cache size.** The flow-LM cache holds 1000 frames. The 7m model uses
  grouped-query attention: its cache has 2 key/value heads, not 8.
- **Mimi decoder state.** Each decoder transformer layer keeps a window of its
  last 50 steps (its attention context), not a cache that grows with the audio.
- **Flow head.** The 2026-10 models use a "drifting" flow head. One evaluation
  gives the next latent frame and takes no time input. `flow_lm_flow.onnx`
  returns `head(c, x) - x`, so the adapter's Euler step `x + flow` gives the
  head's output. The graph accepts `s` and `t` but does not use them. The
  adapter refuses `lsd_steps` other than 1 for this head.
- **Latent scale.** `mimi_decoder.onnx` applies the latent mean and standard
  deviation before the codec. The caller feeds the raw flow-LM latents.
- **Encoder padding.** `mimi_encoder.onnx` pads the clip with silence to whole
  1920-sample frames, as pocket-tts does.

### bundle.json sampling fields

| Field | Value | Use |
| --- | --- | --- |
| `flow_type` | `drifting` | flow head type |
| `sampler_decode_steps` | 1 | default `lsd_steps` |
| `temperature` | 0.3 | noise variance |
| `eos_threshold` | -1.0 | end-of-speech logit threshold |
| `min_frames_before_eos` | 6 | first frame that can end the speech |
| `noise_clamp` | null | when set, the noise is a truncated normal on `[-noise_clamp, noise_clamp]` |
| `flow_gain` | 1.0 | scale on the conditioning before the flow head |
| `model_recommended_frames_after_eos` | null | the adapter then uses the text-length guess plus 2 |

`flow_gain` follows VelvetVoice, which multiplies the flow head's
`cond_embed.weight` by the gain. That layer is linear, so the result is the same
as a multiplication of `c`. Set a different default with `--flow-gain`, or pass
`flow_gain` in `engine_params` or in the synthesis parameters.

## Parity

```bash
python -I parity.py --bundle velvet_mini.pt --onnx-dir pocket-export-7m
python -I parity.py --bundle velvet_mini.pt --onnx-dir pocket-export-7m --flow-gain 1.1
```

Both sides get the same tokens, speaker state and noise. The script prints the
maximum absolute difference of the latents, of the decoder audio from the same
latents, of the full pipeline audio and of the cloning embeddings.

Measured with the `alba` voice and "The quick brown fox jumps over the lazy dog.":

| Model | Frames (torch, ONNX) | Latents | Decoder audio | Pipeline audio | Encoder |
| --- | --- | --- | --- | --- | --- |
| 7m | 34, 34 | 1.1e-2 | 2.0e-6 | 1.1e-2 | 5.1e-7 |
| 18m | 33, 33 | 7.0e-3 | 3.1e-6 | 4.7e-3 | 4.9e-7 |

The latent values go up to about 5.5. The first frames agree to about 1e-6. The
difference grows through the autoregressive loop because each frame feeds the
next.

## Credits and licences

- Pocket TTS model weights: Kyutai, CC-BY-4.0
  (`kyutai/pocket-tts`, `kyutai/pocket-tts-without-voice-cloning`).
- Mimi encoder weights and the bundle: VelvetVoice (`YatharthS/VelvetVoice`),
  CC-BY-4.0. The bundle format comes from the VelvetVoice code
  (`ysharma3501/VelvetVoice`), Apache-2.0.
- `cosette` (Expresso) and `jean` (EARS) preset recordings: CC BY-NC 4.0, as the
  `kyutai/tts-voices` card states.
- pocket-tts code: Kyutai, MIT. `export.py` reimplements its attention and
  rotary embedding with export-safe operations.
