# PhoneVITS

<!-- agent-hint
covers: what the phonevits training engine trains, its train.py flags, its two training-only losses, the modality sampler, and what it does not do yet (export, inference)
source: phoonnx_train/phonevits/lightning.py:PhoneVitsModel, phoonnx_train/phonevits/sampler.py:ModalitySampler, phoonnx_train/phonevits/input_layer.py:MixedInput, phoonnx_train/engines/phonevits.py, phoonnx_train/train.py:_phonevits_extra
generated: no
verify: .venv/bin/python -W ignore -c "import re, sys, inspect, subprocess; from phoonnx_train.phonevits.lightning import PhoneVitsModel; p = open('docs/training/phonevits.md').read(); rows = dict(re.findall(r'^\| \x60(--[a-z-]+)[^\x60]*\x60 \| \x60([^\x60]+)\x60 \|', p, re.M)); sig = inspect.signature(PhoneVitsModel).parameters; want = {'--' + n.replace('_', '-'): ','.join(map(str, d)) if isinstance(d, tuple) else str(d) for n in ('c_ctc', 'c_cons', 'cons_warmup_steps', 'cons_every_n', 'modality_probs', 'mix_word_ratio') for d in [sig[n].default]}; helptext = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'phoonnx_train.train', '--help'], capture_output=True, text=True).stdout; bad = [f for f in want if rows.get(f) != want[f] or f not in helptext]; print(bad, rows); sys.exit(bool(bad))"
see: preprocess.md, training.md, export.md
-->

PhoneVITS is a VITS model that reads plain text, IPA, or text with some words in IPA. It does not need a phonemizer at synthesis time. Text normalization still applies in every mode. This page shows how to train a PhoneVITS model. Export to ONNX and synthesis are not available yet.

## What it trains

The model is the VITS model of the `vits` engine, with three additions:

- **A mixed input layer.** One id space holds the phone ids and the grapheme ids. A grapheme id gets a learned vector. A phone id gets the composition feature input of [Training with a feature table](training.md#training-with-a-feature-table), over phonematcher features. Each id also gets a learned vector for its kind (grapheme or phone). The kind of each id is fixed, so the layer folds into one embedding table.
- **An IPA head.** A linear layer reads the hidden states of the text encoder. Its output is repeated two times in time, and a CTC loss compares it with the phone ids of the utterance. Pad, BOS and EOS are not part of the CTC target. The word blank is part of it.
- **A consistency loss.** The text encoder also reads the phone sequence of the same utterance. The model aligns the prior of each path to the same latent with monotonic alignment search (MAS). Then it compares the two priors frame by frame with an L2 loss. The IPA path has no gradient, so it is the teacher of the text path.

The IPA head and the consistency loss apply only to text and mixed samples. They are not part of the synthesis graph.

## Input modes

For each utterance in a batch, the data loader selects one input mode:

| Mode | Input sequence |
|---|---|
| text | The grapheme ids |
| IPA | The phone ids |
| mixed | The grapheme ids, with a random fraction of the words replaced by their phone ids |

`--modality-probs` sets the probability of each mode. In mixed mode, `--mix-word-ratio` sets the range of the fraction of words. The fraction is uniform in that range, and at least one word is replaced. A replaced word always changes as a whole word, and the words keep their order.

An utterance with `word_spans` set to `null` is never mixed. Its text and IPA probabilities are scaled so that their sum is 1.

## Prepare the data

Preprocess the dataset with `--phonevits` (see [PhoneVITS fields](preprocess.md#phonevits-fields)). The training command stops with an error when the `config.json` or the first row of `dataset.jsonl` has no PhoneVITS fields.

## Train

```bash
python -m phoonnx_train.train --dataset-dir train_out --engine phonevits \
  --quality x-low --default-root-dir train_out/runs
```

The `x-low`, `medium` and `high` presets are the presets of the `vits` engine. Without `--input-features`, the command makes the phone feature table from the `phoneme_id_map` with phonematcher. With `--input-features`, it reads the given table, which must come from the same `phoneme_id_map`. Do not give `--input-layer`: the engine makes its own input layer.

## Flags

| Option | Default | Description |
|---|---|---|
| `--c-ctc FLOAT` | `0.1` | The weight of the IPA head CTC loss |
| `--c-cons FLOAT` | `0.1` | The weight of the consistency loss |
| `--cons-warmup-steps INT` | `0` | The number of steps over which the consistency weight increases linearly from 0 to `--c-cons`. `0` gives the full weight at once |
| `--cons-every-n INT` | `1` | Calculate the consistency loss on every Nth step only. The consistency loss runs the text encoder and MAS a second time, so a larger N makes a step faster on average |
| `--modality-probs T,I,M` | `0.4,0.3,0.3` | The probabilities of text, IPA and mixed input |
| `--mix-word-ratio LOW,HIGH` | `0.3,0.5` | The range of the fraction of words that a mixed input replaces |

The other engines refuse these flags.

## Logs

The generator loss `loss_gen_all` includes both added losses. The log also shows them separately:

| Name | Value |
|---|---|
| `loss_ctc` | The CTC loss of the IPA head, before the weight |
| `loss_cons` | The consistency loss, before the weight. It is not logged on a step that skips it |

## Checkpoints

A run resumes from its own Lightning checkpoint with `--resume-from-checkpoint`. The resume stops with an error when the checkpoint has other `symbol_kinds`, `grapheme_id_map`, `phoneme_id_map`, `num_symbols` or phone feature table. A weight-only warm start from a VITS checkpoint, `--discard-encoder` and `--resume-from-single-speaker-checkpoint` are not available for this engine.

## Not available yet

- ONNX export. `phoonnx_train.export_onnx --engine phonevits` raises `NotImplementedError`.
- Synthesis. phoonnx has no inference adapter for the `phonevits` engine.
- In-training evaluation (`--eval-sentences`), because it needs synthesis.

---

[← Training reference](training.md) · [Home](../index.md) · [Export to ONNX →](export.md)
