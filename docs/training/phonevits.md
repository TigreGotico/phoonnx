# PhoneVITS

<!-- agent-hint
covers: what the phonevits training engine trains, its train.py flags, its two training-only losses, the modality sampler, the ONNX export and its metadata, and how to adapt a trained VITS checkpoint, and what it does not do yet (inference)
source: phoonnx_train/phonevits/lightning.py:PhoneVitsModel, phoonnx_train/phonevits/sampler.py:ModalitySampler, phoonnx_train/phonevits/input_layer.py:MixedInput, phoonnx_train/engines/phonevits.py:PhoneVitsTrainingEngine.export_onnx, phoonnx_train/train.py:_phonevits_extra
generated: no
verify: .venv/bin/python -W ignore -c "import re, sys, inspect, subprocess; from phoonnx_train.phonevits.lightning import PhoneVitsModel; p = open('docs/training/phonevits.md').read(); rows = dict(re.findall(r'^\| \x60(--[a-z-]+)[^\x60]*\x60 \| \x60([^\x60]+)\x60 \|', p, re.M)); sig = inspect.signature(PhoneVitsModel).parameters; want = {'--' + n.replace('_', '-'): ','.join(map(str, d)) if isinstance(d, tuple) else str(d) for n in ('c_ctc', 'c_cons', 'cons_warmup_steps', 'cons_every_n', 'modality_probs', 'mix_word_ratio') for d in [sig[n].default]}; helptext = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'phoonnx_train.train', '--help'], capture_output=True, text=True).stdout; bad = [f for f in want if rows.get(f) != want[f] or f not in helptext]; print(bad, rows); sys.exit(bool(bad))"
see: preprocess.md, training.md, export.md
-->

PhoneVITS is a VITS model that reads plain text, IPA, or text with some words in IPA. It does not need a phonemizer at synthesis time. Text normalization still applies in every mode. This page shows how to train a PhoneVITS model and export it to ONNX. Synthesis is not available yet.

## What it trains

The model is the VITS model of the `vits` engine, with three additions:

- **A mixed input layer.** One id space holds the phone ids and the grapheme ids. A grapheme id gets a learned vector. A phone id gets the composition feature input of [Training with a feature table](training.md#training-with-a-feature-table), over phonematcher features. Each id also gets a learned vector for its kind (grapheme or phone). The kind of each id is fixed, so the layer folds into one embedding table.
- **An IPA head.** A linear layer reads the hidden states of the text encoder. Its output is repeated two times in time, and a CTC loss compares it with the phone ids of the utterance. Pad, BOS and EOS are not part of the CTC target. The word blank is part of it.
- **A consistency loss.** The text encoder also reads the phone sequence of the same utterance. The model aligns the prior of each path to the same latent with monotonic alignment search (MAS). Then it compares the two priors frame by frame with an L2 loss. The IPA path has no gradient, so it is the teacher of the text path.

With `n_langs` above 1, the text encoder of a new model also adds a language vector to every input token. A checkpoint of an older run, which has no such vector, loads without it. The vector is zero at the start, so a warm start gives the output of the checkpoint. The vector is in the ONNX graph, which reads the language id from its `langid` input.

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

The phone feature table gives a null vector to a symbol that is a standalone mark or modifier letter (Unicode categories Mn, Lm and Sk, such as U+0303 or `ː`) and to a symbol that phonematcher cannot read. The log gives the count.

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

## Adapt a trained VITS checkpoint

A run can keep the decoder, the flow and the posterior encoder of a trained VITS checkpoint and train only the input side: the mixed input layer, the text encoder, the duration predictor and the IPA head. The checkpoint can have any number of languages. The preprocessed dataset must have a language id for each row (see [Preprocess](preprocess.md)), and the number of languages must be the one of the checkpoint.

```bash
python -m phoonnx_train.train --dataset-dir train_out --engine phonevits \
  --resume-from-checkpoint IberianVITS_dii_o2i/epoch=34-step=443310.ckpt --discard-encoder \
  --freeze-backbone --consistency-teacher IberianVITS_dii_o2i/epoch=34-step=443310.ckpt \
  --init-phone-emb-from-checkpoint --checkpoint-config IberianVITS_dii_o2i/config.json \
  --duration-start-step 2000 --quality medium --default-root-dir train_out/runs
```

The consistency teacher and the phone rows look up only the phone symbols that occur in the rows of the dataset. A teacher without a symbol that a row uses stops the run. A symbol that no row uses needs no teacher symbol, and its start row stays. When the checkpoint has more languages than `num_langs` of the dataset, the model takes the count of the checkpoint, and the log says so. A dataset with more languages than the checkpoint stops the run. `--resume-from-checkpoint` with `--discard-encoder` copies each weight that has the same key and shape in the model. A weight with another shape stops the run, and so does a language count that differs from the checkpoint, and so does a weight that the frozen backbone needs and the checkpoint does not have. The input layer, the language vector of the text encoder and the IPA head keep their start values.

| Option | Description |
|---|---|
| `--freeze-backbone` | The decoder, flow, posterior encoder, speaker embedding and language embedding do not train, and stay in eval mode. The step has no decoder pass, no discriminator and no discriminator optimizer. The generator loss is the KL loss, the duration loss, the CTC loss and the consistency loss. It needs `--resume-from-checkpoint`. The first start uses `--discard-encoder`. To continue the run, give the Lightning checkpoint of the run without `--discard-encoder`: the weights, the optimizer, the scheduler and the step count come back, and `--duration-start-step` keeps its meaning |
| `--duration-start-step INT` | The duration loss counts from this step. The default is `0`. It needs `--freeze-backbone` |
| `--consistency-teacher PATH` | A VITS or PhoneVITS checkpoint. Its text encoder is frozen and reads the phone ids of each text and mixed row, with the ids mapped by symbol and the language id of the row. The checkpoint must have the same number of languages. Its prior is the target of the consistency loss, in place of the IPA pass of the model. The run stops with an error when the checkpoint has no symbol for a phone symbol of the dataset |
| `--init-phone-emb-from-checkpoint` | The phone vectors start from the text embedding rows of the `--resume-from-checkpoint` checkpoint, matched by symbol. The log gives the exact rows, the rows of a symbol with marks that take the row of their base, and the symbols that the checkpoint does not have. It needs a warm start |
| `--checkpoint-config PATH` | The `config.json` with the `phoneme_id_map` of the warm-start and teacher checkpoints. Without it, the symbols come from the checkpoint, or from a `config.json` or `<checkpoint>.json` beside it |

## Logs

The generator loss `loss_gen_all` includes both added losses. The log also shows them separately:

| Name | Value |
|---|---|
| `loss_ctc` | The CTC loss of the IPA head, before the weight |
| `loss_cons` | The consistency loss, before the weight. It is not logged on a step that skips it |
| `loss_kl`, `loss_dur` | The KL loss and the duration loss, before the duration start step. Only with `--freeze-backbone` |

## Checkpoints

A run resumes from its own Lightning checkpoint with `--resume-from-checkpoint`. The resume stops with an error when the checkpoint has other `symbol_kinds`, `grapheme_id_map`, `phoneme_id_map`, `num_symbols` or phone feature table. A warm start from a VITS or PhoneVITS checkpoint of another run needs `--discard-encoder`, as [Adapt a trained VITS checkpoint](#adapt-a-trained-vits-checkpoint) describes. `--resume-from-single-speaker-checkpoint` is not available for this engine.

## Export

```bash
python -m phoonnx_train.export_onnx train_out/runs/epoch=99.ckpt --engine phonevits \
  -c train_out/config.json -o export --g2p
```

The export folds the mixed input layer into one id embedding (`enc_p.emb.weight`, one row for each of the `num_symbols` ids). The ONNX model then has the inputs and the output of a VITS model: `input`, `input_lengths`, `scales`, `sid` for a multi-speaker model, and `output`. It has no symbol kind input. The IPA head and the consistency loss are not part of it.

The command writes these files in the output folder:

| File | Contents |
|---|---|
| `<checkpoint>.onnx` | The synthesis graph |
| `<stem>.baked.ckpt` | The generator with the baked embedding, in the key names (`model_g.*`) and the hyperparameters of a `vits` model, and the key `pytorch-lightning_version` |
| `<stem>.baked.ckpt.json` | The same voice config as `<stem>.json`, at the path that loom-exporter reads beside the checkpoint |
| `<stem>.json` | The voice config, with `engine`, `phoneme_type`, `phoneme_id_map`, `grapheme_id_map`, `symbol_kinds`, `num_symbols`, `input_modes` and `text_casing` |
| `<stem>.g2p.onnx` | With `--g2p` only. The text encoder and the IPA head |

The ONNX metadata has the keys of a VITS model, with these changes:

| Key | Value |
|---|---|
| `model_type` | `phonevits` |
| `symbol_kinds` | A JSON list with one value for each id: `0` for a phone, `1` for a grapheme. Pad, BOS, EOS and the word blank are phones |
| `word_blank_id` | The id of the word blank, from `phoneme_id_map[" "]` |
| `input_modes` | `["text", "ipa", "mixed"]` |
| `phoneme_id_map` | The phone ids, as JSON |
| `grapheme_id_map` | The grapheme ids, as JSON |

The export stops with an error, before it writes a file, when two symbols have the same id, when an id below `num_symbols` has no symbol, or when `symbol_kinds` does not agree with the map that holds an id.

`<stem>.g2p.onnx` has the inputs `input` and `input_lengths` and the output `logits`, with the shape `[batch, 2 × ids, phones + 1]`. Class `i` is phone id `i`, and the last class is the CTC blank. Its metadata key `blank_id` gives that class. A greedy CTC decode of `logits` gives the phone ids.

## Not available yet

- Synthesis. phoonnx has no inference adapter for the `phonevits` engine.
- In-training evaluation (`--eval-sentences`), because it needs synthesis.

---

[← Training reference](training.md) · [Home](../index.md) · [Export to ONNX →](export.md)
