# PhoneVITS

<!-- agent-hint
covers: what the phonevits training engine trains, its train.py flags, its two training-only losses, the modality sampler, the ONNX export and its metadata, the text, IPA and mixed input of synthesis, and what it does not do yet
source: phoonnx_train/phonevits/lightning.py:PhoneVitsModel, phoonnx_train/phonevits/sampler.py:ModalitySampler, phoonnx_train/phonevits/input_layer.py:MixedInput, phoonnx_train/engines/phonevits.py:PhoneVitsTrainingEngine.export_onnx, phoonnx_train/train.py:_phonevits_extra, phoonnx/engines/phonevits.py:PhoneVitsAdapter
generated: no
verify: .venv/bin/python -W ignore -c "import re, sys, inspect, subprocess; from phoonnx_train.phonevits.lightning import PhoneVitsModel; p = open('docs/training/phonevits.md').read(); rows = dict(re.findall(r'^\| \x60(--[a-z-]+)[^\x60]*\x60 \| \x60([^\x60]+)\x60 \|', p, re.M)); sig = inspect.signature(PhoneVitsModel).parameters; want = {'--' + n.replace('_', '-'): ','.join(map(str, d)) if isinstance(d, tuple) else str(d) for n in ('c_ctc', 'c_cons', 'cons_warmup_steps', 'cons_every_n', 'modality_probs', 'mix_word_ratio') for d in [sig[n].default]}; helptext = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'phoonnx_train.train', '--help'], capture_output=True, text=True).stdout; bad = [f for f in want if rows.get(f) != want[f] or f not in helptext]; print(bad, rows); sys.exit(bool(bad))"
see: preprocess.md, training.md, export.md
-->

PhoneVITS is a VITS model that reads plain text, IPA, or text with some words in IPA. It does not need a phonemizer at synthesis time. Text normalization still applies in every mode. This page shows how to train a PhoneVITS model, export it to ONNX, and synthesise speech with it.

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

## Synthesis

A voice config with `"engine": "phonevits"` selects `PhoneVitsAdapter`. The adapter gives the ids to the graph with the inputs of a VITS model. Two input modes are available:

| Mode | Phonemizer | Ids |
|---|---|---|
| `text` | Does not run | BOS, one grapheme id for each character, EOS. Whitespace gives the word blank id. A `[[...]]` block gives the phone ids of its symbols |
| `ipa` | Runs on all the text | The phone ids, with BOS, EOS and blanks as a `vits` voice gives them |

In each mode, text normalisation and the `text_casing` of the voice apply first. The `text` mode is the default. `engine_params["input_mode"]` sets another default for the voice, and the `input_mode` key of `SynthesisConfig.extra` sets the mode of one call. Another value gives a `ValueError`.

In `text` mode, the adapter changes the text to Unicode NFC before it reads the characters, as preprocessing does. It puts no blank between two grapheme ids. A `[[...]]` block takes the ids of its symbols from the first symbol id to the last symbol id, with the blanks between the symbols that the voice config sets. This is the phone span of a word in preprocessing. A character that `grapheme_id_map` does not have is dropped with a warning, as a `vits` voice drops an unknown phone. When the tokenizer has an unknown id, the character gets that id. No mode changes a phone into a grapheme or a grapheme into a phone.

The ids of a voice with the maps `{"_": 0, "^": 1, "$": 2, " ": 3, "a": 4, "b": 5, "k": 6, "t": 7, "o": 8}` (phones, with a blank between two phones) and `{"a": 9, "b": 10, "c": 11, "t": 12, "o": 13, "é": 14}` (graphemes), and `"text_casing": "lower"`:

| Input | Mode | Ids |
|---|---|---|
| `cab` | `text` | `[1, 11, 9, 10, 2]` |
| `a cat` | `text` | `[1, 9, 3, 11, 9, 12, 2]` |
| `Cat` | `text` | `[1, 11, 9, 12, 2]` |
| `te` + U+0301 | `text` | `[1, 12, 14, 2]` |
| `a [[kat]]` | `text` | `[1, 9, 3, 6, 0, 4, 0, 7, 2]` |
| `[[bo]] cat` | `text` | `[1, 5, 0, 8, 3, 11, 9, 12, 2]` |
| `cxab` | `text` | `[1, 11, 9, 10, 2]` |
| `a bat` | `ipa` | `[1, 0, 4, 0, 3, 0, 5, 0, 4, 0, 7, 0, 2]` |

`tests/test_phonevits_inference.py` holds this table.

```python
from phoonnx.config import SynthesisConfig
from phoonnx.voice import TTSVoice

voice = TTSVoice.load("export/epoch=99.onnx", "export/epoch=99.json")
text = [chunk.audio_float_array for chunk in voice.synthesize("a [[kat]]")]
ipa = [chunk.audio_float_array for chunk in voice.synthesize("a cat", SynthesisConfig(extra={"input_mode": "ipa"}))]
```

## Not available yet

- In-training evaluation (`--eval-sentences`), because it needs synthesis.

---

[← Training reference](training.md) · [Home](../index.md) · [Export to ONNX →](export.md)
