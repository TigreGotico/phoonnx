# PhoneVITS

<!-- agent-hint
covers: what the phonevits training engine trains, the units and the feature input layer, its train.py flags, its two training-only losses, the modality sampler, the warm start from a trained VITS checkpoint, the ONNX export and its metadata, the text, IPA and mixed input of synthesis, and what it does not do yet
source: phoonnx_train/phonevits/lightning.py:PhoneVitsModel, phoonnx_train/phonevits/sampler.py:ModalitySampler, phoonnx_train/phonevits/input_layer.py:PhoneInput, phoonnx/phone_units.py, phoonnx/engines/phonevits.py:PhoneVitsAdapter, phoonnx_train/phonevits/warmstart.py:init_input_layer, phoonnx_train/engines/phonevits.py:PhoneVitsTrainingEngine.export_onnx, phoonnx_train/train.py:_phonevits_extra
generated: no
verify: .venv/bin/python -W ignore -c "import re, sys, inspect, subprocess; from phoonnx_train.phonevits.lightning import PhoneVitsModel; p = open('docs/training/phonevits.md').read(); rows = dict(re.findall(r'^\| \x60(--[a-z-]+)[^\x60]*\x60 \| \x60([^\x60]+)\x60 \|', p, re.M)); sig = inspect.signature(PhoneVitsModel).parameters; want = {'--' + n.replace('_', '-'): ','.join(map(str, d)) if isinstance(d, tuple) else str(d) for n in ('c_ctc', 'c_cons', 'cons_warmup_steps', 'cons_every_n', 'modality_probs', 'mix_word_ratio') for d in [sig[n].default]}; helptext = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'phoonnx_train.train', '--help'], capture_output=True, text=True).stdout; bad = [f for f in want if rows.get(f) != want[f] or f not in helptext]; print(bad, rows); sys.exit(bool(bad))"
see: preprocess.md, training.md, export.md
-->

PhoneVITS is a VITS model that reads plain text, IPA, or text with some words in IPA. It does not need a phonemizer at synthesis time. Text normalization still applies in every mode. This page shows how to train a PhoneVITS model, export it to ONNX, and synthesise speech with it.

## What it trains

The model is the VITS model of the `vits` engine, with three additions:

- **A feature input layer.** A grapheme is a learned vector. A phone is a phonematcher feature vector `f`, and its vector is `W·f + b + e[s]`. `W` and `b` are shared by all phones, so a segment that training never saw still gets a vector from its features. `e[s]` is a residual row for each segment `s` of the inventory. It starts at zero and keeps two segments with the same features apart. A kind row (special, grapheme or phone) and, for a multi-language voice, a language row (`enc_lang`) are added to every position. Both start at zero. The layer is part of the ONNX graph: the export does not fold it into a table.
- **An IPA head.** A linear layer reads the hidden states of the text encoder. Its output is repeated two times in time, and a CTC loss compares it with the segments of the utterance. Its classes are the segments of `ctc_segments`, and the blank is the last class. Pad, BOS, EOS, the word blank, the stress marks and the punctuation are not part of the CTC target.
- **A consistency loss.** The text encoder also reads the phone sequence of the same utterance. The model aligns the prior of each path to the same latent with monotonic alignment search (MAS). Then it compares the two priors frame by frame with an L2 loss. The IPA path has no gradient, so it is the teacher of the text path.

With `n_langs` above 1, the text encoder of a new model also adds a language vector to every input position. The vector is zero at the start, so a warm start gives the output of the checkpoint. The vector is in the ONNX graph, which reads the language id from its `langid` input.

The IPA head and the consistency loss apply only to text and mixed samples. They are not part of the synthesis graph.

## Units and features

An IPA string becomes a list of units. `phonematcher.segments(ipa, keep_stress=True)` cuts it after NFC normalization.

| Unit | Id |
|---|---|
| pad, BOS, EOS | 0, 1, 2 |
| word blank | 3 |
| phone | 4. The position also has an index into `ctc_segments` |
| `ˈ`, `ˌ` | 5, 6 |
| `,`  `.`  `!`  `?`  `:`  `;` | 7 to 12 |
| grapheme | 13 and above |

A phone position carries the feature vector of its segment. The names of the features come from `phonematcher.FEATURES`. A true feature is 1, a false feature is -1, an unspecified feature is 0, and a number such as a tone stays as it is. The stress marks, the punctuation and the word blank are special units. They never go to `phonematcher.vectorize_phones`.

A phone list may have one symbol in each item. An item that is a combining mark, a modifier letter or the second half of a tie bar joins the item before it, when phonematcher reads both as one segment. It never joins across the word blank, a stress mark or punctuation. A segment that phonematcher cannot read loses its final marks one by one until it can be read, and the log gives a warning. A segment with no readable base is dropped, with a warning. Preprocess counts these drops and fails with the symbols and their counts, unless `--allow-unreadable` is set. Preprocess writes the inventory to `ctc_segments` in `config.json`, with the vector of each segment in `segment_features`, and logs the pairs of segments that have equal vectors. The residual rows keep such a pair apart, but only for segments of the inventory.

The training command refuses a `config.json` whose special ids are not the table above, whose grapheme ids are below 13, repeat, or leave a gap, or whose `num_symbols` is not 13 plus the number of graphemes.

## Input modes

For each utterance in a batch, the data loader selects one input mode:

| Mode | Input sequence |
|---|---|
| text | The grapheme ids |
| IPA | The phone units |
| mixed | The grapheme ids, with a random fraction of the words replaced by their phone units |

`--modality-probs` sets the probability of each mode. In mixed mode, `--mix-word-ratio` sets the range of the fraction of words. The fraction is uniform in that range, and at least one word is replaced. A replaced word always changes as a whole word, and the words keep their order.

An utterance with `word_spans` set to `null` is never mixed. Its text and IPA probabilities are scaled so that their sum is 1.

## Prepare the data

Preprocess the dataset with `--phonevits` (see [PhoneVITS fields](preprocess.md#phonevits-fields)). The training command stops with an error when the `config.json` or the first row of `dataset.jsonl` has no PhoneVITS fields.

## Train

```bash
python -m phoonnx_train.train --dataset-dir train_out --engine phonevits \
  --quality x-low --default-root-dir train_out/runs
```

The `x-low`, `medium` and `high` presets are the presets of the `vits` engine. The phone features come from `segment_features` of the `config.json`. Do not give `--input-features` or `--input-layer`: the engine makes its own input layer.

## Flags

| Option | Default | Description |
|---|---|---|
| `--c-ctc FLOAT` | `0.1` | The weight of the IPA head CTC loss |
| `--c-cons FLOAT` | `0.1` | The weight of the consistency loss |
| `--cons-warmup-steps INT` | `0` | The number of steps over which the consistency weight increases linearly from 0 to `--c-cons`. `0` gives the full weight at once |
| `--cons-every-n INT` | `1` | Calculate the consistency loss on every Nth step only. The consistency loss runs the text encoder and MAS a second time, so a larger N makes a step faster on average |
| `--modality-probs T,I,M` | `0.4,0.3,0.3` | The probabilities of text, IPA and mixed input |
| `--mix-word-ratio LOW,HIGH` | `0.3,0.5` | The range of the fraction of words that a mixed input replaces |
| `--residual-dropout FLOAT` | `0.1` | The chance that training sets the residual row of a phone position to zero. The vector then comes from the features alone, as for an unseen segment |
| `--feature-dropout FLOAT` | `0.0` | The chance that training sets one feature value of a phone to zero |

The other engines refuse these flags.

## Adapt a trained VITS checkpoint

A run can keep the decoder, the flow and the posterior encoder of a trained VITS checkpoint and train only the input side: the feature input layer, the text encoder, the duration predictor and the IPA head. The checkpoint can have any number of languages. The preprocessed dataset must have a language id for each row (see [Preprocess](preprocess.md)), and the number of languages must be the one of the checkpoint. Only a VITS checkpoint is a source: a PhoneVITS checkpoint is refused as a warm start and as a teacher.

The warm start fits `W` and `b` by least squares to the text embedding rows of the checkpoint. A segment that is one symbol of the checkpoint has its row as target. A segment of a base symbol and marks has the sum of the rows of its parts as target. The residual row of a segment is the target minus `W·f + b`, so the input layer returns the row of the checkpoint for each segment that the checkpoint has. A segment that the checkpoint lacks takes the fit alone. The special units copy their rows. The claim is exact for the input rows only: the encoder weights above the input layer are those of the checkpoint, and they train.

Preprocess reads the checkpoint voice (see [Teacher ids](preprocess.md#teacher-ids)), so each row has `teacher_ids`, the row in the tokenization of the teacher. The commands for the IberianVITS voice follow. Preprocess:

```bash
python -m phoonnx_train.preprocess -i DATASET -o train_out -l pt-PT --sample-rate 22050 \
  --phoneme-type tugaphone --alphabet ipa --phonevits \
  --phonemes-column phonemes --lang-column lang \
  --lang-id-map "und=0,pt-PT=1,pt-BR=2,gl=3,es-ES=4,es-CO=5,ca=6,an=7,ast=8,mwl=9,eu=10,ca-x-balear=11,ca-x-occident=12,ca-x-valencia=13" \
  --num-langs 16 --teacher-config IberianVITS_dii_o2i/config.json
```

> **Warning:** A checkpoint can contain code, and this command can run that code. Read the [warning about checkpoints](training.md#resuming-and-fine-tuning) before you use a file from another person.

Train:

```bash
python -m phoonnx_train.train --dataset-dir train_out --engine phonevits \
  --resume-from-checkpoint IberianVITS_dii_o2i/epoch=34-step=443310.ckpt --discard-encoder \
  --freeze-backbone --consistency-teacher IberianVITS_dii_o2i/epoch=34-step=443310.ckpt \
  --init-phone-emb-from-checkpoint --checkpoint-config IberianVITS_dii_o2i/config.json \
  --duration-start-step 2000 --quality medium --default-root-dir train_out/runs
```

When the checkpoint has more languages than `num_langs` of the dataset, the model takes the count of the checkpoint, and the log says so. A dataset with more languages than the checkpoint stops the run. `--resume-from-checkpoint` with `--discard-encoder` copies each weight that has the same key and shape in the model. A weight with another shape stops the run, and so does a language count that differs from the checkpoint, and so does a weight that the frozen backbone needs and the checkpoint does not have. The input layer, the language vector of the text encoder and the IPA head keep their start values, and the warm start then sets the input layer.

| Option | Description |
|---|---|
| `--freeze-backbone` | The decoder, flow, posterior encoder, speaker embedding and language embedding do not train, and stay in eval mode. The step has no decoder pass, no discriminator and no discriminator optimizer. The generator loss is the KL loss, the duration loss, the CTC loss and the consistency loss. It needs `--resume-from-checkpoint`. The first start uses `--discard-encoder`. To continue the run, give the Lightning checkpoint of the run without `--discard-encoder`: the weights, the optimizer, the scheduler and the step count come back, and `--duration-start-step` keeps its meaning |
| `--duration-start-step INT` | The duration loss counts from this step. The default is `0`. It needs `--freeze-backbone` |
| `--consistency-teacher PATH` | A VITS checkpoint. Its text encoder is frozen and reads the `teacher_ids` of each text and mixed row, with the language id of the row. Its prior is the target of the consistency loss, in place of the IPA pass of the model. The run stops with an error when the rows have no `teacher_ids` |
| `--init-phone-emb-from-checkpoint` | Fit the input layer to the text embedding rows of the `--resume-from-checkpoint` checkpoint, as above. The log gives the segments with an exact row, the segments that take a sum, and the segments that the checkpoint lacks. It needs a warm start |
| `--checkpoint-config PATH` | The `config.json` with the `phoneme_id_map` of the warm-start checkpoint. Without it, the symbols come from the checkpoint, or from a `config.json` or `<checkpoint>.json` beside it |

## Logs

The generator loss `loss_gen_all` includes both added losses. The log also shows them separately:

| Name | Value |
|---|---|
| `loss_ctc` | The CTC loss of the IPA head, before the weight |
| `loss_cons` | The consistency loss, before the weight. It is not logged on a step that skips it |
| `loss_kl`, `loss_dur` | The KL loss and the duration loss, before the duration start step. Only with `--freeze-backbone` |

## Checkpoints

A run resumes from its own Lightning checkpoint with `--resume-from-checkpoint`. The resume stops with an error when the checkpoint has other `grapheme_id_map`, `ctc_segments`, `feature_names` or `num_symbols`. A warm start from a VITS checkpoint of another run needs `--discard-encoder`, as [Adapt a trained VITS checkpoint](#adapt-a-trained-vits-checkpoint) describes. `--resume-from-single-speaker-checkpoint` is not available for this engine.

## Export

```bash
python -m phoonnx_train.export_onnx train_out/runs/epoch=99.ckpt --engine phonevits \
  -c train_out/config.json -o export --g2p
```

The ONNX model has the inputs `input`, `features`, `segment_index`, `input_lengths`, `scales`, `langid` for a multi-language voice, and `sid` for a multi-speaker voice. The output is `output`. `input` holds the unit ids, `features` holds the feature vector of each position (zero at a position that is not a phone), and `segment_index` holds the inventory index of each phone position and -1 elsewhere. A segment outside the inventory has index -1, so it takes its vector from the features alone. The IPA head and the consistency loss are not part of the graph. The command has no Piper or sherpa-onnx form for this engine, so `--piper` and `--generate-tokens` stop with an error.

The command writes these files in the output folder:

| File | Contents |
|---|---|
| `<checkpoint>.onnx` | The synthesis graph |
| `<stem>.json` | The voice config, with `engine`, `special_ids`, `grapheme_id_map`, `feature_names`, `phonematcher_version`, `ctc_segments`, `num_symbols`, `input_modes` and `text_casing`. It has no `segment_features` |
| `<stem>.g2p.onnx` | With `--g2p` only. The text encoder and the IPA head |

The ONNX metadata has the keys of a VITS model, without `phoneme_id_map`, and with these changes:

| Key | Value |
|---|---|
| `model_type` | `phonevits` |
| `special_ids` | The special ids, as JSON |
| `grapheme_id_map` | The grapheme ids, as JSON |
| `feature_names` | The feature names, in the order of the `features` input, as JSON |
| `phonematcher_version` | The phonematcher version that made the vectors |
| `input_modes` | `["text", "ipa", "mixed"]` |
| `ctc_segments` | The inventory, as JSON |

The export stops with an error, before it writes a file, when a special id is not the one of the table, when a grapheme id is below 13, repeats, or leaves a gap, when `num_symbols` does not agree with the map, when the installed phonematcher lacks a feature name of the voice, or when it gives another vector for a segment of the inventory.

`<stem>.g2p.onnx` has the inputs `input`, `features`, `segment_index`, `input_lengths` and, for a multi-language voice, `langid`. Its output is `logits`, with the shape `[batch, 2 × ids, segments + 1]`. Class `i` is `ctc_segments[i]`, and the last class is the CTC blank. Its metadata key `blank_id` gives that class, and `ctc_segments` gives the segments. A greedy CTC decode of `logits` gives the segments.

## Synthesis

A voice config with `"engine": "phonevits"` selects `PhoneVitsAdapter`. No other config or graph selects it. IPA input reads phone features from phonematcher, which phoonnx installs. A 3.x release of phonematcher keeps the feature names and values that a voice was trained with, and the `phonevits` extra limits the install to those releases:

```bash
pip install phoonnx[phonevits]
```

There are two input modes:

| Mode | Phonemizer | Units |
|---|---|---|
| `text` | Does not run | One unit for each character. A `[[...]]` block holds IPA and gives the units of its phones |
| `ipa` | Runs on all the text | The units of the phonemes |

BOS and EOS are around the units in each mode. Text normalisation and the `text_casing` of the voice apply first. The `text` mode is the default. `engine_params["input_mode"]` sets another default for the voice, and the `input_mode` key of `SynthesisConfig.extra` sets the mode of one call. Another value gives a `ValueError`. Input with an `input_alphabet` such as `ipa` gives phones in both modes. In this input, a `.` inside a word is a syllable boundary and gives no unit, and a `.` at the end of a word is a full stop. The word continues when a phone or a stress mark follows the `.`, also after a parenthesis, a hyphen or a step mark (`ꜛ`, `ꜜ`). So `ˈkæm.(ə.)ɹə` has two syllable boundaries. Any other character after the `.`, such as a space, a quote, a slash or `‖`, ends the word. ARPA input has no syllable boundary, and each `.` is a full stop.

In `text` mode, the adapter changes the text to Unicode NFC. Then it reads each character by the first rule that applies:

1. Whitespace is the word blank.
2. A character of `grapheme_id_map` takes its id.
3. One of `, . ! ? : ;` takes its special id.
4. Any other character is dropped, with one warning for each character.

A block is cut as [Units and features](#units-and-features) describes, by the code that preprocessing uses. In a block, `.` is a syllable boundary and gives no unit.

This table shows the units of a voice with the graphemes `a` 13, `b` 14, `c` 15, `t` 16, `o` 17 and `é` 18, and with `"text_casing": "lower"`. A segment is the phone at each id 4:

| Input | Mode | Ids | Segments |
|---|---|---|---|
| `cab` | `text` | `[1, 15, 13, 14, 2]` | |
| `Cat` | `text` | `[1, 15, 13, 16, 2]` | |
| `a [[kat]]` | `text` | `[1, 13, 3, 4, 4, 4, 2]` | `k`, `a`, `t` |
| `[[ˈbo]] cat` | `text` | `[1, 5, 4, 4, 3, 15, 13, 16, 2]` | `b`, `o` |
| `[[t͡ʃã o]]` | `text` | `[1, 4, 4, 3, 4, 2]` | `t͡ʃ`, `ã`, `o` |
| `[[ka.to]].` | `text` | `[1, 4, 4, 4, 4, 8, 2]` | `k`, `a`, `t`, `o` |
| `a bat.` | `ipa` | `[1, 4, 3, 4, 4, 4, 8, 2]` | `a`, `b`, `a`, `t` |

`tests/engines/test_phonevits_inference.py` holds these rows.

The adapter then fills the graph inputs. `features` takes the values of the `feature_names` of the voice, by name, from the installed phonematcher. `segment_index` is the position of the segment in `ctc_segments`. A segment outside the inventory has its features and the index -1. A multi-language voice gets `langid` from `SynthesisConfig.language`, or from the `lang_code` of the voice, which finds its id as [Language codes](../configuration.md#language-codes) tells. When the map has no id for `lang_code`, `langid` is 0. This applies to text and to phonemic input, because training gives each row the id of its language in all modes.

The load stops with a `VoiceLoadError` in these cases:

- The config lacks `special_ids`, `grapheme_id_map`, `feature_names` or `ctc_segments`.
- `special_ids` is not the table in [Units and features](#units-and-features).
- The installed phonematcher lacks a feature of the voice.

```python
from phoonnx.config import SynthesisConfig
from phoonnx.voice import TTSVoice

voice = TTSVoice.load("export/epoch=99.onnx", "export/epoch=99.json")
mixed = list(voice.synthesize("a [[kat]]"))
ipa = list(voice.synthesize("a cat", SynthesisConfig(extra={"input_mode": "ipa"})))
```

An `Utterance` that you build yourself needs `params["phone_segments"]`: the segment at each phone id, and `None` at each other id.

## Not available yet

- In-training evaluation (`--eval-sentences`).
- Phone names in an alignment. `include_alignments=True` gives the name `<phone>` to each phone position.
- Sentence chunks in `text` mode ([#1244](https://github.com/TigreGotico/phoonnx/issues/1244)).

---

[← Training reference](training.md) · [Home](../index.md) · [Export to ONNX →](export.md)
