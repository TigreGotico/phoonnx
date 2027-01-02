# Preprocess reference

<!-- agent-hint
covers: every phoonnx_train.preprocess flag, the files it writes and the fine-tuning phoneme map
source: phoonnx_train/preprocess/command.py:cli, phoonnx_train/preprocess/phoneme_counts.py:phoneme_counts, phoonnx_train/dataset_loaders.py, phoonnx_train/quality_filter.py, phoonnx/config.py:voice_frontend
generated: no
verify: ! comm -3 <(grep -oP -- '(?<![\w-])--[a-z][a-z0-9-]*' docs/training/preprocess.md | sort -u) <(.venv/bin/python -m phoonnx_train.preprocess --help | grep -oP -- '(?<![\w-])--[a-z][a-z0-9-]*' | sort -u) | grep . && .venv/bin/python -c "import re, sys; import phoonnx_train.dataset_loaders as L; from phoonnx_train.preprocess import cli; cols = {'--text-column': L.DEFAULT_TEXT_COLUMNS, '--audio-column': L.DEFAULT_AUDIO_COLUMNS, '--speaker-column': L.DEFAULT_SPEAKER_COLUMNS, '--phonemes-column': (), '--lang-column': ()}; show = lambda p, o: (', '.join(cols[o]) or 'unset') if o in cols else ('on' if p.default is True else 'off') if p.is_flag else '\"\"' if p.default == '' else str(p.default) if isinstance(p.default, (str, int, float)) else 'none'; want = {o: show(p, o) for p in cli.params for o in p.opts}; rows = [[c.strip() for c in r.split('|')[1:-1]] for r in open('docs/training/preprocess.md').read().splitlines() if r.startswith('| \x60-')]; got = [(re.search(r'--[a-z][a-z0-9-]*', r[0]).group(), r[1].replace('\x60', '')) for r in rows if len(r) == 3 and '<' not in r[1] and (r[1].startswith('\x60') or r[1] in ('on', 'off', 'none', 'unset'))]; bad = [(f, v, want.get(f)) for f, v in got if want.get(f) != v and not (v == 'unset' and want.get(f) == 'none')]; print(len(got), 'defaults checked', bad); sys.exit(bool(bad))"
see: datasets.md, training.md, ../phonemizers.md
-->

This page lists every `phoonnx_train.preprocess` flag and the files that preprocess writes. Read it when you build a training set.

For the guided path, start with the [training quickstart](quickstart.md). For the input formats, see [Datasets](datasets.md).

```bash
python -m phoonnx_train.preprocess --input-dir SRC --output-dir DST --language LANG [options]
```

## What it writes

- `<output-dir>/config.json`: the model and dataset configuration. See the [config.json reference](training.md#configjson-reference).
- `<output-dir>/dataset.jsonl`: one utterance per line, with its text, phonemes, phoneme ids, audio paths and engine extras.
- `<output-dir>/cache/<sample-rate>/`: the normalized audio and the cached spectrograms.

### Phoneme counts

`config.json` has the key `phoneme_counts`, an object from each symbol to the number of times it occurs in `dataset.jsonl`. It is the format of Piper, and synthesis reads it to choose the [closest symbol](../alphabet_model.md#training-counts) (`phoneme_counts` — `phoonnx_train/preprocess/phoneme_counts.py`).

```json
"phoneme_counts": {" ": 12, ".": 4, "a": 7, "t": 9}
```

- The count is of the ids in `phoneme_ids`, so it holds what the model reads. A symbol that the tokenizer drops is not in it.
- The pad, blank, BOS and EOS tokens are not in it. The blank between two symbols is not in it either. The space between words is in it.
- A symbol that does not occur is not in it. The keys are in code point order.
- Symbols that share one id each have the count of that id.
- Two cases differ from the Piper tool. An id that has no symbol stops with an error. A symbol with several ids is left out.
- After `--resume`, the counts are of all the rows of `dataset.jsonl`: the kept rows and the new rows. A resume with no new row writes no file.
- With `--prev-config`, the counts are those of the earlier `config.json` plus those of this dataset, and `prev_phoneme_counts` records the earlier ones, so that a resume adds them one time. When the earlier `config.json` has no counts, `prev_phoneme_counts` is `null`, `phoneme_counts` is absent and preprocess logs a warning, because synthesis replaces a symbol that has no count and what the earlier voice learned is not known.
- A resume of a dataset whose `config.json` has neither `phoneme_counts` nor `prev_phoneme_counts` writes no `phoneme_counts` and logs a warning, unless it has `--prev-config`, because such a dataset can be a fine-tune.
- With `--phonevits`, `config.json` has neither key.
- The [x-vits training stages](engines/xvits.md#the-stage-scripts) read text as preprocess writes it and replace no symbol (`VoiceText` — `phoonnx_train/xvits/text.py`). Synthesis with the voice reads the key and replaces symbols.

To add the key to a voice `config.json` that does not have it, run `python scripts/backfill_phoneme_counts.py config.json dataset.jsonl` from the repository root. It counts with the same function, and its help shows the mode that only checks the key. A fine-tuned dataset needs `--prev-config`, the `config.json` of the earlier voice, unless its own `config.json` has `prev_phoneme_counts`.

## Call preprocess from Python

Skip this section if you use only the command above.

```python
import logging

import torch
from phoonnx_train.preprocess import cli

logging.basicConfig(filename="preprocess.log", level=logging.INFO)
torch.set_num_threads(1)

if __name__ == "__main__":
    cli(["--input-dir", "SRC", "--output-dir", "DST", "--language", "LANG"], standalone_mode=False)
```

Preprocess starts its worker processes with the `spawn` method on every platform. Each worker is a new Python process that imports your script again. This gives three rules:

- Make the call under `if __name__ == "__main__":`. In a script without this guard, the run stops with an error. This is also true on Linux with Python 3.11 to 3.13, where the default method of Python is `fork`.
- Save the script as a file. A script on standard input (`python - < script.py`) stops with an error, even with the guard, because a worker cannot import it.
- Put log handlers and torch settings at the top level of the script. Under the guard, they do not reach the workers, and no error tells you. Each worker opens the log file again, so do not use the file mode `"w"`, which erases it.

Without `standalone_mode=False`, `cli` ends the script after the run.

## Text normalization

Before phonemization, preprocess normalizes each utterance with `text2spoken.normalize` in the language of `--language`. Numbers, dates, times, fractions, units and titles become spoken words, and contractions stay as written. For example, the English text `"I'm Dr. Smith, 3/4 of 10kg"` becomes `"I'm Doctor Smith, three-quarters of ten kilograms"`.

Preprocess and synthesis build their text frontend with the same function, `phoonnx.config.voice_frontend`. A text thus gives the same phonemes at training and at inference.

## Required options

| Option | Description |
|---|---|
| `-i, --input-dir SOURCE` | The dataset source. Give it more than once, or as a comma-separated list, to merge datasets. Preprocess adds the source name to each speaker label. A source is an LJSpeech directory, a `.jsonl` file, a `.parquet` file, shard glob or directory of shards, or a Hugging Face `org/name` repo id |
| `-o, --output-dir DIR` | Where preprocess writes `config.json`, `dataset.jsonl` and the cache |
| `-l, --language TEXT` | The phonemizer language code, for example `en`, `en-US` or `pt-PT` |

## Input format and columns

| Option | Default | Description |
|---|---|---|
| `--dataset-format` | `auto` | `auto`, `ljspeech`, `jsonl`, `parquet` or `hf`. `auto` detects the format of each source (see [Datasets: Input formats](datasets.md#input-formats)) |
| `--text-column NAME` | `text`, `sentence`, `transcription`, `transcript` | The transcript column (jsonl, parquet, hf) |
| `--audio-column NAME` | `audio` | The column with an audio path or embedded bytes (jsonl, parquet, hf) |
| `--speaker-column NAME` | `speaker`, `speaker_id` | The speaker label column (jsonl, parquet, hf) |
| `--phonemes-column NAME` | unset | Opt-in precomputed phonemes, as a string with spaces between the symbols or as a list with one symbol for each element. Preprocess uses them as written and stops with an error on a symbol that the phoneme map does not have |
| `--lang-column NAME` | unset | A language code for each row, copied into the extras of `dataset.jsonl`. A row with a code other than `--language` runs the text frontend of its own language (normalization, casing, diacritics and the phonemizer), with one frontend for each language. With `--lang-id-map`, the row also gets the id of its code, and preprocess stops with a usage error for a code that the map does not have |

Hugging Face and Parquet audio columns often hold embedded bytes and not a path. The loaders read the bytes and write the audio when they need it.

## Resuming

| Option | Description |
|---|---|
| `--resume` | Skip the rows that an existing output `dataset.jsonl` holds, by row id or audio path, and add only the other rows. Writes are atomic. You cannot use it together with `--corpus-only-map` or `--segment-map` |

A resume keeps the `phoneme_id_map` of the existing `config.json` and adds only new symbols after its highest id. It stops with a usage error when `config.json` is missing, has no map or gives a symbol a value that is not one id, and when the map lacks an id of a kept row. With `--prev-config`, a symbol can keep no id or a list of several ids. It also stops when `--language`, `--phoneme-type` or `--alphabet` differs from `lang_code`, `phoneme_type` or `alphabet` of `config.json`, and when `--prev-config` does not give the ids of the map.

## Phonemization

| Option | Default | Description |
|---|---|---|
| `--phoneme-type` | `espeak` | The phonemizer backend, one of the [`PhonemeType`](../phonemizers.md) values |
| `--alphabet` | `ipa` | The output alphabet, one of the [`Alphabet`](../phonemizers.md#alphabet-reference) values |
| `--phonemizer-model TEXT` | `""` | A model path, model name or variant for the backends that take one, such as ByT5, AhoTTS, Cotovia and arbtok |
| `--text-casing` | `ignore` | The casing that preprocess applies before phonemization: `ignore`, `lower`, `upper` or `casefold`. `config.json` records it as `text_casing`, and synthesis applies the same casing. `--resume` keeps the value of the existing `config.json` |
| `--add-diacritics` | off | Add diacritics through scriptconv before phonemization. The run stops if the diacritizer for the language is not installed |
| `--keep-punctuation/--no-keep-punctuation` | on | Keep clause punctuation (`, . ? ! : ;`) in the phonemes, as Piper does. `config.json` records it as `keep_punctuation`, so synthesis does the same. `--resume` keeps the value of the existing `config.json` |

## Audio

| Option | Default | Description |
|---|---|---|
| `-r, --sample-rate INT` | `22050` | The target sample rate. Preprocess resamples every clip to it |
| `--cache-dir DIR` | `<output-dir>/cache/<sample-rate>` | Where preprocess caches the normalized audio and spectrograms |
| `--skip-audio` | off | Phonemize the text only, with no audio |

## Speakers

| Option | Default | Description |
|---|---|---|
| `--single-speaker` | off | Make the dataset one speaker and ignore the speaker columns |
| `--speaker-id INT` | none | A fixed speaker id in each row of a single-speaker dataset. The voice still has one speaker, and the id does not change it. You cannot use it together with `--single-speaker` |

## Languages

These options are for a voice with a language input. Such a model speaks more than one language, or more than one variety of a language. See [A voice with a language input](training.md#a-voice-with-a-language-input) for the full procedure.

| Option | Default | Description |
|---|---|---|
| `--lang-id-map TEXT` | none | The languages of the voice and their ids, as `CODE=ID` pairs with commas between them, such as `"pt=0,pt-PT=1,pt-BR=2"`. Preprocess writes the map to `lang_id_map` in `config.json`, and the highest id plus one to `num_langs`. The count does not depend on the languages that the rows have, so an id without rows still counts. Every row gets the id of `--language`, or the id of its `--lang-column` code: that of its code, or else that of its primary subtag, so `pt-AO` gets the id of `pt`. Two codes can have the same id. A code can occur only one time: `PT` and `pt` are one code, and so are `pt_PT` and `pt-PT` |
| `--num-langs INT` | none | The number of languages of the voice, for a checkpoint that has ids with no rows. It is written to `num_langs` in `config.json`. It needs `--lang-id-map` and cannot be below the highest id of the map plus one. Without it, `num_langs` is the highest id plus one |
| `--language-id INT` | none | The language id of every row, as `language_id` in `dataset.jsonl`. With `--lang-id-map`, it replaces the id of `--language`, and it must be an id of the map. Without `--lang-id-map`, `config.json` gets no language key |

Preprocess one language in each run, into its own folder, and give every run the same `--lang-id-map`. A dataset that has a `--lang-column` can have all the languages in one run. When the map has no id for `--language` and you give no `--language-id`, preprocess stops with a usage error. Each id of the map needs rows in the training folder.

## Fine-tuning (phoneme map)

| Option | Default | Description |
|---|---|---|
| `-c, --prev-config FILE` | none | Use the `phoneme_id_map` of an earlier `config.json`, so the vocabulary stays the same |
| `--drop-extra-phonemes BOOL` | `True` | Drop the symbols that the earlier map does not have, so fine-tuning can continue. Set it to `False` to stop with an error on such a symbol |
| `--corpus-only-map` | off | Build the phoneme map only from the symbols in the corpus, not from the full default IPA table. A symbol outside the map then fails at tokenization, and does not map to an embedding that the model never trained. You can fine-tune such a model only from a config whose map is a subset of it. With `--phonemes-column`, the map holds the symbols of that column |
| `--segment-map` | off | Give each phoneme segment one id. See [Segment map](#segment-map). It implies `--corpus-only-map`. You cannot use it together with `--resume` or `--prev-config` |

When you fine-tune with `--prev-config`, preprocess drops each symbol that the earlier map does not have and logs a warning. Give `--drop-extra-phonemes False` to stop with an error.

### Segment map

With `--segment-map`, one id holds a whole phoneme segment: a symbol, its combining marks, its attached modifier letters (`ʲ`, `ː`, `ʰ`) and the symbol that a tie bar joins to it. So `ɐ̃`, `tʲ`, `aː`, `d͡ʒ` and `a͡i` get one id each. The segments come from `segment_spans` of phonematcher, so install the `train-features` extra.

A superscript nasal after a consonant is a nasal release, as in `tⁿ`. After a vowel or at the start of a word, it joins the next stop, so `aⁿda` gives `a`, `ⁿd`, `a`.

A tone joins the vowel or syllabic consonant right before it, so `ma˥˩` gives `m` and `a˥˩`, and `á` is one id. A run of tone letters after any other phone gets one id of its own. So `tam˧˧` gives `t`, `a`, `m` and `˧˧`, and `ai̯˥`, with the offglide `i̯`, gives `a`, `i̯` and `˥`. The tone notations are Chao letters, left-stem letters and the numerals ¹ to ⁵. A change of notation starts a new id, so the sandhi form `ni˨˩˦꜔꜒` gives `n`, `i˨˩˦` and `꜔꜒`. The neutral tone `⁰` keeps its own id.

Stress marks, spaces and punctuation keep their own ids. A phonemizer item longer than one code point, such as a token from a dataset column, keeps its own id.

A `features.json` input table needs this map, because the table describes whole segments.

At inference, a segment that the training data did not hold loses its mark, so `ẽ` is read as `e`. A precomposed form does not match a decomposed form. Synthesize with the phonemizer that made the training data.

A fine-tune keeps the earlier map, and the tokenizer of that map reads the corpus. For this reason `--segment-map` and `--prev-config` cannot go together.

## Engine-specific preprocessing

These options run the per-utterance feature extraction of a training engine, and record the fields it makes in `dataset.jsonl`. This `--engine` is not the `--engine` of `phoonnx_train.train`. Here it only selects the extra features, such as d-vectors or F0, and not the model that you train later.

| Option | Description |
|---|---|
| `--engine NAME` | Run the `extra_preprocess` of this engine on each utterance, for example `yourtts` d-vectors or `fastpitch` F0 |
| `--speaker-encoder-path PATH` | With `--engine yourtts`: the Coqui ResNet ONNX speaker encoder that computes the d-vectors |
| `--f0-method {pyin,dio,harvest}` | The F0 extractor for the engines that use pitch. The default is `pyin`, which uses `librosa.pyin`. `dio` and `harvest` use WORLD through `pyworld`, from the `train-pyworld` extra, and are faster. The value must match the `f0_method` of the training engine config, because it selects the F0 cache file that training reads |

## Quality filters

These options drop the utterances whose metric is outside `[MIN, MAX]`. You can give `--filter` more than once, and a clip must pass every filter. Filters need `phoonnx[train-eval]`. The metrics and the suggested thresholds are in [Datasets: Quality filtering](datasets.md#quality-filtering).

| Option | Default | Description |
|---|---|---|
| `--filter COLUMN:MIN:MAX` | none | A quality filter. Leave `MIN` or `MAX` empty for no limit |
| `--vad-model NAME` | `silero` | The `vadonnx` model for the `vad_ratio` metric |
| `--speaker-model NAME` | `wespeaker-resnet34` | The `speakeronnx` model for `speaker_consistency` |
| `--asr-model NAME` | `whisper-base` | The model for `wer`, which `onnx_asr.load_model` must load |
| `--metrics-out FILE` | none | Write each metric value of each row to a Parquet file |
| `--metrics-in FILE` | none | Read a metrics file that `--metrics-out` wrote. With `--filter-from-columns`, its values come before a new calculation |
| `--filter-from-columns` | off | Make `--filter` use the value from a dataset column of the same name, or from `--metrics-in`, before it calculates the metric |

## Test-set leak check

These options keep the rows of a test set out of the training data. A hash list gives one leak key for each test row and holds no text. Its format is a TSV with the columns `sha256`, `n_words`, `split`, `lect` and `id`, as in the `test_hashes.tsv` of the shared Portuguese test set (pt-gold). The key is the sha256 of the text after NFC, casefold, and a change of each character that is not a letter, digit or mark to a space. So `¡ Nada !` has the key of `nada`. The key uses only the text: the same text in another language also matches.

| Option | Default | Description |
|---|---|---|
| `--leak-hashes FILE` | none | A hash list. You can give it more than once |
| `--drop-leaks` | off | Drop the leaking rows and continue. Without it, a leak stops the run |
| `--fail-on-contained` | off | A test word or phrase inside a longer text is also a leak. Use it when the phone labels come from a lexicon that holds the gold IPA |

The rules:

1. A text with the key of a test row is a leak.
2. A text that holds a test sentence (split `sentence-tts` or `sentence-asr`) as a run of whole words is a leak.
3. A test word or phrase inside a longer text is counted, and is a leak only with `--fail-on-contained`.

Preprocess checks the loaded rows before it phonemizes, and checks `dataset.jsonl` again before it writes it. On a leak, it prints a `LEAK` line for each of the first 20 matches (row, test id, split, lect, `equal` or `contained`) and exits with code 1, and it does not write `dataset.jsonl`. With `--resume`, a leak in the `dataset.jsonl` to resume also stops the run. When the check passes, `config.json` gets a `leak_check` record: the path and sha256 of each hash list, the number of rows dropped and checked, and the count of contained test rows.

```bash
python -m phoonnx_train.preprocess -i SRC -o DST -l pt-PT \
  --leak-hashes knowledge/datasets/pt-gold/test_hashes.tsv --drop-leaks
```

## PhoneVITS fields

`--phonevits` writes the data for a PhoneVITS model, which reads text, IPA, or a mix of the two. Without the flag, `config.json` and `dataset.jsonl` do not change.

A phone is one IPA segment. The command cuts the phones of each row into units:

- An element that is exactly `" "` is the word blank. An element that is exactly one of `, . ! ? : ;` is a punctuation unit. In IPA, `.` is a syllable boundary, so punctuation never comes from the segmenter.
- Any other element is NFC-normalised and cut with `phonematcher.segments(..., keep_stress=True)`. The stress marks `ˈ` and `ˌ` are units of their own. A segment keeps its base and its marks: `ã`, `t͡ʃ`, `ɐ̃` and `xʲː` are one segment each.
- A phonemizer that gives one code point for each element has its elements joined between the separators before the cut, so a combining mark joins its base.
- phonematcher must read the segment. When it cannot, the command removes marks from the end until it can, and logs a warning. A segment with no readable base stops the command, unless `--allow-unreadable` is set.

The special ids are fixed: pad 0, BOS 1, EOS 2, word blank 3, phone 4, `ˈ` 5, `ˌ` 6, and the punctuation `,` 7, `.` 8, `!` 9, `?` 10, `:` 11, `;` 12. The grapheme ids start at 13.

Each row of `dataset.jsonl` gets these fields:

| Field | Content |
|---|---|
| `text_ids` | The text after the frontend stages (normalization, casing, diacritics), without the phonemizer. It has one id for each character, between the BOS and EOS ids. Whitespace takes the word blank id, and each of `, . ! ? : ;` takes its punctuation id, as in `phone_ids`. Any other character, such as a dash or a quotation mark, takes its grapheme id. There is no blank between characters |
| `phone_ids` | BOS, one id for each unit, EOS. A phone has the id 4. There is no pad between units. `phoneme_ids` holds the same list |
| `segment_index` | For each position of `phone_ids`, the index of its segment in `ctc_segments`. It is -1 at every position that is not a phone |
| `word_spans` | For each word, its `[start, end)` range in `text_ids` and in `phone_ids`, as `{"text": [s, e], "phone": [s, e]}`. A phone word is a run of units between word blanks, so its punctuation is in the range |
| `teacher_ids` | The phones of the row in the tokenization of a VITS teacher. See [Teacher ids](#teacher-ids). The field is absent when there is no teacher |

For a corpus with the one text `ola, mundo.`, the `grapheme_id_map` is `a` 13, `d` 14, `l` 15, `m` 16, `n` 17, `o` 18, `u` 19, and the `text_ids` are `[1, 18, 15, 13, 7, 3, 16, 19, 17, 14, 18, 8, 2]`.

The text is in Unicode NFC form before the command collects the graphemes, so a letter with a combining mark has one grapheme id. The text uses the same sentence chunks as the phonemes.

Text words split on whitespace. A `--phonemes-column` value that is a list has one unit source for each element, as the list above says. A value that is a string splits on whitespace, so such a row has one phone word: its `word_spans` is `null` unless its text is one word. With `--phonevits`, a row with its own phonemes gets its text prepared by the text stages of its language alone, so a language that the phonemizer backend does not have still works. When the two word counts are different, `word_spans` is `null`. That row can train on text only and on phonemes only, but not on a mix. Punctuation that the phonemizer removes, such as a dash between spaces, gives a different count.

`config.json` gets these fields. It has no `phoneme_id_map`, because a phone is its feature vector and not an id.

| Field | Content |
|---|---|
| `engine` | `"phonevits"`. `phoneme_type` keeps the phonemizer that labelled the phones |
| `special_ids` | The special ids, by symbol |
| `grapheme_id_map` | One id for each character of the prepared text, from 13, in code point order. Whitespace and the punctuation `, . ! ? : ;` are not in the map, because they have special ids |
| `feature_names` | The names of the phonematcher features, in order |
| `phonematcher_version` | The phonematcher version that computed the vectors |
| `ctc_segments` | The segments of all rows, sorted. The IPA head predicts them, and the residual table of the model has one row for each |
| `segment_features` | The vector of each segment of `ctc_segments`. True is 1, False is -1, an unspecified feature is 0, and a number (tone) stays as it is |
| `num_symbols` | 13 plus the number of graphemes |

The command prints one line with the number of groups of inventory segments that have one feature vector, and the groups, or `none`. The residual rows keep such segments apart in training, but a segment outside the inventory cannot use that contrast. In PanPhon, the apical sibilant is the plain one: write a laminal or dental sibilant as `s̻` or `s̪`.

At the end, the command prints the number of utterances in, the number out, how many of them are mixable, and how many phone items were unreadable. An unreadable phone item stops the command with the symbols and their counts. `--allow-unreadable` drops them with a warning. A phone code point that the teacher lacks stops the command in the same way. `--allow-teacher-gaps` drops it with a warning. A word blank or punctuation mark that the teacher lacks is dropped without a count.

A training batch must have the PhoneVITS fields in all of its rows or in none of them. A batch with the fields in only some rows raises a `ValueError`.

`--phonevits` cannot be used with `--resume`, because the grapheme range, the inventory and the word spans cover the full corpus.

### Teacher ids

A consistency teacher is a VITS checkpoint that reads each row in its own tokenization. A row gets `teacher_ids` from the first of these that applies:

1. The row has a `phoneme_ids` column in the source dataset. The field keeps that column.
2. `--teacher-config FILE` names the `config.json` of the teacher voice. The command tokenizes the phonemes of the row with its `phoneme_id_map`. When the teacher folds compounds, an item that its map holds is one token. When it does not, the teacher read each item as its NFD code points, and so does the command. Any other item is one token for each code point of its NFD form.

### Example: a warm start of IberianVITS

The source dataset has a text column, an audio column, a language column, a `phonemes` column that is a list with the stress marks and the punctuation as elements, and the `phoneme_ids` of the IberianVITS tokenization. The language ids are those of `IberianVITS_dii_o2i`, which has 16 language rows.

```bash
python -m phoonnx_train.preprocess -i DATASET -o train_out -l pt-PT --sample-rate 22050 \
  --phoneme-type tugaphone --alphabet ipa --phonevits \
  --phonemes-column phonemes --lang-column lang \
  --lang-id-map "und=0,pt-PT=1,pt-BR=2,gl=3,es-ES=4,es-CO=5,ca=6,an=7,ast=8,mwl=9,eu=10,ca-x-balear=11,ca-x-occident=12,ca-x-valencia=13" \
  --num-langs 16
```

The training command is in [PhoneVITS](phonevits.md#adapt-a-trained-vits-checkpoint).

## Cross-machine paths

To preprocess on one machine and train on another, rewrite the paths in `dataset.jsonl`:

| Option | Description |
|---|---|
| `--jsonl-audio-path BASE` | Replace the base folder of each audio path in `dataset.jsonl`. The base folder is the parent of the folder that holds every audio file. In a dataset directory, that folder is the top folder with the audio, such as `wav/` or `wavs/`, so the base folder is the dataset directory |
| `--jsonl-audio-spec-path BASE` | Replace the base folder of each cache path in `dataset.jsonl`. The base folder is the parent of `--cache-dir`, or `--output-dir` when `--cache-dir` is not given |

A `--resume` run needs the same overrides as the first run. Without the `--jsonl-audio-path` of the first run, a resume over rows of audio files stops with a usage error. A resume does not check `--jsonl-audio-spec-path`, because the rows do not record the local cache folder.

## Miscellaneous

| Option | Default | Description |
|---|---|---|
| `-w, --max-workers INT` | CPU count | The number of worker processes, 1 or more |
| `--dataset-name TEXT` | name of the parent of `--output-dir` | The dataset name in `config.json` |
| `--audio-quality TEXT` | name of `--output-dir` | The audio quality label in `config.json` |
| `--debug` | off | Print DEBUG logs |

---

[← Datasets](datasets.md) · [Home](../index.md) · [Training reference →](training.md)
