# Voice sweep

<!-- agent-hint
covers: how to load and synthesise every index voice, check the audio and the ASR transcript, and compare two runs
source: scripts/voice_sweep.py, .github/workflows/voice-sweep.yml
generated: no
verify: ! comm -23 <(sed '/<!-- agent-hint/,/-->/d;/^uv /d;/^VIRTUAL_ENV/d' docs/voice_sweep.md | grep -oP -- '(?<![\w-])--[a-z][a-z-]*' | sort -u) <(for c in run floor diff; do .venv/bin/python -I scripts/voice_sweep.py $c --help; done | grep -oP -- '(?<![\w-])--[a-z][a-z-]*' | sort -u) | grep . && .venv/bin/python -c "import re,sys; sys.path.insert(0,'scripts'); import voice_sweep as v; p=open('docs/voice_sweep.md').read(); rows=re.findall('^[|] '+chr(96)+'([a-z_]+)'+chr(96)+' [|] (.*) [|]$', p, re.M)[:7]; nums=[float(x) for r in rows for x in re.findall('[0-9]+[.][0-9]+', r[1])]; pct=[float(x)/100 for r in rows for x in re.findall('([0-9]+)%', r[1])]; ok=[r[0] for r in rows]==list(v.PROBLEMS) and nums==[v.SILENCE_RMS, v.MIN_SECONDS_PER_CHAR, v.MAX_SECONDS_PER_CHAR, v.DC_LIMIT, v.FULL_SCALE, v.NOISE_FLATNESS] and pct==[v.CLIP_FRACTION]; print(rows); sys.exit(0 if ok else 1)"
see: benchmarking.md, voice_manager.md
-->

This page shows how to check every voice in the bundled index with `scripts/voice_sweep.py`. It is for maintainers who change the index or the synthesis code.

The script loads every voice, makes it speak, and checks the audio. Use it to find index entries that do not load or do not speak, and to compare two commits.

A voice passes when it loads through its load path and returns clean audio for every sentence. The default path is the index path (`TTSModelInfo.load`, then `TTSVoice.synthesize`); `--path` selects another (see Run). The tool checks each sentence's audio for these faults:

| Fault | Rule |
| --- | --- |
| `nonfinite` | a NaN or infinite sample |
| `silent` | RMS below 0.001 |
| `too_short` | less than 0.02 s of audio per letter or digit of the text |
| `too_long` | more than 1.0 s of audio per letter or digit of the text (`--max-seconds-per-char`); a text without a letter or digit is not checked |
| `dc_offset` | a mean sample value above 0.1 |
| `clipped` | more than 1% of the samples at full scale (0.99) |
| `noise` | a median spectral flatness above 0.3 in the frames within 20 dB of the loudest |

On full sentences, working voices measured 0.061 to 0.146 s per letter or digit, far from both bounds. On a short or number-only text ("A.", "1999.", "5 km/h"), two working piper voices measured up to 0.62 s per letter or digit. Thus a sentence file for the sweep needs full sentences, else `too_long` loses its margin. The sentences of `docs/data/voice_sweep/sentences.tsv` have at least 20 letters or digits. `too_long` catches a voice that loops or does not stop, also in a language without a verified ASR model.

Where an ASR model is verified for the language, the tool also transcribes the audio and records WER and CER. A wrong token id or a wrong phonemizer gives fluent audio that says the wrong thing, and only the transcript shows it. Coloured noise and speech under noise also pass the audio checks. For a language without a verified ASR model, `ok` means that the audio has none of the faults above. It does not mean that the speech is intelligible.

Before the tool compares the reference and the transcript, it reads the numbers with text2spoken, composes both texts to NFC, converts them to lower case and replaces punctuation and symbols with a space. Letters and combining marks stay, so the Hindi virama and the Cyrillic stress mark are part of the word. The nonspacing marks of the Arabic script (the blocks U+0600 to U+06FF, U+0870 to U+08FF and U+10EC0 to U+10EFF) are removed for every language. The Persian ASR model cannot write them: its token table holds none. Arabic and Urdu use Whisper, and no measurement shows what it writes for these marks. For Arabic, the tool also folds the letter variants.

## Install

The sweep runs in an environment that has phoonnx with the language extras of the voices you test, plus the ASR stack:

```bash
uv venv --python 3.11 .venv-sweep
VIRTUAL_ENV=.venv-sweep uv pip install --prerelease=allow -e ".[espeak,ar,en,es,pt,ru,he,omnivoice,pockettts,cloning]" \
    onnx-asr soundfile scipy pyarrow
source .venv-sweep/bin/activate
```

A voice whose phonemizer is not installed fails to load, and the sweep records the error.

## Verify the ASR models first

An ASR model that does not know a language still returns fluent text, so its WER means nothing. `floor` scores each model on 15 clips of the FLEURS test split. It keeps the languages where the WER is at most 0.30, or the CER is at most 0.20 for Chinese, Japanese, Thai and other scripts without spaces:

```bash
python scripts/voice_sweep.py floor --out floor.json --reference-dir refs/
```

Each language entry names the ASR model (`model`), its Hugging Face `repo`, the `commit` of the snapshot that the session loaded, the `precision` that ran (`int8`, or `full` when the int8 graphs cannot be loaded: the export has none, or an offline cache does not hold them), and the package `versions` (see below).

The file also stores two FLEURS sentences per verified language. The sweep adds them to that language's sentences, so the transcript is checked on real text in the language. With `--reference-dir`, `floor` also saves one FLEURS clip per language, with its text, for the voices that clone a speaker.

## Run

```bash
HF_HUB_CACHE=/data/sweep-cache python scripts/voice_sweep.py run --sentences sentences.tsv \
    --asr-floor floor.json --reference-dir refs/ --out run.jsonl --jobs 3 --cpus 0-11 --threads 4 \
    --evict --max-cache-gb 30
```

To test one voice, name its language for `floor` and put its id in a file:

```bash
echo "vosk/tamara" > voices.txt
python scripts/voice_sweep.py floor --lang ru --out floor.json --reference-dir refs/
python scripts/voice_sweep.py run --voices voices.txt --sentences docs/data/voice_sweep/sentences.tsv \
    --asr-floor floor.json --reference-dir refs/ --out run.jsonl --keep-audio
```

`--keep-audio` keeps the audio files in `run.jsonl.audio/`, and each sentence record names its file as `wav`. Without it the run removes the files and the key. A run that synthesised a voice which `--out` already holds does not write it: it prints the count and exits with status 1. After you change a voice, use a new `--out` file, because a run skips each voice that its file already holds.

A separate `HF_HUB_CACHE` keeps the downloads of the sweep away from the cache that your installed voices use.

- `--sentences` is a TSV with the columns `lang`, `id`, `text` and `source`. The tool does not read other columns, such as `category`. Each voice gets the rows of its language whose `id` is in `--sentence-ids` (default `plain digits`). A row whose source starts with `script:` is a sentence for the script, not the language, so it gets no WER.
- `--reference-dir` holds `<lang>.wav` and `<lang>.txt`, or `default.wav`, for voices with `requires_reference`.
- Voices that share model files run together in one worker process, so the files download once. A group of more than `--group-size` voices (default 40) is split between the slots. With `--evict` a repo that the run downloaded leaves the Hugging Face cache when no pending voice downloads from it. A repo that was in the cache when the run started stays. `--max-cache-gb` starts no further group while the cache holds more than that. `--min-free-gb` waits while the cache disk has less free space than that.
- `--timeout` is the limit per voice in seconds. A voice that runs out of time is recorded as `timeout`, with the sentences it spoke before. A worker that crashes or stops answering is replaced, and the voice it was on is recorded as `crash` or `timeout`. When a worker ends before it starts a voice, the run records the failure on its next voice. So each replacement worker uses up one voice, and the run always ends.
- `--path` is the load path of every voice of the run. `index` (default) loads the voice with `TTSModelInfo.load`. `manual` calls `TTSVoice.load` on the downloaded files, as a user who has only the files does. For a voice whose index entry has auxiliary files, it adds the engine parameters of the entry to those of the config, and the entry wins for a key in both. A config whose language is `und` (one config that many languages share, such as a SuperTonic model) gets the language of the index entry, and the record holds it as `lang_code_given`. `plugin` speaks through `PhoonnxTTSPlugin.get_tts` and reads the WAV that it writes. It passes the speaker reference of a cloning voice. The plugin has no seed option, so the run adds `seed` to the extra parameters of every synthesis call that the plugin makes with the voice; without it, an engine that builds its noise from the seed of the call (SuperTonic) gives other audio on each run. The plugin writes 16-bit PCM, so the audio hashes of the plugin path differ from those of the other paths for the same audio. One run takes one path: run the command once per path, each with its own `--out`.
- `--default-voices LANG ...` replaces the voice selection: the run takes, for each language, the voice that `PhoonnxTTSPlugin.get_default_voice` gives, as a user's device does from its language alone. The record holds the language as `requested_lang`, next to the voice language `lang`, and the voice speaks the sentences of the requested language. On the plugin path the call names no voice, so the plugin chooses again, and a voice other than the record's voice makes the record `load_failed`. The run gives the plugin no config other than the language, but the plugin reads the `PHOONNX_DEFAULT_VOICE_<LANG>` environment variables before its bundled table: unset them for a run that shows the bundled defaults. Two languages that get one voice stop the run with exit status 2, because a run holds one record per voice.
- `--asr-floor` takes the file that `floor` writes, or a measurement file of `docs/data`, `asr_floor_<lang>.json`. Give the option once per file; two files may not give one language. A measurement file holds one corpus WER of one model on a named speech set. The language in the file name gives the ASR language (`pt-PT` gives `pt`), and the model is verified for it when the WER obeys the `floor` rule (at most 0.30). Such a file has no FLEURS sentences, so the voices of that language get no extra sentences.
- `--max-seconds-per-char` (default 1.0) is the limit of `too_long`. It must be above the limit of `too_short`, 0.02.
- The run checks its options before it starts a worker. It stops with exit status 2 for a missing or unreadable sentence file, a sentence file with no row for `--sentence-ids`, an unreadable `--asr-floor` file, a measurement file whose name does not give the language, two `--asr-floor` files that give one language, a `--default-voices` language with no voice or two of them with one voice, a `--max-seconds-per-char` that is not above 0.02, or a `--voices` id that is not in the index.
- `--max-wer` (default 0.5) and `--max-cer` (default 0.35, for scripts without spaces) are the limits for a voice's pooled score (see `wer`, `cer` below). An ASR model passes `floor` at a WER of up to 0.30 on human speech, so the voice limit sits above that.
- `--seed` (default 0) seeds the noise of a run. Each worker calls `onnxruntime.set_seed` before it creates its first session, and it passes the seed to every voice as the extra synthesis parameter `seed`. The engines that draw noise in numpy read it: PocketTTS, MOSS-TTS, SuperTonic, Rapido, the prior-split VITS adapter, XVITS, ArkTTS, Chatterbox, Indic Parler, LibraTTS, Llasa, Magpie, NeuTTS, OmniVoice, Orpheus, OuteTTS, Qwen3-TTS and SparkTTS. ZipVoice uses a fixed seed of its own. The other engines, the plain VITS adapter among them, take their noise from the onnxruntime graph, which the worker seeds. The noise that an onnxruntime graph draws goes on from one run of its session to the next, so the audio of a sentence depends on the sentences that the same voice spoke before it in the run: two runs repeat with the same sentence list and order for that voice, and the other voices of the run and their order do not change it. PocketTTS and SuperTonic draw their noise from a numpy generator that they build from the seed for each call, so for them a sentence does not depend on the sentences before it. An engine that reads the seed and also has noise nodes in a graph, such as Chatterbox, follows the rule of the graph. For a graph whose only random node is the first node, the seeds 0 and 1 can give the same noise, so use a seed of 2 or more to show that a seed changes the audio. The voice record holds `seed`. Two runs with the same seed, voice files and sentences gave the same audio for the voices that the check ran, and another seed gave other audio. An engine that was not run is not proved reproducible from the source alone, and neither is an engine that draws noise in torch.
- `--threads` caps the onnxruntime threads of every session. The default is 4. With no cap, onnxruntime starts one pinned thread per core, and `--cpus` has no effect.

The run writes `run.jsonl.synth` while it synthesises, then adds the ASR results and writes `run.jsonl`. Both files resume: a stopped run continues where it stopped. The last line states the voices in, the results out and the number of failing voices. The command exits 1 when the counts differ or when any voice fails. Every status except `ok`, `no_sentences` and `needs_reference` is a failure.

Each line of `run.jsonl` is one voice:

| Field | Meaning |
| --- | --- |
| `status` | `ok`, or `partial` when some sentences pass and others do not, or `unintelligible` when the WER or CER is above the limit. `partial` and `unintelligible` are failures. The other failures are `load_failed`, `synth_failed`, `timeout`, `crash`, or a fault from the table above when no sentence passes. `needs_reference` and `no_sentences` mean that the run could not test the voice |
| `error` | what failed: the load or synthesis error, or each failing sentence with its faults |
| `path` | the load path of the run: `index`, `manual` or `plugin` |
| `requested_lang` | with `--default-voices`: the language that selected the voice |
| `plugin_voice` | on the plugin path: the voice that the plugin chose or was told |
| `lang_code_given` | on the manual path: the index language that replaced the `und` of the config |
| `resolved` | adapter, language code, phoneme type, alphabet and sample rate that the loaded voice uses, and its `phonemizer`: the backend, the engine distribution and version, the language and the revision |
| `snapshot` | the Hugging Face revision of the model file |
| `sentences` | per sentence: duration, peak, RMS, DC offset, clipped fraction, flatness, the list of faults, RTF, the SHA-256 of the float32 samples (`sha256`), and transcript, WER and CER where scored |
| `seed` | the seed of the run |
| `versions` | the installed versions of phoonnx, onnx-asr, onnxruntime, text2spoken and scriptconv, `null` for a package that is not installed |
| `asr` | the ASR language, `model` and `verified`, the `floor` score of the model on human speech and the `set` it was measured on. Where the model ran: its `repo`, the `commit` of the snapshot that the session loaded (not the newest commit on the Hub), and the `precision` that ran |
| `wer`, `cer` | the voice WER is pooled over words: the wrong words of all scored sentences over their reference words. The voice CER is pooled over characters the same way. The per-sentence values stay in `sentences` |

## Run on GitHub Actions

The workflow `.github/workflows/voice-sweep.yml` runs `floor` and `run` on a GitHub runner with 4 CPUs and 16 GB of RAM. Start it on the Actions page of the repository ("Voice Sweep", "Run workflow"), or from a shell:

```bash
gh workflow run voice-sweep.yml -f voices="pawp-tts-300k/en vosk/tamara"
```

| Input | Meaning | Default |
| --- | --- | --- |
| `voices` | voice ids, separated by spaces | empty: the workflow reads `voice_list` |
| `voice_list` | a file in the repository with one voice id per line | `docs/data/voice_sweep/one_per_engine.txt` |
| `sentences` | a sentence file in the repository | `docs/data/voice_sweep/sentences.tsv` |
| `timeout` | the limit for each voice, in seconds | 1200 |

The command needs write access and reads the default branch. To test a voice that only a branch holds, add `-r` and the branch name. An id with a space in it does not work, in the input or in the file ([issue 1562](https://github.com/TigreGotico/phoonnx/issues/1562)).

The workflow scores the ASR models only for the languages of the list. A voice of a language with a verified model also speaks two FLEURS sentences, thus the sentence file needs no row for that language. For another language, add rows to the sentence file. The `lang` of a row must be equal to the `lang` of the voice in the index, and the `id` must be `plain` or `digits`.

`one_per_engine.txt` holds one voice for each engine that has no record in the [Voice QA](voice_qa.md) results. The voice is the smallest download of the engine in a FLEURS language. An English voice replaces it when its download is at most 10% larger. The only engine without a voice in a FLEURS language is `neutts`.

In `sentences.tsv`, `plain` is text from Article 1 of the Universal Declaration of Human Rights, and `digits` is a sentence with a number.

### Read the result

The page of the run shows one table row for each voice that has a result. The table in [Run](#run) describes the status, the scores and the error. To get all the files, download the artifact `voice-sweep`:

```bash
gh run download RUN_ID -n voice-sweep
```

`gh run list -w voice-sweep.yml` shows the run ids. The artifact holds the files that the job wrote before it stopped: the voice ids (`voices.txt`), `run.jsonl`, `floor.json`, the log of the workers (`run.jsonl.worker.log`) and the audio of each sentence (`run.jsonl.audio/`). GitHub deletes it after 90 days.

- A green job does not prove that each voice speaks correctly. `no_sentences` and `needs_reference` keep the job green, but the run did not test that voice. An `ok` with no verified ASR model covers only the audio faults.
- A voice speaks at most four sentences, so its WER shows if the voice says the right words. It does not rank voices.
- A red job with a table has a voice that failed, or a step that failed or reached its limit. The limit is 90 minutes for the ASR check and 210 minutes for the sweep. The line above the table says how many voices have a result. For the other voices of `voices.txt`, start a new run with only their ids.
- A red job without a table has no result. Open the step that failed.
- `load_failed` also covers a failed download and a full disk. Read the `error`, and run the voice again before you open an issue.
- "ASR verified" is `false` for a language that usually has a verified model when the download of its FLEURS clips failed. The job stays green. Read `floor.json` and start a new run.
- A `crash` or a `timeout` of a large voice can show the limit of the runner. `orpheus` has 13.3 GB of weights. Run such a voice on a larger machine before you call it broken.
- A pull request that changes the workflow, its data or `scripts/voice_sweep.py` runs only `pawp-tts-300k/en`. Its green check says nothing about the other voices.

Open one issue for each cause of a failure. Give the voice id, the `status`, the `error` and a link to the run.

## Join runs

```bash
python scripts/voice_sweep.py merge most.jsonl mwr.jsonl --out all.jsonl --asr-floor floor.json
```

`merge` writes the records of the runs to one file and removes the `wav` key, which names a local audio file. A voice that two files hold stops the command. With `--asr-floor`, `asr.set` takes the name that the floor file gives. A record that the run scored against another model or floor stops the command.

## Compare two runs

```bash
python scripts/voice_sweep.py diff base.jsonl head.jsonl --wer-margin 0.15
```

`diff` first prints each package whose versions differ between the two files, as `version  <package>: <A> -> <B>`, or `versions: the same`. A file that holds no `versions` shows `not recorded`. A run that resumed in another environment can show two versions of a package.

`diff` compares the voice `wer` or `cer` of the two files as they are. A result file whose voice `wer` is the mean over the sentences holds another statistic than a new file, so `diff` between such a file and a new one compares two different statistics.

`diff` counts these as regressions: a voice whose status is worse in the second run (`ok`, then `partial`, then any failure), a voice that is missing from the second run, a voice that has a WER in the first run and none in the second although it spoke, and a WER that rose by more than the margin. A voice that the second run did not test (`no_sentences` or `needs_reference`) is listed but is not a regression. `diff` exits with status 1 when it finds a regression.

---

[← Engine check](engine_check.md) · [Home](index.md) · [Voice QA →](voice_qa.md)
