# AGENTS.md

phoonnx loads text-to-speech voices from many ecosystems and runs them through ONNX Runtime, behind one `TTSVoice` API, a voice catalog and an OpenVoiceOS plugin. The `phoonnx_train` package trains voices and exports them to the native phoonnx format.

## Map

| Path | What it holds |
|---|---|
| `phoonnx/voice.py` | `TTSVoice`: load a voice, run the text frontend, synthesize, stream, align |
| `phoonnx/reading.py` | The text side of a voice: frontend and encoder, the utterances of a text, the cloning reference |
| `phoonnx/encoders.py` | `Encoder` and `Utterance`: the step from the frontend output to the ids that a model reads |
| `phoonnx/reference_audio.py` | The load of a cloning reference clip from samples, a path or a URL, with limits on a URL |
| `phoonnx/ssml/`, `phoonnx/xsampa.py` | The SSML reader (`parse_ssml`) and its pieces, in `render.py` the chunks and mark events of a document, and X-SAMPA to IPA for `<phoneme>` |
| `phoonnx/settings.py` | The order of the engine settings of a voice and of a call |
| `phoonnx/request.py` | The engine request of one id sequence: parameters, speaker, language, pitch keys |
| `phoonnx/postprocess.py` | The pace and level of the engine's audio, then voice conversion and super-resolution |
| `phoonnx/pauses.py` | The silence of `audio.pauses` at each punctuation mark and between two sentences, on samples and symbols |
| `phoonnx/language_readers.py`, `phoonnx/provenance.py` | The phonemizer of each language of a multilingual voice, and the check of the phonemizer of training |
| `phoonnx/hooks.py` | The hooks of a call: their names, their context and the `text` and `symbols` points |
| `phoonnx/phonemic.py` | Input that is already phonemes, inline `[[...]]` blocks |
| `phoonnx/closest_symbol.py` | The closest phone for a symbol that an IPA voice lacks |
| `phoonnx/audio.py`, `phoonnx/audio_fx.py` | `AudioChunk`, levelling and WAV output; the numpy audio effects of SSML, the time stretch and the loudness target |
| `phoonnx/alignment.py`, `phoonnx/onnx_surgery.py` | Per-phoneme sample counts, and the graph edit that adds the duration output |
| `phoonnx/loading.py`, `phoonnx/spellings.py` | The files, graph, adapter and session of a load; the phonetic spellings table of a language |
| `phoonnx/config.py` | `VoiceConfig`, `SynthesisConfig` and the text frontend on `scriptconv.frontend` |
| `phoonnx/model_manager.py` | `TTSModelManager`, `TTSModelInfo`: the catalog and the files of each voice |
| `phoonnx/downloads.py`, `phoonnx/_onnx_external.py` | The HuggingFace cache, direct downloads and the offline fallback; the external-data file names of an ONNX graph |
| `phoonnx/precision.py` | The `precision` setting: int8 or full files |
| `phoonnx/voice_index/*.json` | The bundled voice index, one file per source, checked by `phoonnx/index_schema.py` |
| `phoonnx/config.schema.json` | The schema of the native `config.json` |
| `phoonnx/formats/` | Readers for the Piper, Mimic 3, Coqui and other config formats, one module per format; `registry.py` holds their order, `export.py` writes Piper and sherpa-onnx, and the `*_config.py` modules convert a Coqui, Larynx GlowTTS, Mixer-TTS or OptiSpeech config to a native `VoiceConfig`. |
| `phoonnx/engines/`, `phoonnx/_safetensors.py` | One inference adapter per engine, the shared parts of the token loop in `token_loop.py`, the text chunker in `text_chunks.py`, the speaker encoders in `speaker_encoders/`, the vocoders in `vocoders/`, and a safetensors reader |
| `phoonnx/tokenizer.py`, `phoonnx/providers.py`, `phoonnx/voice_cache.py` | Tokenizers, ONNX Runtime sessions and providers, the voice cache of the plugin |
| `phoonnx/_bpe.py`, `phoonnx/_sentencepiece.py`, `phoonnx/lang_preprocess.py` | Pure Python readers of `tokenizer.json` and SentencePiece models; the script transforms of the Chatterbox tokenizer |
| `phoonnx/cli.py`, `phoonnx/opm.py` | The `phoonnx-voices` command and the `ovos-tts-plugin-phoonnx` plugin |
| `phoonnx/errors.py`, `phoonnx/util.py`, `phoonnx/log.py` | The typed failures; the language-tag helpers; the logger |
| `phoonnx_train/` | `preprocess/`, `train.py` (options in `train_settings.py`), `export_onnx.py`, `eval_loop.py` with `evaluation/`, `alignment_search.py` (alignment paths and masks), the training engine registry and its modules in `engines/`, the model packages of the engines (such as `vits/`), the separate MOSS-TTS-Nano trainer in `mosstts/`, the `vocos/` vocoder trainer and the audio trim in `norm_audio/` |
| `scripts/` | `engine_matrix.py`, `voices_md.py`, `voice_sweep.py`, `bench_latency.py`, `model_card.py`, `build_voice_table.py`, `index_licenses.py`, `download_sizes.py`, `vc_gate.py`, `id_parity_fixture.py`, `make_sentencepiece_fixtures.py`, `backfill_phoneme_counts.py`, the card example package `card_examples/` and the model conversion scripts |
| `docs/` | User and contributor docs. [docs/index.md](docs/index.md) lists every page. |

The phonemizers are in other packages: `scriptconv` (Apache-2.0), `scriptconv-copyleft` (GPL) and `scriptconv-nonfree` (non-commercial). Change a phonemizer in its own repository. See [Phonemizers](docs/phonemizers.md).

A new text step goes to `scriptconv` too. A text step takes text and gives text, and needs no voice and no audio. Examples are a sentence split, a rule for a line break and a repair of quotes. Add such a step there and call it from phoonnx. Do not add it to phoonnx.

## Setup and tests

`pyproject.toml` sets floors on alpha releases, so the install must allow prereleases. The `test` extra installs every library that the test files import, `torch` included. The `train` and `train-data` extras let the training commands and the `verify` lines of the training pages run.

```bash
uv venv .venv
uv pip install --python .venv/bin/python --prerelease=allow -e '.[test,train,train-data]'
.venv/bin/python -m pytest -q tests/runtime/test_cli.py
```

`tests/` mirrors the code, in the folders `runtime`, `engines`, `index`, `ssml`, `train`, `scripts`, `docs`, `packaging` and `harness` (the tests of the test run itself). Put a new test file in the folder of the code it tests. `tests/conftest.py`, the fixtures and the helpers that several folders import stay in `tests/`.

Run the test files one at a time. CI installs `.[test,train,train-styletts2,train-eval,train-data,train-optispeech,train-pyworld,train-features]` on Python 3.11 to 3.14, with the `espeak-ng` system package (`.github/workflows/build-tests.yml`). The `docs_verify` job of that workflow runs `tests/docs/test_docs_verify.py`, the `verify` line of each docs page, on Python 3.14. The `build` jobs and the coverage job do not run that file.

## Rules the repository enforces

- Every Hugging Face URL in the voice index names a commit sha, not a branch or a tag. Test: `tests/index/test_voice_index_pinned.py`. See [Voice manager](docs/voice_manager.md).

- Every index entry matches `phoonnx/index_schema.py`. Test: `tests/index/test_index_schema.py`.

- `VoiceConfig.to_dict()` gives a native `config.json` that validates against `phoonnx/config.schema.json`. Test: `tests/runtime/test_voice_config_to_dict.py`. See [Configuration reference](docs/configuration.md).

- [Phonemizers](docs/phonemizers.md) has a row for each phoneme type that the schema lists. Test: `tests/runtime/test_voice_config_to_dict.py`.

- Each registered inference adapter has an index voice, or a row in the "Engines with no index voice" table of [Engine architecture](docs/engines.md). Test: `tests/engines/test_engine_coverage.py`.

- The architecture table in [Engine architecture](docs/engines.md) is the output of `scripts/engine_matrix.py`. Edit the script, not the table. Test: `tests/scripts/test_engine_matrix.py`.

- `VOICES.md` is the output of `scripts/voices_md.py`. Test: `tests/scripts/test_voices_md.py`.

- The support table of [SSML](docs/ssml.md) has one row per case that `tests/ssml/test_ssml_audit.py` checks.

- phoonnx never depends on an espeak-ng wrapper library, such as `piper-phonemize` or `phonemizer`. Test: `tests/packaging/test_no_wrapper_deps.py`. See [Installation](docs/installation.md).

- The base install imports `phoonnx.cli` and `phoonnx.model_manager`. Test: `tests/packaging/test_base_deps.py`.

- Python 3.11 is the floor (`requires-python` in `pyproject.toml`).

- A module of `phoonnx/` has at most 800 lines. A function of `phoonnx/` or `phoonnx_train/` has at most 80 lines, without its docstring. A longer one has an entry, with a reason, in `LONG_MODULES` or `LONG_FUNCTIONS`. The lists hold only what is over its limit. Test: `tests/packaging/test_size_guard.py`.

- The release workflow writes `phoonnx/version.py` (`version_file` in `.github/workflows/release_workflow.yml`). Do not edit it.

## Agent hints in the docs

README.md and each page in `docs/` have an HTML comment after the H1, `<!-- agent-hint ... -->`. A rendered page does not show it. The hint names what the page covers, the source files that hold the truth for it, the command that checks it, and the related pages. Each page ends with a footer that links the index and the previous and next page in the order of `docs/index.md`.

## Before a push

1. Run the test files of the code that you changed. Also run the tests in the rules above when you change the index, a config format, an engine or a docs table.
2. For each docs page that you changed, or whose `source` files you changed, run the command on its `verify` line. It exits 0 when the page is true.
