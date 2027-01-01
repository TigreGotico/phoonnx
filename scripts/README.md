# Scripts

Run each script from the repository root. These scripts are not part of the installed package.

| Script | Kind | What it does |
| :--- | :--- | :--- |
| `backfill_phoneme_counts.py` | other | Writes `phoneme_counts` into the `config.json` of a voice from its `dataset.jsonl`. `--prev-config` adds the counts of the earlier voice of a fine-tune. `--check` exits with an error when the key is missing or differs. |
| `build_engine_table.py` | generator | Writes `docs/engine_check.md` from `docs/data/voice_sweep/engine_check.jsonl`. |
| `build_voice_table.py` | generator | Writes `docs/voice_qa.md` from `docs/data/voice_qa.json`. |
| `download_sizes.py` | generator | Writes `docs/data/download_sizes.json`, the download size of each example voice of `docs/voice_manager.md`. |
| `engine_matrix.py` | generator | Writes the architecture table of `docs/engines.md` from the engine registries. |
| `id_parity_fixture.py` | generator | Writes and checks `tests/fixtures/id_parity.json`, the token ids that phoonnx and phoonnx.js share. |
| `index_licenses.py` | generator | Writes `docs/data/index_licenses_report.json`, a licence proposal for each model repository of the voice index. `--apply` writes the licences into `phoonnx/voice_index/*.json`. |
| `make_sentencepiece_fixtures.py` | generator | Writes the SentencePiece models and reference data in `tests/fixtures/` for `tests/runtime/test_sentencepiece_reader.py`. |
| `voices_md.py` | generator | Writes `VOICES.md` from the voice index. |
| `voice_qa.py` | QA | Speaks fixed sentences with the default voice of each leader language, scores them with ASR, and writes `docs/data/voice_qa.json`. |
| `voice_sweep.py` | QA | Loads and speaks every voice of the voice index, and compares two runs. |
| `bench_latency.py` | benchmark | Measures the time of each stage of a synthesis. |
| `vc_gate.py` | benchmark | Scores the `vc_reference` voice conversion stage and exits with an error when a gate fails. |
| `conversion/` | conversion | Exports upstream checkpoints to the phoonnx ONNX format. See [conversion/README.md](conversion/README.md). |
| `card_examples/` | other | Renders the onnxruntime example of a model card. `model_card.py` uses it. |
| `model_card.py` | other | Renders the Hugging Face model card of a phoonnx or Piper voice. It reads `model_card_provenance.json`. |
| `split_mirrors.py` | other | Plans the split of a mirror repository into one Hugging Face repository for each model. |
