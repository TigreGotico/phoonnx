# Training engine contract

<!-- agent-hint
covers: what a training engine provides, the registered engine names with their adapter classes, adapter modules and model folders, and the folders of phoonnx_train that are not engines
source: phoonnx_train/engines/__init__.py:_register_builtins, phoonnx_train/engines/base.py:BaseTrainingEngine, phoonnx_train/engines/*.py, tests/train/test_training_engine_contract.py
generated: no
verify: .venv/bin/python -W ignore -c "import re, sys, pathlib; from phoonnx_train import engines; from phoonnx_train.engines import list_engines, get_engine; p = open('docs/training/engine_contract.md').read(); root = pathlib.Path(engines.__file__).parents[1]; rows = re.findall(r'^\| \x60([a-z0-9-]+)\x60 \| \x60(\w+)\x60 \| \x60(\w+\.py)\x60 \| \x60(\w+)/\x60 \|$', p, re.M); got = sorted((n, c, m) for n, c, m, _ in rows); want = sorted((n, type(get_engine(n)).__name__, type(get_engine(n)).__module__.split('.')[-1] + '.py') for n in list_engines()); other = set(re.findall(r'^\| \x60(\w+)/\x60 \|', p, re.M)); folders = {d.name for d in root.iterdir() if d.is_dir() and any(d.rglob('*.py'))}; bad = sorted(set(got) ^ set(want)) + sorted(folders ^ (other | {f for *_, f in rows})) + [(n, f) for n, _, m, f in rows if 'phoonnx_train.' + f not in (root / 'engines' / m).read_text()]; print(bad); sys.exit(bool(bad))"
see: training.md, export.md, ../engines.md
-->

This page states what a training engine in `phoonnx_train` provides. Read it before you add an engine or change one.

## What an engine provides

| Part | Location |
|---|---|
| Model code | A folder `phoonnx_train/<folder>/` |
| Adapter class | A subclass of `BaseTrainingEngine` in a module of `phoonnx_train/engines/` |
| Registry line | `register_engine("<name>", <AdapterClass>)` in `_register_builtins()` of `phoonnx_train/engines/__init__.py` |
| Export function | The `export_onnx` method of the adapter class |

`<name>` is the value of `--engine`. The adapter module usually has the same name as the engine. Some modules and folders serve more than one engine. The [table](#registered-engines) gives each case.

## Adapter class

`BaseTrainingEngine` is in `phoonnx_train/engines/base.py`. A subclass has these methods:

| Method | Result |
|---|---|
| `create_model(config, dataset_paths, **kwargs)` | The `LightningModule` to train. `config` is a `TrainingEngineConfig` |
| `export_onnx(checkpoint_path, config_path, output_dir, **kwargs)` | The path of the exported `.onnx` file |
| `quality_presets()` | A dictionary from a `--quality` name to model settings |

A subclass can override these methods. The base class gives each one a default.

| Method | Use |
|---|---|
| `extra_preprocess` | Extra features for each utterance in `preprocess` |
| `trainer_kwargs` | Extra arguments for the Lightning `Trainer` |
| `resumes_training_state` | Tells if a checkpoint holds a training state for the model |
| `load_checkpoint` | Loads weights from a checkpoint into the model |
| `eval_text_to_ids` | The model input ids of a text, for evaluation |
| `eval_synthesize` | A synthesis function from a checkpoint, for evaluation |

The `styletts2-aligner`, `styletts2-plbert` and `styletts2-pitch` engines train auxiliary models. Their `export_onnx` raises `NotImplementedError`, because StyleTTS2 reads their checkpoints.

## Registered engines

| `--engine` | Adapter class | Module in `engines/` | Model folder |
|---|---|---|---|
| `vits` | `VitsTrainingEngine` | `vits.py` | `vits/` |
| `phonevits` | `PhoneVitsTrainingEngine` | `phonevits.py` | `phonevits/` |
| `glowtts` | `GlowTTSTrainingEngine` | `glowtts.py` | `glowtts/` |
| `matcha` | `MatchaTrainingEngine` | `matcha.py` | `matcha/` |
| `optispeech` | `OptiSpeechTrainingEngine` | `optispeech.py` | `optispeech/` |
| `fastpitch` | `ForwardTTSTrainingEngine` | `fastpitch.py` | `fastpitch/` |
| `speedyspeech` | `SpeedySpeechTrainingEngine` | `fastpitch.py` | `fastpitch/` |
| `zipvoice` | `ZipVoiceTrainingEngine` | `zipvoice.py` | `zipvoice/` |
| `mixer` | `MixerTTSTrainingEngine` | `mixer.py` | `mixertts/` |
| `mixertts` | `MixerTTSTrainingEngine` | `mixer.py` | `mixertts/` |
| `styletts2` | `StyleTTS2TrainingEngine` | `styletts2.py` | `styletts2/` |
| `styletts2-aligner` | `AlignerTrainingEngine` | `styletts2_aligner.py` | `styletts2/` |
| `styletts2-plbert` | `PLBertTrainingEngine` | `styletts2_plbert.py` | `styletts2/` |
| `styletts2-pitch` | `PitchTrainingEngine` | `styletts2_pitch.py` | `styletts2/` |
| `yourtts` | `YourttsTrainingEngine` | `yourtts.py` | `vits/` |
| `supertonic` | `SuperTonicTrainingEngine` | `supertonic.py` | `supertonic/` |
| `rapido` | `RapidoTrainingEngine` | `rapido.py` | `rapido/` |
| `xvits` | `XVitsTrainingEngine` | `xvits.py` | `xvits/` |

The `mixer` and `mixertts` names select the same class.

## Folders that are not engines

No engine name matches these folders of `phoonnx_train/`:

| Folder | Content |
|---|---|
| `engines/` | The registry and the adapter classes |
| `evaluation/` | Checkpoint scoring for the training run and `eval_loop` |
| `mosstts/` | The MOSS-TTS-Nano pipeline, with its own commands. See [MOSS-TTS-Nano](engines/mosstts.md) |
| `norm_audio/` | Audio trim and cache for `preprocess` |
| `preprocess/` | The dataset step, `python -m phoonnx_train.preprocess`. See [Training](training.md) |
| `vocos/` | The Vocos vocoder trainer. `train_vocos.py` and `export_vocos.py` use it |

## Tests

`tests/train/test_training_engine_contract.py` checks two rules:

- Each folder of `phoonnx_train/` with Python code has the name of an engine, or is in the `TOOLS` list of the test.
- Each adapter class in `phoonnx_train/engines/` is registered, and each adapter module has one.

The `verify` command of this page compares each row of the two tables with the registry, with the folders, and with the imports of the adapter module.

---

[← Export to ONNX](export.md) · [Home](../index.md) · [Matcha-TTS →](engines/matcha.md)
