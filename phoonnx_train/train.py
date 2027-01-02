import json
import logging
import os
from pathlib import Path
from typing import Optional

import click
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

from phoonnx_train.engines import get_engine, list_engines
from phoonnx_train.engines.base import TrainingEngineConfig
from phoonnx_train.train_settings import TrainSettings
from phoonnx_train.vits.input_features import INPUT_LAYERS, load_input_features

# Matrix multiplications benefit from TF32/reduced precision on Ampere+ GPUs;
# "high" trades a small amount of accuracy for a meaningful speedup and is
# safe for training (not inference-critical precision).
torch.set_float32_matmul_precision('high')


def _engine_params(dataset_config: dict) -> dict:
    """The engine_params of config.json, without the keys that repeat a value of the dataset.

    The dataset rows are made for the values of the dataset, so engine_params cannot change them.
    """
    params = dict(dataset_config.get("engine_params", {}))
    audio = dataset_config.get("audio", {})
    for key, name, block in (("sample_rate", "audio.sample_rate", audio),
                             ("num_symbols", "num_symbols", dataset_config),
                             ("num_speakers", "num_speakers", dataset_config),
                             ("num_langs", "num_langs", dataset_config)):
        if key in params and key in block:
            value = params.pop(key)
            if block[key] is None:
                raise click.UsageError(f"{name} is null in the dataset config.json: give it a value")
            if value != block[key]:
                raise click.UsageError(f"engine_params.{key} is {value!r} but {name} is {block[key]!r} "
                                       f"in the dataset config.json: remove engine_params.{key}")
    return params


def _build_extra(quality_kwargs: dict, engine_params: dict, **cli_values) -> dict:
    """Merge the engine extra bag. Precedence: explicit CLI flag >
    config.json engine_params > CLI default > quality preset."""
    extra = {**quality_kwargs, **engine_params}
    ctx = click.get_current_context(silent=True)
    for name, value in cli_values.items():
        source = ctx.get_parameter_source(name) if ctx else None
        explicit = source is not None and source.name == "COMMANDLINE"
        if explicit or name not in extra:
            extra[name] = value
    return extra

_LOGGER = logging.getLogger(__package__)


def _weights_only_reason(path: str, engine, model) -> Optional[str]:
    """Why Lightning cannot resume a training state from ``path``, or None when it can.

    Only a local file is read: it resumes when Lightning wrote it and the engine
    finds a training state of ``model`` in it. A URL or a remote path goes to
    Lightning as given, which reads it.
    """
    from phoonnx_train.torch_compat import read_checkpoint

    if not os.path.isfile(path):
        return None
    checkpoint = read_checkpoint(path)
    if "pytorch-lightning_version" not in checkpoint:
        return "is not a Lightning checkpoint"
    if not engine.resumes_training_state(model, checkpoint):
        return "was trained with other parameters than this model has"
    return None


def _checkpoint_langs(path: str, dataset_langs: int) -> Optional[int]:
    """The language count of the checkpoint at *path* when it is above *dataset_langs*, else None.

    A checkpoint can have ids that the dataset has no rows for. The model takes the count of the
    checkpoint, so the language embedding keeps all its rows.
    """
    from phoonnx_train.torch_compat import read_checkpoint

    if not os.path.isfile(path):
        return None
    rows = read_checkpoint(path)["hyper_parameters"].get("n_langs", 0)
    return rows if rows > dataset_langs else None


def _floats(flag: str, text: str, count: int) -> list:
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        values = []
    if len(values) != count:
        raise click.BadParameter(f"needs {count} numbers separated by commas; got {text!r}", param_hint=flag)
    return values


def _phonevits_extra(dataset_config: dict, dataset_path: Path, *, modality_probs: str, mix_word_ratio: str,
                     **losses) -> dict:
    """The PhoneVITS part of the engine extra bag: the config symbols, the segment inventory and the flags."""
    from phoonnx_train.engines.phonevits import CONFIG_FIELDS, check_dataset

    try:
        check_dataset(dataset_config, [dataset_path / "dataset.jsonl"])
    except (ValueError, FileNotFoundError) as e:
        raise click.UsageError(str(e))
    return {
        **{key: dataset_config[key] for key in CONFIG_FIELDS},
        "modality_probs": _floats("--modality-probs", modality_probs, 3),
        "mix_word_ratio": _floats("--mix-word-ratio", mix_word_ratio, 2),
        **losses,
    }


def _validate_keep_checkpoints(ctx, param, value):
    if value == 0:
        raise click.BadParameter("must be 1 or more, or -1 to keep every checkpoint")
    return value


def periodic_checkpoint_callback(checkpoint_epochs: int, keep_checkpoints: int) -> ModelCheckpoint:
    # "step" grows with training, so the top-k are the newest checkpoints.
    return ModelCheckpoint(every_n_epochs=checkpoint_epochs, save_top_k=keep_checkpoints,
                           monitor="step", mode="max")


def _validate_engine(ctx, param, value):
    available = list_engines()
    if value.lower() not in [e.lower() for e in available]:
        raise click.BadParameter(
            f"Unknown engine {value!r}. Choose from: {', '.join(available)}"
        )
    return value.lower()


def _read_dataset_config(config_path: Path) -> dict:
    if config_path.is_file():
        with open(config_path, "r", encoding="utf-8") as f:
            dataset_config = json.load(f)
    else:
        # the styletts2* engines use the upstream list layout
        # (train_list.txt/val_list.txt + wavs/), which has no config.json
        dataset_config = {}
        _LOGGER.warning("No %s — using engine defaults", config_path)
    return dataset_config


def _quality_preset(training_engine, quality: str):
    """The quality that the engine has for *quality*, and its preset."""
    presets = training_engine.quality_presets()
    if quality not in presets:
        fallback = "medium" if "medium" in presets else next(iter(presets))
        _LOGGER.warning(
            "Quality %r not found in engine presets %s — falling back to %r",
            quality, list(presets), fallback,
        )
        quality = fallback
    quality_kwargs = presets.get(quality, {})
    return quality, quality_kwargs


def _add_phonevits_options(settings: TrainSettings, dataset_config: dict, dataset_path: Path, extra: dict) -> None:
    """Check the PhoneVITS options, and add them to *extra* for the phonevits engine."""
    phonevits_flags = ("residual_dropout", "feature_dropout", "c_ctc", "c_cons", "cons_warmup_steps", "cons_every_n",
                       "modality_probs", "mix_word_ratio", "freeze_backbone", "duration_start_step",
                       "consistency_teacher", "init_phone_emb_from_checkpoint", "checkpoint_config")
    if settings.engine == "phonevits":
        if settings.input_layer != "ids":
            raise click.UsageError("the phonevits engine builds its own input layer: do not pass --input-layer")
        if settings.input_features:
            raise click.UsageError("the phonevits engine reads the phone features from phonematcher by name: "
                                   "do not pass --input-features")
        extra.update(_phonevits_extra(dataset_config, dataset_path,
                                      residual_dropout=settings.residual_dropout,
                                      feature_dropout=settings.feature_dropout,
                                      c_ctc=settings.c_ctc, c_cons=settings.c_cons,
                                      cons_warmup_steps=settings.cons_warmup_steps,
                                      cons_every_n=settings.cons_every_n, modality_probs=settings.modality_probs,
                                      mix_word_ratio=settings.mix_word_ratio,
                                      freeze_backbone=settings.freeze_backbone,
                                      duration_start_step=settings.duration_start_step,
                                      consistency_teacher=settings.consistency_teacher,
                                      init_phone_emb_from_checkpoint=settings.init_phone_emb_from_checkpoint,
                                      checkpoint_config=settings.checkpoint_config))
        if settings.resume_from_checkpoint and (
                rows := _checkpoint_langs(settings.resume_from_checkpoint, dataset_config.get("num_langs", 0))):
            _LOGGER.info("The checkpoint has %d languages and the dataset %d: the model has %d",
                         rows, dataset_config.get("num_langs", 0), rows)
            extra["n_langs"] = rows
        if settings.freeze_backbone and not settings.resume_from_checkpoint:
            raise click.UsageError("--freeze-backbone needs --resume-from-checkpoint: the checkpoint to adapt "
                                   "(with --discard-encoder), or the checkpoint of the frozen run to continue")
        if settings.init_phone_emb_from_checkpoint and not (
                settings.resume_from_checkpoint and settings.discard_encoder):
            raise click.UsageError("--init-phone-emb-from-checkpoint needs a warm start: "
                                   "--resume-from-checkpoint with --discard-encoder")
        if settings.duration_start_step and not settings.freeze_backbone:
            raise click.UsageError("--duration-start-step needs --freeze-backbone")
    elif given := [n for n in phonevits_flags
                   if click.get_current_context().get_parameter_source(n).name == "COMMANDLINE"]:
        raise click.UsageError(f"{', '.join('--' + n.replace('_', '-') for n in given)} "
                               "apply to the phonevits engine only")


def _add_input_layer(settings: TrainSettings, dataset_config: dict, config_path: Path, num_symbols: int,
                     extra: dict) -> None:
    """Check ``--input-layer`` and ``--input-features``, and add the feature layer to *extra*."""
    if settings.engine != "phonevits" and (settings.input_layer != "ids" or settings.input_features):
        if settings.engine != "vits":
            raise click.UsageError("--input-layer and --input-features apply to the vits engine only")
        if settings.input_layer == "ids" or not settings.input_features:
            raise click.UsageError("--input-features needs --input-layer residual or composition, "
                                   "and those layers need --input-features")
        if "phoneme_id_map" not in dataset_config:
            raise click.UsageError(f"--input-features needs a phoneme_id_map in {config_path}")
        extra["input_layer"] = settings.input_layer
        extra["input_features"] = load_input_features(
            Path(settings.input_features), dataset_config["phoneme_id_map"], num_symbols)
        _LOGGER.info("Text-encoder input: %s over %s (%d features)", settings.input_layer, settings.input_features,
                     len(extra["input_features"]["feature_names"]))


def build_model(settings: TrainSettings):
    """The model of the options, with its training engine and the dataset config."""
    dataset_path = Path(settings.dataset_dir)
    config_path = dataset_path / "config.json"
    dataset_config = _read_dataset_config(config_path)

    styletts2_engine = settings.engine.startswith("styletts2")
    num_symbols = dataset_config.get("num_symbols",
                                     178 if styletts2_engine else 256)
    num_speakers = dataset_config.get("num_speakers", 1)
    sample_rate = dataset_config.get("audio", {}).get(
        "sample_rate", 24000 if styletts2_engine else 22050)

    training_engine = get_engine(settings.engine)
    quality, quality_kwargs = _quality_preset(training_engine, settings.quality)

    _LOGGER.info(
        "Training engine=%s  quality=%s  symbols=%d  speakers=%d  sr=%d",
        settings.engine, quality, num_symbols, num_speakers, sample_rate,
    )

    extra = _build_extra(
        quality_kwargs,
        # engine-specific knobs (asr_path, plbert_dir, stage, backbone,
        # download_aux, ...) ride in an "engine_params" dict in config.json
        _engine_params(dataset_config),
        batch_size=settings.batch_size,
        validation_split=settings.validation_split,
        num_workers=settings.num_workers,
        log_audio_samples=settings.log_audio_samples,
    )
    _add_phonevits_options(settings, dataset_config, dataset_path, extra)
    _add_input_layer(settings, dataset_config, config_path, num_symbols, extra)
    engine_config = TrainingEngineConfig(
        num_symbols=num_symbols,
        num_speakers=num_speakers,
        sample_rate=sample_rate,
        extra=extra,
    )
    model = training_engine.create_model(
        config=engine_config,
        dataset_paths=[dataset_path],
    )
    _LOGGER.info("Model created: %s", type(model).__name__)
    return model, training_engine, dataset_config


def load_checkpoint(settings: TrainSettings, training_engine, model) -> Optional[str]:
    """Load the checkpoints of the options into *model*.

    Returns the checkpoint that ``Trainer.fit`` resumes from, or None for a start from weights.
    """
    resume_from_checkpoint = settings.resume_from_checkpoint
    discard_encoder = settings.discard_encoder
    # A plain --resume-from-checkpoint (same architecture, not discarding the
    # encoder) is a *true resume*: optimizer state, LR scheduler, epoch and
    # global_step must all continue from the checkpoint, otherwise Adam's
    # moment estimates are lost, the epoch counter restarts and max_epochs is
    # miscounted. Lightning only restores those when the checkpoint is handed to
    # Trainer.fit(ckpt_path=...); a manual state_dict load copies weights only.
    # The --discard-encoder and single-speaker paths intentionally change the
    # architecture, so they stay weight-only warm starts (fit_ckpt_path=None).
    # So does a local file that Lightning did not write (e.g. an upstream
    # release): it holds weights and no training state to resume. So does a
    # checkpoint that the engine refuses, such as one without the language
    # embedding of the model.
    fit_ckpt_path: Optional[str] = None
    weights_only = None
    if settings.load_weights_only and not resume_from_checkpoint:
        _LOGGER.warning("--weights-only has no effect without --resume-from-checkpoint")
    if resume_from_checkpoint and not discard_encoder:
        weights_only = ("is loaded with --weights-only" if settings.load_weights_only
                        else _weights_only_reason(resume_from_checkpoint, training_engine, model))
    if resume_from_checkpoint and not discard_encoder and not weights_only:
        fit_ckpt_path = resume_from_checkpoint
        _LOGGER.info("Resuming full training state from checkpoint: %s",
                     resume_from_checkpoint)
    elif resume_from_checkpoint:
        if weights_only:
            _LOGGER.warning("%s %s: loading its weights only, so "
                            "the optimizer state and the step count start again",
                            resume_from_checkpoint, weights_only)
        training_engine.load_checkpoint(
            model,
            Path(resume_from_checkpoint),
            discard_encoder=discard_encoder,
        )
        _LOGGER.info("Warm-started weights from checkpoint: %s", resume_from_checkpoint)

    if settings.resume_from_single_speaker_checkpoint:
        training_engine.load_checkpoint(
            model,
            Path(settings.resume_from_single_speaker_checkpoint),
            resume_from_single_speaker_checkpoint=True,
        )
        _LOGGER.info(
            "Loaded single-speaker checkpoint: %s",
            settings.resume_from_single_speaker_checkpoint,
        )
    return fit_ckpt_path


def _eval_callback(settings: TrainSettings, training_engine, dataset_config: dict, run_dir: Path):
    """The callback that scores the checkpoints on ``--eval-sentences``."""
    from phoonnx_train.evaluation.callbacks import EvalScoreboardCallback
    from phoonnx_train.engines.base import BaseTrainingEngine
    from phoonnx_train.evaluation import (CheckpointScorer, MetricsTracker,
                                          SelectionPolicy)
    from phoonnx_train.eval_utils import read_sentences

    # In-training scoring loads each checkpoint through
    # engine.eval_synthesize; engines that never implemented it would fail
    # silently at the first scoring firing (deep inside a swallowed
    # callback exception) after wasting a full training run. Fail loudly at
    # startup instead, naming the engines that DO support it.
    if type(training_engine).eval_synthesize is BaseTrainingEngine.eval_synthesize:
        supported = sorted(
            name for name in list_engines()
            if type(get_engine(name)).eval_synthesize
            is not BaseTrainingEngine.eval_synthesize
        )
        raise click.UsageError(
            f"engine {settings.engine!r} does not support in-training evaluation "
            f"(--eval-sentences / --eval-every); it has no eval_synthesize "
            f"implementation. Engines that do: {', '.join(supported) or 'none'}."
        )

    sentences = read_sentences(settings.eval_sentences)
    eval_dir = run_dir / "eval"
    scorer = CheckpointScorer(
        training_engine, dataset_config, sentences,
        speaker_ref_dir=Path(settings.eval_speaker_ref_dir) if settings.eval_speaker_ref_dir else None,
        speaker_id=settings.eval_speaker_id,
        seed=settings.eval_seed,
    )
    selection = SelectionPolicy(metric="utmos_mean", min_spk_sim=settings.min_spk_sim)
    tracker = MetricsTracker(eval_dir)
    callback = EvalScoreboardCallback(
        scorer, tracker, selection, eval_dir,
        every_n_epochs=settings.eval_every,
        patience=settings.early_stop_patience or None,
    )
    _LOGGER.info("In-training evaluation enabled: every %d epoch(s), "
                 "patience=%s, scoreboard=%s", settings.eval_every,
                 settings.early_stop_patience or None, eval_dir)
    return callback


def build_trainer(settings: TrainSettings, training_engine, dataset_config: dict) -> Trainer:
    """The ``Trainer`` with its checkpoint, stop file and evaluation callbacks."""
    checkpoint_callback = periodic_checkpoint_callback(settings.checkpoint_epochs, settings.keep_checkpoints)
    callbacks = [checkpoint_callback]

    # StopFileCallback is ALWAYS added: it watches the run directory for a
    # stop.flag written by an external sidecar scoreboard (the sidecar->trainer
    # bridge). With no flag present it is a no-op.
    from phoonnx_train.evaluation.callbacks import StopFileCallback

    run_dir = Path(settings.default_root_dir) if settings.default_root_dir else Path.cwd()
    run_dir.mkdir(parents=True, exist_ok=True)
    callbacks.append(StopFileCallback(run_dir / "stop.flag"))

    # In-training scoreboard is opt-in: only wired up when both an eval
    # sentences file and a positive --eval-every are given.
    if settings.eval_sentences and settings.eval_every > 0:
        callbacks.append(_eval_callback(settings, training_engine, dataset_config, run_dir))

    return Trainer(
        max_epochs=settings.max_epochs,
        devices=settings.devices,
        accelerator=settings.accelerator,
        default_root_dir=settings.default_root_dir,
        precision=settings.precision,
        callbacks=callbacks,
        **training_engine.trainer_kwargs(),
    )


def compile_model(model, engine: str, compile_mode: str) -> None:
    """Compile the parts of *model* that torch.compile can take; a failure leaves it uncompiled."""
    # torch.compile can raise at call time on unsupported python/torch
    # combinations (e.g. dynamo has no CPython 3.12 backend on torch<2.3).
    # A compile failure must never abort a training run that would have
    # been perfectly fine uncompiled: warn and continue.
    try:
        from phoonnx_train.torch_compat import disable_compile_on_transforms
        if hasattr(model, "model_g") and hasattr(model, "model_d"):
            _LOGGER.info("Compiling model_g/model_d with torch.compile (mode=%s)", compile_mode)
            model.model_g = torch.compile(model.model_g, mode=compile_mode)
            model.model_d = torch.compile(model.model_d, mode=compile_mode)
            # Exclude the VITS spline transforms from graph capture — their
            # data-dependent control flow cannot be traced by dynamo. Only
            # once compile succeeded; export paths never see the wrapper.
            disable_compile_on_transforms()
        elif engine == "rapido":
            # the Rápido loop calls the text, condition and velocity stages and
            # never model.forward, so a compiled wrapper would only rename every
            # checkpoint key to model._orig_mod.* and break the export
            _LOGGER.warning("compile not supported for engine %r — running uncompiled", engine)
        elif isinstance(getattr(model, "model", None), torch.nn.Module):
            _LOGGER.info("Compiling model with torch.compile (mode=%s)", compile_mode)
            model.model = torch.compile(model.model, mode=compile_mode)
        else:
            _LOGGER.warning("compile not supported for engine %r yet — running uncompiled", engine)
    except Exception as err:
        _LOGGER.warning(
            "torch.compile unavailable: %s — continuing uncompiled", err
        )


@click.command(context_settings=dict(ignore_unknown_options=True))
@click.option('--dataset-dir', required=True,
              type=click.Path(exists=True, file_okay=False),
              help='Path to pre-processed dataset directory')
@click.option('--engine', default='vits',
              type=str,
              callback=_validate_engine,
              help='TTS architecture to train (default: vits)')
@click.option('--checkpoint-epochs', default=1, type=int,
              help='Save checkpoint every N epochs (default: 1)')
@click.option('--keep-checkpoints', default=3,
              type=click.IntRange(min=-1),
              callback=_validate_keep_checkpoints,
              help='Keep the newest N periodic checkpoints; '
                   '-1 keeps every checkpoint (default: 3)')
@click.option('--quality', default='medium',
              type=str,
              help='Quality/size of model (default: medium)')
@click.option('--resume-from-checkpoint', default=None,
              help='Load an existing checkpoint and resume training')
@click.option('--weights-only', 'load_weights_only', is_flag=True, default=False,
              help='Take only the weights of the checkpoint to resume from: the optimizer state, '
                   'the epoch and the step count start again')
@click.option('--resume-from-single-speaker-checkpoint', default=None,
              help='Convert a single-speaker checkpoint to multi-speaker')
@click.option('--seed', type=int, default=1234, help='Random seed')
# Common Trainer options
@click.option('--max-epochs', type=int, default=1000)
@click.option('--devices', default='1', type=str)
@click.option('--accelerator', default='auto')
@click.option('--default-root-dir', type=click.Path(file_okay=False), default=None)
@click.option('--precision', default='32', type=str)
@click.option('--batch-size', type=int, default=16)
@click.option('--validation-split', type=float, default=0.1)
@click.option('--num-workers', type=int, default=4)
@click.option('--log-audio-samples/--no-log-audio-samples', default=False,
              help='Log synthesized validation audio samples to the logger '
                   'each epoch (requires a TensorBoard logger)')
@click.option('--discard-encoder', is_flag=True, default=False)
@click.option('--input-layer', type=click.Choice(INPUT_LAYERS), default='ids',
              help='VITS text-encoder input: an embedding per id (default), or a projection '
                   'of the feature table plus a learned vector per id (residual) or per base '
                   'symbol and mark (composition)')
@click.option('--input-features', type=click.Path(exists=True, dir_okay=False), default=None,
              help='features.json table for the residual or composition input layer; it must '
                   'be made from the dataset config\'s phoneme_id_map')
# PhoneVITS (--engine phonevits)
@click.option('--c-ctc', type=float, default=0.1,
              help='PhoneVITS: weight of the IPA head CTC loss (default: 0.1)')
@click.option('--c-cons', type=float, default=0.1,
              help='PhoneVITS: weight of the text/IPA consistency loss (default: 0.1)')
@click.option('--cons-warmup-steps', type=int, default=0,
              help='PhoneVITS: steps of the linear ramp of the consistency weight (default: 0, no ramp)')
@click.option('--cons-every-n', type=int, default=1,
              help='PhoneVITS: compute the consistency loss every N steps (default: 1)')
@click.option('--freeze-backbone', is_flag=True, default=False,
              help='PhoneVITS: train only the text encoder, the duration predictor and the IPA head; '
                   'the decoder, flow, posterior encoder and embeddings stay fixed, with no '
                   'discriminator. Needs a warm start')
@click.option('--duration-start-step', type=int, default=0,
              help='PhoneVITS: the duration loss counts from this step; needs the frozen backbone (default: 0)')
@click.option('--consistency-teacher', type=click.Path(exists=True, dir_okay=False), default=None,
              help='PhoneVITS: a VITS checkpoint whose frozen text encoder gives the target of the '
                   'consistency loss. It reads each row as teacher_ids, in its own tokenization')
@click.option('--init-phone-emb-from-checkpoint', is_flag=True, default=False,
              help='PhoneVITS: start the input layer from the text embedding rows of the VITS '
                   'warm-start checkpoint: fit the feature projection to the rows of the phone '
                   'segments, and keep what the fit misses in the residual rows. Needs a warm start')
@click.option('--checkpoint-config', type=click.Path(exists=True, dir_okay=False), default=None,
              help='PhoneVITS: config.json with the phoneme_id_map of the warm-start VITS checkpoint, '
                   'when it does not record its symbols')
@click.option('--residual-dropout', type=click.FloatRange(0.0, 1.0, max_open=True), default=0.1,
              help='PhoneVITS: probability that the residual row of a phone position is zeroed in training, '
                   'so that the features alone also give a usable input (default: 0.1)')
@click.option('--feature-dropout', type=click.FloatRange(0.0, 1.0, max_open=True), default=0.0,
              help='PhoneVITS: probability that one feature value is zeroed in training (default: 0.0)')
@click.option('--modality-probs', default='0.4,0.3,0.3',
              help='PhoneVITS: probabilities of text, IPA and mixed input (default: 0.4,0.3,0.3)')
@click.option('--mix-word-ratio', default='0.3,0.5',
              help='PhoneVITS: range of the fraction of words a mixed input replaces (default: 0.3,0.5)')
# In-training evaluation / early stopping (all opt-in; default = off)
@click.option('--eval-sentences', type=click.Path(exists=True, dir_okay=False), default=None,
              help='Held-out sentences file (one per line); enables in-training scoring')
@click.option('--eval-every', type=int, default=0,
              help='Score the newest checkpoint every N epochs (0 = off, default)')
@click.option('--early-stop-patience', type=int, default=0,
              help='Stop after this many scored epochs without improvement (0 = off)')
@click.option('--eval-speaker-ref-dir', type=click.Path(exists=True, file_okay=False), default=None,
              help='Reference-speaker wav dir enabling the speaker-similarity gate')
@click.option('--min-spk-sim', type=float, default=None,
              help='Similarity gate floor for best-checkpoint selection')
@click.option('--eval-speaker-id', type=int, default=None,
              help='Speaker id used for in-training evaluation synthesis on '
                   'multi-speaker models (default: None = engine default voice)')
@click.option('--eval-seed', type=int, default=1234,
              help='Base seed for per-utterance evaluation synthesis (default: 1234)')
@click.option('--compile', 'use_compile', is_flag=True, default=False,
              help='Compile the model with torch.compile for faster training (default: False)')
@click.option('--compile-mode', default='default',
              type=click.Choice(['default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs']),
              help='torch.compile mode (default: default)')

def main(**options):
    settings = TrainSettings(**options)
    logging.basicConfig(level=logging.DEBUG)
    torch.manual_seed(settings.seed)

    model, training_engine, dataset_config = build_model(settings)
    fit_ckpt_path = load_checkpoint(settings, training_engine, model)
    trainer = build_trainer(settings, training_engine, dataset_config)
    if settings.use_compile:
        compile_model(model, settings.engine, settings.compile_mode)

    _LOGGER.info("Training started!")
    # torch>=2.6 defaults torch.load(weights_only=True), which rejects our own
    # pickled Lightning checkpoints on ckpt_path resume.
    from phoonnx_train.torch_compat import trusting_torch_load
    with trusting_torch_load():
        trainer.fit(model, ckpt_path=fit_ckpt_path)


if __name__ == '__main__':
    main()
