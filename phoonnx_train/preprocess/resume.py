"""--resume: the rows an existing dataset.jsonl holds, and what a run that adds to it must keep."""
import json
import logging
import os
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import click

from phoonnx.config import lang_key
from phoonnx_train.dataset_loaders import PreprocessorConfig, Utterance
from phoonnx_train.leak_check import HashList, describe
from phoonnx_train.preprocess.phoneme_map import id_list, previous_map
from phoonnx_train.preprocess.settings import Settings

_LOGGER = logging.getLogger("preprocess")


def _row_key(row: Dict[str, Any]) -> str:
    """Resume identity for an existing dataset.jsonl row: row_id or audio path."""
    return str(row.get("row_id") or row.get("audio_path") or "")


def _utt_key(utt: Utterance) -> str:
    """Resume identity for a freshly loaded utterance: row_id or audio path."""
    return str(utt.row_id or utt.audio_path or "")


def _written_audio_base(rows: List[Dict[str, Any]], jsonl_audio_path: Path, cache_dir: Path) -> Optional[Path]:
    """The local audio base that *rows* were written with under *jsonl_audio_path*, or None.

    A row of an audio file keeps its local path in ``row_id``. A row of embedded
    audio was decoded to ``<cache_dir>/audio`` under the same file name.
    """
    for row in rows:
        written = Path(row.get("audio_path") or "")
        if written == jsonl_audio_path or not written.is_relative_to(jsonl_audio_path):
            continue
        tail = written.relative_to(jsonl_audio_path).parts
        for local in (Path(row.get("row_id") or ""), cache_dir / "audio" / tail[-1]):
            local = local.absolute()
            if local.parts[-len(tail):] == tail:
                return Path(*local.parts[:-len(tail)])
    return None


def _has_rewritten_audio_path(row: Dict[str, Any]) -> bool:
    """Whether *row* was written with --jsonl-audio-path.

    A row of an audio file keeps its local path in ``row_id``. A row of embedded
    audio does not, so it never counts: its decoded file name is the hash of its
    ``row_id`` under either base.
    """
    row_id = row.get("row_id")
    audio_path = Path(row.get("audio_path") or "")
    return (bool(row_id) and audio_path != Path("") and audio_path != Path(row_id)
            and audio_path.name != f"{sha256(row_id.encode('utf-8')).hexdigest()}.wav")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read existing dataset.jsonl rows, tolerating a truncated final line."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                _LOGGER.warning("Ignoring truncated/malformed row while resuming: %.60s", line)
    return rows


def resume_manifest(settings: Settings, config: PreprocessorConfig, utterances: List[Utterance],
                    audio_dirs: List[str], audio_base: Optional[Path], test_hashes: Optional[HashList],
                    ) -> Tuple[List[Dict[str, Any]], List[Utterance], Optional[Path]]:
    """The rows to keep, the utterances they do not cover, and the audio base of both.

    No utterance is left when the manifest covers them all.
    """
    # Resume: skip rows already written to an existing dataset.jsonl.
    dataset_path = config.output_dir / "dataset.jsonl"
    resume_rows: List[Dict[str, Any]] = []
    if settings.resume and dataset_path.exists():
        resume_rows = _read_jsonl(dataset_path)
        if test_hashes:
            report = test_hashes.check(((str(r.get("row_id") or r.get("audio_path")), r["text"])
                                        for r in resume_rows), settings.fail_on_contained)
            if report.leaks:
                click.echo(describe(report))
                raise click.ClickException(
                    f"The {dataset_path} to resume holds {len(report.leaking_rows)} rows with a test row. "
                    "Run again without --resume.")
        done_keys = {_row_key(r) for r in resume_rows}
        kept = [u for u in utterances if _utt_key(u) not in done_keys]
        _LOGGER.info("Resume: %d rows already done, %d new rows to process.",
                     len(resume_rows), len(kept))
        utterances = kept
        if not utterances:
            _LOGGER.info("Resume: nothing new to process.")
            return resume_rows, [], audio_base
        if audio_base is not None:
            # the new rows have to share the base the existing rows were written with
            first_base = _written_audio_base(resume_rows, Path(settings.jsonl_audio_path), config.cache_dir)
            if first_base is None or not Path(os.path.commonpath(audio_dirs)).is_relative_to(first_base):
                raise click.UsageError(
                    f"--resume would write a second audio base into {dataset_path}: its rows use "
                    f"{first_base or 'a base that cannot be read back'}, and the new rows need {audio_base}. "
                    "Write the new rows to another output folder.")
            audio_base = first_base
        elif not settings.jsonl_audio_path and any(_has_rewritten_audio_path(r) for r in resume_rows):
            raise click.UsageError(
                f"--resume would mix two audio bases in {dataset_path}: its rows were written with "
                "--jsonl-audio-path. Pass the --jsonl-audio-path of the first run again.")

    return resume_rows, utterances, audio_base


def resumed_options(config: PreprocessorConfig, resume_rows: List[Dict[str, Any]], keep_punctuation: bool) -> bool:
    """The keep_punctuation of the run; a resume also sets ``config.text_casing``."""
    # A resumed manifest must not mix rows phonemized with and without
    # punctuation, or in two casings. A config written before keep_punctuation
    # existed was without it; one written before text_casing existed does not
    # say, so the command line stands.
    existing_config_path = config.output_dir / "config.json"
    if resume_rows and existing_config_path.is_file():
        existing = json.loads(existing_config_path.read_text(encoding="utf-8"))
        resumed_punctuation = bool(existing.get("keep_punctuation", False))
        if resumed_punctuation != keep_punctuation:
            _LOGGER.warning("Resume: keeping keep_punctuation=%s from the existing config.json",
                            resumed_punctuation)
        keep_punctuation = resumed_punctuation
        resumed_casing = existing.get("text_casing", config.text_casing)
        if resumed_casing != config.text_casing:
            _LOGGER.warning("Resume: keeping text_casing=%s from the existing config.json",
                            resumed_casing)
        config.text_casing = resumed_casing

    return keep_punctuation


def read_prior_config(config: PreprocessorConfig, resume_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The config.json of the run that wrote *resume_rows*."""
    # The previous config, read before it is overwritten: a resume needs both
    # its counts and the registry version that produced them.
    prior_config: Dict[str, Any] = {}
    prior_config_path = config.output_dir / "config.json"
    if resume_rows and prior_config_path.is_file():
        prior_config = json.loads(prior_config_path.read_text(encoding="utf-8"))

    return prior_config


def check_resumed_map(settings: Settings, config: PreprocessorConfig, alphabet: str,
                      prior_config: Dict[str, Any], resume_rows: List[Dict[str, Any]]) -> None:
    """Stop a resume that cannot keep the phoneme ids of *resume_rows*.

    *alphabet* is the one of the phonemizer, as config.json records it.
    """
    if not resume_rows:
        return
    config_path = config.output_dir / "config.json"
    stop = f"--resume cannot keep the phoneme ids of the rows in {config.output_dir / 'dataset.jsonl'}: "
    if not config_path.is_file():
        raise click.UsageError(f"{stop}{config_path} is missing. Run again without --resume.")
    phoneme_map = prior_config.get("phoneme_id_map")
    if not phoneme_map:
        raise click.UsageError(f"{stop}there is no phoneme_id_map in {config_path}. Run again without --resume.")
    for option, first, this in (
            ("--language", prior_config.get("lang_code", ""), config.language),
            ("--phoneme-type", prior_config.get("phoneme_type", ""), config.phoneme_type.value),
            ("--alphabet", prior_config.get("alphabet", ""), alphabet)):
        same = lang_key(first) == lang_key(this) if option == "--language" else first == this
        if not same:
            raise click.UsageError(
                f"{stop}{config_path} has {option} {first!r}, and this run has {this!r}. "
                f"Give the {option} of the first run, or run again without --resume.")
    for symbol, value in phoneme_map.items():
        # only a --prev-config gives a symbol no id or several
        listed = settings.prev_config and isinstance(value, list) and len(value) != 1
        if not isinstance(value, int) and not listed:
            raise click.UsageError(f"{stop}the phoneme_id_map of {config_path} gives {symbol!r} the value "
                                   f"{value!r}, not one id. Run again without --resume.")
    ids = {i for value in phoneme_map.values() for i in id_list(value)}
    if any(i not in ids for row in resume_rows for i in row.get("phoneme_ids") or []):
        raise click.UsageError(f"{stop}they hold ids that the phoneme_id_map of {config_path} does not have. "
                               "Run again without --resume.")
    if settings.prev_config:
        previous = previous_map(json.loads(Path(settings.prev_config).read_text(encoding="utf-8")))
        if any(previous.get(symbol) != i for symbol, i in phoneme_map.items()):
            raise click.UsageError(
                f"{stop}--prev-config {settings.prev_config} does not give the ids of {config_path}. "
                "Give the --prev-config of the first run, or run again without --resume.")
