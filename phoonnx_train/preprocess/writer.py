"""Write dataset.jsonl and config.json."""
import dataclasses
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import click
import torch

from phoonnx.config import lang_id_for
from phoonnx.tokenizer import TTSTokenizer
from phoonnx_train.dataset_loaders import PreprocessorConfig, Utterance
from phoonnx_train.leak_check import HashList, describe
from phoonnx_train.preprocess.dataset import Speakers
from phoonnx_train.preprocess.phonevits_rows import (PhoneVITSRows, check_unreadable, phonevits_fields,
                                                     prepare_phonevits)
from phoonnx_train.preprocess.settings import Settings

_LOGGER = logging.getLogger("preprocess")


# Path fields of a dataset.jsonl row that hold cache files, such as an engine
# step's d-vector. audio_path has its own override.
_CACHE_PATH_FIELDS: Tuple[str, ...] = tuple(
    field.name for field in dataclasses.fields(Utterance)
    if field.type == Optional[Path] and field.name != "audio_path")


class PathEncoder(json.JSONEncoder):
    """JSON encoder for Path objects."""

    def default(self, o: Any) -> Union[str, Any]:
        """
        Converts Path objects to strings for serialization.

        Args:
            o: The object to serialize.

        Returns:
            The serialized string representation or the default JSON serialization.
        """
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


@dataclass
class Counts:
    """Rows in dataset.jsonl. Counted at the write, because the writer drops rows."""
    written: int = 0
    phonemized: int = 0
    from_column: int = 0
    mixable: int = 0
    phoneme_ids: Counter = field(default_factory=Counter)


def _load_engine(settings: Settings) -> Tuple[Any, Dict[str, Any]]:
    """The training engine of --engine, or None, and the arguments of its feature step."""
    training_engine = None
    engine_kwargs = {}
    if settings.engine:
        from phoonnx_train.engines import get_engine

        training_engine = get_engine(settings.engine)
        if settings.speaker_encoder_path:
            engine_kwargs["speaker_encoder_path"] = settings.speaker_encoder_path
        if settings.language_id is not None:
            engine_kwargs["language_id"] = settings.language_id
        if settings.f0_method:
            engine_kwargs["f0_method"] = settings.f0_method
    return training_engine, engine_kwargs


def _encode_utterance(utt: Utterance, speakers: Speakers, phone_rows: Optional[PhoneVITSRows],
                      tokenizer: TTSTokenizer) -> Optional[Dict[str, Any]]:
    """Set the speaker and phoneme ids of *utt*; return its PhoneVITS fields, or None to skip the row."""
    if speakers.is_multispeaker and utt.speaker is not None:
        if utt.speaker not in speakers.ids:
            _LOGGER.error("Speaker '%s' not in speaker_id_map. This indicates an issue with your metadata.csv file.", utt.speaker)
            return None
        utt.speaker_id = speakers.ids[utt.speaker]

    fields: Dict[str, Any] = {}
    if phone_rows is not None:
        fields = phonevits_fields(utt, phone_rows.unit_lists[id(utt)], phone_rows.grapheme_id_map,
                                 phone_rows.segment_ids, phone_rows.teacher_tokenizer, phone_rows.teacher_missing)
        # the generic loader reads the length of phoneme_ids
        utt.phoneme_ids = fields["phone_ids"] if phone_rows.unit_lists[id(utt)] else []
    elif utt.phonemes:
        # Apply the final phoneme ID map to each utterance
        utt.phoneme_ids = tokenizer.tokenize(utt.phonemes)

    if not utt.phoneme_ids:
        _LOGGER.warning("Skipping utterance with invalid phoneme_ids before writing: %s", utt.audio_path)
        return None

    # Monotonic alignment needs at least one spectrogram frame per
    # phoneme id; a shorter spectrogram means the audio does not
    # contain the full text (e.g. a truncated clip)
    # The worker that wrote or read the spectrogram measured it; an
    # utterance without a count is read back from disk.
    if utt.audio_spec_path is not None:
        spec_frames = utt.spec_frames
        if spec_frames is None:
            spec_frames = torch.load(utt.audio_spec_path, map_location="cpu", weights_only=True).size(-1)
        if spec_frames < len(utt.phoneme_ids):
            _LOGGER.warning(
                "Skipping utterance with more phonemes (%d) than spectrogram frames (%d), "
                "audio is too short for its text: %s",
                len(utt.phoneme_ids), spec_frames, utt.audio_path)
            return None
    return fields


def _set_language_id(utt: Utterance, settings: Settings) -> None:
    if settings.lang_column and settings.lang_id_map and utt.extras.get(settings.lang_column):
        utt.language_id = lang_id_for(settings.lang_id_map, str(utt.extras[settings.lang_column]))
    elif settings.language_id is not None:
        utt.language_id = settings.language_id


def _output_row(utt: Utterance, settings: Settings, config: PreprocessorConfig, fields: Dict[str, Any],
                audio_base: Optional[Path]) -> Dict[str, Any]:
    """The dataset.jsonl row of *utt*."""
    # The cache path override replaces the parent of --cache-dir, or
    # --output-dir by default, and keeps the rest.
    cache_base = config.cache_dir.parent if settings.cache_dir else config.output_dir
    # path overrides, so a dataset preprocessed on one machine trains on another.
    # They run after the engine step, which must read the local audio.
    if audio_base is not None and str(utt.audio_path) != ".":
        utt.audio_path = Path(settings.jsonl_audio_path) / utt.audio_path.absolute().relative_to(audio_base)
    row = utt.asdict()
    if fields:
        row.update(fields)
    if settings.jsonl_audio_spec_path:
        for key in _CACHE_PATH_FIELDS:
            if row[key] and Path(row[key]).is_relative_to(cache_base):
                row[key] = str(Path(settings.jsonl_audio_spec_path) / Path(row[key]).relative_to(cache_base))
    return row


def write_dataset(settings: Settings, config: PreprocessorConfig, config_data: Dict[str, Any],
                  utterances: List[Utterance], speakers: Speakers, resume_rows: List[Dict[str, Any]],
                  audio_base: Optional[Path], dataset_tmp: Path) -> Tuple[Counts, Optional[PhoneVITSRows]]:
    """Write the resumed rows and then *utterances* to *dataset_tmp*, with their phoneme ids."""
    # Writes go to a temp file and are atomically renamed into place so an
    # interrupted run never leaves a half-written manifest. With --resume the
    # already-processed rows are re-emitted first, then the new rows appended.
    # Counted here rather than off the result queue: three paths below drop a
    # collected utterance before it reaches the manifest, so queue-side counts
    # describe more rows than the file holds.
    _LOGGER.info("Writing dataset.jsonl...")
    counts = Counts()

    tokenizer = TTSTokenizer.from_phoonnx_config(config_data)
    phone_rows = prepare_phonevits(settings, config_data, utterances) if settings.phonevits else None

    with open(dataset_tmp, "w", encoding="utf-8") as dataset_file:
        for row in resume_rows:
            json.dump(row, dataset_file, ensure_ascii=False, cls=PathEncoder)
            print("", file=dataset_file)
            counts.written += 1
            counts.phoneme_ids.update(row.get("phoneme_ids") or [])

        training_engine, engine_kwargs = _load_engine(settings)

        for utt in utterances:
            fields = _encode_utterance(utt, speakers, phone_rows, tokenizer)
            if fields is None:
                continue

            _set_language_id(utt, settings)

            if training_engine is not None and utt.audio_path:
                extra = training_engine.extra_preprocess(
                    Path(utt.audio_path), config.cache_dir,
                    settings.sample_rate, **engine_kwargs)
                for key, value in extra.items():
                    setattr(utt, key, value)

            row = _output_row(utt, settings, config, fields, audio_base)
            if fields:
                counts.mixable += row["word_spans"] is not None

            json.dump(
                row,
                dataset_file,
                ensure_ascii=False,
                cls=PathEncoder,
            )
            print("", file=dataset_file)
            counts.written += 1
            counts.phoneme_ids.update(row["phoneme_ids"])
            if utt.phonemes_precomputed:
                counts.from_column += 1
            else:
                counts.phonemized += 1
    return counts, phone_rows


def publish_dataset(settings: Settings, config: PreprocessorConfig, config_data: Dict[str, Any], counts: Counts,
                    phone_rows: Optional[PhoneVITSRows], dataset_tmp: Path, test_hashes: Optional[HashList],
                    leaks_dropped: int) -> None:
    """Rename *dataset_tmp* to dataset.jsonl, or remove it when the manifest must not be trained."""
    if phone_rows is not None and phone_rows.teacher_missing:
        try:
            check_unreadable(phone_rows.teacher_missing, "the teacher has no symbol for", settings.allow_teacher_gaps,
                             "--allow-teacher-gaps")
        except click.ClickException:
            dataset_tmp.unlink()
            raise

    if not counts.written:
        dataset_tmp.unlink()
        raise click.ClickException("No utterance was written: every row failed phonemization "
                                   "or the audio checks. The log names each one.")
    if test_hashes:
        # The written manifest is what trains: check it, not only its sources.
        report = test_hashes.check_jsonl(dataset_tmp, settings.fail_on_contained)
        click.echo(f"Leak check on dataset.jsonl: {report.summary()}")
        if report.leaks:
            click.echo(describe(report))
            dataset_tmp.unlink()
            raise click.ClickException(f"dataset.jsonl holds {len(report.leaking_rows)} rows with a test row; "
                                       "it was not written.")
        config_data["leak_check"] = {
            "hash_lists": test_hashes.provenance(),
            "fail_on_contained": settings.fail_on_contained,
            "rows_dropped": leaks_dropped,
            "rows_checked": report.texts,
            "leaks": 0,
            "contained": dict(sorted(report.contained.items())),
        }
    dataset_tmp.rename(config.output_dir / "dataset.jsonl")


def write_config(config_data: Dict[str, Any], output_dir: Path) -> None:
    """Write config.json through a temp file."""
    config_tmp = output_dir / "config.json.tmp"
    with open(config_tmp, "w", encoding="utf-8") as config_file:
        json.dump(config_data, config_file, ensure_ascii=False, indent=2)
    config_tmp.rename(output_dir / "config.json")


def log_summary(utterance_count: int, counts: Counts, phone_rows: Optional[PhoneVITSRows]) -> None:
    """Report the rows of the run."""
    _LOGGER.info("Preprocessing complete. Wrote %d valid utterances to dataset.jsonl.", counts.written)
    if phone_rows is not None:
        click.echo(f"PhoneVITS: {utterance_count} utterances in, {counts.written} out, "
                   f"{counts.mixable} mixable, {counts.written - counts.mixable} not mixable "
                   "(the word counts of the text and the phonemes differ), "
                   f"{sum(phone_rows.unreadable.values())} unreadable phone items dropped, "
                   f"{sum(phone_rows.teacher_missing.values())} teacher symbols missing")
