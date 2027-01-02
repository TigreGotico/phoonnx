"""Load the utterances of every source."""
import logging
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Set, Tuple

import click

from phoonnx_train.dataset_loaders import PreprocessorConfig, Utterance, load_source
from phoonnx_train.leak_check import HashList, describe
from phoonnx_train.preprocess.settings import Settings

_LOGGER = logging.getLogger("preprocess")


def load_sources(settings: Settings, config: PreprocessorConfig,
                 sources: List[str]) -> Tuple[List[Utterance], List[str], Optional[Path]]:
    """The utterances of *sources*, their audio folders and the base that --jsonl-audio-path replaces."""
    # Load all utterances, merging multiple sources. When more than one source
    # is given, speaker labels are namespaced by source ("<tag>:<speaker>") so
    # identical speaker ids across datasets do not collide.
    _LOGGER.info("Loading utterances from %d source(s)...", len(sources))
    utterances: List[Utterance] = []
    audio_dirs: List[str] = []
    for src_index, source in enumerate(sources):
        source_tag = Path(source).stem or Path(source).name or source
        source_dir = Path(source).absolute() if Path(source).is_dir() else None
        source_speakers: Set[str] = set()
        for utt in load_source(source, config):
            if len(sources) > 1 and utt.speaker is not None:
                source_speakers.add(utt.speaker)
                utt.speaker = f"{source_tag}:{utt.speaker}"
            utterances.append(utt)
            if not settings.jsonl_audio_path:
                continue
            if str(utt.audio_path) != ".":
                audio_dir = utt.audio_path.absolute().parent
                # inside a dataset directory, the audio folder is its top folder, such as wav/
                if source_dir is not None and source_dir in audio_dir.parents:
                    audio_dir = source_dir / audio_dir.relative_to(source_dir).parts[0]
                audio_dirs.append(str(audio_dir))
            elif utt.audio_bytes is not None and not config.skip_audio:
                # ensure_audio_path decodes these rows into <cache_dir>/audio
                audio_dirs.append(str((config.cache_dir / "audio").absolute()))
        if len(sources) > 1 and source_speakers:
            _LOGGER.info("Source %r speakers namespaced as %s", source,
                         ", ".join(f"{source_tag}:{s}" for s in sorted(source_speakers)))

    # A path override replaces the base folder of each audio path and keeps the
    # rest. The audio base is the parent of the folder that holds every audio
    # file. It comes from every loaded row, before --resume or a filter drops
    # any, so each run over the same sources writes the same base.
    audio_base: Optional[Path] = Path(os.path.commonpath(audio_dirs)).parent if audio_dirs else None

    if not utterances:
        raise click.ClickException("No valid utterances found in dataset.")

    return utterances, audio_dirs, audio_base


def check_leaks(settings: Settings, utterances: List[Utterance],
                test_hashes: Optional[HashList]) -> Tuple[List[Utterance], int]:
    """The utterances that hold no test row, and the number that --drop-leaks dropped."""
    # Test-set leak check, before the expensive steps.
    leaks_dropped = 0
    if test_hashes:
        report = test_hashes.check(((u.row_id or str(u.audio_path), u.text) for u in utterances),
                                   settings.fail_on_contained)
        click.echo(f"Leak check on the loaded rows: {report.summary()}")
        if report.leaks:
            click.echo(describe(report))
            if not settings.drop_leaks:
                raise click.ClickException(
                    f"{len(report.leaking_rows)} rows hold a test row. Remove them from the source, "
                    "or pass --drop-leaks to drop them in this run.")
            bad = report.leaking_rows
            utterances = [u for i, u in enumerate(utterances) if i not in bad]
            leaks_dropped = len(bad)
            click.echo(f"--drop-leaks: dropped {leaks_dropped} rows, {len(utterances)} rows left")
            if not utterances:
                raise click.ClickException("No utterances left after the leak check.")

    return utterances, leaks_dropped


class Speakers(NamedTuple):
    """The speakers of a corpus; *ids* is empty for a single speaker."""
    counts: Counter
    is_multispeaker: bool
    ids: Dict[str, int]


def assign_speakers(utterances: List[Utterance]) -> Speakers:
    """Count the speakers of *utterances* and give each an id."""
    speaker_counts: Counter[str] = Counter(u.speaker for u in utterances if u.speaker)
    is_multispeaker: bool = len(speaker_counts) > 1
    speaker_ids: Dict[str, int] = {}
    if is_multispeaker:
        _LOGGER.info("%s speakers detected", len(speaker_counts))
        # Assign speaker ids by most number of utterances first
        for speaker_id, (speaker, _) in enumerate(speaker_counts.most_common()):
            speaker_ids[speaker] = speaker_id
    else:
        _LOGGER.info("Single speaker dataset")

    return Speakers(speaker_counts, is_multispeaker, speaker_ids)
