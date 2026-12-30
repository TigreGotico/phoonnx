"""The checks of the options, before the run writes anything."""
import dataclasses
import importlib.util
import logging
from typing import List, NamedTuple, Optional, Tuple

import click

from phoonnx.config import lang_id_for
from phoonnx_train.dataset_loaders import PreprocessorConfig
from phoonnx_train.leak_check import HashList
from phoonnx_train.preprocess.settings import Settings

_LOGGER = logging.getLogger("preprocess")


class Checked(NamedTuple):
    """The options after the checks."""
    # language_id and corpus_only_map hold what the other options imply
    settings: Settings
    config: PreprocessorConfig
    sources: List[str]
    num_langs: int
    test_hashes: Optional[HashList]


def _require_sidecar_libraries(settings: Settings) -> None:
    if settings.metrics_out or settings.metrics_in:
        # Checked first: the sidecar is written after the filter metrics are computed.
        try:
            import pandas  # noqa: F401
            import pyarrow  # noqa: F401
        except ImportError as e:
            raise click.UsageError(f"--metrics-out and --metrics-in need pandas and pyarrow "
                                   f"({e.name} is missing); install phoonnx[train-data]") from None


def _setup_logging(debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(level=level)
    logging.getLogger().setLevel(level)
    logging.getLogger("numba").setLevel(logging.WARNING)


def _language_ids(settings: Settings) -> Tuple[int, Optional[int]]:
    """The number of languages of --lang-id-map, and the language id of the rows."""
    num_langs = max(settings.lang_id_map.values(), default=-1) + 1
    if settings.num_langs_flag is not None:
        if not settings.lang_id_map:
            raise click.UsageError("--num-langs needs --lang-id-map")
        if settings.num_langs_flag < num_langs:
            raise click.UsageError(f"--num-langs {settings.num_langs_flag} is below the highest id of --lang-id-map "
                                   f"plus one, {num_langs}")
        num_langs = settings.num_langs_flag
    language_id = settings.language_id
    if settings.lang_id_map:
        if language_id is None:
            language_id = lang_id_for(settings.lang_id_map, settings.language)
            if language_id is None:
                raise click.UsageError(f"--lang-id-map has no id for --language {settings.language}: "
                                       "add the language to the map, or give --language-id")
        elif not 0 <= language_id < num_langs:
            raise click.UsageError(f"--language-id {language_id} is not an id of --lang-id-map: "
                                   f"its ids are 0 to {num_langs - 1}")
    return num_langs, language_id


def check_options(settings: Settings) -> Checked:
    """Refuse options that cannot work together; return them as the run uses them."""
    _require_sidecar_libraries(settings)

    # Split any comma-separated sources into a flat list.
    sources: List[str] = [s.strip() for spec in settings.input_sources for s in spec.split(",") if s.strip()]

    config = settings.preprocessor_config(sources)
    _setup_logging(config.debug)

    num_langs, language_id = _language_ids(settings)

    # Validation
    if config.single_speaker and (config.speaker_id is not None):
        _LOGGER.fatal("--single-speaker and --speaker-id cannot both be provided")
        raise click.Abort()

    if settings.segment_map and importlib.util.find_spec("phonematcher") is None:
        raise click.UsageError("--segment-map needs phonematcher: install phoonnx[train-features]")
    if settings.segment_map and settings.prev_config:
        raise click.UsageError(
            "--segment-map cannot be combined with --prev-config: the previous "
            "config's phoneme map is kept, and its own tokenizer reads the corpus.")
    # the default seed table holds single code points, not segments
    corpus_only_map = settings.corpus_only_map or settings.segment_map
    if settings.teacher_config and not settings.phonevits:
        raise click.UsageError("--teacher-config needs --phonevits")
    if (settings.drop_leaks or settings.fail_on_contained) and not settings.leak_hashes:
        raise click.UsageError("--drop-leaks and --fail-on-contained need --leak-hashes")
    try:
        test_hashes = HashList(settings.leak_hashes) if settings.leak_hashes else None
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--leak-hashes")
    if settings.phonevits and settings.resume:
        raise click.UsageError("--phonevits cannot be combined with --resume: "
                               "the grapheme id range and the word spans cover the whole corpus.")
    if settings.resume and corpus_only_map:
        raise click.UsageError(
            "--resume cannot be combined with --corpus-only-map: resuming "
            "reprocesses only new rows, so it cannot reconstruct a corpus-only "
            "phoneme map from the already-written rows (symbols occurring only "
            "in those rows would be lost). Rerun without --resume, or without "
            "--corpus-only-map."
        )

    settings = dataclasses.replace(settings, language_id=language_id, corpus_only_map=corpus_only_map)
    return Checked(settings, config, sources, num_langs, test_hashes)
