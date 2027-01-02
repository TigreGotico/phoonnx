"""The preprocess run: one call for each stage, in order."""
import logging

import click

from phoonnx_train.preprocess.checks import check_options
from phoonnx_train.preprocess.dataset import assign_speakers, check_leaks, load_sources
from phoonnx_train.preprocess.filtering import filter_utterances
from phoonnx_train.preprocess.identity import prepare_text, record_phonemizer
from phoonnx_train.preprocess.phoneme_counts import fine_tune_record, record_counts
from phoonnx_train.preprocess.phoneme_map import build_phoneme_map, dataset_config
from phoonnx_train.preprocess.resume import (check_resumed_map, read_prior_config, resume_manifest,
                                              resumed_options)
from phoonnx_train.preprocess.settings import Settings
from phoonnx_train.preprocess.workers import process_utterances
from phoonnx_train.preprocess.writer import log_summary, publish_dataset, write_config, write_dataset

_LOGGER = logging.getLogger("preprocess")


def run(settings: Settings) -> None:
    """Write config.json, dataset.jsonl and the audio cache that *settings* asks for."""
    checked = check_options(settings)
    settings, config, sources = checked.settings, checked.config, checked.sources
    num_langs, test_hashes = checked.num_langs, checked.test_hashes

    # Create directories
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.cache_dir.mkdir(parents=True, exist_ok=True)

    utterances, audio_dirs, audio_base = load_sources(settings, config, sources)

    utterances, leaks_dropped = check_leaks(settings, utterances, test_hashes)

    resume_rows, utterances, audio_base = resume_manifest(settings, config, utterances, audio_dirs,
                                                          audio_base, test_hashes)
    if not utterances:
        return

    if settings.quality_filters:
        utterances = filter_utterances(settings, config, utterances)
        if not utterances:
            # A row the filter dropped never reaches dataset.jsonl, so a resume
            # meets it again as new; the manifest it resumes stays as it is.
            if resume_rows:
                _LOGGER.info("Resume: the filters dropped every new row, nothing new to write.")
                return
            raise click.ClickException("No utterances left after quality filtering.")

    num_utterances: int = len(utterances)
    _LOGGER.info("Found %d utterances.", num_utterances)

    speakers = assign_speakers(utterances)

    # --- Single Pass: Process audio/phonemes and collect results ---
    _LOGGER.info("Starting single pass processing with %d workers...", config.max_workers)

    keep_punctuation = resumed_options(config, resume_rows, settings.keep_punctuation)

    make_frontend, phonemizer = prepare_text(config, utterances, keep_punctuation, settings.lang_column,
                                             settings.lang_id_map)
    prior_config = read_prior_config(config, resume_rows)
    check_resumed_map(settings, config, phonemizer.alphabet.value, prior_config, resume_rows)
    processed = process_utterances(config, utterances, make_frontend)

    final_phoneme_id_map, num_symbols = build_phoneme_map(settings, phonemizer, processed, prior_config,
                                                          resume_rows)

    config_data = dataset_config(settings, config, num_langs, keep_punctuation, phonemizer, speakers,
                                 final_phoneme_id_map, num_symbols)
    # PhoneVITS has no phoneme_id_map, as all its phones share one id: it gets no counts
    if not settings.phonevits:
        config_data.update(fine_tune_record(settings.prev_config, prior_config, final_phoneme_id_map))

    dataset_tmp = config.output_dir / "dataset.jsonl.tmp"
    counts, phone_rows = write_dataset(settings, config, config_data, processed.utterances, speakers,
                                       resume_rows, audio_base, dataset_tmp)
    publish_dataset(settings, config, config_data, counts, phone_rows, dataset_tmp, test_hashes, leaks_dropped)

    record_phonemizer(config_data, phonemizer, config.language, counts, prior_config, resume_rows)
    if not settings.phonevits:
        record_counts(config_data, counts.phoneme_ids, prior_config)

    write_config(config_data, config.output_dir)

    log_summary(len(utterances), counts, phone_rows)
