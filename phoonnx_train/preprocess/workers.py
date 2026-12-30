"""The worker processes: the phonemes and the cached audio of each utterance."""
import itertools
import logging
import multiprocessing
import queue
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Set, Tuple, Union

from tqdm import tqdm
from scriptconv.frontend import Chunk, Stages, TextFrontend

from phoonnx.config import get_text_casing
from phoonnx_train.dataset_loaders import PreprocessorConfig, Utterance, ensure_audio_path
from phoonnx_train.norm_audio import cache_norm_audio, make_silence_detector
from phoonnx_train.segments import segment_phonemes

_LOGGER = logging.getLogger("preprocess")


# Spawned workers: a forked child has the parent's thread pools but not their threads,
# and its first parallel torch call waits for them without end.
_WORKERS = multiprocessing.get_context("spawn")
Process, Queue, JoinableQueue = _WORKERS.Process, _WORKERS.Queue, _WORKERS.JoinableQueue


def row_language(utt: Utterance, config: PreprocessorConfig) -> Optional[str]:
    """The language code of the ``--lang-column`` of *utt*, or None when the row has none or has the default language."""
    code = utt.extras.get(config.lang_column) if config.lang_column else None
    return code if code and code != config.language else None


def phonemize_worker(
        config: PreprocessorConfig,
        task_queue: JoinableQueue,
        result_queue: Queue,
        make_frontend: Callable[..., TextFrontend],
) -> None:
    """
    Worker process for phonemization and audio processing.

    Args:
        config: The configuration object containing runtime parameters.
        task_queue: Queue for receiving batches of Utterance objects.
        result_queue: Queue for sending processed results (Utterance, set of phonemes).
        make_frontend: Builds this worker's text frontend; called with the language
            code of a row that has another language than ``config.language``
            (``--lang-column``), and with no argument for the rest. The worker
            keeps one frontend for each language, and builds its
            own because a loaded phonemizer may hold native handles that do not
            pickle, and a spawned process pickles every argument.
    """
    # A spawned process has no log setup of its parent.
    logging.basicConfig(level=logging.DEBUG if config.debug else logging.INFO)
    logging.getLogger("numba").setLevel(logging.WARNING)
    try:
        # Built on the first row that needs it: a run of precomputed phonemes
        # never reads text, so a backend that rejects the language must not stop it.
        frontends: Dict[Tuple[Optional[str], bool], TextFrontend] = {}

        def frontend_for(language: Optional[str], text_only: bool = False) -> TextFrontend:
            key = (language, text_only)
            if key not in frontends:
                frontends[key] = make_frontend(language, True) if text_only else (
                    make_frontend(language) if language else make_frontend())
            return frontends[key]

        casing: Callable[[str], str] = get_text_casing(config.text_casing)
        silence_detector = make_silence_detector()

        while True:
            # Get a batch of utterances to process
            utterance_batch: Union[List[Utterance], None] = task_queue.get()
            if utterance_batch is None:
                # Signal to exit
                task_queue.task_done()
                break

            for utt in utterance_batch:
                try:
                    language = row_language(utt, config)
                    if utt.phonemes_precomputed:
                        # Phonemes come verbatim from a dataset column: use them
                        # as-is, never normalized or case-mangled.
                        if not utt.phonemes:
                            raise RuntimeError("empty precomputed phonemes")
                    else:
                        # Normalize, case, diacritize and phonemize as synthesis does
                        utt.phonemes = frontend_for(language).phonemize_flat(
                            utt.text, Stages(diacritize=config.add_diacritics, casing=casing))
                        if not utt.phonemes:
                            raise RuntimeError(f"Phonemes not found for '{utt.text}'")
                    if config.phonevits:
                        # NFC: a combining mark must not take a grapheme id of its own
                        utt.prepared_text = unicodedata.normalize("NFC", frontend_for(
                            language, utt.phonemes_precomputed).prepare(
                            utt.text, Stages(diacritize=config.add_diacritics, casing=casing,
                                             chunk=Chunk.SENTENCE)))

                    # Process audio if not skipping
                    if not config.skip_audio:
                        audio_path = ensure_audio_path(utt, config.cache_dir)
                        utt.audio_norm_path, utt.audio_spec_path, utt.spec_frames = cache_norm_audio(
                            audio_path,
                            config.cache_dir,
                            silence_detector,
                            config.sample_rate,
                        )

                    # Put the processed utterance and its phonemes into the result queue
                    # The result is a tuple of (Utterance, set of unique phonemes in that utterance)
                    symbols = utt.phonemes
                    if config.segment_map and all(len(p) == 1 for p in utt.phonemes):
                        # the tokenizer reads a longer item whole, so only single code points are cut
                        symbols = segment_phonemes("".join(utt.phonemes))
                    result_queue.put((utt, set(symbols)))
                except Exception:
                    _LOGGER.exception("Failed to process utterance: %s", utt.audio_path)
                    result_queue.put((None, set()))

            task_queue.task_done()

    except Exception:
        _LOGGER.exception("Worker process failed")
        # A non-zero exit code is how the parent learns the worker is gone.
        raise SystemExit(1)


def next_result(result_queue: Queue, task_queue: JoinableQueue,
                processes: List[Process]) -> Tuple[Optional[Utterance], Set[str]]:
    """Wait for the next worker result; stop every worker when one has failed.

    A worker that dies sends no result for the batch it held, and its stop
    signal stays in the task queue, so waiting longer would never end. The
    batches nobody will read stay in the pipe, so the queues' feeder threads
    are not joined at exit.
    """
    while True:
        try:
            return result_queue.get(timeout=1.0)
        except queue.Empty:
            failed = [proc for proc in processes if proc.exitcode not in (None, 0)]
            if failed:
                for proc in processes:
                    proc.terminate()
                task_queue.cancel_join_thread()
                result_queue.cancel_join_thread()
                raise RuntimeError(f"{len(failed)} preprocessing worker(s) stopped, the first with "
                                   f"exit code {failed[0].exitcode}; see the worker log above")


def batched(iterable: Iterable[Any], n: int) -> Iterable[List[Any]]:
    """
    Batch data from an iterable into lists of length n. The last batch may be shorter.

    Args:
        iterable: The input iterable to be batched.
        n: The desired size of each batch.

    Yields:
        List[Any]: A list representing a batch of items.
    """
    if n < 1:
        raise ValueError("n must be at least one")
    it = iter(iterable)
    batch = list(itertools.islice(it, n))
    while batch:
        yield batch
        batch = list(itertools.islice(it, n))


class Processed(NamedTuple):
    """What the workers return for a corpus."""
    utterances: List[Utterance]
    # symbols of the rows that this run phonemized, and of the rows from a dataset column
    phonemes: Set[str]
    precomputed_symbols: Set[str]


def process_utterances(config: PreprocessorConfig, utterances: List[Utterance],
                       make_frontend: Callable[..., TextFrontend]) -> Processed:
    """Phonemize *utterances* and cache their audio in worker processes."""
    num_utterances = len(utterances)
    batch_size: int = max(1, int(num_utterances / (config.max_workers * 2)))

    task_queue: "JoinableQueue[Optional[List[Utterance]]]" = JoinableQueue()
    # The result queue will hold tuples of (Utterance, set(phonemes))
    result_queue: "Queue[Tuple[Optional[Utterance], Set[str]]]" = Queue()

    # Start workers
    processes: List[Process] = [
        Process(
            target=phonemize_worker,
            args=(config, task_queue, result_queue, make_frontend)
        )
        for _ in range(config.max_workers)
    ]

    for proc in processes:
        proc.start()

    # Populate the task queue with batches
    task_count: int = 0
    for utt_batch in batched(utterances, batch_size):
        task_queue.put(utt_batch)
        task_count += len(utt_batch)

    # Signal workers to stop
    for _ in range(config.max_workers):
        task_queue.put(None)

    # Collect results from the queue with a progress bar. Phonemes read from a
    # dataset column (precomputed) never expand the phoneme map: they are kept
    # aside and validated against the final map so a mismatched inventory fails
    # loudly instead of silently growing the vocab.
    processed_utterances: List[Utterance] = []
    all_phonemes: Set[str] = set()
    precomputed_symbols: Set[str] = set()
    num_from_column: int = 0
    num_phonemized: int = 0
    for _ in tqdm(range(task_count), desc="Processing utterances"):
        result: Tuple[Optional[Utterance], Set[str]] = next_result(result_queue, task_queue, processes)
        utt, unique_phonemes = result
        if utt is not None:
            processed_utterances.append(utt)
            if utt.phonemes_precomputed:
                precomputed_symbols.update(unique_phonemes)
                num_from_column += 1
            else:
                all_phonemes.update(unique_phonemes)
                num_phonemized += 1

    # Wait for workers to finish
    task_queue.join()
    for proc in processes:
        proc.join()

    if config.phonemes_column:
        _LOGGER.info("Phoneme source split: %d rows from column %r, %d phonemized.",
                     num_from_column, config.phonemes_column, num_phonemized)

    return Processed(processed_utterances, all_phonemes, precomputed_symbols)
