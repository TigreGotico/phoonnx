"""The text frontend of the rows, and which engine phonemized them."""
import dataclasses
import functools
import logging
from importlib.metadata import PackageNotFoundError, packages_distributions, version
from typing import Any, Callable, Dict, List, Optional, Tuple

import click
from scriptconv.diacritics import diacritize
from scriptconv.frontend import Stages, TextFrontend

from phoonnx.config import Alphabet, PhonemeType, _voice_phonemizer, lang_id_for, voice_frontend
from phoonnx_train.dataset_loaders import PreprocessorConfig, Utterance
from phoonnx_train.preprocess.writer import Counts

_LOGGER = logging.getLogger("preprocess")


def phonemizer_registry(phonemizer: Any) -> Tuple[str, str]:
    """Name the distribution the phonemizer class came from, and its version.

    This is the registry that resolved the phonemizer, not the grapheme-to-
    phoneme backend. For a phoneme type that shells out — espeak runs the system
    ``espeak-ng`` binary — the backend and its version are not captured here and
    nothing in the config identifies them.

    Returns the distribution name and version, or the top-level module and an
    empty version when the class comes from no installed distribution. Where
    several distributions provide the same top-level module the lowest name
    wins, so the field does not vary between machines with the same install.
    """
    module = type(phonemizer).__module__.split(".")[0]
    dist = sorted(packages_distributions().get(module, [module]))[0]
    try:
        return dist, version(dist)
    except PackageNotFoundError:
        return dist, ""


def phonemizer_identity(phonemizer: Any, lang: str) -> Dict[str, Optional[str]]:
    """Name the engine that phonemized the rows, as scriptconv reports it.

    The keys are ``backend``, ``distribution``, ``version`` (for espeak-ng, the
    version of the binary), ``lang`` (the resolved lect) and ``revision`` (a
    hash of the spec, code and data that make the phonemes, or None) and ``frontend`` (None, because the
    backend is called directly). Unlike :func:`phonemizer_registry`,
    this names the grapheme-to-phoneme engine itself.
    """
    return dataclasses.asdict(phonemizer.identity(lang))


def build_row_frontend(phoneme_type: PhonemeType, alphabet: Alphabet, model: Optional[str],
                       keep_punctuation: bool, add_diacritics: bool, default_language: str,
                       language: Optional[str] = None, text_only: bool = False) -> TextFrontend:
    """:func:`build_frontend` for the language of a row, or for the default language. Module level, so a partial of it pickles.

    With *text_only*, the backend is the grapheme one, which serves every language: the frontend
    runs its text stages (normalization, casing, diacritics) and the row has its own phonemes.
    """
    if text_only:
        phone_type, phone_alphabet, model = PhonemeType.GRAPHEMES, Alphabet.UNICODE, None
    else:
        phone_type, phone_alphabet = phoneme_type, alphabet
    return build_frontend(phone_type, phone_alphabet, model, keep_punctuation, language or default_language,
                          add_diacritics)


def build_frontend(phoneme_type: PhonemeType, alphabet: Alphabet, model: Optional[str],
                   keep_punctuation: bool, language: str, add_diacritics: bool) -> TextFrontend:
    """Build the text frontend a worker uses, the one a voice builds at inference.

    It is strict, so a row whose diacritizer or normaliser fails is dropped
    rather than trained on text without that stage. Module level, so a partial
    of it pickles.
    """
    phonemizer = _voice_phonemizer(phoneme_type, alphabet, model, keep_punctuation=keep_punctuation)
    return voice_frontend(phonemizer, language, Stages(diacritize=add_diacritics), strict=True)


def prepare_text(config: PreprocessorConfig, utterances: List[Utterance], keep_punctuation: bool,
                 lang_column: Optional[str], lang_id_map: Dict[str, int],
                 ) -> Tuple[Callable[..., TextFrontend], Any]:
    """The frontend factory of the workers and the phonemizer of the parent, after the checks
    that must fail before a worker starts."""
    make_frontend = functools.partial(build_row_frontend, config.phoneme_type, config.alphabet,
                                      config.phonemizer_model, keep_punctuation, config.add_diacritics,
                                      config.language)
    if lang_column and lang_id_map:
        codes = {str(u.extras[lang_column]) for u in utterances if u.extras.get(lang_column)}
        unknown = sorted(c for c in codes if lang_id_for(lang_id_map, c) is None)
        if unknown:
            raise click.UsageError(f"--lang-id-map has no id for the languages {unknown} of the "
                                   f"column {lang_column!r}")
    # The parent keeps its own phonemizer for the alphabet and the provenance record.
    phonemizer = _voice_phonemizer(config.phoneme_type,
                                   config.alphabet,
                                   config.phonemizer_model,
                                   keep_punctuation=keep_punctuation)

    if config.phonevits and all(utt.phonemes_precomputed for utt in utterances):
        make_frontend(None, True)
    elif config.phonevits or any(not utt.phonemes_precomputed for utt in utterances):
        # A worker that cannot build its frontend (an unsupported language, a
        # missing backend) dies before it reads a task, and the run would wait
        # for its results forever.
        make_frontend()

    if config.add_diacritics and any(not utt.phonemes_precomputed for utt in utterances):
        # In a worker this failure is per utterance, so a missing backend would
        # drop every row and still exit 0.
        diacritize("a", config.language)

    return make_frontend, phonemizer


def record_phonemizer(config_data: Dict[str, Any], phonemizer: Any, language: str, counts: Counts,
                      prior_config: Dict[str, Any], resume_rows: List[Dict[str, Any]]) -> None:
    """Record in *config_data* which engine phonemized the rows of dataset.jsonl."""
    # Written after the manifest so the counts describe the file that exists
    # beside them, and so an interrupted run leaves no config claiming rows
    # that were never written.
    #
    # A resumed run re-emits rows it never processed, so its own counts cover
    # only part of the manifest. Fold the previous config's counts in and the
    # pair keeps describing the whole file across any number of resumes. Two
    # cases cannot be folded and then all five fields are omitted rather than
    # left describing a subset: a previous config predating these keys, and one
    # written by a different registry version or phonemizer engine, whose rows
    # this run did not produce and must not be named over.
    registry, registry_version = phonemizer_registry(phonemizer)
    # Only a run that phonemized rows asks the engine. A column-only resume adds
    # no rows of an engine's making, so it keeps the earlier rows' engine, or
    # records none when the earlier config did not name one.
    identity: Optional[Dict[str, Optional[str]]] = (
        phonemizer_identity(phonemizer, language) if counts.phonemized
        else prior_config.get("phonemizer_identity"))
    phonemized_total: Optional[int] = counts.phonemized
    from_column_total: Optional[int] = counts.from_column
    if resume_rows:
        prior_phonemized = prior_config.get("phonemes_phonemized")
        # A previous run that phonemized nothing named no registry, so there are
        # no rows of its making to mis-attribute and its counts fold whatever
        # version wrote them.
        same_producer = (
            prior_phonemized == 0
            or (prior_config.get("phonemizer_registry") == registry
                and prior_config.get("phonemizer_registry_version") == registry_version
                and (not counts.phonemized
                     or prior_config.get("phonemizer_identity") == identity))
        )
        if (prior_phonemized is not None
                and "phonemes_from_column" in prior_config
                and same_producer):
            phonemized_total += prior_phonemized
            from_column_total += prior_config["phonemes_from_column"]
        else:
            phonemized_total = from_column_total = None

    if phonemized_total is not None:
        # Nothing was phonemized here, so no producer is claimed: the phonemes
        # came out of a dataset column and this run cannot vouch for them.
        if not phonemized_total:
            registry, registry_version, identity = "", "", {}
        config_data["phonemizer_registry"] = registry
        config_data["phonemizer_registry_version"] = registry_version
        if identity is not None:
            config_data["phonemizer_identity"] = identity
        config_data["phonemes_phonemized"] = phonemized_total
        config_data["phonemes_from_column"] = from_column_total
