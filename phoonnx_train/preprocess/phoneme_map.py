"""The phoneme map of a corpus and the dataset config that records it."""
import json
import logging
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from phoonnx.config import Alphabet
from phoonnx.tokenizer import DEFAULT_BLANK_WORD_TOKEN, DEFAULT_BOS_TOKEN, DEFAULT_EOS_TOKEN, DEFAULT_PAD_TOKEN, \
    TTSTokenizer, phoneme_map_seed, untrained_map_symbols
from phoonnx.version import VERSION_STR
from phoonnx_train.dataset_loaders import PreprocessorConfig, Utterance
from phoonnx_train.preprocess.dataset import Speakers
from phoonnx_train.preprocess.settings import Settings
from phoonnx_train.preprocess.workers import Processed

_LOGGER = logging.getLogger("preprocess")


# Base phoneme map
DEFAULT_SPECIAL_PHONEME_ID_MAP: Dict[str, int] = {
    DEFAULT_PAD_TOKEN: 0,
    DEFAULT_BOS_TOKEN: 1,
    DEFAULT_EOS_TOKEN: 2,
    DEFAULT_BLANK_WORD_TOKEN: 3,
}
MAX_PHONEMES = 256


def id_list(value: Union[int, List[int]]) -> List[int]:
    """The ids of one map value: a symbol gives one id, several, or none."""
    return value if isinstance(value, list) else [value]


def previous_map(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The phoneme map of a --prev-config: a one-id list, as Piper writes, is that
    id, and a symbol with no id or several keeps its list."""
    return {k: v[0] if isinstance(v, list) and len(v) == 1 else v
            for k, v in cfg["phoneme_id_map"].items()}


def tokenizer_reading(cfg: Dict[str, Any], utterances: List[Utterance]) -> Tuple[Set[str], Set[str], Set[str]]:
    """How the tokenizer of *cfg* reads *utterances*: the symbols it cannot read
    in phonemized rows and in dataset-column rows, and the map keys it uses."""
    phonemized, from_column = TTSTokenizer.from_phoonnx_config(cfg), TTSTokenizer.from_phoonnx_config(cfg)
    used: Set[int] = set()
    for utt in utterances:
        tokenizer = from_column if utt.phonemes_precomputed else phonemized
        used.update(tokenizer.encode(utt.phonemes))
    keys = {k for k, v in cfg["phoneme_id_map"].items()
            if any(i in used for i in id_list(v))}
    return set(phonemized.not_found_characters), set(from_column.not_found_characters), keys


def _check_precomputed_symbols(precomputed_symbols: Set[str], final_phoneme_id_map: Dict[str, int],
                               column: Optional[str]) -> None:
    # Precomputed (column) phonemes must already be representable in the final
    # map; a mismatched inventory fails loudly instead of expanding the vocab.
    if precomputed_symbols:
        missing = sorted(precomputed_symbols - set(final_phoneme_id_map))
        if missing:
            raise ValueError(
                f"precomputed phonemes from column {column!r} contain "
                f"{len(missing)} symbol(s) absent from the final phoneme map: "
                f"{' '.join(missing)}"
            )


def build_phoneme_map(settings: Settings, phonemizer: Any, processed: Processed, prior_config: Dict[str, Any],
                      resume_rows: List[Dict[str, Any]]) -> Tuple[Dict[str, int], int]:
    """The phoneme map of the voice and its symbol count.

    *prior_config* is the config.json of the run that wrote *resume_rows*, or empty.
    """
    resumed_map: Dict[str, int] = prior_config.get("phoneme_id_map", {})
    processed_utterances = processed.utterances
    all_phonemes, precomputed_symbols = processed.phonemes, processed.precomputed_symbols
    _LOGGER.info("Building a phoneme map from collected dataset phonemes...")
    corpus_phonemes: Set[str] = set(all_phonemes) | precomputed_symbols

    if settings.prev_config:
        with open(settings.prev_config) as f:
            cfg = json.load(f)
        prev_phoneme_id_map = previous_map(cfg)

        prev_num_symbols = cfg.get("num_symbols", MAX_PHONEMES)
        _LOGGER.info(f"Loaded phoneme map from previous config: '{settings.prev_config}'")
        # The previous voice's tokenizer reads the corpus as the fine-tuned voice
        # will, whether its map holds code points or whole segments.
        all_phonemes, precomputed_symbols, corpus_phonemes = tokenizer_reading(cfg, processed_utterances)
        all_phonemes.update(prev_phoneme_id_map.keys())
        final_phoneme_id_map = prev_phoneme_id_map
        _LOGGER.info("previous phoneme map contains %d phonemes.", len(final_phoneme_id_map))
    else:
        final_phoneme_id_map: Dict[str, int] = dict(resumed_map or DEFAULT_SPECIAL_PHONEME_ID_MAP)
        if settings.phonevits:
            # the VITS phoneme map is not used by PhoneVITS; it must cover the column
            all_phonemes = all_phonemes | precomputed_symbols
        all_phonemes = phoneme_map_seed(all_phonemes,
                                        ipa=phonemizer.alphabet == Alphabet.IPA,
                                        # a resumed map already holds the seed of its first run
                                        include_defaults=not (settings.corpus_only_map or resumed_map))

    # Filter out tokens that are already in the map
    existing_keys: Set[str] = set(final_phoneme_id_map.keys())
    new_phonemes: List[str] = sorted([p for p in all_phonemes
                                      if p not in existing_keys]
                                     )

    _LOGGER.info("Collected %d new phonemes.", len(new_phonemes))

    finetune_error = settings.prev_config and len(new_phonemes)
    if finetune_error:
        if not settings.drop_extra_phonemes:
            raise ValueError("training data contains different phonemes than previous phoneme map! Can not finetune model")
        else:
            _LOGGER.error("training data contains different phonemes than previous phoneme map! "
                          "Discarding new phonemes to still allow model finetuning")

    current_id: int = max(i for v in final_phoneme_id_map.values() for i in id_list(v)) + 1
    for pho in new_phonemes:
        if finetune_error:
            _LOGGER.info(f"Discarded phoneme: {pho}")
        else:
            final_phoneme_id_map[pho] = current_id
            current_id += 1
            _LOGGER.debug(f"New phoneme: {pho}")

    kept_ids = {i for row in resume_rows for i in row.get("phoneme_ids") or []}
    corpus_phonemes |= {symbol for symbol, v in final_phoneme_id_map.items() if kept_ids.intersection(id_list(v))}

    unused = [] if settings.phonevits else untrained_map_symbols(final_phoneme_id_map, corpus_phonemes)
    if unused:
        _LOGGER.warning(
            "%d phoneme map symbols never occur in the corpus and their embeddings will "
            "not be trained; feeding them at inference produces undefined audio: %s",
            len(unused), " ".join(unused))

    if new_phonemes:
        _LOGGER.info("Final phoneme map contains %d phonemes.", len(final_phoneme_id_map))

    _check_precomputed_symbols(precomputed_symbols, final_phoneme_id_map, settings.phonemes_column)
    num_symbols = prev_num_symbols if settings.prev_config else current_id
    # never below the count of the kept rows
    return final_phoneme_id_map, max(num_symbols, prior_config.get("num_symbols", 0))


def dataset_config(settings: Settings, config: PreprocessorConfig, num_langs: int, keep_punctuation: bool,
                   phonemizer: Any, speakers: Speakers, final_phoneme_id_map: Dict[str, int],
                   num_symbols: int) -> Dict[str, Any]:
    """The config.json of the dataset, without the fields of the written rows."""
    speaker_counts, is_multispeaker, speaker_ids = speakers
    _LOGGER.info("Writing dataset config...")
    audio_quality = config.audio_quality or config.output_dir.name
    dataset_name = config.dataset_name or config.output_dir.parent.name

    # Phonemes taken from a dataset column were not produced here, so nothing
    # about this environment reconstructs them. Naming a registry over them
    # would be worse than naming nothing: a reader would believe the column is
    # reproducible from a version that never touched it.
    config_data: Dict[str, Any] = {
        "dataset": dataset_name,
        "audio": {
            "sample_rate": config.sample_rate,
            "quality": audio_quality,
        },
        "lang_code": config.language,
        "inference": {"noise_scale": 0.667,
                      "length_scale": 1,
                      "noise_w": 0.8,
                      "add_diacritics": config.add_diacritics},
        "alphabet": phonemizer.alphabet.value,
        "phoneme_type": config.phoneme_type.value,
        "phonemizer_model": config.phonemizer_model,
        "keep_punctuation": keep_punctuation,
        "text_casing": config.text_casing,
        "phoneme_id_map": final_phoneme_id_map,
        "num_symbols": num_symbols,
        "num_speakers": len(speaker_counts) if is_multispeaker else 1,
        "speaker_id_map": speaker_ids,
        "phoonnx_version": VERSION_STR,
    }
    if settings.segment_map:
        # the tokenizer finds a segment by its longest key first
        config_data["fold_compounds"] = True
    if settings.lang_id_map:
        config_data["num_langs"] = num_langs
        config_data["lang_id_map"] = settings.lang_id_map

    return config_data
