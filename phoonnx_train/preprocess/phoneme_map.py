"""The phoneme map of a corpus and the dataset config that records it."""
import json
import logging
from typing import Any, Dict, List, Optional, Set, Tuple

from phoonnx.config import Alphabet
from phoonnx.tokenizer import DEFAULT_BLANK_WORD_TOKEN, DEFAULT_BOS_TOKEN, DEFAULT_EOS_TOKEN, DEFAULT_PAD_TOKEN, \
    TTSTokenizer, phoneme_map_seed, untrained_map_symbols
from phoonnx_train.dataset_loaders import Utterance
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


def tokenizer_reading(cfg: Dict[str, Any], utterances: List[Utterance]) -> Tuple[Set[str], Set[str], Set[str]]:
    """How the tokenizer of *cfg* reads *utterances*: the symbols it cannot read
    in phonemized rows and in dataset-column rows, and the map keys it uses."""
    phonemized, from_column = TTSTokenizer.from_phoonnx_config(cfg), TTSTokenizer.from_phoonnx_config(cfg)
    used: Set[int] = set()
    for utt in utterances:
        tokenizer = from_column if utt.phonemes_precomputed else phonemized
        used.update(tokenizer.encode(utt.phonemes))
    keys = {k for k, v in cfg["phoneme_id_map"].items()
            if any(i in used for i in (v if isinstance(v, list) else [v]))}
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


def build_phoneme_map(settings: Settings, phonemizer: Any, processed: Processed) -> Tuple[Dict[str, int], int]:
    """The phoneme map of the voice, and the symbol count of the previous config."""
    processed_utterances = processed.utterances
    all_phonemes, precomputed_symbols = processed.phonemes, processed.precomputed_symbols
    _LOGGER.info("Building a phoneme map from collected dataset phonemes...")
    corpus_phonemes: Set[str] = set(all_phonemes) | precomputed_symbols

    if settings.prev_config:
        with open(settings.prev_config) as f:
            cfg = json.load(f)
        # flatten list, same models (eg. piper) use a list of ids
        prev_phoneme_id_map = {k: v if not isinstance(v, list) else v[0]
                               for k, v in cfg["phoneme_id_map"].items()}

        prev_num_symbols = cfg.get("num_symbols", MAX_PHONEMES)
        _LOGGER.info(f"Loaded phoneme map from previous config: '{settings.prev_config}'")
        # The previous voice's tokenizer reads the corpus as the fine-tuned voice
        # will, whether its map holds code points or whole segments.
        all_phonemes, precomputed_symbols, corpus_phonemes = tokenizer_reading(cfg, processed_utterances)
        all_phonemes.update(prev_phoneme_id_map.keys())
        final_phoneme_id_map = prev_phoneme_id_map
        _LOGGER.info("previous phoneme map contains %d phonemes.", len(final_phoneme_id_map))
    else:
        prev_num_symbols = MAX_PHONEMES
        final_phoneme_id_map: Dict[str, int] = DEFAULT_SPECIAL_PHONEME_ID_MAP.copy()
        if settings.phonevits:
            # the VITS phoneme map is not used by PhoneVITS; it must cover the column
            all_phonemes = all_phonemes | precomputed_symbols
        all_phonemes = phoneme_map_seed(all_phonemes,
                                        ipa=phonemizer.alphabet == Alphabet.IPA,
                                        include_defaults=not settings.corpus_only_map)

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

    current_id: int = len(final_phoneme_id_map)
    for pho in new_phonemes:
        if finetune_error:
            _LOGGER.info(f"Discarded phoneme: {pho}")
        else:
            final_phoneme_id_map[pho] = current_id
            current_id += 1
            _LOGGER.debug(f"New phoneme: {pho}")

    unused = [] if settings.phonevits else untrained_map_symbols(final_phoneme_id_map, corpus_phonemes)
    if unused:
        _LOGGER.warning(
            "%d phoneme map symbols never occur in the corpus and their embeddings will "
            "not be trained; feeding them at inference produces undefined audio: %s",
            len(unused), " ".join(unused))

    if new_phonemes:
        _LOGGER.info("Final phoneme map contains %d phonemes.", len(final_phoneme_id_map))

    _check_precomputed_symbols(precomputed_symbols, final_phoneme_id_map, settings.phonemes_column)
    return final_phoneme_id_map, prev_num_symbols
