"""The phoneme map of a corpus and the dataset config that records it."""
import logging
from typing import Any, Dict, List, Set, Tuple

from phoonnx.tokenizer import DEFAULT_BLANK_WORD_TOKEN, DEFAULT_BOS_TOKEN, DEFAULT_EOS_TOKEN, DEFAULT_PAD_TOKEN, \
    TTSTokenizer
from phoonnx_train.dataset_loaders import Utterance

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
