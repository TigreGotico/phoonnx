"""The text of a voice as the ids of its dataset, with the word of each id.

Ported from x-vits by Flavio De Melo (MIT, https://github.com/femelo/x-vits, commit ae1afdf).
"""
import json
from pathlib import Path
from typing import List, Tuple

from scriptconv.frontend import Stages

from phoonnx.config import get_text_casing
from phoonnx.engines.xvits import align_words, token_words

from ..evaluation.scorer import build_encoder


class VoiceText:
    """The text front end of the dataset ``config.json`` that preprocessing wrote."""

    def __init__(self, config_path: Path):
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.frontend, self.tokenizer, lang, _, _ = build_encoder(config)
        # ids must equal the rows of the dataset, and preprocessing replaces no symbol
        self.tokenizer.closest = None
        # preprocessing applies the casing of the config, after normalisation
        casing = config.get("text_casing", "ignore")
        self.stages = Stages(lang=lang, casing=None if casing == "ignore" else get_text_casing(casing))
        vocabulary = self.tokenizer.vocabulary
        self.id_to_symbol = vocabulary.idx2char
        self.bos_id, self.eos_id = vocabulary.bos_id, vocabulary.eos_id
        self.pad_id = vocabulary.pad_id

    def phonemes(self, text: str) -> List[str]:
        return self.frontend.phonemize_flat(text, self.stages)

    def ids(self, text: str) -> List[int]:
        return self.tokenizer.tokenize(self.phonemes(text))

    def read(self, text: str) -> Tuple[List[int], List[int]]:
        """The ids of *text* and the word of each; -1 for BOS, EOS and spaces.

        The phonemizer can merge words, so the symbols of the whole text are
        aligned with the phonemes of each word read alone.
        """
        symbols = self.phonemes(text)
        ids = self.tokenizer.tokenize(symbols)
        words = align_words(symbols, [self.phonemes(word) for word in text.split()])
        raw_ids, raw_words = [], []
        for symbol, word in zip(symbols, words):
            encoded = self.tokenizer.encode([symbol])
            raw_ids += encoded
            raw_words += [word] * len(encoded)
        if raw_ids != self.tokenizer.encode(symbols):
            raise ValueError("this voice's tokenizer reads symbols in groups, so its tokens "
                             "cannot be matched to words")
        return ids, token_words(ids, raw_ids, raw_words, self.bos_id, self.eos_id)
