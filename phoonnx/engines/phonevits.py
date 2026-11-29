"""PhoneVITS inference adapter: a VITS graph that reads grapheme ids, phone ids, or a mix.

The export bakes both kinds of id into one embedding, so the graph has the VITS
inputs and the feed of :class:`VitsAdapter`. Only the tokenizer differs.

``text`` mode (the default) reads the normalised text with no phonemizer. Each
character takes its ``grapheme_id_map`` id, whitespace takes the word blank id,
and the sequence starts with BOS and ends with EOS, with no blanks between
characters, as ``preprocess --phonevits`` writes ``text_ids``. A ``[[...]]``
block takes the phone ids of its symbols, framed as a VITS phone word.

``ipa`` mode runs the phonemizer on all the text and frames the phones as VITS does.
"""
import logging
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterator, List, Mapping, Sequence

from scriptconv.frontend import TextFrontend

from phoonnx.config import SynthesisConfig
from phoonnx.encoders import SymbolEncoder, TextEncoder, Utterance
from phoonnx.engines.base import INLINE_BLOCK
from phoonnx.engines.vits import VitsAdapter
from phoonnx.tokenizer import DEFAULT_BLANK_WORD_TOKEN

LOG = logging.getLogger(__name__)

INPUT_MODES = ("text", "ipa")


@dataclass(frozen=True)
class PhoneVitsTokenizer:
    """Text with ``[[...]]`` blocks to PhoneVITS ids."""

    grapheme_id_map: Mapping[str, int]
    tokenizer: Any

    def phone_word(self, symbols: str) -> List[int]:
        """The ids of *symbols* from the first symbol id to the last, so the blanks between them stay.

        This is the phone span of one word in ``preprocess --phonevits``.
        """
        ids, streams = self.tokenizer.tokenize_with_streams(list(symbols), {"own": [1] * len(symbols)})
        own = [k for k, flag in enumerate(streams["own"]) if flag]
        return ids[own[0]:own[-1] + 1] if own else []

    def __call__(self, text: str) -> List[int]:
        vocabulary = self.tokenizer.vocabulary
        blank_word = vocabulary.char2idx[DEFAULT_BLANK_WORD_TOKEN]
        unknown = self.tokenizer.unknown_id
        ids = [vocabulary.bos_id]
        for index, part in enumerate(INLINE_BLOCK.split(text)):
            if index % 2:
                ids.extend(self.phone_word(part))
                continue
            for char in unicodedata.normalize("NFC", part):
                if char.isspace():
                    ids.append(blank_word)
                elif char in self.grapheme_id_map:
                    ids.append(self.grapheme_id_map[char])
                elif unknown is not None:
                    ids.append(unknown)
                else:
                    LOG.warning("Out-of-vocabulary grapheme %r not found in grapheme_id_map, dropping it", char)
        ids.append(vocabulary.eos_id)
        return ids


@dataclass(frozen=True)
class PhoneVitsEncoder:
    """Picks the encoder of each call from ``SynthesisConfig.extra["input_mode"]``."""

    text: TextEncoder
    ipa: SymbolEncoder
    default_mode: str

    def mode(self, config: SynthesisConfig) -> str:
        mode = config.extra.get("input_mode", self.default_mode)
        if mode not in INPUT_MODES:
            raise ValueError(f"PhoneVITS input_mode {mode!r} is not one of {list(INPUT_MODES)}")
        return mode

    def encode(self, text: str, config: SynthesisConfig) -> Iterator[Utterance]:
        encoder = self.text if self.mode(config) == "text" else self.ipa
        return encoder.encode(text, config)

    def encode_symbols(self, symbols: Sequence[str], config: SynthesisConfig) -> Utterance:
        return self.ipa.encode_symbols(symbols, config)


class PhoneVitsAdapter(VitsAdapter):
    """VITS feed and outputs; text, IPA or mixed ids from the voice's two id maps."""

    def make_encoder(self, voice_config: Any, frontend: TextFrontend, tokenizer: Any) -> PhoneVitsEncoder:
        tokenize = PhoneVitsTokenizer(voice_config.grapheme_id_map, tokenizer)
        return PhoneVitsEncoder(
            text=TextEncoder(frontend, lambda text, config: [tokenize(text)], whole_text=True),
            ipa=SymbolEncoder(frontend, tokenizer),
            default_mode=voice_config.engine_params.get("input_mode", "text"),
        )

    @staticmethod
    def detect(config=None, session=None) -> bool:
        return bool(config) and config.get("engine") == "phonevits"
