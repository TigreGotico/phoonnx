"""PhoneVITS inference adapter: a VITS graph that reads graphemes, phone features, or a mix.

A position of the input is a special symbol, a grapheme or a phone. A phone has no
id of its own: its position holds the phone id, the phonematcher feature vector of
its segment, and the index of the segment in the training inventory. The encoder
cuts text and phones into these units with :mod:`phoonnx.phone_units`, as
``preprocess --phonevits`` does, and the feed adds ``features`` and
``segment_index`` to the VITS inputs.

``text`` mode (the default) reads the normalised text with no phonemizer. A
``[[...]]`` block holds IPA and gives phones. ``ipa`` mode runs the phonemizer on
all the text.
"""
import logging
import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np
from scriptconv.frontend import Chunk, TextFrontend

from phoonnx.config import Alphabet, SynthesisConfig, spoken_lang_id
from phoonnx.encoders import Utterance, stages_of
from phoonnx.engines.base import INLINE_BLOCK, AdapterSynthesisRequest
from phoonnx.engines.vits import VitsAdapter
from phoonnx.errors import VoiceLoadError
from phoonnx.phone_units import (BOS, EOS, PHONE, PUNCTUATION, SPECIAL_IDS, WORD, Unit, feature_names, phone_units,
                                 segment_units, segment_vector)

LOG = logging.getLogger(__name__)

INPUT_MODES = ("text", "ipa")
#: The request param with the segment at each id, None where the id is not a phone.
SEGMENTS = "phone_segments"
#: The config fields that synthesis reads.
REQUIRED = ("special_ids", "grapheme_id_map", "feature_names", "ctc_segments")
#: A "." inside an IPA word. The next syllable can start with a parenthesis, a hyphen or a step mark.
SYLLABLE_DOT = re.compile(r"(?<=[^\s,.!?:;])\.(?=[()\-ꜛꜜ]*\w)")


@dataclass(frozen=True)
class PhoneVitsEncoder:
    """Text or phones to PhoneVITS units, in the mode of ``SynthesisConfig.extra["input_mode"]``."""

    frontend: TextFrontend
    tokenizer: Any
    grapheme_id_map: Mapping[str, int]
    default_mode: str

    def encode(self, text: str, config: SynthesisConfig) -> Iterator[Utterance]:
        mode = config.extra.get("input_mode", self.default_mode)
        if mode not in INPUT_MODES:
            raise ValueError(f"PhoneVITS input_mode {mode!r} is not one of {list(INPUT_MODES)}; "
                             "text mode reads a mix, with the IPA in [[...]] blocks")
        stages = stages_of(config)
        if mode == "text":
            prepared = self.frontend.prepare(text, stages).strip()
            if units := self.text_units(prepared):
                yield self.utterance(units, prepared)
            return
        # in IPA "." is a syllable boundary, but the frontend gives a block symbol by symbol,
        # and a "." symbol is a full stop
        text = INLINE_BLOCK.sub(lambda block: block[0].replace(".", ""), text)
        join = stages.chunk in (None, Chunk.SENTENCE)
        for segment in self.frontend.segments(text, stages, join_sentences=join):
            if units := phone_units(segment.phonemes, joined=True):
                yield self.utterance(units, segment.text, segment.phonemes)

    def encode_symbols(self, symbols: Sequence[str], config: SynthesisConfig) -> Iterator[Utterance]:
        ipa = "".join(symbols)
        # the conversion of ARPA removes the spaces, so there a "." between two phones ends a word
        if config.input_alphabet != Alphabet.ARPA:
            ipa = SYLLABLE_DOT.sub("", ipa)
        yield self.utterance(phone_units(ipa, joined=True), None, symbols)

    def text_units(self, text: str) -> List[Unit]:
        """One unit per character of *text*, and the phones of each ``[[...]]`` block."""
        units: List[Unit] = []
        for index, part in enumerate(INLINE_BLOCK.split(text)):
            if index % 2:
                units.extend(segment_units(part))
                continue
            for char in unicodedata.normalize("NFC", part):
                if char.isspace():
                    units.append((WORD, None))
                elif char in self.grapheme_id_map:
                    units.append((self.grapheme_id_map[char], None))
                elif char in PUNCTUATION:
                    units.append((PUNCTUATION[char], None))
                elif char not in self.tokenizer.not_found_characters:
                    self.tokenizer.not_found_characters.add(char)
                    LOG.warning("Out-of-vocabulary grapheme %r not found in grapheme_id_map, dropping it", char)
        return units

    @staticmethod
    def utterance(units: List[Unit], text: Any, symbols: Any = None) -> Utterance:
        """The utterance of *units* between BOS and EOS; with no units it has no ids."""
        if not units:
            return Utterance(text=text, symbols=None, ids=())
        ids, segments = zip((BOS, None), *units, (EOS, None))
        return Utterance(text=text, symbols=None if symbols is None else tuple(symbols), ids=ids,
                         params={SEGMENTS: segments})


class PhoneVitsAdapter(VitsAdapter):
    """The VITS feed and outputs, with the features and the inventory index of each phone."""

    def __init__(self) -> None:
        self.feature_names: List[str] = []
        self.segment_ids: Dict[str, int] = {}
        self.language_id: Optional[int] = None

    def configure(self, voice_config: Any) -> None:
        """Read the feature names and the inventory, and refuse a voice this phoonnx or phonematcher cannot feed."""
        fields = voice_config.phonevits
        if missing := [key for key in REQUIRED if key not in fields]:
            raise VoiceLoadError(f"the PhoneVITS config has no {', '.join(missing)}: export the voice again")
        if fields["special_ids"] != SPECIAL_IDS:
            raise VoiceLoadError(f"special_ids is {fields['special_ids']}; phoonnx reads {SPECIAL_IDS}")
        self.feature_names = fields["feature_names"]
        self.segment_ids = {segment: index for index, segment in enumerate(fields["ctc_segments"])}
        self.language_id = spoken_lang_id(voice_config.lang_id_map, voice_config.lang_code)
        try:
            known = feature_names()
        except ImportError as e:
            LOG.warning("This voice reads text only: %s", e)
            return
        if missing := [name for name in self.feature_names if name not in known]:
            raise VoiceLoadError(f"the installed phonematcher has no feature {missing}: the voice needs "
                                 f"phonematcher {fields.get('phonematcher_version')}")

    def make_encoder(self, voice_config: Any, frontend: TextFrontend, tokenizer: Any) -> PhoneVitsEncoder:
        return PhoneVitsEncoder(frontend, tokenizer, voice_config.phonevits["grapheme_id_map"],
                                voice_config.engine_params.get("input_mode", "text"))

    def build_feed_dict(self, request: AdapterSynthesisRequest, session: Any) -> Dict[str, np.ndarray]:
        ids = request.phoneme_ids[0]
        segments = request.params.get(SEGMENTS, [None] * len(ids))
        if [segment is not None for segment in segments] != (ids == PHONE).tolist():
            raise ValueError(f"each phone id ({PHONE}) of a PhoneVITS utterance needs its segment in "
                             f"params[{SEGMENTS!r}], and no other id has one")
        features = np.zeros((1, len(ids), len(self.feature_names)), dtype=np.float32)
        segment_index = np.full((1, len(ids)), -1, dtype=np.int64)
        for position, segment in enumerate(segments):
            if segment is not None:
                features[0, position] = segment_vector(segment, self.feature_names)
                segment_index[0, position] = self.segment_ids.get(segment, -1)
        if request.language_id is None:
            # training gives phones the language id of their row, so phones have no id 0 of their own
            request = replace(request, language_id=self.language_id)
        return {**super().build_feed_dict(request, session), "features": features, "segment_index": segment_index}

    @staticmethod
    def detect(config=None, session=None) -> bool:
        return bool(config) and config.get("engine") == "phonevits"
