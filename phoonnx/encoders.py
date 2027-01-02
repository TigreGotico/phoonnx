"""The step between the text frontend and the engine: text or symbols to the ids a model reads.

An :class:`Encoder` does not run a neural network. A graph named ``encoder.onnx`` is part of the
model and stays in the adapter. Two encoders cover the engines of the package:

* :class:`SymbolEncoder` reads the symbol chunks of the frontend and gives them to the voice's
  vocabulary tokenizer.
* :class:`TextEncoder` gives the staged text of each chunk to the engine's own tokenizer, such as a
  BPE with a language prefix.

``adapter.make_encoder`` builds the encoder of a voice.
"""
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterator, List, Mapping, Optional, Protocol, Sequence, Tuple

from scriptconv.frontend import Chunk, Stages, TextFrontend

from phoonnx.config import SynthesisConfig

#: The request fields that hold one value per phoneme id, as a phonemizer's side streams fill them.
SIDE_STREAMS = ("language_ids", "stress")


@dataclass(frozen=True)
class Utterance:
    """The model input for one engine call, from :meth:`TTSVoice.prepare`."""

    text: Optional[str]
    """The text of this engine call's chunk, from ``Segment.text``. ``""`` when
    the previous utterance's text covers this chunk, and None when it is
    unknown."""

    symbols: Optional[Tuple[str, ...]]
    """The phonemes or characters that the tokenizer read. None for an engine
    that reads text, whose tokenizer turns the text into ids itself."""

    ids: Tuple[int, ...]
    """The token ids that the engine reads."""

    streams: Mapping[str, Sequence[int]] = field(default_factory=dict)
    """Values a phonemizer gives beside its symbols, one per id, keyed by the
    ``AdapterSynthesisRequest`` field they fill, such as ``language_ids``."""

    params: Mapping[str, Any] = field(default_factory=dict)
    """Values the adapter's ``read_text`` learned about this utterance. They join the
    request params of the engine call."""

    language_id: Optional[int] = None
    """The language id that :meth:`TTSVoice.prepare` chose for the text. A call that names a
    language overrides it. None for a caller-built utterance and for phonemic input."""

    ends_paragraph: bool = False
    """Whether a paragraph ends with this utterance, from ``Segment.ends_paragraph``. The end of the text
    counts as one. False for an engine that cuts the text itself."""

    continues: bool = False
    """Whether this utterance is a further part of the sentence of the previous one, which the engine
    reads in several calls."""


class Encoder(Protocol):
    def encode(self, text: str, config: SynthesisConfig) -> Iterator[Utterance]:
        """The utterances of *text*, one per engine call. An utterance with no ids is not yielded."""

    def encode_symbols(self, symbols: Sequence[str], config: SynthesisConfig) -> Iterator[Utterance]:
        """The utterances of symbols that are already phonemic, one per engine call, with no
        frontend pass. An utterance can have no ids."""


def stages_of(config: SynthesisConfig) -> Stages:
    """The text stages of *config*. A language code in ``config.language`` sets the
    stage language when *config* leaves it unset."""
    if config.stages.lang is None and isinstance(config.language, str):
        return replace(config.stages, lang=config.language)
    return config.stages


@dataclass(frozen=True)
class SymbolEncoder:
    """Frontend symbol chunks, tokenized by the voice's vocabulary tokenizer."""

    frontend: TextFrontend
    tokenizer: Any
    rewrite: Optional[Callable[[Sequence[str], Optional[str], Mapping[str, Sequence[int]]],
                               Tuple[List[str], Mapping[str, Sequence[int]]]]] = None
    """The symbols hooks of a call: ``(symbols, text, streams)`` to the symbols and the streams to tokenize."""

    def encode(self, text: str, config: SynthesisConfig) -> Iterator[Utterance]:
        stages = stages_of(config)
        join = stages.chunk in (None, Chunk.SENTENCE)
        for segment in self.frontend.segments(text, stages, join_sentences=join):
            if not segment.phonemes:
                continue
            symbols = list(segment.phonemes)
            streams = {name: list(values) for name, values in segment.streams.items()
                       if name in SIDE_STREAMS}
            if self.rewrite is not None:
                symbols, streams = self.rewrite(symbols, segment.text, streams)
                if not symbols:
                    continue
            if streams:
                ids, streams = self.tokenizer.tokenize_with_streams(symbols, streams)
            else:
                ids = self.tokenizer.tokenize(symbols)
            if ids:
                yield Utterance(text=segment.text, symbols=tuple(symbols), ids=tuple(ids),
                                streams=streams, ends_paragraph=segment.ends_paragraph)

    def encode_symbols(self, symbols: Sequence[str], config: SynthesisConfig) -> Iterator[Utterance]:
        if self.rewrite is not None:
            symbols, _ = self.rewrite(symbols, None, {})
            if not symbols:
                return
        yield Utterance(text=None, symbols=tuple(symbols), ids=tuple(self.tokenizer.tokenize(list(symbols))))


@dataclass(frozen=True)
class TextEncoder:
    """The staged text of each frontend chunk, tokenized by the engine's own tokenizer.

    ``tokenize(text, config)`` returns one id list per engine call that the text needs.

    With ``whole_text`` the encoder gives ``tokenize`` the whole staged text in one call, as the
    ``encode_text`` of an adapter expects, and that adapter cuts the text itself.
    """

    frontend: TextFrontend
    tokenize: Callable[[str, SynthesisConfig], List[List[int]]]
    whole_text: bool = False

    def encode(self, text: str, config: SynthesisConfig) -> Iterator[Utterance]:
        stages = stages_of(config)
        if self.whole_text:
            prepared = self.frontend.prepare(text, stages)
            id_lists = self.tokenize(prepared, config)
            chunk_text = prepared if len(id_lists) == 1 else None
            for ids in id_lists:
                if ids:
                    yield Utterance(text=chunk_text, symbols=None, ids=tuple(ids))
            return
        for segment in self.frontend.segments(text, stages):
            parts = [ids for ids in self.tokenize(segment.text, config) if ids]
            for number, ids in enumerate(parts):
                yield Utterance(text=segment.text, symbols=None, ids=tuple(ids),
                                ends_paragraph=segment.ends_paragraph, continues=number > 0)

    def encode_symbols(self, symbols: Sequence[str], config: SynthesisConfig) -> Iterator[Utterance]:
        """A text engine reads symbols as the text they spell, one utterance per id list.

        ``tokenize`` does not tell where it cut the text. An utterance holds the text and the
        symbols only when it is the one utterance of them.
        """
        text = "".join(symbols)
        id_lists = self.tokenize(text, config)
        whole = len(id_lists) == 1
        for ids in id_lists:
            yield Utterance(text=text if whole else None, symbols=tuple(symbols) if whole else None,
                            ids=tuple(ids))
