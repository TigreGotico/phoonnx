"""The modality sampler and the collate function that applies it to a batch.

For each utterance the sampler picks one input mode: the grapheme sequence
(text), the phone sequence (IPA), or the grapheme sequence with a random part
of its words replaced by their phone spans (mixed). A mixed sequence has the
shape of runtime text with inline ``[[IPA]]`` blocks.
"""
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import LongTensor

from phoonnx_train.vits.dataset import Batch, UtteranceCollate, _pad

TEXT, IPA, MIXED = 0, 1, 2
MODES = ("text", "ipa", "mixed")


class ModalitySampler:
    """Draws the input mode and the input sequence of one utterance.

    ``modality_probs`` are the probabilities of text, IPA and mixed.
    ``mix_word_ratio`` is the range of the uniform fraction of words that a
    mixed sequence replaces; at least one word is replaced. An utterance with
    no word spans is never mixed: its text and IPA probabilities are scaled to
    sum to 1, and both 0 is an error. ``generator`` makes the draws repeatable; with None, the draws
    use the global torch generator, which each data loader worker seeds on its
    own.
    """

    def __init__(self, modality_probs: Sequence[float] = (0.4, 0.3, 0.3),
                 mix_word_ratio: Tuple[float, float] = (0.3, 0.5),
                 generator: Optional[torch.Generator] = None):
        probs = torch.tensor(modality_probs, dtype=torch.float64)
        if probs.shape != (3,) or (probs < 0).any() or probs.sum() <= 0:
            raise ValueError(f"modality_probs needs 3 values >= 0 for text, ipa and mixed, "
                             f"with a sum > 0; got {modality_probs}")
        low, high = mix_word_ratio
        if not 0 < low <= high <= 1:
            raise ValueError(f"mix_word_ratio needs 0 < low <= high <= 1; got {mix_word_ratio}")
        self.probs = probs / probs.sum()
        self.mix_word_ratio = (float(low), float(high))
        self.generator = generator

    def mode(self, mixable: bool) -> int:
        probs = self.probs if mixable else torch.cat([self.probs[:2], self.probs.new_zeros(1)])
        if probs.sum() <= 0:
            raise ValueError("an utterance with no word spans cannot be mixed, "
                             "and modality_probs gives text and ipa 0")
        return int(torch.multinomial(probs, 1, generator=self.generator))

    def sample(self, text_ids: LongTensor, phone_ids: LongTensor, phone_segments: LongTensor,
               word_spans: Optional[List[Dict[str, List[int]]]]) -> Tuple[int, LongTensor, LongTensor]:
        """The mode, the input ids and the inventory index of the segment at each id (-1 for a grapheme)."""
        mode = self.mode(bool(word_spans))
        text_segments = torch.full_like(text_ids, -1)
        if mode == TEXT:
            return mode, text_ids, text_segments
        if mode == IPA:
            return mode, phone_ids, phone_segments
        low, high = self.mix_word_ratio
        ratio = low + (high - low) * float(torch.rand(1, generator=self.generator))
        count = max(1, round(ratio * len(word_spans)))
        replaced = set(torch.randperm(len(word_spans), generator=self.generator)[:count].tolist())
        parts, segments, at = [], [], 0
        for index, span in enumerate(word_spans):
            start, end = span["text"]
            parts.append(text_ids[at:start])
            segments.append(text_segments[at:start])
            if index in replaced:
                parts.append(phone_ids[span["phone"][0]:span["phone"][1]])
                segments.append(phone_segments[span["phone"][0]:span["phone"][1]])
            else:
                parts.append(text_ids[start:end])
                segments.append(text_segments[start:end])
            at = end
        parts.append(text_ids[at:])
        segments.append(text_segments[at:])
        return mode, torch.cat(parts), torch.cat(segments)


@dataclass
class PhoneVitsBatch(Batch):
    """A batch whose ``phoneme_ids`` hold the sampled encoder input.

    ``phone_ids`` and ``phone_segments`` keep the full phone sequence: the CTC
    target and the input of the IPA path of the consistency loss. ``modes`` hold
    the mode of each row, and ``input_segments`` the inventory index of the
    segment at each position of ``phoneme_ids``.
    """
    modes: Optional[LongTensor] = None
    input_segments: Optional[LongTensor] = None


class PhoneVitsCollate(UtteranceCollate):
    """The VITS collate function, with the encoder input drawn by a :class:`ModalitySampler`."""

    def __init__(self, sampler: ModalitySampler, **kwargs):
        super().__init__(**kwargs)
        self.sampler = sampler

    def __call__(self, utterances) -> PhoneVitsBatch:
        batch = super().__call__(utterances)
        if batch.text_ids is None:
            raise ValueError("the batch has no PhoneVITS fields (text_ids, phone_ids, word_spans): "
                             "preprocess the dataset with --phonevits")
        modes, inputs, input_segments = [], [], []
        for row, spans in enumerate(batch.word_spans):
            mode, seq, segments = self.sampler.sample(
                batch.text_ids[row, :batch.text_lengths[row]], batch.phone_ids[row, :batch.phone_lengths[row]],
                batch.phone_segments[row, :batch.phone_lengths[row]], spans)
            modes.append(mode)
            inputs.append(seq)
            input_segments.append(segments)
        phoneme_ids, phoneme_lengths = _pad(inputs)
        input_segments, _ = _pad(input_segments, value=-1)
        values = {f.name: getattr(batch, f.name) for f in fields(Batch)}
        values.update(phoneme_ids=phoneme_ids, phoneme_lengths=phoneme_lengths)
        return PhoneVitsBatch(**values, modes=LongTensor(modes), input_segments=input_segments)
