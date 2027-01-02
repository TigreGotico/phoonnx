import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import torch
from torch import FloatTensor, LongTensor
from torch.utils.data import Dataset

_LOGGER = logging.getLogger("vits.dataset")


@dataclass
class Utterance:
    phoneme_ids: List[int]
    audio_norm_path: Path
    audio_spec_path: Path
    speaker_id: Optional[int] = None
    text: Optional[str] = None
    # YourTTS: precomputed speaker d-vector (see phoonnx_train/engines/yourtts.py
    # extra_preprocess), cached as a .pt tensor next to the mel features.
    d_vector_path: Optional[Path] = None
    # YourTTS: numeric language id for the additive language embedding.
    language_id: Optional[int] = None
    # PhoneVITS (preprocess --phonevits): grapheme ids, phone ids with the
    # inventory index of the segment at each phone position (-1 elsewhere), and per word
    # its [start, end) range in each ({"text": [s, e], "phone": [s, e]}).
    # word_spans is None when the word counts of the two sequences differ.
    # teacher_ids: the phone sequence in the tokenization of the consistency teacher.
    text_ids: Optional[List[int]] = None
    phone_ids: Optional[List[int]] = None
    segment_index: Optional[List[int]] = None
    word_spans: Optional[List[Dict[str, List[int]]]] = None
    teacher_ids: Optional[List[int]] = None
    prosody: Optional[List[List[float]]] = None  # [n_tok, channels]


@dataclass
class UtteranceTensors:
    phoneme_ids: LongTensor
    spectrogram: FloatTensor
    audio_norm: FloatTensor
    speaker_id: Optional[LongTensor] = None
    text: Optional[str] = None
    d_vector: Optional[FloatTensor] = None
    language_id: Optional[LongTensor] = None
    text_ids: Optional[LongTensor] = None
    phone_ids: Optional[LongTensor] = None
    segment_index: Optional[LongTensor] = None
    word_spans: Optional[List[Dict[str, List[int]]]] = None
    teacher_ids: Optional[LongTensor] = None
    prosody: Optional[FloatTensor] = None  # [channels, n_tok]

    @property
    def spec_length(self) -> int:
        return self.spectrogram.size(1)


@dataclass
class Batch:
    phoneme_ids: LongTensor
    phoneme_lengths: LongTensor
    spectrograms: FloatTensor
    spectrogram_lengths: LongTensor
    audios: FloatTensor
    audio_lengths: LongTensor
    speaker_ids: Optional[LongTensor] = None
    d_vectors: Optional[FloatTensor] = None
    language_ids: Optional[LongTensor] = None
    # PhoneVITS fields, padded with 0, in the same order as the other fields
    text_ids: Optional[LongTensor] = None
    text_lengths: Optional[LongTensor] = None
    phone_ids: Optional[LongTensor] = None
    phone_lengths: Optional[LongTensor] = None
    phone_segments: Optional[LongTensor] = None
    word_spans: Optional[List[Optional[List[Dict[str, List[int]]]]]] = None
    teacher_ids: Optional[LongTensor] = None
    teacher_lengths: Optional[LongTensor] = None
    prosody: Optional[FloatTensor] = None  # [b, channels, max_tok]


class PhoonnxDataset(Dataset):
    """
    Dataset format:

    * phoneme_ids (required)
    * audio_norm_path (required)
    * audio_spec_path (required)
    * text (optional)
    * phonemes (optional)
    * audio_path (optional)
    * prosody (optional): one list of channel values per phoneme id
    """

    def __init__(
        self,
        dataset_paths: List[Union[str, Path]],
        max_phoneme_ids: Optional[int] = None,
    ):
        """
        Initialize the dataset by loading utterance metadata from one or more dataset files.
        
        Parameters:
            dataset_paths (List[Union[str, Path]]): Paths to dataset files (each file contains one JSON utterance per line).
            max_phoneme_ids (Optional[int]): If provided, skip utterances whose phoneme ID count exceeds this value.
        
        Raises:
            ValueError: If no utterances are loaded from the provided dataset paths.
        """
        self.utterances: List[Utterance] = []

        for dataset_path in dataset_paths:
            dataset_path = Path(dataset_path)
            _LOGGER.debug("Loading dataset: %s", dataset_path)
            self.utterances.extend(
                PhoonnxDataset.load_dataset(dataset_path, max_phoneme_ids=max_phoneme_ids)
            )
        if not self.utterances:
            raise ValueError("No utterances loaded")

    def __len__(self):
        return len(self.utterances)

    def __getitem__(self, idx) -> UtteranceTensors:
        utt = self.utterances[idx]
        return UtteranceTensors(
            phoneme_ids=LongTensor(utt.phoneme_ids),
            audio_norm=torch.load(utt.audio_norm_path, weights_only=True),
            spectrogram=torch.load(utt.audio_spec_path, weights_only=True),
            speaker_id=LongTensor([utt.speaker_id])
            if utt.speaker_id is not None
            else None,
            text=utt.text,
            d_vector=torch.load(utt.d_vector_path, weights_only=True).reshape(-1).float()
            if utt.d_vector_path is not None
            else None,
            language_id=LongTensor([utt.language_id])
            if utt.language_id is not None
            else None,
            text_ids=LongTensor(utt.text_ids) if utt.text_ids is not None else None,
            phone_ids=LongTensor(utt.phone_ids) if utt.phone_ids is not None else None,
            segment_index=LongTensor(utt.segment_index) if utt.segment_index is not None else None,
            word_spans=utt.word_spans,
            teacher_ids=LongTensor(utt.teacher_ids) if utt.teacher_ids is not None else None,
            prosody=FloatTensor(utt.prosody).t().contiguous() if utt.prosody is not None else None,
        )

    @staticmethod
    def load_dataset(
        dataset_path: Path,
        max_phoneme_ids: Optional[int] = None,
    ) -> Iterable[Utterance]:
        """
        Yield Utterance objects parsed from a line-oriented dataset file.
        
        Reads the file at `dataset_path` one line at a time, parses each non-empty line into an Utterance (expects JSON per line), and yields utterances whose phoneme count is less than or equal to `max_phoneme_ids` when that limit is provided. Malformed lines or other parse errors are logged and skipped; utterances that exceed the phoneme limit are counted and cause a final warning if any were skipped.
        
        Parameters:
            dataset_path (Path): Path to a dataset file containing one JSON-encoded utterance per line.
            max_phoneme_ids (Optional[int]): If set, only yield utterances with
                len(phoneme_ids) <= max_phoneme_ids.
        
        Returns:
            Iterable[Utterance]: An iterator over parsed Utterance objects from the file.
        """
        num_skipped = 0

        with open(dataset_path, "r", encoding="utf-8") as dataset_file:
            for line_idx, line in enumerate(dataset_file):
                line = line.strip()
                if not line:
                    continue

                try:
                    utt = PhoonnxDataset.load_utterance(line)
                    if (max_phoneme_ids is None) or (
                        len(utt.phoneme_ids) <= max_phoneme_ids
                    ):
                        yield utt
                    else:
                        num_skipped += 1
                except Exception:
                    _LOGGER.exception(
                        "Error on line %s of %s: %s",
                        line_idx + 1,
                        dataset_path,
                        line,
                    )

        if num_skipped > 0:
            _LOGGER.warning("Skipped %s utterance(s)", num_skipped)

    @staticmethod
    def load_utterance(line: str) -> Utterance:
        utt_dict = json.loads(line)
        if not utt_dict["phoneme_ids"]:
            raise ValueError(f"invalid utterance line - phoneme_ids not set ({line})")
        return Utterance(
            phoneme_ids=utt_dict["phoneme_ids"],
            audio_norm_path=Path(utt_dict["audio_norm_path"]),
            audio_spec_path=Path(utt_dict["audio_spec_path"]),
            speaker_id=utt_dict.get("speaker_id"),
            text=utt_dict.get("text"),
            d_vector_path=Path(utt_dict["d_vector_path"])
            if utt_dict.get("d_vector_path")
            else None,
            language_id=utt_dict.get("language_id"),
            text_ids=utt_dict.get("text_ids"),
            phone_ids=utt_dict.get("phone_ids"),
            segment_index=utt_dict.get("segment_index"),
            word_spans=utt_dict.get("word_spans"),
            teacher_ids=utt_dict.get("teacher_ids"),
            prosody=utt_dict.get("prosody"),
        )


class UtteranceCollate:
    def __init__(
        self,
        is_multispeaker: bool,
        segment_size: int,
        has_d_vector: bool = False,
        has_language_id: bool = False,
    ):
        self.is_multispeaker = is_multispeaker
        self.segment_size = segment_size
        self.has_d_vector = has_d_vector
        self.has_language_id = has_language_id

    def __call__(self, utterances: Sequence[UtteranceTensors]) -> Batch:
        num_utterances = len(utterances)
        assert num_utterances > 0, "No utterances"

        max_phonemes_length = 0
        max_spec_length = 0
        max_audio_length = 0

        num_mels = 0

        # Determine lengths
        for utt_idx, utt in enumerate(utterances):
            assert utt.spectrogram is not None
            assert utt.audio_norm is not None

            phoneme_length = utt.phoneme_ids.size(0)
            spec_length = utt.spectrogram.size(1)
            audio_length = utt.audio_norm.size(1)

            max_phonemes_length = max(max_phonemes_length, phoneme_length)
            max_spec_length = max(max_spec_length, spec_length)
            max_audio_length = max(max_audio_length, audio_length)

            num_mels = utt.spectrogram.size(0)
            if self.is_multispeaker:
                assert utt.speaker_id is not None, "Missing speaker id"

        # Audio cannot be smaller than segment size (8192)
        max_audio_length = max(max_audio_length, self.segment_size)

        # Create padded tensors
        phonemes_padded = LongTensor(num_utterances, max_phonemes_length)
        spec_padded = FloatTensor(num_utterances, num_mels, max_spec_length)
        audio_padded = FloatTensor(num_utterances, 1, max_audio_length)

        phonemes_padded.zero_()
        spec_padded.zero_()
        audio_padded.zero_()

        phoneme_lengths = LongTensor(num_utterances)
        spec_lengths = LongTensor(num_utterances)
        audio_lengths = LongTensor(num_utterances)

        speaker_ids: Optional[LongTensor] = None
        if self.is_multispeaker:
            speaker_ids = LongTensor(num_utterances)

        d_vectors: Optional[FloatTensor] = None
        d_vector_dim = 0
        if self.has_d_vector:
            assert utterances[0].d_vector is not None, "Missing d_vector"
            d_vector_dim = utterances[0].d_vector.size(0)
            d_vectors = FloatTensor(num_utterances, d_vector_dim)

        language_ids: Optional[LongTensor] = None
        if self.has_language_id:
            language_ids = LongTensor(num_utterances)

        prosody: Optional[FloatTensor] = None
        if all(u.prosody is not None for u in utterances):
            prosody = torch.zeros(num_utterances, utterances[0].prosody.size(0), max_phonemes_length)

        # Sort by decreasing spectrogram length
        sorted_utterances = sorted(
            utterances, key=lambda u: u.spectrogram.size(1), reverse=True
        )
        for utt_idx, utt in enumerate(sorted_utterances):
            phoneme_length = utt.phoneme_ids.size(0)
            spec_length = utt.spectrogram.size(1)
            audio_length = utt.audio_norm.size(1)

            phonemes_padded[utt_idx, :phoneme_length] = utt.phoneme_ids
            phoneme_lengths[utt_idx] = phoneme_length

            spec_padded[utt_idx, :, :spec_length] = utt.spectrogram
            spec_lengths[utt_idx] = spec_length

            audio_padded[utt_idx, :, :audio_length] = utt.audio_norm
            audio_lengths[utt_idx] = audio_length

            # a dataset row can hold a speaker id that the model has no table for
            if speaker_ids is not None:
                speaker_ids[utt_idx] = utt.speaker_id

            if self.has_d_vector:
                assert utt.d_vector is not None, "Missing d_vector"
                d_vectors[utt_idx] = utt.d_vector

            if self.has_language_id:
                assert utt.language_id is not None, "Missing language_id"
                language_ids[utt_idx] = utt.language_id

            if prosody is not None:
                prosody[utt_idx, :, :phoneme_length] = utt.prosody

        text_ids, text_lengths = _pad([u.text_ids for u in sorted_utterances])
        phone_ids, phone_lengths = _pad([u.phone_ids for u in sorted_utterances])
        phone_segments, _ = _pad([u.segment_index for u in sorted_utterances], value=-1)
        teacher_ids, teacher_lengths = _pad([u.teacher_ids for u in sorted_utterances])
        return Batch(
            phoneme_ids=phonemes_padded,
            phoneme_lengths=phoneme_lengths,
            spectrograms=spec_padded,
            spectrogram_lengths=spec_lengths,
            audios=audio_padded,
            audio_lengths=audio_lengths,
            speaker_ids=speaker_ids,
            d_vectors=d_vectors,
            language_ids=language_ids,
            text_ids=text_ids,
            text_lengths=text_lengths,
            phone_ids=phone_ids,
            phone_lengths=phone_lengths,
            phone_segments=phone_segments,
            teacher_ids=teacher_ids,
            teacher_lengths=teacher_lengths,
            word_spans=[u.word_spans for u in sorted_utterances] if text_ids is not None else None,
            prosody=prosody,
        )


def _pad(sequences: List[Optional[LongTensor]], value: int = 0):
    """*sequences* padded with *value* into one tensor, and their lengths; (None, None) when the field is absent."""
    missing = sum(seq is None for seq in sequences)
    if missing == len(sequences):
        return None, None
    if missing:
        raise ValueError(f"{missing} of {len(sequences)} rows in the batch have no PhoneVITS fields: "
                         "preprocess the whole dataset with --phonevits")
    lengths = LongTensor([seq.size(0) for seq in sequences])
    padded = LongTensor(len(sequences), int(lengths.max())).fill_(value)
    for index, seq in enumerate(sequences):
        padded[index, :seq.size(0)] = seq
    return padded, lengths
