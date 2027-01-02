"""The options of the preprocess command."""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from phoonnx.config import Alphabet, PhonemeType
from phoonnx_train.dataset_loaders import PreprocessorConfig


@dataclass
class Settings:
    """The options of the command, each under the name of its parameter."""
    # input
    input_sources: Tuple[str, ...]
    dataset_format: str
    text_column: Optional[str]
    audio_column: Optional[str]
    speaker_column: Optional[str]
    phonemes_column: Optional[str]
    lang_column: Optional[str]
    resume: bool
    single_speaker: bool
    speaker_id: Optional[int]
    # text
    language: str
    prev_config: Optional[Path]
    drop_extra_phonemes: bool
    corpus_only_map: bool
    segment_map: bool
    phoneme_type: str
    alphabet: str
    phonemizer_model: str
    text_casing: str
    add_diacritics: bool
    keep_punctuation: bool
    phonevits: bool
    teacher_config: Optional[Path]
    allow_unreadable: bool
    allow_teacher_gaps: bool
    language_id: Optional[int]
    lang_id_map: Dict[str, int]
    num_langs_flag: Optional[int]
    # audio
    sample_rate: int
    cache_dir: Optional[Path]
    skip_audio: bool
    engine: Optional[str]
    speaker_encoder_path: Optional[str]
    f0_method: str
    # filter
    metrics_out: Optional[Path]
    metrics_in: Optional[Path]
    filter_from_columns: bool
    quality_filters: Tuple[str, ...]
    vad_model: str
    speaker_model: str
    asr_model: str
    leak_hashes: Tuple[Path, ...]
    drop_leaks: bool
    fail_on_contained: bool
    # output and run
    output_dir: Path
    dataset_name: Optional[str]
    audio_quality: Optional[str]
    jsonl_audio_path: Optional[str]
    jsonl_audio_spec_path: Optional[str]
    max_workers: Optional[int]
    debug: bool

    def preprocessor_config(self, sources: List[str]) -> PreprocessorConfig:
        """The configuration that the dataset loaders and the workers read."""
        return PreprocessorConfig(
            input_dir=Path(sources[0]) if sources else Path(""),
            output_dir=self.output_dir,
            language=self.language,
            sample_rate=self.sample_rate,
            cache_dir=self.cache_dir or self.output_dir / "cache" / str(self.sample_rate),
            max_workers=self.max_workers or os.cpu_count() or 1,
            single_speaker=self.single_speaker,
            speaker_id=self.speaker_id,
            phoneme_type=PhonemeType(self.phoneme_type),
            alphabet=Alphabet(self.alphabet),
            phonemizer_model=self.phonemizer_model,
            text_casing=self.text_casing,
            dataset_name=self.dataset_name,
            audio_quality=self.audio_quality,
            skip_audio=self.skip_audio,
            debug=self.debug,
            add_diacritics=self.add_diacritics,
            dataset_format=self.dataset_format,
            text_column=self.text_column,
            audio_column=self.audio_column,
            speaker_column=self.speaker_column,
            phonemes_column=self.phonemes_column,
            lang_column=self.lang_column,
            segment_map=self.segment_map,
            phonevits=self.phonevits,
        )
