"""
TTSVoice — architecture-agnostic TTS voice.

This module is the main user-facing synthesis interface.  It delegates
all ONNX-specific I/O to an engine adapter (``phoonnx.engines``),
which means the same TTSVoice class works for VITS or
any future architecture without code changes here.
"""
import copy
import dataclasses
import hashlib
import json
import os.path
import re
import shutil
import tempfile
import threading
import wave
import weakref
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from functools import cached_property
from types import MappingProxyType
from typing import (Any, Callable, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple,
                    Union, Dict)

import numpy as np
import onnxruntime
from linguatag import closest_lang
from scriptconv.frontend import FrontendConfig, Stages, TextFrontend

from phoonnx.alignment import UNSET, alignment_model_path, ensure_alignment_session
from phoonnx.audio import write_wav
from phoonnx.config import VoiceConfig, SynthesisConfig, SpeakerReference, Alphabet, Engine, PhonemeType, _voice_phonemizer, \
    check_lang_supported, get_text_casing, spoken_lang_id, voice_frontend, without_normalizer
from scriptconv.graph import DEFAULT_GRAPH
from phoonnx.engines import detect_engine, get_adapter, list_engines
from phoonnx.engines.vits import VitsAdapter
from phoonnx.engines.vits_streaming import VitsStreamingAdapter
from phoonnx.engines.xvits import XVitsAdapter
from phoonnx.encoders import Encoder, SIDE_STREAMS, SymbolEncoder, Utterance, final_marks_of, stages_of
from phoonnx.engines.base import (
    AdapterSynthesisRequest,
    BaseOnnxAdapter,
    INLINE_BLOCK,
)
from scriptconv.phonemizers.base import BasePhonemizer, PhonemizerIdentity
from phoonnx.providers import ProviderSpec, make_session, resolve_providers, resolve_threads
from phoonnx.reference_audio import load_reference_audio
from phoonnx import audio_fx
from phoonnx.pauses import MARK_SYMBOLS, SENTENCE_ENDS, VERSE_LINE_END, Pauses, between, edges, heard, end_of, kinds_of, marks_of, passages, pauses_for, widen
from phoonnx.expression import dramatized
from phoonnx.sounds import Sounds
from phoonnx.ssml import Piece, parse_ssml, strip_ssml, within_budget
from scriptconv.phonemizers.base import PhonemizedChunks
from phoonnx.errors import FrontendMismatchError, NonFiniteAudioError, VoiceLoadError
from phoonnx.tokenizer import TTSTokenizer
from phoonnx.util import LOG


# Alias kept for callers that imported the sentinel from here before it moved.
_UNSET = UNSET

# Spellings of the r-coloured vowels for a voice whose map lacks the first one,
# best first. ɹ comes before r because English phonemizers write ɹ.
_RHOTIC_FALLBACKS = {
    "ɝ": ("ɜɹ", "ɚ", "əɹ"),
    "ɚ": ("əɹ",),
}
# espeak-ng writes the stressed r-coloured vowel of en-us and en-gb as ɜː, never ɜɹ.
_ESPEAK_NURSE = "ɜː"


def _respell_rhotics(ipa: str, phoneme_map: Mapping[str, int],
                     phoneme_type: Optional[PhonemeType] = None) -> str:
    """Replace each r-coloured vowel that ``phoneme_map`` cannot encode with the
    first fallback it can. For an espeak voice, ɝ becomes ɜː first. A vowel with no
    such fallback stays in place, so the tokenizer warns about it."""
    def held(spelling: str) -> bool:
        return all(c in phoneme_map for c in spelling)

    for vowel, fallbacks in _RHOTIC_FALLBACKS.items():
        if vowel == "ɝ" and phoneme_type == PhonemeType.ESPEAK:
            fallbacks = (_ESPEAK_NURSE, *fallbacks)
        if not held(vowel):
            ipa = ipa.replace(vowel, next(filter(held, fallbacks), vowel))
    return ipa


def _phonemic_chunks(text: str, alphabet: Optional[Alphabet]) -> PhonemizedChunks:
    """Split an already-phonemic string into per-sentence symbol lists.

    Space-separated notations (ARPA) tokenize on whitespace; char-based
    alphabets tokenize per character.
    """
    chunks = BasePhonemizer.chunk_text(text)
    if alphabet == Alphabet.ARPA:
        return [chunk.split() for chunk, _, _ in chunks if chunk.strip()]
    return [[c for c in chunk] for chunk, _, _ in chunks if chunk]


_SKIPPED_BLOCKS = re.compile(r"\s*(?:\[\[.*?\]\]\s*)+")


def _gap(match: "re.Match[str]") -> str:
    """What stands where a run of skipped blocks was: nothing when a mark follows the last block
    directly, else the whitespace around or between them with the most line breaks, else one space."""
    spaces = INLINE_BLOCK.split(match[0])[::2]
    following = match.string[match.end():match.end() + 1]
    if not spaces[-1] and not following.isalnum():
        return ""
    widest = max(spaces, key=lambda space: space.count("\n"))
    return widest if "\n" in widest else " "


_LINE_END = re.compile(r"(\w)([)\"'”’»]*)([^\S\n]*)\n(\s*)(?=(\S))")
_WRAPPED_LINE = 50
"""A line of this many characters or more can be a line that an editor or an e-mail wrapped."""


def pause_at_line_breaks(text: str) -> str:
    """End each line that has no mark at its end, so that a list or a title is not read in one breath.

    ``Milk\\nEggs`` becomes ``Milk.\\nEggs``. A line takes a full stop, or a comma when it ends in a digit, because
    ``1.`` is an ordinal in German, or when the next line starts in lower case, as in ``milk\\neggs``. A line of
    ``_WRAPPED_LINE`` characters or more before a single line break can be wrapped prose, and it stays as it is, as
    does a line whose last letter belongs to a script with no case, such as Chinese, whose marks are not these."""
    def ended(match: "re.Match[str]") -> str:
        last, closing, spaces, blank, following = match.groups()
        line = match.end(2) - (text.rfind("\n", 0, match.start()) + 1)
        paragraph = "\n" in blank
        if not (last.isdigit() or last.lower() != last.upper()) or line >= _WRAPPED_LINE and not paragraph:
            return match[0]
        mark = "," if last.isdigit() or following.islower() and not paragraph else "."
        return f"{last}{closing}{mark}{spaces}\n{blank}"

    return _LINE_END.sub(ended, text)


_LEADING_MARK = re.compile(r"\s*[.,;:!?…]+(?=\s|$)")
_BREATH_ROOM_S = 0.55
"""A shorter pause has no room for a breath."""
_BREATH_AFTER_S = 3.0
_BREATH_MS = 300


def _write_wav(path: str, audio: np.ndarray, sample_rate: int) -> str:
    """Write mono float32 ``audio`` to ``path`` as 16-bit PCM WAV.

    voiceclonnx is a file-in/file-out API, so the in-memory chunks have to land on
    disk for the conversion hop.
    """
    pcm = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes((pcm * 32767.0).astype("<i2").tobytes())
    return path


def _unlink(path: str) -> None:
    with suppress(OSError):
        os.unlink(path)


@dataclass
class _SuperResolutionRun:
    """The super-resolution engine of one call and what it did so far.

    A call writes one stream at one rate: once one chunk is upscaled, a later
    failure is an error, and a failure before any upscale turns the stage off
    for the rest of the call.
    """
    engine: Any
    upscaled: bool = False
    failed: bool = False


@dataclass
class _Join:
    """The silence still owed between two chunks of one call, in seconds, and the pauses it comes from.

    ``synthesize_ssml`` carries one from piece to piece, so a sentence that ends just before a tag still
    gets its stop. A ``<break>`` says its own time and clears what is owed."""

    pauses: Optional[Pauses]
    owed: float = 0.0
    trailing: float = 0.0
    """The silence that the last chunk ended with. It counts in what is owed."""
    spoken: float = 0.0
    """The seconds of speech since the last breath."""
    shared: bool = False
    stop: float = 0.0
    """The silence that the words before ask for. What is owed is the part that the last chunk did not have."""
    aside: Optional[float] = None
    """What :attr:`stop` is instead when the words of the next piece go on with the sentence."""

    def follows(self, trailing: float) -> None:
        """Start again after a chunk that ends with *trailing* seconds of silence."""
        self.owed, self.trailing, self.stop, self.aside = 0.0, trailing, 0.0, None

    def resized(self, trailing: float) -> None:
        """Owe the same stop after the last chunk was stretched and ends with *trailing* seconds of silence."""
        self.owed, self.trailing = max(0.0, self.stop - trailing), trailing

    def paid(self, seconds: float) -> None:
        """Take a silence that is already there off what is owed."""
        self.owed = max(0.0, self.owed - seconds)

    def at_least(self, milliseconds: float) -> None:
        """Owe a silence of *milliseconds* or more."""
        self.aside = None
        self.stop = max(self.stop, milliseconds / 1000)
        self.owed = max(self.owed, milliseconds / 1000 - self.trailing)

    def runs_on(self) -> None:
        """Owe only the silence of an aside, or less when some of it is there already: the sentence goes on."""
        if self.aside is not None:
            self.stop, self.owed = self.aside, min(self.owed, max(0.0, self.aside - self.trailing))


def _changed(counts: np.ndarray, scale: float, changes: Sequence[Tuple[int, int]], owners: Sequence[int]) -> np.ndarray:
    """The samples of each sound after the *changes* of :func:`phoonnx.pauses.widen`.

    A silence that was put in belongs to the mark that asked for it, by its index in *owners*. One that was cut
    comes off the sounds that held it. *scale* is the samples of the audio for one of *counts*."""
    ends = np.cumsum(counts) * scale
    kept = ends - sum(np.clip(ends - at, 0, -size) for at, size in changes if size < 0)
    changed = np.diff(np.round(kept / scale).astype(np.int64), prepend=0)
    for owner, (_, size) in zip(owners, changes):
        if size > 0:
            changed[owner] += round(size / scale)
    return changed


def _without_end(counts: Sequence[int], cut: int) -> np.ndarray:
    """The sample *counts* of consecutive sounds once the last *cut* samples of the audio are gone."""
    ends = np.cumsum(counts)
    return np.diff(np.minimum(ends, max(0, int(ends[-1]) - cut)), prepend=0)


def _is_known(utterance: Utterance) -> bool:
    """Whether *utterance* says which words are in it. An engine that cuts a long text itself does not."""
    return bool(utterance.text or utterance.symbols)


def _runs_on(following: Optional[str]) -> bool:
    """Whether the sentence goes on with *following*, the words after a question or an exclamation in it."""
    return next((char for char in following or "" if char.isalnum()), "").islower()


def _stop_ms(audio: np.ndarray, rate: int, kind: str, pauses: Pauses, following: Optional[str] = None) -> float:
    """The milliseconds of silence after a sentence with the mark *kind*, when *following* is what is said next.

    In "Who is there?" asked the wolf, the sentence goes on: its mark is an ``aside``, as inside one utterance."""
    if kind in ("question", "exclamation") and _runs_on(following):
        kind = "aside"
    return between(audio, rate, kind, pauses) * 1000 / rate


def _with_last(utterances: Iterable[Utterance]) -> Iterator[Tuple[Utterance, bool]]:
    """Each of *utterances*, and whether it is a last one that does not say which words are in it.

    Only such an utterance waits for the next one: any other is rendered before the next is prepared."""
    held: Optional[Utterance] = None
    for utterance in utterances:
        if held is not None:
            yield held, False
        held = None if _is_known(utterance) else utterance
        if held is None:
            yield utterance, False
    if held is not None:
        yield held, True


class _VoiceConversion:
    """A loaded voiceclonnx cloner together with the reference WAV it reads.

    The two are one resource. voiceclonnx re-reads the reference file on every
    ``clone_voice`` call, so the file has to outlive every request still holding
    this object — and no longer. Tying its lifetime to the object rather than to
    the voice's cache slot means a later call for a different speaker can replace
    the cache without pulling the file out from under a synthesis already
    streaming, and the file still goes away once nobody is converting to it.
    """

    def __init__(self, cloner, ref_path: str):
        self.cloner = cloner
        self.ref_path = ref_path
        weakref.finalize(self, _unlink, ref_path)


# Directory of user phonetic spellings (``<lang>.txt``) applied over the packaged ones.
USER_SPELLINGS_DIR_ENV = "PHOONNX_PHONETIC_SPELLINGS_DIR"


@dataclass
class PhoneticSpellings:
    replacements: Dict[str, str] = field(default_factory=dict)

    @staticmethod
    def from_lang(lang: str, locale_path: str = f"{os.path.dirname(__file__)}/locale",
                  user_dir: Optional[str] = None):
        """The spellings for *lang*: the packaged file, then the user's.

        A user directory (``user_dir``, or ``$PHOONNX_PHONETIC_SPELLINGS_DIR``) may hold
        ``<lang>.txt`` files in the same ``word: spelling`` format, named by primary language
        (``fr.txt``) and/or full tag (``fr-CA.txt``). They are applied over the packaged file,
        the full tag over the primary language, so a name, a brand or a place the voice gets
        wrong can be respelled without touching the package."""
        replacements: Dict[str, str] = {}
        found = False
        lang2 = closest_lang(lang, os.listdir(locale_path))
        if lang2 is not None:
            replacements.update(
                PhoneticSpellings.from_path(f"{locale_path}/{lang2}/phonetic_spellings.txt").replacements)
            found = True
        user_dir = user_dir if user_dir is not None else os.environ.get(USER_SPELLINGS_DIR_ENV)
        if user_dir:
            tag = lang.replace("_", "-")
            for name in dict.fromkeys((tag.split("-")[0], tag)):
                for candidate in dict.fromkeys((name, name.lower())):
                    path = os.path.join(user_dir, f"{candidate}.txt")
                    if not os.path.isfile(path):
                        continue
                    try:
                        user = PhoneticSpellings.from_path(path).replacements
                    except UnicodeDecodeError as e:
                        LOG.warning(f"Skipping phonetic spellings file that is not UTF-8: {path} ({e})")
                        break
                    # apply() matches ignoring case, so a user word replaces every packaged
                    # word that differs from it only in case
                    for word, spelling in user.items():
                        for key in [k for k in replacements if k.lower() == word.lower()]:
                            del replacements[key]
                        replacements[word] = spelling
                    found = True
                    break
        if not found:
            raise FileNotFoundError(f"Spellings file for '{lang}' not found")
        return PhoneticSpellings(replacements)

    @staticmethod
    def from_path(spellings_file: str):
        replacements = {}
        with open(spellings_file, encoding="utf-8-sig") as f:
            lines = f.read().split("\n")
            for l in lines:
                l = l.strip()
                if not l or l.startswith("#"):
                    continue
                if ":" not in l:
                    LOG.warning(f"Skipping malformed phonetic spelling line: {l!r}")
                    continue
                word, spelling = l.split(":", 1)
                replacements[word.strip()] = spelling.strip()
        return PhoneticSpellings(replacements)

    def apply(self, text: str) -> str:
        for k, v in self.replacements.items():
            # Use regex to ensure word boundaries
            pattern = r'\b' + re.escape(k) + r'\b'
            # Replace using regex with case insensitivity
            text = re.sub(pattern, v, text, flags=re.IGNORECASE)
        return text


_LOUDNESS_WARNED = False


def level_audio(audio: np.ndarray, syn_config: "SynthesisConfig", sample_rate: int) -> np.ndarray:
    """Set a synthesized sentence's level: a loudness target if asked for, else the peak."""
    global _LOUDNESS_WARNED
    if not audio.size:
        return audio
    if syn_config.audio.target_loudness is not None:
        try:
            from phoonnx.audio_fx import normalize_loudness
            return normalize_loudness(audio, float(syn_config.audio.target_loudness), rate=sample_rate)
        except ImportError:
            if not _LOUDNESS_WARNED:
                _LOUDNESS_WARNED = True
                LOG.warning("target_loudness needs scipy, which is not installed: "
                            "using peak normalization")
    if syn_config.audio.normalize:
        max_val = np.max(np.abs(audio))
        if max_val < 1e-8:
            # Prevent division by zero
            return np.zeros_like(audio)
        return audio / max_val
    return audio


@dataclass
class PhonemeAlignment:
    """A single phoneme paired with the number of audio samples it spans."""

    phoneme: str
    num_samples: int


def _stretched_counts(counts: Sequence[int], ratio: float) -> np.ndarray:
    """Sample counts scaled by `ratio`, rounded at the running total so they sum to the scaled total."""
    edges = np.rint(np.cumsum(counts, dtype=np.float64) * ratio).astype(np.int64)
    return np.diff(edges, prepend=0)


@dataclass
class AudioChunk:
    """Chunk of raw audio."""

    sample_rate: int
    """Rate of chunk samples in Hertz."""

    sample_width: int
    """Width of chunk samples in bytes."""

    sample_channels: int
    """Number of channels in chunk samples."""

    audio_float_array: np.ndarray
    """Audio data as float numpy array in [-1, 1]."""

    phonemes: List[str] = field(default_factory=list)
    """Phonemes that produced this audio chunk (empty for text-token models)."""

    phoneme_ids: List[int] = field(default_factory=list)
    """Phoneme/token ids that produced this audio chunk."""

    phoneme_id_samples: Optional[np.ndarray] = None
    """Number of audio samples for each phoneme id — only populated when
    ``synthesize(include_alignments=True)`` and the model exposes durations."""

    phoneme_alignments: Optional[List[PhonemeAlignment]] = None
    """Per-phoneme (phoneme, num_samples) alignments — only populated when
    ``synthesize(include_alignments=True)`` and the model exposes durations."""

    _audio_int16_array: Optional[np.ndarray] = None
    _audio_int16_bytes: Optional[bytes] = None
    _MAX_WAV_VALUE: float = 32767.0

    @property
    def audio_int16_array(self) -> np.ndarray:
        """
        Get audio as an int16 numpy array.

        :return: Audio data as int16 numpy array.
        """
        if self._audio_int16_array is None:
            self._audio_int16_array = np.clip(
                self.audio_float_array * self._MAX_WAV_VALUE, -self._MAX_WAV_VALUE, self._MAX_WAV_VALUE
            ).astype(np.int16)

        return self._audio_int16_array

    @property
    def audio_int16_bytes(self) -> bytes:
        """
        Get audio as 16-bit PCM bytes.

        :return: Audio data as signed 16-bit sample bytes.
        """
        return self.audio_int16_array.tobytes()


# config formats whose voices are single VITS graphs, read by the vits adapter
_VITS_FORMATS = ("piper", "mimic3", "coqui", "phoonnx", "transformers")


def adapter_name(engine) -> str:
    """Give the registered adapter name for the ``engine`` value of a voice config.

    The VITS config formats and an unset engine give ``"vits"``.
    """
    name = (engine or "vits").lower()  # an Engine member is a str
    return "vits" if name in _VITS_FORMATS else name


def splits_to_stream(engine) -> bool:
    """Whether a voice of *engine* streams through the ``vits_streaming`` adapter once its graph is split.

    Only a plain VITS graph splits at the flow/HiFiGAN boundary. Other VITS-family
    adapters (shami, yourtts, xvits) take inputs the streaming encoder does not, and a
    VitsAdapter subclass such as vits_prior_split reads other graphs, so it does not qualify.
    """
    name = adapter_name(engine)
    return name in list_engines() and type(get_adapter(name)) in (VitsAdapter, VitsStreamingAdapter)


def config_files(engine_params: dict) -> Dict[str, str]:
    """The ``*_path`` values of a config's ``engine_params`` that are relative to the config folder."""
    return {key: value for key, value in engine_params.items()
            if key.endswith("_path") and isinstance(value, str) and value and not os.path.isabs(value)}


def streaming_graphs(model_path, config_dict: dict, config_dir: str,
                     engine_params: Optional[dict] = None) -> Tuple[Any, dict, bool]:
    """Give the graph to open, the config ``engine_params`` of a voice, and whether it streams.

    A config names its files (each ``*_path``) relative to its own folder. A voice whose
    config sets ``"streaming": true`` and names no decoder graph gets one: its
    single VITS graph is split into an encoder and a decoder, cached next to
    it, so it can stream with no re-export. A graph that does not split loads
    as a normal voice. The voice streams when its config sets ``"streaming": true``,
    it has a decoder graph, and :func:`splits_to_stream` accepts its engine; it then reads
    the encoder graph through the ``vits_streaming`` adapter.
    """
    params = config_dict.get("engine_params") or {}
    params = {**params, **{key: os.path.join(config_dir, name) for key, name in config_files(params).items()}}
    has_decoder = bool(params.get("decoder_path") or (engine_params or {}).get("decoder_path"))
    if config_dict.get("streaming") and not has_decoder:
        try:
            from phoonnx.engines.vits_split import ensure_split_vits
            model_path, decoder_path = ensure_split_vits(str(model_path))
            params = {**params, "decoder_path": decoder_path}
            has_decoder = True
        except Exception as e:
            LOG.warning(f"Streaming requested but auto-split of '{model_path}' failed ({e}); "
                        f"loading as a normal single-graph voice.")
    streams = bool(config_dict.get("streaming")) and has_decoder and splits_to_stream(config_dict.get("engine"))
    return model_path, params, streams


def check_num_symbols(config: VoiceConfig, adapter: BaseOnnxAdapter, source: object) -> None:
    """Raise VoiceLoadError when a VITS-family vocabulary uses an id the embedding does not have.

    num_symbols sizes the embedding of a VITS-family graph only; other engines
    carry the field without using it.
    """
    if not adapter.VITS_GRAPH or not isinstance(config.tokenizer, TTSTokenizer):
        return
    ids = [i for value in config.tokenizer.vocabulary.char2idx.values()
           for i in (value if isinstance(value, list) else [value])]
    if ids and max(ids) >= config.num_symbols:
        raise VoiceLoadError(f"{source}: the vocabulary uses id {max(ids)}, but the model "
                             f"has num_symbols={config.num_symbols}")


@dataclass
class TTSVoice:
    session: onnxruntime.InferenceSession
    config: VoiceConfig
    phonetic_spellings: Optional[PhoneticSpellings] = None
    phonemizer: Optional[BasePhonemizer] = None
    adapter: Optional[BaseOnnxAdapter] = None
    # Mend the words and liaisons that eSpeak misreads in French and English (scriptconv's
    # ``espeak_corrections``). Off, an eSpeak voice gets the phonemes of eSpeak, as in training.
    # A voice of another phonemizer never reads it.
    correct_readings: bool = False

    # Super-resolution engines by model name; the lock makes concurrent first requests load once.
    _sr_engines: Dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _sr_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False,
                                     compare=False)
    # Post-synthesis voice-conversion state (``SynthesisConfig.audio.voice_conversion``).
    # ``(key, conversion)`` in one attribute, where ``key`` is the (engine,
    # reference content) the ``_VoiceConversion`` was built for. A later call naming
    # a different engine or target speaker, or the same path holding a different
    # recording, rebuilds instead of silently reusing the wrong voice. One attribute
    # means a reader never sees one request's key next to another request's conversion.
    _vc: Optional[Tuple[tuple, _VoiceConversion]] = field(default=None, init=False, repr=False)
    # Path to the ONNX model file backing ``session``, kept so a later
    # ``include_alignments=True`` call can locate-and-patch a model that was
    # exported without the alignment output (see ``_ensure_alignment_session``).
    # ``None`` for voices constructed directly from a session (e.g. tests),
    # which simply skip the on-demand-surgery path.
    model_path: Optional[str] = None
    # Cache for the on-demand alignment-surgery outcome: unset (sentinel
    # object, distinguishable from a real ``None`` "surgery ran and failed"
    # result) until the first ``include_alignments=True`` call actually needs
    # it, so a voice that never asks for alignments never even imports
    # ``onnx``. Set to an ``onnxruntime.InferenceSession`` on success, or
    # ``None`` on a cached negative result (tried once, no dice).
    _alignment_session: Any = field(default=UNSET, repr=False, compare=False)
    # The text frontend, the phonemizer it was built for, and the values it was
    # built from. ``frontend`` rebuilds it when one of them changes.
    _frontend: Optional[TextFrontend] = field(default=None, init=False, repr=False, compare=False)
    _frontend_phonemizer: Optional[BasePhonemizer] = field(default=None, init=False, repr=False,
                                                           compare=False)
    _frontend_key: Any = field(default=None, init=False, repr=False, compare=False)
    # The frontend that with_frontend gave this voice; it replaces the one built from the phonemizer.
    _pinned_frontend: Optional[TextFrontend] = field(default=None, init=False, repr=False, compare=False)
    # The encoder, with the frontend, tokenizer and adapter it was built from.
    _encoder: Optional[Encoder] = field(default=None, init=False, repr=False, compare=False)
    _encoder_parts: Tuple[Any, ...] = field(default=(), init=False, repr=False, compare=False)
    # The thread of the provenance check; None when the voice has nothing to check.
    _provenance_thread: Optional[threading.Thread] = field(default=None, init=False, repr=False,
                                                           compare=False)
    # The encoder of each language that phonemizer_identity_by_lang names, by language code.
    _lang_encoders: Dict[str, Encoder] = field(default_factory=dict, init=False, repr=False, compare=False)
    # The provenance check of each language other than the voice's own, started at its first read.
    _lang_checks: Dict[str, threading.Thread] = field(default_factory=dict, init=False, repr=False,
                                                      compare=False)
    _lang_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def __post_init__(self):
        """
        Initialize optional phonetic resources after dataclass construction.
        
        Attempts to load phonetic spellings for the voice's language and, if a phonemizer was not provided, selects and assigns one based on the voice configuration.
        
        Notes:
        - If no phonetic spellings file is found for the configured language, the absence is ignored.
        """
        try:
            self.phonetic_spellings = PhoneticSpellings.from_lang(self.config.lang_code)
        except FileNotFoundError:
            pass

        # Name the voice by its model filename (e.g. "tdt-TL_joao"), not the
        # full HF snapshot path -- ``model_path`` is a cache path, not a
        # human-facing identifier.
        voice_name = Path(self.model_path).stem if self.model_path else "<voice>"

        # Phonemizer
        if self.phonemizer is None:
            # Fail fast (typed) if no scriptconv backend serves this voice's
            # language, instead of the voice loading fine and crashing mid
            # synthesis with an opaque ValueError once text is sent.
            check_lang_supported(
                voice_name,
                self.config.phonemizer_lang or self.config.lang_code,
                self.config.phoneme_type,
            )
            self.phonemizer = _voice_phonemizer(
                self.config.phoneme_type,
                self.config.alphabet,
                self.config.phonemizer_model,
                keep_punctuation=self.config.keep_punctuation,
            )

        # Engine adapter — auto-detect if not explicitly provided
        if self.adapter is None:
            try:
                self.adapter = get_adapter(adapter_name(self.config.engine))
            except KeyError:
                # A training-only engine is refused here; any other name probes the session.
                self.adapter = detect_engine(config={"engine": self.config.engine.value}, session=self.session)

        # Let the adapter set up engine-specific runtime state (e.g. Matcha
        # building its vocoder from config.engine_params).
        self.adapter.configure(self.config)
        self._provenance_thread = self._start_provenance_check(voice_name)

    def _start_provenance_check(self, voice_name: str) -> Optional[threading.Thread]:
        """Start :meth:`_check_provenance` in a daemon thread, or return None when there is nothing to check.

        The frontend is built here, on the load path as before. Only its
        ``identity()``, which can take seconds, runs in the thread, so the
        thread and a first synthesis never build the frontend twice. A frontend
        that fails to build is built again in the thread, which reports it.
        """
        if not self._has_provenance_block():
            return None
        try:
            frontend = self.frontend
        except Exception:
            frontend = None
        thread = threading.Thread(target=self._check_provenance, args=(voice_name, frontend),
                                  name=f"phoonnx-provenance-{voice_name}", daemon=True)
        thread.start()
        return thread

    def _provenance_block(self, name: Optional[str] = None) -> Tuple[Any, Optional[str]]:
        """The recorded identity of language *name* (default: the voice's language), and
        that language when the map holds it."""
        name = self._lang_entry(name or self.config.lang_code)
        if name is not None:
            return self.config.phonemizer_identity_by_lang[name], name
        return self.config.phonemizer_identity, None

    def _has_provenance_block(self, name: Optional[str] = None) -> bool:
        recorded = self._provenance_block(name)[0]
        return not (recorded is None or recorded == {} or self.config.alphabet == Alphabet.GRAPHEMES)

    def _check_provenance(self, voice_name: str, frontend: Optional[TextFrontend] = None,
                          lang: Optional[str] = None) -> None:
        """Warn when the running phonemizer differs from the one the voice was trained with.

        A load runs it in a background thread (:meth:`_start_provenance_check`)
        and never waits for it, so the warning comes when the thread ends. The
        first read of another language of the map runs it for that language
        (*lang*). A language of the map is compared with its entry and the
        frontend of that entry. The config's
        ``phonemizer_identity`` names the phonemizer of training. A field that
        differs from the running identity, by
        :meth:`PhonemizerIdentity.differs_from`, gives one warning. A block that
        cannot be read, or a running phonemizer that cannot name itself, gives
        one warning too. The voice loads in every case. A voice with no block
        (``phonemizer_identity`` ``None`` or ``{}``), or one whose engine reads
        text, is not checked.

        A block with no ``frontend`` was trained through the backend alone, so
        it is compared with the backend's identity. A block with a ``frontend``
        is compared with :meth:`TextFrontend.identity`.
        """
        if not self._has_provenance_block(lang):
            return
        recorded, name = self._provenance_block(lang)
        try:
            known = {field.name for field in dataclasses.fields(PhonemizerIdentity)}
            trained = PhonemizerIdentity(**{key: value for key, value in recorded.items() if key in known})
            if name is not None:
                frontend = self._lang_encoder(name).frontend
            elif frontend is None:
                frontend = self.frontend
            # identity() leaves the engine cache alone. An engine that runs for it, as
            # the tugaphone probe, runs in a child process, so it needs no lock against a synthesis.
            running = frontend.identity()
            if trained.frontend is None:
                # Preprocessing calls the backend directly and records no frontend version.
                running = frontend.backend.identity(running.lang)
        except Exception as err:
            key = "phonemizer_identity" if name is None else f"phonemizer_identity_by_lang[{name!r}]"
            LOG.warning(f"Voice {voice_name}: cannot compare {key} {recorded!r} "
                        f"with the running phonemizer ({err}). The voice loads without the check.")
            return
        differing = "; ".join(
            f"{name}: trained {getattr(trained, name)!r}, running {getattr(running, name)!r}"
            for name in trained.differs_from(running))
        if differing:
            of_lang = "" if name is None else f" for {name}"
            LOG.warning(f"Voice {voice_name} was trained with another phonemizer{of_lang}: {differing}. "
                        "The voice loads, but its pronunciation can differ from training.")

    def warmup(self) -> None:
        """
        Run one throwaway inference to pay ONNX Runtime's first-call kernel
        selection / graph optimization cost outside the first real request.

        Builds the smallest valid synthesis request (a single phoneme id)
        and routes it through the adapter's own ``synthesize`` (which calls
        ``build_feed_dict`` → ``session.run`` → ``parse_outputs``), so it
        exercises the exact same code path as a real call rather than
        hand-rolled input names. Adapters that cannot make sense of a
        minimal input (or that need extra state ``configure`` didn't set
        up) fail this quietly: warmup is an optimization, not a
        requirement, so any error is logged at debug level and swallowed.
        """
        try:
            request = AdapterSynthesisRequest(
                phoneme_ids=np.array([[1]], dtype=np.int64),
                phoneme_lengths=np.array([1], dtype=np.int64),
                speaker_id=0,
                language_id=0,
                params=dict(self._engine_defaults),
            )
            self.adapter.synthesize(request, self.session)
        except Exception as err:
            LOG.debug(
                f"warmup skipped for adapter '{type(self.adapter).__name__}': {err}"
            )

    @property
    def tokenizer(self) -> TTSTokenizer:
        """
        Return the tokenizer configured for this voice.
        
        Returns:
            TTSTokenizer: The TTSTokenizer instance from the voice configuration.
        """
        return self.config.tokenizer

    @staticmethod
    def load(
            model_path: Union[str, Path],
            config_path: Optional[Union[str, Path]] = None,
            vocab_path: Optional[Union[str, Path]] = None,
            tokenizer_config_path: Optional[Union[str, Path]] = None,
            phonemes_txt: Optional[str] = None,
            phoneme_map: Optional[str] = None,
            lang_code: Optional[str] = None,
            phoneme_type_str: Optional[str] = None,
            alphabet_str: Optional[str] = None,
            engine_params: Optional[Dict[str, Any]] = None,
            providers: Optional[Sequence[ProviderSpec]] = None,
            warmup: bool = False,
            phonemizer_lang: Optional[str] = None,
            threads: Optional[int] = None,
            frontend: Optional[Union[FrontendConfig, TextFrontend]] = None,
    ) -> "TTSVoice":
        """
        Load a TTS voice ONNX model and its configuration into a TTSVoice instance.
        
        Parameters:
            model_path (str | Path): Path to the ONNX voice model file.
            config_path (str | Path, optional): Path to the JSON voice configuration. If omitted, defaults to model_path + ".json".
                A voice with no config file raises :class:`~phoonnx.errors.VoiceLoadError`.
            phonemes_txt (str, optional): Path to a tokens file (``.txt`` or ``.json``) to override the config's phoneme list.
            phoneme_map (str, optional): Optional phoneme mapping specification or file path used to map phonemes (may be None).
            lang_code (str, optional): Language code to override or set in the loaded voice configuration.
            phonemizer_lang (str, optional): The language the phonemizer reads when it differs from
                ``lang_code``. Overrides the configuration's own.
            phoneme_type_str (str, optional): Phoneme type identifier to override the configuration (for example, "arpabet" or "ipa").
            alphabet_str (str, optional): Alphabet override to pass into the VoiceConfig during load.
            engine_params (dict, optional): Engine settings that win over the ``engine_params`` of the config.
                A path given here is used as written; a relative ``*_path`` in the config is relative
                to the config folder.
            providers (Sequence, optional): Ordered ONNX Runtime execution providers, e.g.
                ``["ROCMExecutionProvider", "CPUExecutionProvider"]``. When omitted, the
                ``PHOONNX_ONNX_PROVIDERS`` environment variable is used, falling back to
                auto-detecting the best provider the installed runtime offers. The resolved
                list also drives the auxiliary graphs an engine loads (vocoders, speaker
                encoders, ...).
            warmup (bool): Run a throwaway inference (see :meth:`TTSVoice.warmup`)
                before returning, so the first real ``synthesize`` call does not
                pay ONNX Runtime's first-call kernel-selection cost.
            threads (int, optional): Threads per graph operator in every session of the voice
                (``intra_op_num_threads``). When omitted, the ``PHOONNX_ORT_THREADS`` environment
                variable is used, falling back to ONNX Runtime's one thread per core.

        Returns:
            TTSVoice: A TTSVoice instance prepared with the loaded ONNX session and merged configuration.
        """
        if config_path is None:
            config_path = f"{model_path}.json"

        if not os.path.isfile(config_path):
            raise VoiceLoadError(f"No voice config at {config_path}; pass config_path to TTSVoice.load")
        with open(config_path, "r", encoding="utf-8") as config_file:
            config_dict = json.load(config_file)

        if config_dict.get("sounds"):  # a relative folder is one beside the config
            config_dict["sounds"] = os.path.join(os.path.dirname(os.path.abspath(config_path)), config_dict["sounds"])

        vocab_dict = {}
        tokenizer_dict = {}
        if vocab_path and os.path.isfile(vocab_path):
            with open(vocab_path, "r", encoding="utf-8") as vocab_file:
                vocab_dict = json.load(vocab_file)
            if tokenizer_config_path and os.path.isfile(tokenizer_config_path):
                with open(tokenizer_config_path, "r", encoding="utf-8") as tokenizer_file:
                    tokenizer_dict = json.load(tokenizer_file)
        resolved_providers = resolve_providers(providers)
        resolved_threads = resolve_threads(threads)

        model_path, config_params, streams = streaming_graphs(
            model_path, config_dict, os.path.dirname(os.path.abspath(config_path)), engine_params)
        if config_params:
            config_dict["engine_params"] = config_params

        session = make_session(model_path, providers=resolved_providers, threads=resolved_threads)

        # Auto-detect engine adapter from config + session
        adapter = get_adapter("vits_streaming") if streams else detect_engine(config=config_dict, session=session)

        # Engines load auxiliary graphs of their own (vocoders, speaker encoders, text encoders) on
        # these providers and threads. A caller key wins over them; they win over a config key.
        engine_params = dict(engine_params or {})
        engine_params.setdefault("providers", resolved_providers)
        if resolved_threads is not None:
            engine_params.setdefault("threads", resolved_threads)

        try:
            voice_config = VoiceConfig.from_dict(
                config_dict,
                vocab=vocab_dict,
                tokenizer_config=tokenizer_dict,
                alphabet=alphabet_str,
                tokens_txt=phonemes_txt,
                lang_code=lang_code,
                phonemizer_lang=phonemizer_lang,
                phoneme_type=phoneme_type_str,
                # an x-vits voice has a Piper config that names no engine
                engine=Engine.XVITS if isinstance(adapter, XVitsAdapter) else None,
                engine_params=engine_params,
            )
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise  # an unreadable tokens file, not a fault of the config
        except ValueError as e:
            raise ValueError(f"{config_path}: {e}") from e

        if "num_symbols" in config_dict:
            check_num_symbols(voice_config, adapter, config_path)

        voice = TTSVoice(
            config=voice_config,
            session=session,
            adapter=adapter,
            model_path=str(model_path),
        )
        if frontend is not None:
            voice = voice.with_frontend(frontend)
        if warmup:
            voice.warmup()
        return voice

    def with_frontend(self, frontend: Union[FrontendConfig, TextFrontend],
                      probe_text: Optional[str] = None) -> "TTSVoice":
        """A voice that reads text through *frontend*, and shares this voice's session, tokenizer and adapter.

        The new frontend must give the symbols this voice was trained on: the same
        alphabet, and the same choice to keep or drop punctuation. With *probe_text*,
        the new frontend phonemizes it, and every symbol must be in the voice
        vocabulary. A raw-text engine reads no symbols, so it skips the probe.
        Later phonemizer changes do not reach the new voice: its frontend stays fixed.

        Raises:
            FrontendMismatchError: the alphabet or the punctuation setting differs,
                or the probe gives a symbol that the vocabulary lacks.
        """
        if isinstance(frontend, FrontendConfig):
            frontend = TextFrontend(frontend)
        own = self.frontend
        for name, new, old in (("alphabet", frontend.backend.alphabet, own.backend.alphabet),
                               ("keep_punctuation", frontend.config.keep_punctuation,
                                own.config.keep_punctuation)):
            if new != old:
                raise FrontendMismatchError(f"the frontend gives {name} {new!r}, and the voice reads {old!r}")
        if probe_text and self.adapter.takes_symbols:
            tokenizer = copy.copy(self.tokenizer)
            tokenizer.not_found_characters = set()
            encoder = (self.adapter.make_encoder(self.config, frontend, tokenizer)
                       if isinstance(self.adapter, BaseOnnxAdapter)
                       else SymbolEncoder(frontend, tokenizer, final_marks_of(self.config)))
            for _ in encoder.encode(probe_text, SynthesisConfig()):
                pass
            if tokenizer.not_found_characters:
                raise FrontendMismatchError(
                    f"the frontend gives symbols that the voice vocabulary lacks: "
                    f"{sorted(tokenizer.not_found_characters)}")
        voice = copy.copy(self)
        voice.phonemizer = frontend.backend
        voice._pinned_frontend = frontend
        voice._encoder = None
        return voice

    @property
    def frontend(self) -> TextFrontend:
        """The text frontend that takes this voice's text to phonemes.

        It reads :attr:`phonemizer`. The phonemizer's ``normalizer`` becomes the
        frontend's normalisation hook, so it runs before diacritization, and the
        frontend reads a copy of the phonemizer without it. Every voice runs the
        hook. The frontend skips it for a backend that names ``normalize`` in its
        ``owned_stages``, because that backend normalises the text itself. Such a
        phonemizer has no ``normalizer``, so its frontend gets
        :func:`scriptconv.frontend.spoken_normalizer`, which reads only a ``<say-as>``.

        Assigning another phonemizer to :attr:`phonemizer`, as the Vosk voices
        do once their dictionary is known, reaches the frontend through
        :meth:`TextFrontend.with_backend`. A change to the phoneme type, the
        language, the text casing, or the phonemizer's ``keep_punctuation`` or
        ``normalizer`` builds a new frontend. The frontend applies the voice's
        ``text_casing`` after normalisation, as training did.
        """
        if self._pinned_frontend is not None:
            return self._pinned_frontend
        phonemizer = self.phonemizer
        key = (self.config.phoneme_type, self.config.lang_code, self.config.phonemizer_lang,
               self.config.text_casing, phonemizer.keep_punctuation, phonemizer.normalizer,
               self.correct_readings)
        if self._frontend is None or key != self._frontend_key:
            casing = None if self.config.text_casing == "ignore" else get_text_casing(self.config.text_casing)
            self._frontend = voice_frontend(phonemizer, self.config.lang_code, Stages(casing=casing),
                                            phonemizer_lang=self.config.phonemizer_lang,
                                            corrections=self._corrections(self.config.phoneme_type))
            self._frontend_key = key
        elif phonemizer is not self._frontend_phonemizer:
            self._frontend = self._frontend.with_backend(without_normalizer(phonemizer))
        self._frontend_phonemizer = phonemizer
        return self._frontend

    @property
    def encoder(self) -> Encoder:
        """The encoder that turns text into the ids this voice's engine reads.

        The adapter builds it with :meth:`BaseOnnxAdapter.make_encoder`. An object that is
        not a ``BaseOnnxAdapter`` gets a :class:`SymbolEncoder`. The encoder is built once and
        rebuilt when :attr:`frontend`, the tokenizer or the adapter is another object, so
        assigning another phonemizer, as the Vosk voices do, reaches it.
        """
        parts = (self.frontend, self.tokenizer, self.adapter)
        if self._encoder is None or any(new is not old for new, old in zip(parts, self._encoder_parts)):
            frontend, tokenizer, adapter = parts
            if isinstance(adapter, BaseOnnxAdapter):
                self._encoder = adapter.make_encoder(self.config, frontend, tokenizer)
            else:
                self._encoder = SymbolEncoder(frontend, tokenizer, final_marks_of(self.config))
            self._encoder_parts = parts
        return self._encoder

    def _with_voice_defaults(self, syn_config: SynthesisConfig) -> SynthesisConfig:
        """*syn_config* with the voice's own text settings where it sets none."""
        stages = syn_config.stages
        diacritize = stages.diacritize
        if diacritize is None:
            diacritize = self.config.add_diacritics
        return replace(syn_config, stages=replace(
            stages, diacritize=diacritize,
            diacritizer_model=stages.diacritizer_model or self.config.diacritizer_model))

    def phonemize(self, text: str, lang: Optional[str] = None) -> PhonemizedChunks:
        """
        Text to phonemes grouped by sentence, with no diacritizer.

        Inline ``[[phoneme]]`` blocks reach the output as written.

        :param text: Text to phonemize.
        :param lang: Language code to phonemize in; defaults to the voice's own
            ``lang_code``. Used to phonemize a cloning reference transcription in
            *its* language (which may differ from the target's).
        :return: List of phonemes for each sentence.
        """
        name = self._lang_entry(lang or self.config.lang_code)
        if name is None:
            return self.frontend.phonemize(text, Stages(diacritize=False, lang=lang))
        return self._lang_encoder(name).frontend.phonemize(text, Stages(diacritize=False, lang=name))

    def _iter_phonemes(
            self, text: str, src_alphabet: Alphabet, tgt_alphabet: Alphabet, stages: Stages,
    ) -> Iterable[Tuple[List[str], Dict[str, List[int]], Optional[str]]]:
        """Yield ``(phonemes, streams, text)`` per chunk of *text*, by whichever
        conversion its alphabet calls for. One job: getting phonemes.

        ``streams`` holds the per-symbol values a phonemizer gives beside its
        symbols, keyed by ``AdapterSynthesisRequest`` field, such as Shami's
        ``language_ids`` and dizione's ``stress``. Phonemic input carries none.
        The third element is the chunk's staged source text from
        ``Segment.text``; phonemic input has none, so it is None."""
        # Already-phonemic input: transcode to the model's alphabet through
        # scriptconv's graph (a no-op when src == tgt), then split.
        if src_alphabet != Alphabet.GRAPHEMES:
            try:
                text = DEFAULT_GRAPH.convert(text, src_alphabet.value, tgt_alphabet.value,
                                             lang=self.config.lang_code)
            except ValueError:
                LOG.debug("no conversion path %s -> %s; passing through", src_alphabet, tgt_alphabet)
            if (src_alphabet == Alphabet.ARPA and tgt_alphabet == Alphabet.IPA
                    and isinstance(self.tokenizer, TTSTokenizer)):
                text = _respell_rhotics(text, self.tokenizer.vocabulary.char2idx,
                                        self.config.phoneme_type)
            for phonemes in _phonemic_chunks(text, tgt_alphabet):
                yield phonemes, {}, None
            return

        # Graphemes: the text frontend reads the whole text, then yields one chunk at a time.
        for segment in self.frontend.segments(text, stages):
            yield list(segment.phonemes), {name: list(values) for name, values in segment.streams.items()
                                           if name in SIDE_STREAMS}, segment.text

    @property
    def _voice_name(self) -> str:
        return Path(self.model_path).stem if self.model_path else "<voice>"

    def _inline_blocks(self, text: str, alphabet: Optional[Alphabet]) -> str:
        """*text* with each ``[[...]]`` block in the voice's *alphabet*, or with the blocks left out.

        A block holds IPA. An adapter that takes no symbols has no input for it, so
        the blocks are left out with one warning. For any other voice, a block is
        converted from IPA to *alphabet* where scriptconv has a path, and kept as
        written where it has none. ARPA symbols have more than one character, and the
        frontend adds a block one character at a time, so an ARPA voice keeps the IPA.
        """
        blocks = INLINE_BLOCK.findall(text)
        if not blocks:
            return text
        if not self.adapter.takes_symbols:
            LOG.warning("Voice %s takes no symbol input: skipping the inline blocks %s", self._voice_name,
                        ["[[%s]]" % block for block in blocks])
            return _SKIPPED_BLOCKS.sub(_gap, text).strip()
        if alphabet in (None, Alphabet.IPA, Alphabet.ARPA):
            return text

        def convert(block: "re.Match[str]") -> str:
            try:
                symbols = DEFAULT_GRAPH.convert(block[1], Alphabet.IPA.value, alphabet.value,
                                                lang=self.config.lang_code)
            except ValueError:
                return block[0]
            return f"[[{symbols}]]"

        return INLINE_BLOCK.sub(convert, text)

    def prepare(self, text: str, config: Optional[SynthesisConfig] = None) -> Iterator[Utterance]:
        """Turn *text* into model input: one :class:`Utterance` per engine call.

        This is the text half of :meth:`synthesize`. It applies the phonetic
        spellings and reads the text through :attr:`frontend` with the stages of
        *config*. :attr:`encoder` turns each chunk into ids, a sentence unless
        ``config.stages.chunk`` names another size. Input in a phonemic alphabet
        (``config.input_alphabet``) is converted to the voice's alphabet, is not
        phonemized, and goes to ``encoder.encode_symbols``.

        The method is a generator, so the second chunk is read only after
        the caller has rendered the first. An utterance with no ids is not
        yielded.

        :param text: The text to read.
        :param config: The synthesis settings. Only the text settings apply.
        :raises ValueError: If ``config.language`` is a code that a
            multilingual voice does not speak.
        """
        config = self._with_voice_defaults(config or SynthesisConfig())
        # An unknown language code fails here, before the phonemizer reads it.
        language_id = self._language_id(config.language)
        if language_id is None and config.input_alphabet in (None, Alphabet.GRAPHEMES):
            # Plain text with no language is read in the voice's own language. Phonemic
            # input keeps None: id 0 of a multi-language model is its IPA mode.
            language_id = spoken_lang_id(self.config.lang_id_map, self.config.lang_code)
        encoder = self.encoder
        if (self.config.phonemizer_identity_by_lang and language_id == 0
                and config.input_alphabet in (None, Alphabet.GRAPHEMES)):
            # id 0 of a multi-language model reads IPA: no phonemizer
            config = replace(config, input_alphabet=Alphabet.IPA)
        elif (name := self._lang_entry(language_id)) is not None:
            encoder = self._lang_encoder(name)
            config = replace(config, stages=replace(stages_of(config), lang=name))
        for utterance in self._read(text, config, encoder):
            yield replace(utterance, language_id=language_id)

    def _lang_entry(self, language: Optional[Union[int, str]]) -> Optional[str]:
        """The key of the ``phonemizer_identity_by_lang`` entry that reads *language*, an id or
        a code. None when the phonemizer of the voice reads it."""
        entries = self.config.phonemizer_identity_by_lang
        if not entries or self.adapter.READS_TEXT is True:
            return None
        ident = spoken_lang_id(self.config.lang_id_map, language) if isinstance(language, str) else language
        return next((code for code, i in self.config.lang_id_map.items() if i == ident and code in entries), None)

    def _corrections(self, phoneme_type: PhonemeType) -> Any:
        """The corrections of the readings of *phoneme_type*: those of eSpeak with :attr:`correct_readings`, else none."""
        if not self.correct_readings or phoneme_type != PhonemeType.ESPEAK:
            return None
        try:
            from scriptconv.frontend import espeak_corrections
        except ImportError as e:
            raise ImportError("correct_readings needs a scriptconv with espeak_corrections") from e
        return espeak_corrections()

    @staticmethod
    def _corrects(frontend: TextFrontend) -> bool:
        """True when *frontend* corrects the readings of its phonemizer."""
        return getattr(frontend.config, "corrections", None) is not None

    def _lang_encoder(self, name: str) -> Encoder:
        """The encoder that reads language *name* through the phonemizer of its
        ``phonemizer_identity_by_lang`` entry. One phonemizer serves each entry, until
        :attr:`correct_readings` changes for an entry of eSpeak."""
        with self._lang_lock:
            entry = self.config.phonemizer_identity_by_lang[name]
            corrects = self.correct_readings and PhonemeType(entry["backend"]) == PhonemeType.ESPEAK
            encoder = self._lang_encoders.get(name)
            if encoder is None or corrects != self._corrects(encoder.frontend):
                phonemizer = _voice_phonemizer(PhonemeType(entry["backend"]), self.config.alphabet,
                                               self.config.phonemizer_model,
                                               keep_punctuation=self.config.keep_punctuation)
                casing = None if self.config.text_casing == "ignore" else get_text_casing(self.config.text_casing)
                frontend = voice_frontend(phonemizer, name, Stages(casing=casing), phonemizer_lang=entry["lang"],
                                          corrections=self._corrections(PhonemeType(entry["backend"])))
                encoder = self.adapter.make_encoder(self.config, frontend, self.tokenizer)
                self._lang_encoders[name] = encoder
                if name != self._lang_entry(self.config.lang_code) and name not in self._lang_checks:
                    # The load checks the voice's own language; another language is checked at its first read.
                    thread = threading.Thread(target=self._check_provenance,
                                              args=(self._voice_name, None, name),
                                              name=f"phoonnx-provenance-{self._voice_name}-{name}",
                                              daemon=True)
                    self._lang_checks[name] = thread
                    thread.start()
            return encoder

    def _read(self, text: str, config: SynthesisConfig, encoder: Encoder) -> Iterator[Utterance]:
        """The utterances of :meth:`prepare`, with no language id."""
        LOG.debug("text=%s", text)
        spoken = text
        if self.phonetic_spellings and config.phonetic_spellings:
            spoken = self.phonetic_spellings.apply(spoken)

        src_alphabet = config.input_alphabet if config.input_alphabet is not None else Alphabet.GRAPHEMES
        if src_alphabet == Alphabet.GRAPHEMES:
            spoken = self._inline_blocks(pause_at_line_breaks(spoken), self.config.alphabet)
            if self.adapter.READS_TEXT is True:
                yield from self.adapter.read_text(spoken, self, config, stages_of(config))
            else:
                yield from encoder.encode(spoken, config)
            return

        if not self.adapter.takes_symbols:
            LOG.warning("Voice %s takes no symbol input: phonetic input in %s is not supported",
                        self._voice_name, src_alphabet.value)
        for symbols, _, _ in self._iter_phonemes(spoken, src_alphabet, self.config.alphabet,
                                                 stages_of(config)):
            if symbols:
                utterance = self.encoder.encode_symbols(symbols, config)
                if utterance.ids:
                    yield utterance

    def _load_super_resolution(self, syn_config: SynthesisConfig):
        """
        Lazily load the audio super-resolution engine when enabled in ``syn_config``.

        Reads ``syn_config.audio.super_resolution`` (a bool) and
        ``syn_config.audio.super_resolution_model`` (the ``audiosronnx`` engine name).
        Disabled — the default — is a strict no-op: ``audiosronnx`` is never imported
        and synthesis is untouched. When explicitly enabled, ``audiosronnx`` is
        imported lazily and each named engine is loaded once and cached on the
        instance; a missing install raises a clear ImportError naming the extra rather
        than silently downgrading a feature the caller asked for.

        Returns:
            The loaded SR engine, or None when disabled.
        """
        if not syn_config.audio.super_resolution:
            return None
        name = syn_config.audio.super_resolution_model or "novasr"
        engine = self._sr_engines.get(name)
        if engine is not None:
            return engine
        try:
            from audiosronnx import load_sr
        except ImportError as e:
            raise ImportError(
                "audio.super_resolution is enabled but 'audiosronnx' is not installed; "
                "install it with `pip install phoonnx[audiosr]` (or set "
                "audio.super_resolution=False)") from e

        with self._sr_lock:
            engine = self._sr_engines.get(name)
            if engine is None:
                engine = self._sr_engines[name] = load_sr(engine=name)
                LOG.info(f"Audio super-resolution enabled (engine={name}); "
                         "output will be upscaled to 48 kHz")
        return engine

    @staticmethod
    def _maybe_upscale(audio: np.ndarray, run: Optional[_SuperResolutionRun], in_sr: int):
        """
        Upscale ``audio`` via the super-resolution engine of ``run``, if one is loaded.

        Returns ``(audio, sample_rate)`` — untouched when ``run`` is None or has been
        turned off, and the upscaled audio together with the rate the engine reports
        otherwise, so the caller always emits a sample rate that matches the samples
        it got. When the engine raises before any chunk of the call was upscaled, the
        stage is off for the rest of the call and the whole stream keeps the native
        rate. When it raises after an upscaled chunk, the error propagates: the
        stream would otherwise hold two rates.
        """
        if run is None or run.engine is None or run.failed:
            return audio, in_sr
        try:
            up, out_sr = run.engine.upscale(audio, in_sr)
        except Exception as exc:
            if run.upscaled:
                LOG.error(f"Super-resolution failed ({exc}) after an upscaled chunk")
                raise
            run.failed = True
            LOG.warning(f"Super-resolution failed ({exc}); this call keeps the native "
                        f"{in_sr} Hz rate")
            return audio, in_sr
        run.upscaled = True
        return up.astype(np.float32), out_sr

    def _load_voice_conversion(
            self, syn_config: SynthesisConfig) -> Optional[_VoiceConversion]:
        """
        Lazily build the ``voiceclonnx`` cloner for ``syn_config.audio.voice_conversion``.

        Disabled — no reference, the default — is a strict no-op:
        ``voiceclonnx`` is never imported and synthesis is untouched. When enabled,
        the cloner and its materialized reference WAV are cached as one
        :class:`_VoiceConversion`, so repeated calls naming the same target speaker
        do not reload the ONNX sessions. The object is handed to the caller, which
        holds it for the whole of its synthesis; a later call for a different
        speaker replaces the cache slot without disturbing it.

        The reference is normalised by
        :func:`phoonnx.reference_audio.load_reference_audio`, the same guarded
        loader ``reference`` uses, so URLs are fetched under its address and
        size limits and non-WAV clips are decoded rather than handed to voiceclonnx
        raw. The cache is keyed on the resulting *samples*, not on the path or URL
        that produced them, because a path is not a stable identity for a
        recording: a reference rewritten in place under the same name is a
        different speaker, and serving the previous one would be a wrong answer.
        The cost of that is reading, and for a URL fetching, the reference once per
        call. :meth:`synthesize_ssml` calls this once and hands the result to each piece.

        A missing install raises an ImportError naming the extra. A missing or
        unreadable reference raises rather than degrading: skipping the conversion
        would emit the *source* speaker, which is a wrong answer, not a
        reduced-quality one.

        Returns:
            The :class:`_VoiceConversion` to convert with, or None when disabled.
        """
        target = syn_config.audio.voice_conversion
        ref = None if target is None else target.audio
        if ref is None:
            return None

        engine = syn_config.audio.voice_conversion_engine or "openvoice"
        if isinstance(ref, (str, Path)) and not str(ref).lower().startswith(
                ("http://", "https://")) and not os.path.isfile(str(ref)):
            raise FileNotFoundError(
                f"audio.voice_conversion points at no readable file: {str(ref)!r}")

        audio, sr = load_reference_audio(ref)
        key = (engine, hashlib.sha1(audio.tobytes()).hexdigest(), int(sr))
        cached = self._vc
        if cached is not None and cached[0] == key:
            return cached[1]

        try:
            from voiceclonnx import VoiceCloner
        except ImportError as e:
            raise ImportError(
                "audio.voice_conversion is set but 'voiceclonnx' is not installed; "
                "install it with `pip install phoonnx[vc]` (or set "
                "audio.voice_conversion=None)") from e

        cloner = VoiceCloner(engine=engine)
        fd, ref_path = tempfile.mkstemp(prefix="phoonnx_vc_ref_", suffix=".wav")
        os.close(fd)
        try:
            _write_wav(ref_path, audio, sr)
        except BaseException:
            _unlink(ref_path)
            raise

        conversion = _VoiceConversion(cloner, ref_path)
        self._vc = (key, conversion)
        LOG.info(f"Voice conversion enabled (engine={engine}); output will be "
                 f"converted to the reference speaker at {cloner.sample_rate} Hz")
        return conversion

    @staticmethod
    def _maybe_convert(audio: np.ndarray, vc: Optional[_VoiceConversion],
                       in_sr: int) -> Tuple[np.ndarray, int]:
        """``(audio, sample_rate)`` converted to the target speaker, or as given when *vc* is None.

        Per chunk, which is safe because voiceclonnx engines keep no state across calls.
        A chunk under 0.3 s is too short for the content encoders: it is only resampled
        to the cloner rate, so the stream keeps one rate. A conversion failure raises,
        because the source speaker is a wrong answer, not a degraded one.
        """
        if vc is None:
            return audio, in_sr
        if audio.size < int(0.3 * in_sr):
            LOG.debug("chunk too short for voice conversion; resampling to the cloner rate")
            target = vc.cloner.sample_rate
            return audio_fx.resample_rate(audio, in_sr, target), target

        tmpdir = tempfile.mkdtemp(prefix="phoonnx_vc_")
        try:
            src = os.path.join(tmpdir, "src.wav")
            dst = os.path.join(tmpdir, "out.wav")
            _write_wav(src, audio, in_sr)
            vc.cloner.clone_voice(src, vc.ref_path, dst)
            return load_reference_audio(dst)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def synthesize(
            self,
            text: str,
            syn_config: Optional[SynthesisConfig] = None,
            include_alignments: bool = False,
            *,
            _sr_run: Optional[_SuperResolutionRun] = None,
            _vc: Optional[_VoiceConversion] = None,
            _join: Optional[_Join] = None,
    ) -> Iterable[AudioChunk]:
        """One float32 mono AudioChunk per sentence: :meth:`render` over :meth:`prepare`.

        The voice conversion and super-resolution of *syn_config* load once per call.
        With *include_alignments*, each chunk also carries ``phoneme_id_samples`` and
        ``phoneme_alignments`` when the model exposes durations; the audio is the same
        either way, and both fields stay ``None`` when it does not.

        With ``syn_config.audio.pauses``, the silence at each punctuation mark has the length that
        :mod:`phoonnx.pauses` gives it, and a chunk starts with the silence after the sentence before it.
        """
        syn_config = self._resolve_reference(syn_config or SynthesisConfig())
        # Loaded before the text is read, so a missing extra or reference fails first.
        if syn_config.audio.expression and _join is None and syn_config.input_alphabet in (None, Alphabet.GRAPHEMES):
            self._language_id(syn_config.language)  # a language that the voice does not speak is refused as without expression
            whole = [Piece(text, self._text_lang(syn_config))]
            pieces = dramatized(whole, whole[0].lang, self._sound_length(syn_config))
            if pieces != whole:
                yield from self.synthesize_ssml(text, syn_config, include_alignments=include_alignments, _pieces=pieces)
                return
        sr_run = _sr_run or _SuperResolutionRun(self._load_super_resolution(syn_config))
        vc = _vc or self._load_voice_conversion(syn_config)
        join = _join or _Join(pauses_for(syn_config.audio.pauses, text))
        if join.pauses is not None and syn_config.input_alphabet in (None, Alphabet.GRAPHEMES):
            yield from self._paused(text, syn_config, include_alignments, sr_run, vc, join)
            return
        for utterance in self.prepare(text, syn_config):
            yield self._render(utterance, syn_config, include_alignments, sr_run, vc)

    @cached_property
    def sounds(self) -> Optional[Sounds]:
        """The laughs, sobs and other sounds of the voice, from the folder that its config names."""
        folder = getattr(self.config, "sounds", None)
        return Sounds(folder) if folder and isinstance(folder, str) else None

    def _sound_length(self, config: SynthesisConfig) -> Callable[[str], Optional[int]]:
        """The length in milliseconds of each sound that a call can play. A cloned or converted voice has none:
        they are in the timbre of this voice."""
        if self.sounds is None or config.reference is not None or config.audio.voice_conversion is not None:
            return lambda _name: None
        return self.sounds.length_ms

    def _text_lang(self, config: SynthesisConfig) -> str:
        """The language of the text of a call that gives no markup: the one it asks for, else the voice's."""
        asked = config.language if self.takes_language(config.language) else None
        if isinstance(asked, int):  # an id of lang_id_map: the markup reads codes
            asked = next(code for code, ident in self.config.lang_id_map.items() if ident == asked)
        return asked or self.config.lang_code

    def _paused(self, text: str, config: SynthesisConfig, include_alignments: bool, sr_run: _SuperResolutionRun,
                vc: Optional[_VoiceConversion], join: _Join) -> Iterator[AudioChunk]:
        """:meth:`synthesize` with the pauses of *join*: the silence at each mark has the length it asks for.

        The silence between two sentences is at the start of the second one, so a chunk never waits for the next."""
        pauses = join.pauses
        if pauses.pace != 1.0:
            length = config.length_scale if config.length_scale is not None else self._voice_length_scale()
            config = replace(config, length_scale=length / pauses.pace)
        if _runs_on(text):
            join.runs_on()
        lead = _LEADING_MARK.match(text)
        if lead:  # "<emphasis>oui</emphasis>, puis": the mark belongs to the words before it
            for kind in marks_of(lead[0] + " "):
                join.at_least(getattr(pauses, kind, 0))
            text = text[lead.end():]
        for passage in passages(text):
            kind = ""
            # Only the corrections of the readings know the mark of a line of verse.
            words = passage.text if self.correct_readings else passage.text.replace(VERSE_LINE_END, "")
            ended: Optional[Tuple[np.ndarray, int, str]] = None
            for utterance, last in _with_last(self.prepare(words, config)):
                if ended:
                    join.at_least(_stop_ms(*ended, pauses, utterance.text))
                chunk = self._render(utterance, config, True, sr_run, vc)
                chunk = self._with_pauses(chunk, utterance, pauses, include_alignments)
                kind = end_of(utterance.text, chunk.phonemes)
                if last:
                    kind = end_of(passage.text, ())
                chunk = self._joined(chunk, join, trailing=not kind and join.shared and (last or _is_known(utterance)))
                yield chunk
                audio, rate = np.asarray(chunk.audio_float_array), chunk.sample_rate
                join.follows(edges(audio, rate)[1] / rate)
                ended = (audio, rate, kind) if kind else None
            if ended:
                join.at_least(_stop_ms(*ended, pauses))
                if kind in ("question", "exclamation") and not passage.after:
                    join.aside = between(audio, rate, "aside", pauses) / rate
            if passage.after:
                # A blank line after "langage :" sets the words apart, and the sentence goes on.
                join.at_least(getattr(pauses, passage.after if kind in SENTENCE_ENDS else "line"))

    def _joined(self, chunk: AudioChunk, join: _Join, trailing: bool = False) -> AudioChunk:
        """*chunk* with the silence that *join* owes at its start, and a breath in it when the pauses have one.

        With *trailing* the silence at the end goes: the words go on in the next piece."""
        rate = chunk.sample_rate
        audio = np.asarray(chunk.audio_float_array, dtype=np.float32)
        first, last = edges(audio, rate)
        cut = max(0, last - rate * 3 // 100) if trailing else 0
        join.paid(first / rate)
        silence = np.zeros(int(join.owed * rate), dtype=np.float32)
        breath = join.pauses.breath if join.pauses is not None else 0.0
        seconds = (len(audio) - first - last) / rate
        if breath and join.owed >= _BREATH_ROOM_S and seconds + join.spoken > _BREATH_AFTER_S:
            sound = audio_fx.breath(rate, _BREATH_MS, breath, seed=len(audio))
            at = len(silence) - len(sound) - rate * 6 // 100
            silence[at:at + len(sound)] = sound
            join.spoken = 0.0
        join.spoken += seconds
        if not len(silence) and not cut:
            return chunk
        samples, alignments = chunk.phoneme_id_samples, chunk.phoneme_alignments
        if samples is not None and len(samples):
            samples = np.asarray(samples).copy()
            samples[0] += len(silence)
            samples = _without_end(samples, cut)
        if alignments:
            alignments = list(alignments)
            alignments[0] = replace(alignments[0], num_samples=alignments[0].num_samples + len(silence))
            counts = _without_end([alignment.num_samples for alignment in alignments], cut)
            alignments = [replace(alignment, num_samples=int(count)) for alignment, count in zip(alignments, counts)]
        return replace(chunk, audio_float_array=np.concatenate([silence, audio[:len(audio) - cut]]),
                       phoneme_id_samples=samples, phoneme_alignments=alignments,
                       _audio_int16_array=None, _audio_int16_bytes=None)

    def _with_pauses(self, chunk: AudioChunk, utterance: Utterance, pauses: Pauses, keep: bool) -> AudioChunk:
        """*chunk* with the silence of *pauses* at each mark inside the sentence.

        The duration of each id says where a mark is. For a voice that gives none, :func:`phoonnx.pauses.heard` finds
        the silences that the marks left. The durations and the alignments leave the chunk unless *keep* is set."""
        samples = chunk.phoneme_id_samples
        dropped = {} if keep else {"phoneme_id_samples": None, "phoneme_alignments": None}
        tokenizer = self.config.tokenizer
        vocabulary = tokenizer.vocabulary if tokenizer is not None else None
        audio = np.asarray(chunk.audio_float_array, dtype=np.float32)
        if samples is None and utterance.text and audio.ndim == 1:
            paused, _ = widen(audio, chunk.sample_rate, heard(audio, chunk.sample_rate, utterance.text, pauses), pauses)
            return replace(chunk, audio_float_array=paused, _audio_int16_array=None, _audio_int16_bytes=None, **dropped)
        if samples is None or vocabulary is None or len(samples) != len(chunk.phoneme_ids) or audio.ndim != 1:
            return replace(chunk, **dropped) if dropped else chunk
        silent = {tokenizer.blank_id, vocabulary.bos_id, vocabulary.eos_id}
        symbols = [None if i in silent else vocabulary.idx2char.get(i, "?") for i in chunk.phoneme_ids]
        kinds = iter(kinds_of([s for s in symbols if s in MARK_SYMBOLS], utterance.text))
        # The durations of an engine can sum to a little less or more than its audio.
        scale = len(audio) / max(1, int(np.sum(samples)))
        ends = np.cumsum(samples) * scale
        spans, owners, start, open_ = [], [], 0, None
        for index, symbol in enumerate(symbols):
            if symbol in MARK_SYMBOLS:
                kind = next(kinds)
                if open_ is None or getattr(pauses, kind, 0) > getattr(pauses, open_[0], 0):
                    open_ = (kind, index)
            elif symbol is not None and not symbol.isspace():
                begins = int(ends[index - 1]) if index else 0
                if open_ is not None and start:
                    spans.append((open_[0], start, begins))
                    owners.append(open_[1])
                open_, start = None, int(ends[index])
        audio, changes = widen(audio, chunk.sample_rate, spans, pauses)
        if keep and any(size for _, size in changes):
            samples = _changed(np.asarray(samples), scale, changes, owners)
            dropped = {"phoneme_id_samples": samples, "phoneme_alignments": self._as_written(
                self._reconstruct_alignments(
                    list(chunk.phoneme_ids), samples, vocabulary.idx2char, tokenizer.blank_id, vocabulary.bos_id,
                    vocabulary.eos_id), utterance)}
        return replace(chunk, audio_float_array=audio, _audio_int16_array=None, _audio_int16_bytes=None, **dropped)

    def stream(self, text: str, config: Optional[SynthesisConfig] = None) -> Iterator[AudioChunk]:
        """Synthesize *text* and yield its audio as the engine makes it.

        An engine with ``synthesize_stream`` yields parts of a sentence, and any other
        engine one chunk per sentence. The parts join to the audio of :meth:`synthesize`.
        Peak normalisation, a loudness target, pauses (``audio.pauses``), ``audio.expression``, voice conversion and super-resolution need
        the whole sentence, so with any of them on each sentence is one chunk. The first
        part of a sentence carries its phonemes and ids.
        """
        config = self._resolve_reference(config or SynthesisConfig())
        sr_run = _SuperResolutionRun(self._load_super_resolution(config))
        vc = self._load_voice_conversion(config)
        if config.audio.expression or pauses_for(config.audio.pauses, text) is not None:
            yield from self.synthesize(text, config, _sr_run=sr_run, _vc=vc)
            return
        whole_sentence = (config.audio.normalize or config.audio.target_loudness is not None
                          or sr_run.engine is not None or vc is not None
                          or self._pace_stretch(config) != 1.0)
        for utterance in self.prepare(text, config):
            if whole_sentence:
                yield self._render(utterance, config, False, sr_run, vc)
                continue
            phonemes, ids = list(utterance.symbols or []), list(utterance.ids)
            request = self._request(utterance.ids, self._with_params(config, utterance),
                                    utterance.streams, utterance.text)
            for part in self.adapter.synthesize_stream(request, self.session):
                yield AudioChunk(sample_rate=self.config.sample_rate, sample_width=2,
                                 sample_channels=1, audio_float_array=self._level(part.audio, config),
                                 phonemes=phonemes, phoneme_ids=ids)
                phonemes, ids = [], []

    def render(self, utterance: Utterance, config: Optional[SynthesisConfig] = None, *,
               alignments: bool = False) -> AudioChunk:
        """Turn one :class:`Utterance` into audio: the audio half of :meth:`synthesize`.

        The engine reads the ids and streams of *utterance* with the engine
        settings of *config*. The audio is then levelled, scaled by
        ``config.audio.volume`` and clipped to [-1, 1]. Voice conversion and
        super-resolution run last, when *config* asks for them, and the chunk
        reports the sample rate that they give.

        :param utterance: An utterance from :meth:`prepare`, or one built by the
            caller with ids for this voice.
        :param config: The synthesis settings. The text settings do not apply.
        :param alignments: As ``include_alignments`` in :meth:`synthesize`.
        :return: One chunk, also when the model gives no durations.
        """
        config = self._resolve_reference(config or SynthesisConfig())
        return self._render(utterance, config, alignments,
                            _SuperResolutionRun(self._load_super_resolution(config)),
                            self._load_voice_conversion(config))

    def _render(self, utterance: Utterance, syn_config: SynthesisConfig, include_alignments: bool,
                sr_run: _SuperResolutionRun, vc: Optional[_VoiceConversion]) -> AudioChunk:
        """:meth:`render` with the super-resolution engine and the voice conversion already loaded."""
        # Special-token ids for alignment reconstruction, read only when alignments are requested.
        _idx2char: dict = {}
        _blank_id = _bos_id = _eos_id = None
        if include_alignments:
            _tok = self.config.tokenizer
            _vocab = _tok.vocabulary if _tok is not None else None
            if _vocab is not None:
                _idx2char = _vocab.idx2char
                _blank_id = _tok.blank_id
                _bos_id = _vocab.bos_id
                _eos_id = _vocab.eos_id
            else:  # BPE-style tokenizers have no vocabulary: no alignments, no error
                include_alignments = False

        syn_config = self._with_params(syn_config, utterance)
        factor = self._pace_stretch(syn_config)
        engine_config = syn_config
        if factor != 1.0 and self.adapter.PACE_CONTROL:
            # The stretch is the whole change of pace: the engine speaks at the voice's own.
            engine_config = replace(syn_config, length_scale=None, extra={
                key: value for key, value in syn_config.extra.items() if key != "length_scale"})
        audio, phoneme_id_samples = self._infer(
            utterance.ids, engine_config, include_alignments, utterance.streams,
            text=utterance.text)

        mono = np.squeeze(np.asarray(audio, dtype=np.float32))
        if factor != 1.0 and mono.ndim <= 1:  # a stretch is for one channel of samples
            mono = mono.reshape(-1)
            stretched = audio_fx.time_stretch(mono, factor, self.config.sample_rate)
            if phoneme_id_samples is not None:
                phoneme_id_samples = _stretched_counts(phoneme_id_samples,
                                                       len(stretched) / max(1, mono.size))
            audio = stretched

        audio = self._level(audio, syn_config)

        # VC and SR each change the rate of the samples, so the chunk must
        # report the rate that came back with them, not the voice's native one
        spoken = np.size(audio)
        audio, chunk_sr = self._maybe_convert(
            audio, vc, self.config.sample_rate)
        audio, chunk_sr = self._maybe_upscale(audio, sr_run, chunk_sr)
        if phoneme_id_samples is not None and np.size(audio) != spoken:
            # The counts are samples of the audio that leaves, as sample_rate is.
            phoneme_id_samples = _stretched_counts(phoneme_id_samples, np.size(audio) / max(1, spoken))

        ids = list(utterance.ids)
        phoneme_alignments = self._as_written(self._reconstruct_alignments(
            ids, phoneme_id_samples,
            _idx2char, _blank_id, _bos_id, _eos_id,
        ), utterance) if phoneme_id_samples is not None else None

        return AudioChunk(
            sample_rate=chunk_sr,
            sample_width=2,
            sample_channels=1,
            audio_float_array=audio,
            phonemes=list(utterance.symbols or []),
            phoneme_ids=ids,
            phoneme_id_samples=phoneme_id_samples,
            phoneme_alignments=phoneme_alignments,
        )

    def _voice_length_scale(self) -> Any:
        """The voice's own length scale, the one a call's is measured against: the voice's
        ``engine_params``, then its ``inference`` block, then the engine's default, then 1.
        It is the order in which :meth:`_request` merges them."""
        for value in (self.config.engine_params.get("length_scale"), self.config.length_scale,
                      self._engine_defaults.get("length_scale")):
            if value is not None:
                return value
        return 1.0

    def _pace_stretch(self, syn_config: SynthesisConfig) -> float:
        """How much ``audio.stretch_pace`` stretches this call's audio (1.0: not at all).

        Only an engine without pace control, or one that sets ``PACE_BY_STRETCH``, is
        stretched, and the latter not when the call names the engine's own speed key. The
        factor is the call's length scale (``extra`` first, then ``length_scale``) over the
        voice's own (:meth:`_voice_length_scale`), within 0.5 to 2.
        """
        if not syn_config.audio.stretch_pace:
            return 1.0
        if self.adapter.PACE_CONTROL and (
                not self.adapter.PACE_BY_STRETCH
                or any(key in syn_config.extra for key in self.adapter.length_scale_params(1.0))):
            return 1.0
        call = syn_config.extra.get("length_scale", syn_config.length_scale)
        if call is None:
            return 1.0
        try:
            factor = float(call) / float(self._voice_length_scale())
        except (TypeError, ValueError, ZeroDivisionError):
            return 1.0
        if not np.isfinite(factor) or factor <= 0 or abs(factor - 1.0) < 1e-3:
            return 1.0
        return min(2.0, max(0.5, factor))

    @staticmethod
    def _with_params(syn_config: SynthesisConfig, utterance: Utterance) -> SynthesisConfig:
        """*syn_config* with the language id of *utterance* where the call names none, and its params joined to ``extra``."""
        if syn_config.language is None and utterance.language_id is not None:
            syn_config = replace(syn_config, language=utterance.language_id)
        if not utterance.params:
            return syn_config
        return replace(syn_config, extra={**syn_config.extra, **utterance.params})

    @cached_property
    def _engine_defaults(self) -> Mapping[str, Any]:
        """The adapter's default params, which are fixed once the adapter is configured."""
        return MappingProxyType(self.adapter.default_params())

    def _level(self, audio: np.ndarray, syn_config: SynthesisConfig) -> np.ndarray:
        """The engine's *audio* levelled, scaled by ``syn_config.audio.volume`` and clipped to [-1, 1].

        The adapter's ``output_gain`` for the parameters of the call also scales it.

        Raises :class:`NonFiniteAudioError` when the engine returned NaN or inf, which
        the int16 cast would write as silence.
        """
        if not np.isfinite(audio).all():
            raise NonFiniteAudioError(self.model_path or "<voice>")
        audio = level_audio(audio, syn_config, self.config.sample_rate)
        volume = syn_config.audio.volume
        if isinstance(self.adapter, BaseOnnxAdapter):
            volume *= self.adapter.output_gain({**self.config.engine_params, **syn_config.extra})
        if volume == 1.0:
            return np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)
        # A new array, so the clip writes into it. asarray: a 0-d audio times a float is a scalar.
        scaled = np.asarray(audio * volume)
        np.clip(scaled, -1.0, 1.0, out=scaled)
        return scaled.astype(np.float32, copy=False)

    def _alignment_model_path(self) -> Optional[Path]:
        """Where this voice's alignment-patched model is cached, if it has one."""
        if not self.model_path:
            return None
        return alignment_model_path(self.model_path)

    def _ensure_alignment_session(self) -> Optional[onnxruntime.InferenceSession]:
        """At-most-once, best-effort attempt to retrofit a duration output onto
        this voice's model.

        Returns an alternate session with the duration tensor exposed as an
        extra output, or ``None`` when this model cannot produce one. The
        outcome — including the negative one — is cached on the instance, so
        the surgery in :mod:`phoonnx.alignment` is attempted at most once per
        voice.
        """
        if self._alignment_session is not UNSET:
            return self._alignment_session

        if not self.model_path:
            LOG.debug("no alignment output: this voice's model_path is "
                      "unknown, cannot retrofit one")
            result = None
        else:
            try:
                providers = self.session.get_providers()
                threads = self.session.get_session_options().intra_op_num_threads
            except Exception:
                providers = threads = None
            result = ensure_alignment_session(self.model_path, providers, threads)

        self._alignment_session = result
        return result

    @staticmethod
    def _reconstruct_alignments(
            phoneme_ids: List[int],
            phoneme_id_samples: np.ndarray,
            idx2char: dict,
            blank_id: Optional[int],
            bos_id: Optional[int],
            eos_id: Optional[int],
    ) -> Optional[List[PhonemeAlignment]]:
        """Fold per-id sample counts onto the real phonemes.

        Walk ``phoneme_ids`` and their per-id sample counts together. Blank/bos
        durations are absorbed forward into the next real phoneme; eos duration
        is absorbed backward into the last real phoneme. This works regardless
        of the tokenizer's blank_at_start/end settings. Returns ``None`` when
        the sample counts don't line up one-to-one with the ids (e.g. a padded
        model input), so callers degrade to "alignments unavailable" rather
        than emitting a wrong alignment.
        """
        if np.size(phoneme_id_samples) != len(phoneme_ids):
            return None
        alignments: List[PhonemeAlignment] = []
        pending: int = 0
        for pid, n_samples in zip(phoneme_ids, phoneme_id_samples.tolist()):
            if pid == bos_id or pid == blank_id:
                pending += n_samples
            elif pid == eos_id:
                if alignments:
                    prev = alignments[-1]
                    alignments[-1] = PhonemeAlignment(prev.phoneme, prev.num_samples + n_samples)
            else:
                token = idx2char.get(pid, "?")
                alignments.append(PhonemeAlignment(token, pending + n_samples))
                pending = 0
        # Absorb any leftover pending (e.g. trailing blank with no phoneme after).
        if pending and alignments:
            prev = alignments[-1]
            alignments[-1] = PhonemeAlignment(prev.phoneme, prev.num_samples + pending)
        return alignments or None

    def _as_written(self, alignments: Optional[List[PhonemeAlignment]],
                    utterance: Utterance) -> Optional[List[PhonemeAlignment]]:
        """*alignments* with the marks that ``final_marks`` gave the voice as the one mark of the text."""
        mark = utterance.symbols[-1] if utterance.symbols else ""
        given = final_marks_of(self.config).get(mark)
        if not given or not alignments or utterance.streams:  # a chunk with streams keeps its mark
            return alignments
        # The symbol behind each id, counted from 1: a mark can have several ids, and an id that the tokenizer adds has 0.
        tokenizer = self.config.tokenizer
        symbols = [*utterance.symbols[:-1], *given]
        ids, streams = tokenizer.tokenize_with_streams(symbols, {"symbol": range(1, len(symbols) + 1)})
        silent = (tokenizer.blank_id, tokenizer.vocabulary.bos_id, tokenizer.vocabulary.eos_id)
        behind = [symbol for i, symbol in zip(ids, streams["symbol"]) if i not in silent]
        marks = [k for k, symbol in enumerate(behind) if symbol >= len(utterance.symbols)]
        if len(behind) != len(alignments) or not marks:
            return alignments
        samples = sum(alignment.num_samples for alignment in alignments[marks[0]:marks[-1] + 1])
        return [*alignments[:marks[0]], PhonemeAlignment(mark, samples), *alignments[marks[-1] + 1:]]

    def synthesize_wav(
            self,
            text: str,
            wav_file: wave.Wave_write,
            syn_config: Optional[SynthesisConfig] = None,
            set_wav_format: bool = True,
    ) -> None:
        """
        Synthesize and write WAV audio from text.

        :param text: Text to synthesize.
        :param wav_file: WAV file writer.
        :param syn_config: Synthesis configuration.
        :param set_wav_format: True if the WAV format should be set automatically.
        """

        # The voice's rate is set first, so text that gives no audio still leaves a valid WAV.
        write_wav(self.synthesize(text, syn_config=syn_config), wav_file,
                  sample_rate=self.config.sample_rate, set_wav_format=set_wav_format)

    def synthesize_ssml(
            self,
            ssml: str,
            syn_config: Optional[SynthesisConfig] = None,
            lang: Optional[str] = None,
            include_alignments: bool = False,
            on_mark: Optional[Callable[[str, float], None]] = None,
            seed: Optional[int] = None,
            *,
            _pieces: Optional[Sequence[Piece]] = None,
    ) -> Iterable[AudioChunk]:
        """Synthesize SSML, yielding silence, speech and sound chunks in order.

        The markup is read by :func:`phoonnx.ssml.parse_ssml`. ``<break>``, ``<p>`` and ``<s>``
        become silence; ``<prosody rate>`` and ``<emphasis>`` change the length scale (a rate of
        1.25 is ``length_scale / 1.25``); ``<prosody volume>`` scales the samples; ``<prosody
        pitch>`` is made by an engine with pitch controls of its own (``pitch_shift_params``), and
        else shifts the finished audio (:mod:`phoonnx.audio_fx`), as ``vocal-tract-length`` always
        does; ``<prosody range>`` reaches only an engine with a range control
        (``pitch_range_params``);
        ``<prosody duration>`` and ``amazon:max-duration`` stretch the speech to the time asked
        for (within a factor of two); ``<lang>`` (or ``xml:lang`` on any element) picks the language
        id of a multilingual voice when it has one, and the language of an engine that is told the
        tag itself (SuperTonic; a monolingual voice says the words in its own
        language); :meth:`scriptconv.frontend.TextFrontend.say_as` of :attr:`frontend` reads
        ``<say-as>``; ``<sub>`` and ``<phoneme>`` are read as words and phonemes;
        ``<amazon:effect>`` whispers, shouts, softens or compresses the audio; ``<amazon:emotion>`` gives the
        words a manner of :mod:`phoonnx.expression`; ``<audio src="sound:laugh">`` plays a sound of the voice; ``<amazon:auto-breaths>`` and
        ``<amazon:breath>`` add breaths; an expletive is a bleep. A text that is not SSML is
        synthesized as it is.

        Silences are exactly ``rate * ms // 1000`` samples, and speech that starts or stops on a
        loud sample is faded over a few milliseconds so a join does not click.

        :param ssml: A ``<speak>`` document, or plain text.
        :param syn_config: Base synthesis configuration; each piece adjusts a copy.
        :param lang: Language of the text when the markup does not say (default: the voice's).
        :param include_alignments: As in :meth:`synthesize`.
        :param on_mark: Called as ``on_mark(name, seconds)`` for each ``<mark name>``, just before
            the audio that follows it is yielded; `seconds` is the time since the start of the
            audio, counted from the samples yielded so far. A mark written before a ``<break>`` is
            called before its silence is yielded, one written after it after.
        :param seed: Seeds the noise of whispers and breaths: the same markup and seed give the
            same samples. Without it they use the defaults of :mod:`phoonnx.audio_fx`.
        """
        base = self._resolve_reference(syn_config or SynthesisConfig())
        sr_run = _SuperResolutionRun(self._load_super_resolution(base))  # one for all pieces: one rate
        vc = self._load_voice_conversion(base)
        base_length = base.length_scale
        if base_length is None:
            # the voice's own length scale, in the order _request merges it
            base_length = self.config.engine_params.get("length_scale")
        if base_length is None:
            base_length = self.config.length_scale
        if base_length is None:
            base_length = self._engine_defaults.get("length_scale", 1.0)
        # The language of the text where the markup says none: the caller's, which an engine
        # that is told the tag may also get as SynthesisConfig.language, else the voice's.
        voice_lang = lang or self._text_lang(base)
        # Set by the first speech chunk: voice conversion and super-resolution can move it off
        # the model's own rate, and every chunk of one stream must share it.
        rate: Optional[int] = None
        waiting: deque = deque()  # sounds and marks ahead of the first speech, made once rate is known
        written = 0  # samples yielded so far
        noises = 0  # whispers and breaths made so far: each gets its own seed

        join = _Join(pauses_for(base.audio.pauses, strip_ssml(ssml) if _pieces is None else ssml), shared=True)
        length_of = self._sound_length(base)
        pieces = _pieces
        if pieces is None:
            pieces = parse_ssml(ssml, voice_lang, self.frontend, self.adapter.takes_symbols, length_of)
            if base.audio.expression:
                pieces = dramatized(pieces, voice_lang, length_of)
        if base.audio.expression:  # acted already: a piece is said as it is
            pieces = within_budget(pieces)  # with the sounds that the acting added
            base = replace(base, audio=replace(base.audio, expression=False))

        def elapsed() -> float:
            return written / rate if rate else 0.0

        def passed(chunk: AudioChunk) -> AudioChunk:
            nonlocal written, rate
            rate = chunk.sample_rate
            written += len(chunk.audio_float_array)
            return chunk

        def next_seed() -> Dict[str, int]:
            nonlocal noises
            noises += 1
            return {} if seed is None else {"seed": seed + noises}

        def silence(samples: int, at_rate: int) -> AudioChunk:
            return AudioChunk(sample_rate=at_rate, sample_width=2, sample_channels=1,
                              audio_float_array=np.zeros(samples, dtype=np.float32))

        def tone(kind: str, ms: int, volume: float, at_rate: int) -> AudioChunk:
            if kind not in ("beep", "breath"):  # as long as the take is, and not the longest take
                samples = self.sounds.take(kind, at_rate, volume * base.audio.volume, **next_seed())
                return AudioChunk(sample_rate=at_rate, sample_width=2, sample_channels=1, audio_float_array=samples)
            samples = audio_fx.beep(at_rate, ms) if kind == "beep" else audio_fx.breath(
                at_rate, ms, volume, **next_seed())
            exact = at_rate * ms // 1000  # not int(at_rate * ms / 1000): a float can land under it
            if len(samples) != exact:
                samples = np.pad(samples[:exact], (0, max(0, exact - len(samples))))
            return AudioChunk(sample_rate=at_rate, sample_width=2, sample_channels=1,
                              audio_float_array=samples)

        def lead_in(pause_ms: int, marks: Sequence[str], offsets: Sequence[int],
                    at_rate: int) -> Iterable[AudioChunk]:
            """A pause with its marks inside it, each at the millisecond it was written at."""
            offsets = list(offsets) + [pause_ms] * (len(marks) - len(offsets))
            done_ms = 0
            for name, at in zip(marks, offsets):
                at = min(max(at, done_ms), pause_ms)
                if at > done_ms:
                    yield passed(silence(at_rate * at // 1000 - at_rate * done_ms // 1000, at_rate))
                    done_ms = at
                if on_mark is not None:
                    on_mark(name, elapsed())
            if pause_ms > done_ms:
                yield passed(silence(at_rate * pause_ms // 1000 - at_rate * done_ms // 1000, at_rate))

        def sound(piece: Any, at_rate: int) -> Iterable[AudioChunk]:
            """A piece with no words: its pause and marks, then its sound if it has one."""
            yield from lead_in(piece.pause_ms, piece.marks, piece.mark_pauses, at_rate)
            if piece.sound is not None:
                kind, ms, volume = piece.sound
                yield passed(tone(kind, ms, volume, at_rate))

        voice_pauses = join.pauses
        for piece in pieces:
            join.pauses = pauses_for(piece.reading) if piece.reading else voice_pauses
            if join.pauses is None and not any(letter.isalnum() for letter in piece.text):
                piece = replace(piece, text="")  # the mark after a quotation: with no words, a model makes a noise of it
            if piece.broke:
                join.owed = 0.0
            elif piece.edge == "p" and join.pauses is not None and rate is not None:
                join.at_least(join.pauses.paragraph)
            join.paid(piece.pause_ms / 1000)
            if rate is not None and (piece.sound is not None or piece.text and (
                    join.pauses is None or piece.duration_ms is not None or piece.max_duration_ms is not None)):
                # The stop of a sentence comes before a breath or a bleep. The voice's own pauses add nothing to
                # what is owed, and a duration is that of the words alone.
                if join.owed:
                    yield passed(silence(int(join.owed * rate), rate))
                join.follows(0.0)
            if piece.sound is not None or not piece.text:
                if rate is None:
                    waiting.append(piece)
                else:
                    yield from sound(piece, rate)
                continue
            lead = [piece.pause_ms, list(piece.marks), list(piece.mark_pauses)]

            def before_audio(at_rate: int) -> Iterable[AudioChunk]:
                """The sounds still waiting, then the pause and the marks, ahead of a piece's audio."""
                while waiting:
                    yield from sound(waiting.popleft(), at_rate)
                pause_ms, marks, offsets = lead
                lead[:] = [0, [], []]
                yield from lead_in(pause_ms, marks, offsets, at_rate)

            settings: Dict[str, Any] = {}
            if piece.rate != 1.0:
                settings["length_scale"] = base_length / piece.rate
            if piece.volume != 1.0:
                settings["audio"] = replace(base.audio, volume=base.audio.volume * piece.volume)
            spoken_in = piece.voice_lang or piece.lang
            lang_id = spoken_lang_id(self.config.lang_id_map, spoken_in)
            if lang_id is not None:
                settings["language"] = lang_id
            elif self.takes_language(spoken_in):
                settings["language"] = spoken_in
            elif self.takes_language(base.language):
                # A language the model lacks keeps the voice's own, not the one the call asked.
                settings["language"] = None
            native, shifted = self._native_pitch(piece, base)
            if native:
                settings["extra"] = {**base.extra, **native}
            piece_config = replace(base, **settings) if settings else base
            # The engine made the prosody pitch itself: only the vocal tract is left to the audio.
            effects_piece = replace(piece, pitch=piece.tract) if shifted else piece
            if rate is not None:
                # The silence and the marks ahead of this speech do not wait for it to be made: a
                # listener should not wait for the model to hear the pause they asked for.
                yield from before_audio(rate)
            spoken = self.synthesize(piece.text, syn_config=piece_config,
                                     include_alignments=include_alignments, _sr_run=sr_run, _vc=vc, _join=join)
            if piece.duration_ms is not None or piece.max_duration_ms is not None:
                spoken = self._fitted(list(spoken), piece)
                if spoken and join.pauses is not None:
                    last = np.asarray(spoken[-1].audio_float_array)
                    join.resized(edges(last, spoken[-1].sample_rate)[1] / spoken[-1].sample_rate)
            for index, chunk in enumerate(spoken):
                # Silence is made at the rate of the speech that follows it, which post-processing
                # (e.g. super-resolution) may have moved off the model's native rate.
                yield from before_audio(chunk.sample_rate)
                if piece.breaths and index and index % piece.breaths[2] == 0:
                    yield passed(tone("breath", piece.breaths[1], piece.breaths[0], chunk.sample_rate))
                chunk = self._with_effects(chunk, effects_piece,
                                           seed=None if seed is None else seed + 1000 + index)
                yield passed(self._declicked(chunk))
            # A piece that made no audio still owes its pause and its marks.
            yield from before_audio(rate or self.config.sample_rate)
        for piece in waiting:  # no words at all: the model's own rate
            yield from sound(piece, self.config.sample_rate)

    def _native_pitch(self, piece: Any, base: SynthesisConfig) -> Tuple[Dict[str, Any], bool]:
        """The engine's own pitch keys for a piece's ``<prosody pitch>`` and ``range``, and
        whether they make the pitch shift (else it is left to the finished audio).

        The keys build on the engine's settings as the call resolves them: its defaults, the
        voice's ``engine_params``, then the call's ``extra``. The range is applied first, then
        the shift. The part of the pitch that ``vocal-tract-length`` asks for is never sent to
        the engine: it moves the formants too, which only the audio shift does.
        """
        # pitch and tract are each within +-12 st, so their difference can reach 24
        semitones = max(-12.0, min(12.0, piece.pitch - piece.tract))
        pitch_range = piece.pitch_range
        if not semitones and pitch_range == 1.0:
            return {}, False
        params = {**self._engine_defaults,
                  **self.config.engine_params, **base.extra}
        session = self.session
        speaker = self._pitch_speaker(base)
        keys: Dict[str, Any] = {}
        if pitch_range != 1.0:
            ranged = self.adapter.pitch_range_params(pitch_range, params, session, speaker)
            if isinstance(ranged, Mapping):
                keys.update(ranged)
                params.update(ranged)
        shifted = False
        if semitones:
            shift = self.adapter.pitch_shift_params(semitones, params, session, speaker)
            if isinstance(shift, Mapping) and shift:
                keys.update(shift)
                shifted = True
        return keys, shifted

    def _pitch_speaker(self, syn_config: SynthesisConfig) -> Optional[int]:
        """The speaker id a call resolves to, as :meth:`_request` resolves it: the call's
        speaker (a name through the voice's ``speaker_id_map``), else the voice's default on a
        multi-speaker voice. ``None`` when there is none, which the engine reads as speaker 0:
        a single-speaker voice, a multi-speaker voice without a default, or a name only the
        engine knows."""
        config = self.config
        try:
            speaker = self._speaker_id(syn_config.speaker)
        except ValueError:
            return None
        if speaker is None and config.num_speakers > 1:
            speaker = config.default_speaker_id
        try:
            return None if speaker is None else int(speaker)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _fitted(chunks: list, piece: Any) -> list:
        """`chunks` stretched or squeezed together to the piece's ``duration`` (or under its maximum).

        The factor is the same for every chunk and stays within 0.5 to 2: past that the speech is
        not speech any more, and the nearest the limit allows is as close as it gets. The phoneme
        samples and alignments of a chunk are stretched with its audio, so they still sum to it.
        """
        spoken = sum(len(c.audio_float_array) / c.sample_rate for c in chunks)
        if not chunks or spoken <= 0:
            return chunks
        target = (piece.duration_ms / 1000.0) if piece.duration_ms is not None else spoken
        if piece.max_duration_ms is not None:
            target = min(target, piece.max_duration_ms / 1000.0)
        factor = min(2.0, max(0.5, target / spoken))
        if abs(factor - 1.0) < 0.02:
            return chunks
        fitted = []
        for chunk in chunks:
            audio = audio_fx.time_stretch(np.asarray(chunk.audio_float_array, dtype=np.float32),
                                          factor, chunk.sample_rate)
            ratio = len(audio) / max(1, len(chunk.audio_float_array))
            samples, alignments = chunk.phoneme_id_samples, chunk.phoneme_alignments
            if samples is not None:
                samples = _stretched_counts(samples, ratio)
            if alignments is not None:
                counts = _stretched_counts([a.num_samples for a in alignments], ratio)
                alignments = [PhonemeAlignment(a.phoneme, int(n)) for a, n in zip(alignments, counts)]
            fitted.append(replace(chunk, audio_float_array=audio, phoneme_id_samples=samples,
                                  phoneme_alignments=alignments,
                                  _audio_int16_array=None, _audio_int16_bytes=None))
        return fitted

    @staticmethod
    def _declicked(chunk: AudioChunk) -> AudioChunk:
        """`chunk`, faded in or out where it would start or stop on a loud sample (else itself)."""
        samples = np.asarray(chunk.audio_float_array, dtype=np.float32)
        smoothed = audio_fx.declick(samples, chunk.sample_rate)
        if smoothed is samples or len(samples) < 2:
            return chunk
        return replace(chunk, audio_float_array=smoothed, _audio_int16_array=None, _audio_int16_bytes=None)

    @staticmethod
    def _with_effects(chunk: AudioChunk, piece: Any, seed: Optional[int] = None) -> AudioChunk:
        """`chunk` with the piece's pitch shift and effects applied (the chunk itself if none)."""
        if not piece.pitch and not piece.effects:
            return chunk
        samples = np.asarray(chunk.audio_float_array, dtype=np.float32)
        if piece.pitch:
            samples = audio_fx.pitch_shift(samples, chunk.sample_rate, piece.pitch)
        if "whisper" in piece.effects:
            samples = audio_fx.whisper(samples, chunk.sample_rate, **({} if seed is None else {"seed": seed}))
        if "tremble" in piece.effects:
            samples = audio_fx.tremble(samples, chunk.sample_rate)
        if "shout" in piece.effects:
            samples = audio_fx.shout(samples, chunk.sample_rate)
        if "soft" in piece.effects:
            samples = audio_fx.soft(samples, chunk.sample_rate)
        if "drc" in piece.effects:
            samples = audio_fx.compress(samples, chunk.sample_rate)
        return replace(chunk, audio_float_array=samples,
                       _audio_int16_array=None, _audio_int16_bytes=None)

    def _speaker_id(self, speaker: Optional[Union[int, str]]) -> Optional[Union[int, str]]:
        """The speaker that the engine gets: the id of a name in the voice's
        ``speaker_id_map``, or else *speaker* as it is. An engine with its own
        speaker names, such as Magpie, reads a name that the map lacks.

        Raises:
            ValueError: If *speaker* is a name that the map lacks and the engine has no
                speaker names of its own.
        """
        if isinstance(speaker, str):
            if speaker in self.config.speaker_id_map:
                return int(self.config.speaker_id_map[speaker])
            # A digit string is an id, which the engine reads with int().
            if not self.adapter.SPEAKER_NAMES and not speaker.isdigit():
                raise ValueError(f"voice {self._voice_name} has no speaker {speaker!r}. "
                                 f"Its speakers are: {sorted(self.config.speaker_id_map)}")
        return speaker

    def _language_id(self, language: Optional[Union[int, str]]) -> Optional[Union[int, str]]:
        """The language that the engine gets: the id of a code in the voice's
        ``lang_id_map``, or else *language* as it is. A code on a voice with no map
        gives ``None``, because the code then only sets the text-stage language.

        Raises:
            ValueError: If *language* is a code that a multilingual voice does not speak.
        """
        if not isinstance(language, str):
            return language
        language_id = spoken_lang_id(self.config.lang_id_map, language)
        if language_id is None and self.config.lang_id_map:
            raise ValueError(f"voice {self._voice_name} has no language {language!r}. "
                             f"Its languages are: {sorted(self.config.lang_id_map)}")
        return language_id

    def takes_language(self, code: Optional[str]) -> bool:
        """Whether this voice speaks the language *code* when a call asks for it as
        ``SynthesisConfig.language``, through an engine that is told the tag itself
        (SuperTonic). A voice with a ``lang_id_map`` takes the codes that :func:`spoken_lang_id` finds in it."""
        if code is None or code == "":  # 0 is the id of a language
            return False
        if self.config.lang_id_map:
            if isinstance(code, int):
                return code in self.config.lang_id_map.values()
            return spoken_lang_id(self.config.lang_id_map, code) is not None
        return self.adapter.takes_language(code) is True

    def synthesize_ssml_wav(
            self,
            ssml: str,
            wav_file: wave.Wave_write,
            syn_config: Optional[SynthesisConfig] = None,
            set_wav_format: bool = True,
            lang: Optional[str] = None,
            on_mark: Optional[Callable[[str, float], None]] = None,
            seed: Optional[int] = None,
    ) -> None:
        """Synthesize SSML and write it as WAV audio (see :meth:`synthesize_ssml`)."""
        write_wav(self.synthesize_ssml(ssml, syn_config=syn_config, lang=lang, on_mark=on_mark,
                                       seed=seed),
                  wav_file, sample_rate=self.config.sample_rate, set_wav_format=set_wav_format)

    def _prompt_token_ids(self, text: str, lang: Optional[str] = None) -> list[int]:
        """Tokenize a cloning reference transcription into prompt token ids, reusing
        the voice's own phonemizer + tokenizer (for in-context engines like ZipVoice).

        ``lang`` phonemizes the transcription in the reference's own language (which
        may differ from the target's); defaults to the voice's ``lang_code``.
        """
        ids: list[int] = []
        for phonemes in self.phonemize(text, lang):
            if phonemes:
                ids.extend(self.tokenizer.tokenize(phonemes))
        return ids

    def _resolve_reference(self, config: SynthesisConfig) -> SynthesisConfig:
        """*config* with its cloning reference read once for the whole request.

        The clip becomes an ``(samples, rate)`` tuple, which :func:`load_reference_audio`
        passes through unchanged. The transcription becomes the ``prompt_tokens`` and
        ``speaker_reference_text`` request params, in ``extra``, and leaves the reference,
        so it is phonemized once and not for each chunk. The result belongs
        to one request: nothing is cached across requests.
        """
        reference = config.reference
        if reference is None or (reference.audio is None and not reference.text):
            return config
        extra = config.extra
        if reference.text:
            extra = {**extra,
                     "prompt_tokens": self._prompt_token_ids(reference.text, reference.lang),
                     "speaker_reference_text": self.frontend.prepare(
                         reference.text, Stages(diacritize=False, lang=reference.lang))}
        audio = None if reference.audio is None else load_reference_audio(reference.audio)
        return replace(config, reference=replace(reference, audio=audio, text=None), extra=extra)

    def _request(
            self, phoneme_ids: Sequence[int], syn_config: SynthesisConfig,
            streams: Optional[Mapping[str, Sequence[int]]] = None,
            text: Optional[str] = None,
    ) -> AdapterSynthesisRequest:
        """The engine request for one id sequence, with the parameters merged from the
        adapter, the voice config and *syn_config*."""
        phoneme_ids_array = np.expand_dims(
            np.array(phoneme_ids, dtype=np.int64), 0
        )
        phoneme_ids_lengths = np.array(
            [phoneme_ids_array.shape[1]], dtype=np.int64
        )
        # Merge defaults from adapter → VoiceConfig → SynthesisConfig
        params = dict(self._engine_defaults)
        # Override with voice-config level defaults
        params.update({
            k: v for k, v in {
                "noise_scale": self.config.noise_scale,
                "length_scale": self.config.length_scale,
                "noise_w_scale": self.config.noise_w_scale,
            }.items() if v is not None
        })
        # Override with any engine-specific extras from voice config
        params.update(self.config.engine_params)
        # The voice's own length scale, before the call changes it
        voice_length = params.get("length_scale")
        # Override with per-call SynthesisConfig
        if syn_config.noise_scale is not None:
            params["noise_scale"] = syn_config.noise_scale
        if syn_config.length_scale is not None:
            params["length_scale"] = syn_config.length_scale
        if syn_config.noise_w_scale is not None:
            params["noise_w_scale"] = syn_config.noise_w_scale
        # Engine-specific extras from SynthesisConfig
        params.update(syn_config.extra)
        # An engine with a speed key of its own gets it from the length scale,
        # unless the voice config or the call names that key itself. A call that
        # changes the length scale (an SSML rate, or a length_scale of its own)
        # still scales a speed the voice config names: the configured speed is the
        # voice's normal pace, and the call's change is relative to the voice's own
        # length scale. A speed the call names wins outright.
        if "length_scale" in params:
            named, extra = self.config.engine_params, syn_config.extra
            own = self.adapter.length_scale_params(params["length_scale"])
            params.update({key: value for key, value in own.items()
                           if key not in named and key not in extra})
            base = 1.0 if voice_length is None else voice_length
            if params["length_scale"] != base:
                normal = self.adapter.length_scale_params(base)
                params.update({key: float(named[key]) * value / normal[key]
                               for key, value in own.items()
                               if key in named and key not in extra and normal.get(key)
                               and isinstance(named[key], (int, float))
                               and not isinstance(named[key], bool)})
        # Voice cloning: hand the cloning adapter the reference clip and — for
        # in-context engines (ZipVoice) — the prompt tokens of its transcription.
        reference = syn_config.reference or SpeakerReference()
        if reference.audio is not None:
            params["reference_audio"] = load_reference_audio(reference.audio)
        if syn_config.exaggeration is not None:
            params["exaggeration"] = syn_config.exaggeration
        if syn_config.temperature is not None:
            params["temperature"] = syn_config.temperature
        if syn_config.top_p is not None:
            params["top_p"] = syn_config.top_p

        side_streams = {}
        for name, values in (streams or {}).items():
            if len(values) != len(phoneme_ids):
                raise ValueError(f"side stream {name!r} has {len(values)} values for {len(phoneme_ids)} phoneme ids")
            side_streams[name] = np.array([values], dtype=np.int64)

        speaker_id = self._speaker_id(syn_config.speaker)
        if speaker_id is None and self.config.num_speakers > 1:
            speaker_id = self.config.default_speaker_id
        language_id = self._language_id(syn_config.language)

        return AdapterSynthesisRequest(
            phoneme_ids=phoneme_ids_array,
            phoneme_lengths=phoneme_ids_lengths,
            speaker_id=speaker_id,
            language_id=language_id,
            params=params,
            text=text,
            **side_streams,
        )

    def _infer(
            self, phoneme_ids: Sequence[int], syn_config: SynthesisConfig,
            include_alignments: bool = False,
            streams: Optional[Mapping[str, Sequence[int]]] = None,
            text: Optional[str] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Run the engine on one id sequence: the engine step of :meth:`render`.

        ``streams`` holds one value per id for each ``AdapterSynthesisRequest``
        field it names. Returns the float audio, not normalized, and the number
        of audio samples of each id, or ``None`` in its place when alignments are
        not requested, or the model has no duration output and none can be added.
        The audio is the same with and without alignments.
        """
        request = self._request(phoneme_ids, syn_config, streams, text)

        # A retrofitted alignment session from an earlier call: use it directly.
        session_to_use = self.session
        if (
            include_alignments
            and self._alignment_session is not UNSET
            and self._alignment_session is not None
        ):
            session_to_use = self._alignment_session

        result = self.adapter.synthesize(request, session_to_use)

        if not include_alignments:
            return result.audio, None

        phoneme_id_samples = result.extras.get("phoneme_id_samples")
        if phoneme_id_samples is None and session_to_use is self.session:
            # No duration output: retrofit one (once per voice, result cached) and rerun.
            alignment_session = self._ensure_alignment_session()
            if alignment_session is not None:
                result = self.adapter.synthesize(request, alignment_session)
                phoneme_id_samples = result.extras.get("phoneme_id_samples")

        if phoneme_id_samples is None:
            return result.audio, None

        # Frames to samples. atleast_1d: an adapter may squeeze a one-token duration to 0-d.
        phoneme_id_samples = (
            np.atleast_1d(np.asarray(phoneme_id_samples)) * self.config.hop_length
        ).astype(np.int64)

        return result.audio, phoneme_id_samples
