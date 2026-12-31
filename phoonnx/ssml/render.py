"""The chunks of an SSML document: its pauses, sounds, marks and speech, in order."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, Optional, Sequence, Tuple

import numpy as np

from phoonnx import audio_fx
from phoonnx.audio import AudioChunk, PhonemeAlignment, stretched_counts
from phoonnx.config import SynthesisConfig, spoken_lang_id
from phoonnx.pacing import Join
from phoonnx.pauses import edges, pauses_for
from phoonnx.request import native_pitch
from phoonnx.ssml.pieces import Mark, Piece

if TYPE_CHECKING:
    from phoonnx.postprocess import PostRun
    from phoonnx.voice import TTSVoice


def text_lang(voice: TTSVoice, config: SynthesisConfig) -> str:
    """The language of a text whose markup says none: the one that the call asks for, else the voice's."""
    asked = config.language if voice.takes_language(config.language) else None
    if isinstance(asked, int):  # an id of lang_id_map: the markup reads codes
        asked = next(code for code, ident in voice.config.lang_id_map.items() if ident == asked)
    return asked or voice.config.lang_code


class Renderer:
    """Speaks the pieces of one document with *voice*. One instance serves one document.

    The arguments are those of :meth:`TTSVoice.synthesize_ssml`; *base* has its reference
    resolved, and *post* is the one post-processing that every piece shares. *join* holds the pauses
    of the document and the silence owed between its pieces.
    """

    def __init__(self, voice: TTSVoice, base: SynthesisConfig, post: PostRun, lang: Optional[str],
                 include_alignments: bool, on_mark: Optional[Callable[[str, float], None]],
                 seed: Optional[int], join: Optional[Join] = None):
        self.voice = voice
        self.base = base
        self.post = post
        self.include_alignments = include_alignments
        self.on_mark = on_mark
        self.seed = seed
        self.join = join or Join(None, shared=True)
        self.voice_pauses = self.join.pauses
        base_length = base.length_scale
        if base_length is None:
            # Unlike call_params(), a None in engine_params falls through, and extra is not read.
            base_length = voice.config.engine_params.get("length_scale")
        if base_length is None:
            base_length = voice.config.length_scale
        if base_length is None:
            base_length = voice._engine_defaults.get("length_scale", 1.0)
        self.base_length = base_length
        # The language of the text where the markup says none: the caller's, which an engine
        # that is told the tag may also get as SynthesisConfig.language, else the voice's.
        self.voice_lang = lang or text_lang(voice, base)
        # Set by the first speech chunk: voice conversion and super-resolution can move it off
        # the model's own rate, and every chunk of one stream must share it.
        self.rate: Optional[int] = None
        self.waiting: deque = deque()  # sounds and marks ahead of the first speech, made once rate is known
        self.written = 0  # samples yielded so far
        self.noises = 0  # whispers and breaths made so far: each gets its own seed
        # pause and marks still owed ahead of the current piece's audio
        self.owed: Tuple[int, Sequence[Mark]] = (0, ())

    def chunks(self, pieces: Iterable[Piece]) -> Iterator[AudioChunk]:
        """The audio of *pieces*, as it is made."""
        for piece in pieces:
            self.join.pauses = pauses_for(piece.reading) if piece.reading else self.voice_pauses
            if self.join.pauses is None and not any(letter.isalnum() for letter in piece.text):
                piece = replace(piece, text="")  # the mark after a quotation: with no words, a model makes a noise of it
            yield from self._between(piece)
            if piece.sound is not None or not piece.text:
                if self.rate is None:
                    self.waiting.append(piece)
                else:
                    yield from self._sound(piece, self.rate)
                continue
            yield from self._speech(piece)
        for piece in self.waiting:  # no words at all: the model's own rate
            yield from self._sound(piece, self.voice.config.sample_rate)

    def _between(self, piece: Piece) -> Iterator[AudioChunk]:
        """The silence that the marks before *piece* still ask for, less the pause written ahead of it."""
        join = self.join
        if piece.broke:
            join.owed, join.broke = 0.0, True
        elif piece.edge == "p" and join.pauses is not None and self.rate is not None:
            join.at_least(join.pauses.paragraph)
        join.paid(piece.pause_ms / 1000)
        if self.rate is not None and (piece.sound is not None or piece.text and (
                join.pauses is None or piece.duration_ms is not None or piece.max_duration_ms is not None)):
            # The stop of a sentence comes before a breath or a bleep. The voice's own pauses add nothing to
            # what is owed, and a duration is that of the words alone.
            if join.owed:
                yield self._passed(self._silence(int(join.owed * self.rate), self.rate))
            join.follows(0.0)

    def _speech(self, piece: Piece) -> Iterator[AudioChunk]:
        """A piece with words, behind everything owed ahead of it."""
        self.owed = (piece.pause_ms, piece.marks)
        piece_config, effects_piece = self._configure(piece)
        if self.rate is not None:
            # The silence and the marks ahead of this speech do not wait for it to be made: a
            # listener should not wait for the model to hear the pause they asked for.
            yield from self._before_audio(self.rate)
        spoken = self.voice.synthesize(piece.text, syn_config=piece_config,
                                       include_alignments=self.include_alignments, _post_run=self.post,
                                       _join=self.join)
        if piece.duration_ms is not None or piece.max_duration_ms is not None:
            spoken = _fitted(list(spoken), piece)
            if spoken and self.join.pauses is not None:
                last = np.asarray(spoken[-1].audio_float_array)
                self.join.resized(edges(last, spoken[-1].sample_rate)[1] / spoken[-1].sample_rate)
        for index, chunk in enumerate(spoken):
            # Silence is made at the rate of the speech that follows it, which post-processing
            # (e.g. super-resolution) may have moved off the model's native rate.
            yield from self._before_audio(chunk.sample_rate)
            if piece.breaths and index and index % piece.breaths.every == 0:
                yield self._passed(self._tone("breath", piece.breaths.ms, piece.breaths.volume,
                                              chunk.sample_rate))
            chunk = _with_effects(chunk, effects_piece,
                                  seed=None if self.seed is None else self.seed + 1000 + index)
            yield self._passed(_declicked(chunk))
        self.join.broke = False
        # A piece that made no audio still owes its pause and its marks.
        yield from self._before_audio(self.rate or self.voice.config.sample_rate)

    def _configure(self, piece: Piece) -> Tuple[SynthesisConfig, Piece]:
        """The config to speak *piece* with, and the piece whose effects its audio still needs."""
        base = self.base
        settings: Dict[str, Any] = {}
        if piece.rate != 1.0:
            settings["length_scale"] = self.base_length / piece.rate
        if piece.volume != 1.0:
            settings["audio"] = replace(base.audio, volume=base.audio.volume * piece.volume)
        spoken_in = piece.voice_lang or piece.lang
        lang_id = spoken_lang_id(self.voice.config.lang_id_map, spoken_in)
        if lang_id is not None:
            settings["language"] = lang_id
        elif self.voice.takes_language(spoken_in):
            settings["language"] = spoken_in
        elif self.voice.takes_language(base.language):
            # A language the model lacks keeps the voice's own, not the one the call asked.
            settings["language"] = None
        native, shifted = native_pitch(self.voice.config, self.voice.adapter, self.voice.session, piece, base,
                                       self.voice._engine_defaults)
        if native:
            settings["extra"] = {**base.extra, **native}
        piece_config = replace(base, **settings) if settings else base
        # The engine made the prosody pitch itself: only the vocal tract is left to the audio.
        effects_piece = replace(piece, pitch=piece.tract) if shifted else piece
        return piece_config, effects_piece

    def _before_audio(self, at_rate: int) -> Iterable[AudioChunk]:
        """The sounds still waiting, then the pause and the marks, ahead of a piece's audio."""
        while self.waiting:
            yield from self._sound(self.waiting.popleft(), at_rate)
        pause_ms, marks = self.owed
        self.owed = (0, ())
        yield from self._lead_in(pause_ms, marks, at_rate)

    def _sound(self, piece: Piece, at_rate: int) -> Iterable[AudioChunk]:
        """A piece with no words: its pause and marks, then its sound if it has one."""
        yield from self._lead_in(piece.pause_ms, piece.marks, at_rate)
        if piece.sound is not None:
            yield self._passed(self._tone(piece.sound.kind, piece.sound.ms, piece.sound.volume, at_rate))

    def _lead_in(self, pause_ms: int, marks: Sequence[Mark], at_rate: int) -> Iterable[AudioChunk]:
        """A pause with its marks inside it, each at the millisecond it was written at."""
        done_ms = 0
        for mark in marks:
            at = min(max(mark.at_ms, done_ms), pause_ms)
            if at > done_ms:
                yield self._passed(self._silence(at_rate * at // 1000 - at_rate * done_ms // 1000, at_rate))
                done_ms = at
            if self.on_mark is not None:
                self.on_mark(mark.name, self._elapsed())
        if pause_ms > done_ms:
            yield self._passed(self._silence(at_rate * pause_ms // 1000 - at_rate * done_ms // 1000, at_rate))

    def _elapsed(self) -> float:
        return self.written / self.rate if self.rate else 0.0

    def _passed(self, chunk: AudioChunk) -> AudioChunk:
        self.rate = chunk.sample_rate
        self.written += len(chunk.audio_float_array)
        return chunk

    def _next_seed(self) -> Dict[str, int]:
        self.noises += 1
        return {} if self.seed is None else {"seed": self.seed + self.noises}

    @staticmethod
    def _silence(samples: int, at_rate: int) -> AudioChunk:
        return AudioChunk(sample_rate=at_rate, sample_width=2, sample_channels=1,
                          audio_float_array=np.zeros(samples, dtype=np.float32))

    def _tone(self, kind: str, ms: int, volume: float, at_rate: int) -> AudioChunk:
        if kind not in ("beep", "breath"):  # as long as the take is, and not the longest take
            samples = self.voice.sounds.take(kind, at_rate, volume * self.base.audio.volume, **self._next_seed())
            return AudioChunk(sample_rate=at_rate, sample_width=2, sample_channels=1, audio_float_array=samples)
        samples = audio_fx.beep(at_rate, ms) if kind == "beep" else audio_fx.breath(
            at_rate, ms, volume, **self._next_seed())
        exact = at_rate * ms // 1000  # not int(at_rate * ms / 1000): a float can land under it
        if len(samples) != exact:
            samples = np.pad(samples[:exact], (0, max(0, exact - len(samples))))
        return AudioChunk(sample_rate=at_rate, sample_width=2, sample_channels=1,
                          audio_float_array=samples)


def _fitted(chunks: list, piece: Piece) -> list:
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
            samples = stretched_counts(samples, ratio)
        if alignments is not None:
            counts = stretched_counts([a.num_samples for a in alignments], ratio)
            alignments = [PhonemeAlignment(a.phoneme, int(n)) for a, n in zip(alignments, counts)]
        fitted.append(replace(chunk, audio_float_array=audio, phoneme_id_samples=samples,
                              phoneme_alignments=alignments,
                              _audio_int16_array=None, _audio_int16_bytes=None))
    return fitted


def _declicked(chunk: AudioChunk) -> AudioChunk:
    """`chunk`, faded in or out where it would start or stop on a loud sample (else itself)."""
    samples = np.asarray(chunk.audio_float_array, dtype=np.float32)
    smoothed = audio_fx.declick(samples, chunk.sample_rate)
    if smoothed is samples or len(samples) < 2:
        return chunk
    return replace(chunk, audio_float_array=smoothed, _audio_int16_array=None, _audio_int16_bytes=None)


def _with_effects(chunk: AudioChunk, piece: Piece, seed: Optional[int] = None) -> AudioChunk:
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
