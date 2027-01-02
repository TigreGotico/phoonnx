"""The chunks of an SSML document: its pauses, sounds, marks and speech, in order."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, Optional, Sequence, Tuple

import numpy as np

from phoonnx import audio_fx
from phoonnx.audio import AudioChunk, PhonemeAlignment, stretched_counts
from phoonnx.config import SynthesisConfig, spoken_lang_id
from phoonnx.pauses import Join, joined, pauses_for, spoken, start_of
from phoonnx.request import native_pitch
from phoonnx.settings import call_settings
from phoonnx.ssml.pieces import Mark, Piece

if TYPE_CHECKING:
    from phoonnx.postprocess import PostRun
    from phoonnx.voice import TTSVoice


class Renderer:
    """Speaks the pieces of one document with *voice*. One instance serves one document.

    The arguments are those of :meth:`TTSVoice.synthesize_ssml`; *base* has its reference
    resolved, and *post* is the one post-processing that every piece shares.

    The renderer yields each silence between two pieces, the one of ``audio.pauses`` included, so a
    mark is called at the time where the words after it start.
    """

    def __init__(self, voice: TTSVoice, base: SynthesisConfig, post: PostRun, lang: Optional[str],
                 include_alignments: bool, on_mark: Optional[Callable[[str, float], None]],
                 seed: Optional[int]):
        self.voice = voice
        self.post = post
        self.include_alignments = include_alignments
        self.on_mark = on_mark
        self.seed = seed
        base_length = call_settings(voice.config, voice._engine_defaults, base).get("length_scale")
        self.base_length = 1.0 if base_length is None else base_length
        if base.extra.get("length_scale") is not None:
            # the pieces carry the length in the field, where a rate scales it
            base = replace(base, length_scale=self.base_length,
                           extra={key: value for key, value in base.extra.items() if key != "length_scale"})
        self.base = base
        # The language of the text where the markup says none: the caller's, which an engine
        # that is told the tag may also get as SynthesisConfig.language, else the voice's.
        asked = base.language if voice.takes_language(base.language) else None
        if isinstance(asked, int):  # an id of lang_id_map: the markup reads codes
            asked = next(code for code, ident in voice.config.lang_id_map.items() if ident == asked)
        self.voice_lang = lang or asked or voice.config.lang_code
        # Set by the first speech chunk: voice conversion and super-resolution can move it off
        # the model's own rate, and every chunk of one stream must share it.
        self.rate: Optional[int] = None
        self.waiting: deque = deque()  # sounds and marks ahead of the first speech, made once rate is known
        self.written = 0  # samples yielded so far
        self.noises = 0  # whispers and breaths made so far: each gets its own seed
        # the pauses of the punctuation, and the silence they still ask for after the last words
        self.voice_pauses = None
        self.join = Join(None)
        # pause and marks still owed ahead of the current piece's audio
        self.owed: Tuple[int, Sequence[Mark]] = (0, ())

    def chunks(self, pieces: Iterable[Piece]) -> Iterator[AudioChunk]:
        """The audio of *pieces*, as it is made."""
        if self.base.audio.pauses is not None:
            pieces = list(pieces)
            self.voice_pauses = pauses_for(self.base.audio.pauses, " ".join(piece.text for piece in pieces))
        for piece in pieces:
            self._ask_before(piece)
            if piece.sound is not None or not piece.text:
                if self.rate is None:
                    self.waiting.append(piece)
                else:
                    if piece.sound is not None:
                        yield from self._owed_silence(self.rate)
                    yield from self._sound(piece, self.rate)
                continue
            yield from self._speech(piece)
        for piece in self.waiting:  # no words at all: the model's own rate
            yield from self._sound(piece, self.voice.config.sample_rate)

    def _ask_before(self, piece: Piece) -> None:
        """Ask for the silence of the punctuation between the last words and *piece*.

        The pause of the markup ahead of *piece* counts in it, and a ``<break>`` says the whole pause."""
        join = self.join
        join.pauses = pauses_for(piece.reading) if piece.reading else self.voice_pauses
        if piece.broke:
            join.clear()
            return
        if join.pauses is not None:
            if piece.edge == "p":
                join.at_least(join.pauses.paragraph)
            elif piece.edge == "s" and not join.kind:
                join.at_least(join.pauses.stop)
            # "<emphasis>oui</emphasis>, puis": the mark belongs to the words before it, and the
            # text frontend gives no symbol for it.
            for kind in start_of(piece.text):
                join.at_least(getattr(join.pauses, kind))
        join.trailing += piece.pause_ms / 1000

    def _owed_silence(self, at_rate: int) -> Iterator[AudioChunk]:
        """The silence that the punctuation still asks for, when no words wait for it."""
        samples = int(self.join.owed * at_rate)
        self.join.clear()
        if samples:
            yield self._passed(self._silence(samples, at_rate))

    def _spoken(self, piece: Piece, config: SynthesisConfig) -> Iterator[Tuple[np.ndarray, AudioChunk]]:
        """The chunks of the words of *piece*, each with the samples to play before it."""
        nothing = np.zeros(0, dtype=np.float32)
        timed = piece.duration_ms is not None or piece.max_duration_ms is not None
        if self.join.pauses is None:
            made = ((nothing, chunk) for chunk in self.voice.synthesize(
                piece.text, syn_config=config, include_alignments=self.include_alignments, _post_run=self.post))
        else:
            made = spoken(self.voice, piece.text, config, self.include_alignments, self.post, self.join, apart=True)
        if not timed:
            yield from made
            return
        # The time is that of the words: the silence before the first one is not in it.
        pairs = list(made)
        chunks = [joined(chunk, silence if index else nothing) for index, (silence, chunk) in enumerate(pairs)]
        fitted = _fitted(chunks, piece)
        if fitted and self.join.pauses is not None:
            stop = self.join.stop  # the stretch changed the silence at the end, and not the one asked for
            self.join.follows(fitted[-1], self.join.kind)
            self.join.stop = stop
        for index, chunk in enumerate(fitted):
            yield (nothing if index else pairs[0][0]), chunk

    def _speech(self, piece: Piece) -> Iterator[AudioChunk]:
        """A piece with words, behind everything owed ahead of it."""
        self.owed = (piece.pause_ms, piece.marks)
        piece_config, effects_piece = self._configure(piece)
        if self.rate is not None and self.join.pauses is None:
            yield from self._owed_silence(self.rate)  # after a story, before words with no pauses of their own
        if self.rate is not None and not self.join.owed:
            # The silence and the marks ahead of this speech do not wait for it to be made: a
            # listener should not wait for the model to hear the pause they asked for.
            yield from self._before_audio(self.rate)
        for index, (silence, chunk) in enumerate(self._spoken(piece, piece_config)):
            if len(silence):
                yield self._passed(replace(self._silence(0, chunk.sample_rate), audio_float_array=silence))
            # Silence is made at the rate of the speech that follows it, which post-processing
            # (e.g. super-resolution) may have moved off the model's native rate.
            yield from self._before_audio(chunk.sample_rate)
            if piece.breaths and index and index % piece.breaths.every == 0:
                yield self._passed(self._tone("breath", piece.breaths.ms, piece.breaths.volume,
                                              chunk.sample_rate))
            chunk = _with_effects(chunk, effects_piece,
                                  seed=None if self.seed is None else self.seed + 1000 + index)
            yield self._passed(_declicked(chunk))
            if self.join.pauses is None and self.join.started:  # words with no pauses of their own after a story
                self.join.follows(chunk)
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
