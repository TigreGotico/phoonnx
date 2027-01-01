"""
Base adapter for ONNX TTS inference.

Each TTS architecture (VITS, OptiSpeech, Matcha-TTS, etc.) has different:
  - ONNX input names and semantics
  - Scale parameter meanings
  - Output tensor layouts
  - Config/metadata formats

An OnnxAdapter encapsulates these differences behind a single interface
so that TTSVoice.render works identically for any engine.
"""
import os
import re
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np
import onnxruntime
from scriptconv.frontend import Stages, TextFrontend

from phoonnx.config import Engine
from phoonnx.encoders import SIDE_STREAMS, Encoder, SymbolEncoder, TextEncoder, final_marks_of
from phoonnx.engines.text_chunks import chunk_text

_GRAPH_INPUTS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def graph_inputs(session: onnxruntime.InferenceSession) -> Dict[str, "onnxruntime.NodeArg"]:
    """The inputs of the graph of *session* by name, in graph order.

    The mapping is built once for each list that ``session.get_inputs()`` gives. onnxruntime
    gives the same list until ``set_providers`` replaces the C session, and a ``NodeArg`` of
    the replaced session keeps that session alive.
    """
    declared = session.get_inputs()
    cached = _GRAPH_INPUTS.get(session)
    if cached is None or cached[0] is not declared:
        cached = _GRAPH_INPUTS[session] = (declared, {inp.name: inp for inp in declared})
    return cached[1]


INLINE_BLOCK = re.compile(r"\[\[(.*?)\]\]")
"""An inline phoneme block: the shortest ``[[...]]`` on one line, as scriptconv's frontend reads it."""


def config_files(engine_params: dict) -> Dict[str, str]:
    """The ``*_path`` values of a config's ``engine_params`` that are relative to the config folder."""
    return {key: value for key, value in engine_params.items()
            if key.endswith("_path") and isinstance(value, str) and value and not os.path.isabs(value)}


@dataclass
class AdapterSynthesisRequest:
    """Architecture-agnostic container for a single synthesis call."""

    phoneme_ids: np.ndarray
    """int64 array of shape (1, T)."""

    phoneme_lengths: np.ndarray
    """int64 array of shape (1,)."""

    speaker_id: Optional[int] = None
    language_id: Optional[int] = None

    # Per-phoneme language IDs for models that consume a parallel language stream
    # (e.g. ShamiVITS).  Shape (1, T), dtype int64, when provided.
    language_ids: Optional[np.ndarray] = None

    # Per-phoneme stress (0 none, 1 primary, 2 secondary) for models with a stress
    # input (e.g. tiny-voca).  Shape (1, T), dtype int64, when provided.
    stress: Optional[np.ndarray] = None

    # Engine-specific key→value (noise_scale, d_factor, …).
    # Populated from SynthesisConfig + VoiceConfig defaults.
    params: Dict[str, Any] = field(default_factory=dict)

    text: Optional[str] = None
    """The chunk's text, per ``Utterance.text``."""


@dataclass
class AdapterSynthesisResult:
    """Architecture-agnostic container returned after synthesis."""

    audio: np.ndarray
    """1-D float32 array in [-1, 1]."""

    # Optional extras (durations, pitch, energy, attention, …)
    extras: Dict[str, Any] = field(default_factory=dict)


_NO_SINGLE_GRAPH = ("{0} has no {1}(): an adapter of one graph defines build_feed_dict() and "
                    "parse_outputs(), and any other adapter defines its own synthesize()")


class BaseOnnxAdapter(ABC):
    """
    Translates between the generic phoonnx voice layer and a specific
    ONNX model layout.

    Subclasses **must** implement
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    - ``default_params``   — engine-default control parameters
    - an engine of one graph: ``build_feed_dict`` (SynthesisRequest → ONNX feed
      dict) and ``parse_outputs`` (raw ONNX outputs → SynthesisResult)
    - an engine of several graphs, or with a sampling loop: ``synthesize``

    Subclasses **may** override
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    - ``detect``           — auto-detect whether a config/session belongs
                             to this engine
    - ``parse_onnx_meta``  — pull engine-specific fields from ONNX metadata
    - ``max_input_tokens`` — the most ids one model call reads; a longer
                             request is cut (see :meth:`_cut`)
    - ``max_utterance_len`` — the most text one model call reads, for an engine
                             that reads text; :meth:`utterances` cuts by it
    - ``DURATION_OUTPUT_NAMES`` — candidate ONNX output names that carry a
                             per-phoneme duration/frame-count tensor, used by
                             :meth:`_find_duration_output` for the alignment
                             feature (see ``docs/usage.md``).

    Adapters are stateless between requests
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    One adapter instance serves every request a voice receives, and a server
    runs those concurrently. Anything belonging to a single request — the
    reference clip, its transcription, sampling seeds, decoded prompts —
    therefore rides on the :class:`AdapterSynthesisRequest` and comes back in
    the :class:`AdapterSynthesisResult`; writing it to ``self`` hands one
    caller's voice to the next caller.

    What may live on the instance is setup: what ``__init__``, ``configure``,
    ``configure_from_params``, ``parse_onnx_meta`` and ``load_voice`` derive
    from the voice's config, plus the individual values a request-path helper is
    allowed to memoize, named one by one in ``MEMOIZED_WRITES``. A memoized
    value must be safe to serve to the next request — a lazily opened
    auxiliary session, a KV-cache shape read off the model, a cache keyed on
    the input it was derived from. ``tests/engines/test_adapter_statelessness.py``
    holds every adapter to this.
    """

    # ``{method: {attribute}}`` — the exact writes a request-path method may
    # make, each one a claim that the value is either a property of the model
    # or a cache keyed on what produced it. Scoped per attribute so exempting
    # a method does not blanket-exempt everything else it touches.
    MEMOIZED_WRITES: Dict[str, frozenset] = {}

    # Candidate ONNX output names that expose per-phoneme durations for this
    # engine family (matched case-insensitively against
    # ``session.get_outputs()`` names by :meth:`_find_duration_output`).
    # Empty by default: engines opt in per-family. Listing a name here does
    # NOT guarantee a given checkpoint's export has it — real exports vary;
    # this only makes detection automatic once a model *does* expose one.
    DURATION_OUTPUT_NAMES: List[str] = []

    # The engine that ``TTSVoice.load`` gives the voice config, over the one the config
    # names. ``None`` leaves the engine to the config.
    ENGINE: Optional[Engine] = None

    # True for an engine that reads the ``tokenizer.json`` of an index entry, which then
    # has no vocab or tokens file.
    READS_TOKENIZER_JSON: bool = False

    # True for an adapter that reads the text of a phonemizing voice itself, in ``read_text``.
    READS_TEXT: bool = False

    # True for an adapter whose engine has speaker names of its own. The voice then
    # passes a name that its ``speaker_id_map`` lacks to the engine, and does not reject it.
    SPEAKER_NAMES: bool = False

    # True for an adapter that runs a VITS graph, whose embedding has ``num_symbols`` rows.
    VITS_GRAPH: bool = False

    # False for an adapter whose engine cannot change its pace: it reads neither
    # ``length_scale`` nor a speed key of its own. ``AudioPost.stretch_pace`` then
    # stretches its audio instead.
    PACE_CONTROL: bool = True

    # True for an adapter whose own pace control does not make the speech at the pace asked
    # for. With ``AudioPost.stretch_pace`` the engine then speaks at the voice's own pace and
    # its audio is stretched, as for an engine without pace control. A call that names the
    # engine's own speed key still goes to the engine.
    PACE_BY_STRETCH: bool = False

    # The most text one model call reads, as ``utterance_length`` measures it: characters
    # unless the engine says otherwise. ``None`` for an engine that does not cut its text.
    max_utterance_len: Optional[int] = None
    utterance_length: Callable[[str], int] = len
    # The keys of ``SynthesisConfig.extra`` that set the limit of one call; the first present wins.
    utterance_len_keys: Tuple[str, ...] = ("max_chunk_chars",)
    # False: each sentence is its own model call.
    packs_sentences: bool = True
    # False: a blank line does not end a piece.
    paragraphs_end_pieces: bool = True

    # The most ids one model call reads. ``None`` means the engine is never cut.
    # An engine that sets it also sets ``bos``, ``eos``, ``word_gap`` and
    # ``clause_marks`` (a set of ids) in ``configure``; :meth:`_cut` reads them.
    max_input_tokens: Optional[int] = None
    bos: int
    eos: int
    word_gap: int
    clause_marks: set

    # ------------------------------------------------------------------
    # One graph: these two. More than one graph, or a loop: synthesize().
    # ------------------------------------------------------------------

    def build_feed_dict(
        self,
        request: AdapterSynthesisRequest,
        session: onnxruntime.InferenceSession,
    ) -> Dict[str, np.ndarray]:
        """The ``{name: array}`` dict of the one ``session.run`` call of :meth:`synthesize`."""
        raise NotImplementedError(_NO_SINGLE_GRAPH.format(type(self).__name__, "build_feed_dict"))

    def parse_outputs(
        self,
        outputs: List[np.ndarray],
        request: AdapterSynthesisRequest,
        output_names: Optional[List[str]] = None,
    ) -> AdapterSynthesisResult:
        """The audio, and the extras, of the output tensors of that call.

        ``output_names`` are the names of ``session.get_outputs()``, in the order of
        ``outputs``, or ``None`` when the session has none (a mock in a test). An engine
        with alignments finds its duration tensor by name (:meth:`_find_duration_output`).
        """
        raise NotImplementedError(_NO_SINGLE_GRAPH.format(type(self).__name__, "parse_outputs"))

    @abstractmethod
    def default_params(self) -> Dict[str, float]:
        """
        Return the engine's default scale / control parameters.

        Keys must match what the adapter reads from ``request.params``. The values must
        not change after :meth:`configure`: a voice reads them once. Examples::

            VITS:        {"noise_scale": 0.667, "length_scale": 1.0, "noise_w_scale": 0.8}
            OptiSpeech:  {"d_factor": 1.0, "p_factor": 1.0, "e_factor": 1.0}
        """

    # ------------------------------------------------------------------
    # Optional
    # ------------------------------------------------------------------

    def output_gain(self, params: Mapping[str, Any]) -> float:
        """The factor of the audio of a call with the request *params*.

        ``TTSVoice`` applies it after it levels the sentence. A level that is part of the
        voice, such as a quiet whisper style, comes from here, because the levelling of the
        sentence would remove it from the audio of the engine.
        """
        return 1.0

    def length_scale_params(self, length_scale: float) -> Dict[str, float]:
        """The engine's own speed parameters for a VITS-style ``length_scale``.

        A length scale above 1 makes the speech slower. An engine that reads
        ``length_scale`` itself keeps this default, which returns nothing. An
        engine with a speed key of its own returns that key, scaled the way the
        engine reads it. ``TTSVoice`` sets the key from it, unless the voice config
        or the call names the key. A key the voice config names is scaled when the
        call changes the length scale, by the ratio this hook gives between the
        call's length scale and the voice's.
        """
        return {}

    def pitch_shift_params(self, semitones: float, params: Mapping[str, Any],
                           session: Any, speaker: Optional[int] = None) -> Dict[str, float]:
        """The engine's own pitch keys for a shift of *semitones*, or nothing.

        *params* are the engine's settings as the voice resolves them (the engine's defaults,
        the voice's ``engine_params`` and the call's ``extra``), so a pitch the voice already
        sets is shifted from where it is. *session* is the voice's model, for an engine whose
        graph may lack the inputs. *speaker* is the speaker id the call resolves to, for an
        engine whose pitch depends on the speaker. ``None`` means the engine's first speaker
        (speaker 0): a single-speaker voice, or a multi-speaker voice with no default speaker,
        whose engine is fed speaker 0. Returning nothing leaves the shift to the finished audio
        (:func:`phoonnx.audio_fx.pitch_shift`). An engine that returns keys makes the shift
        itself, so the formants stay where the voice has them.
        """
        return {}

    def pitch_range_params(self, pitch_range: float, params: Mapping[str, Any],
                           session: Any, speaker: Optional[int] = None) -> Dict[str, float]:
        """The engine's own keys for a pitch range of *pitch_range* times the voice's, or nothing.

        ``<prosody range>`` reaches only an engine that returns keys here; on any other it
        has no effect. *params*, *session* and *speaker* are as for :meth:`pitch_shift_params`.
        """
        return {}

    @property
    def takes_symbols(self) -> bool:
        """Whether the model reads phoneme symbols, so an inline ``[[...]]`` block can reach it.

        An adapter that overrides :meth:`encode_text` reads text, and one that
        sets this to False has no symbol input at all.
        """
        return type(self).encode_text is BaseOnnxAdapter.encode_text

    def takes_language(self, code: str) -> bool:
        """Whether a call may ask this engine to speak the language *code* (a BCP-47 tag).

        For a model that speaks several languages and is told which by the tag itself, on a
        voice with no ``lang_id_map``. The tag then reaches the adapter as
        ``SynthesisConfig.language``. False for every other engine, whose voice speaks the
        language it was made for.
        """
        return False

    def encode_text(self, text: str, voice: Any, syn_config: Any) -> List[List[int]]:
        """Turn text into the model's input token-id sequences, one per sentence.

        *text* comes from ``voice.frontend.prepare``, so it is normalised and
        diacritized already. Every engine receives text and produces the ids its
        model consumes. The default is the phoneme pipeline — phonemize with no
        text stage, then vocab-tokenize. Text-token engines (e.g. Chatterbox,
        whose subword BPE does its own normalization) override this to BPE the
        text directly. ``voice`` exposes the frontend / tokenizer.
        """
        stages = Stages(normalize=False, diacritize=False)
        return [voice.tokenizer.tokenize(p) for p in voice.frontend.phonemize(text, stages) if p]

    def utterances(self, text: str, syn_config: Any = None, max_len: Optional[int] = None,
                   spans: bool = False) -> List[str]:
        """``text`` in pieces of at most ``max_utterance_len``, one for each model call.

        ``max_len`` replaces the engine's limit, and a key of ``utterance_len_keys`` in
        ``syn_config.extra`` replaces both. A null value reads as an absent key. ``spans``
        keeps ``|...|`` phoneme spans whole.
        """
        limit = self.max_utterance_len if max_len is None else max_len
        extra = {} if syn_config is None else syn_config.extra
        key = next((k for k in self.utterance_len_keys if extra.get(k) is not None), None)
        if key is not None:
            try:
                limit = int(extra[key])
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"{key} must be a number, got {extra[key]!r}") from None
        return chunk_text(text, max(1, limit), length=self.utterance_length, spans=spans,
                          pack=self.packs_sentences, paragraphs=self.paragraphs_end_pieces)

    def make_encoder(self, voice_config: Any, frontend: TextFrontend, tokenizer: Any) -> Encoder:
        """The encoder that turns text into this engine's ids.

        The default reads the symbols of the frontend. An adapter that overrides
        :meth:`encode_text` gets a :class:`TextEncoder` that hands the whole prepared text to
        ``encode_text``, which cuts it itself. An engine that tokenizes each chunk itself returns
        a ``TextEncoder`` of its own.
        """
        if type(self).encode_text is BaseOnnxAdapter.encode_text:
            return SymbolEncoder(frontend, tokenizer, final_marks_of(voice_config))
        voice = SimpleNamespace(config=voice_config, frontend=frontend, tokenizer=tokenizer)
        return TextEncoder(frontend, lambda text, config: self.encode_text(text, voice, config),
                           whole_text=True)

    def read_text(self, text: str, voice: Any, config: Any, stages: Any) -> Iterator[Any]:
        """Yield the :class:`~phoonnx.voice.Utterance` objects of *text*, one per engine call.

        Only an adapter with ``READS_TEXT`` is asked. An engine that needs more than ids from
        the text, such as the word each token belongs to, reads it here, through
        ``voice.frontend`` and ``voice.tokenizer``, and puts what it learned in
        ``Utterance.params``. Those values join the request params of that utterance.
        """
        raise NotImplementedError

    def synthesize(
        self,
        request: AdapterSynthesisRequest,
        session: onnxruntime.InferenceSession,
    ) -> AdapterSynthesisResult:
        """Run full inference for one request.

        Default is the single static-graph path: ``build_feed_dict`` →
        ``session.run`` → ``parse_outputs``. Multi-ONNX / iterative engines
        (e.g. flow-matching, where ``session`` is one of several graphs and the
        output is produced by a sampling loop) override this to run their own
        pipeline. ``session`` is the voice's primary model; any auxiliary graphs
        are loaded in :meth:`configure` from ``engine_params``. A request longer
        than ``max_input_tokens`` runs as several pieces whose audio is joined;
        a cut request returns no extras.
        """
        results = []
        for piece in self._cut(request):
            feed = self.build_feed_dict(piece, session)
            outputs = session.run(None, feed)
            results.append(self.parse_outputs(outputs, piece, output_names=self._output_names(session)))
        if len(results) == 1:
            return results[0]
        return AdapterSynthesisResult(audio=np.concatenate([r.audio for r in results]))

    def synthesize_stream(
        self,
        request: AdapterSynthesisRequest,
        session: onnxruntime.InferenceSession,
    ) -> Iterator[AdapterSynthesisResult]:
        """Yield the audio of one request in parts; joined, they are :meth:`synthesize`'s audio.

        An engine that makes audio in steps yields each part once it exists. The
        default yields the one result of :meth:`synthesize`.
        """
        yield self.synthesize(request, session)

    @classmethod
    def graphs_to_open(cls, model_path, config_dict: dict, config_dir: str,
                       engine_params: Optional[dict] = None) -> Tuple[Any, dict, Optional[str]]:
        """The graph to open, the config ``engine_params``, and the name of the adapter that must read the voice.

        A config names its files (each ``*_path``) relative to its own folder. The name is
        None when the usual choice of adapter applies. *engine_params* are those of the caller.
        """
        params = config_dict.get("engine_params") or {}
        params = {**params, **{key: os.path.join(config_dir, name) for key, name in config_files(params).items()}}
        return model_path, params, None

    @classmethod
    def streaming_adapter(cls) -> Optional[str]:
        """The adapter that reads a split voice of this engine; None when the engine cannot stream split graphs."""
        return None

    @staticmethod
    def detect(
        config: Optional[Dict[str, Any]] = None,
        session: Optional[onnxruntime.InferenceSession] = None,
    ) -> bool:
        """Return ``True`` if this adapter handles the given model."""
        return False

    def parse_onnx_meta(
        self, session: onnxruntime.InferenceSession,
    ) -> Dict[str, Any]:
        """
        Extract engine-specific parameters from ONNX model metadata.
        """
        return {}

    def configure(self, voice_config: Any) -> None:
        """
        Set up engine-specific runtime state from the resolved VoiceConfig.

        Called once when a ``TTSVoice`` is constructed, after the adapter has
        been selected.  Engines that need extra ONNX models (e.g. Matcha-TTS
        loading its vocoder from ``voice_config.engine_params``) build them
        here.  Default: no-op.
        """
        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _cut(self, request: AdapterSynthesisRequest) -> List[AdapterSynthesisRequest]:
        """*request* cut into pieces of at most ``max_input_tokens`` ids.

        The request's ids run from ``bos`` to ``eos``. A piece ends after the
        last clause mark that fits, else before the last word gap that fits; the
        word gap at the cut is dropped. Every piece gets ``bos`` and ``eos``
        again, and each side stream is cut at the same places. The request's own
        ``bos`` and ``eos`` keep their stream values; every ``bos`` and ``eos``
        the cut adds gets the neutral value 0.
        """
        limit = self.max_input_tokens
        if limit is None or request.phoneme_ids.shape[1] <= limit:
            return [request]
        body = request.phoneme_ids[0].tolist()[1:-1]
        room = limit - 2
        spans = []
        start = 0
        while len(body) - start > room:
            window = range(start + room - 1, start, -1)
            cut = next((i + 1 for i in window if body[i] in self.clause_marks), None)
            if cut is not None:
                end, resume = cut, cut + (body[cut] == self.word_gap)
            else:
                gap = next((i for i in range(start + room, start, -1) if body[i] == self.word_gap), None)
                if gap is None:
                    raise ValueError(f"one word is longer than {limit} tokens")
                end, resume = gap, gap + 1
            spans.append((start, end))
            start = resume
        spans.append((start, len(body)))
        streams = {name: getattr(request, name)[0].tolist()
                   for name in SIDE_STREAMS if getattr(request, name) is not None}
        pieces = []
        last = len(spans) - 1
        for index, (start, end) in enumerate(spans):
            piece_ids = [self.bos] + body[start:end] + [self.eos]
            fields = {name: np.array([[values[0] if index == 0 else 0]
                                      + values[1:-1][start:end]
                                      + [values[-1] if index == last else 0]], dtype=np.int64)
                      for name, values in streams.items()}
            pieces.append(replace(request,
                                  phoneme_ids=np.array([piece_ids], dtype=np.int64),
                                  phoneme_lengths=np.array([len(piece_ids)], dtype=np.int64),
                                  **fields))
        return pieces

    @staticmethod
    def _input_rank(
        session: onnxruntime.InferenceSession, name: str,
    ) -> Optional[int]:
        """The declared rank of input *name*, or ``None`` if the graph has no such input."""
        inp = graph_inputs(session).get(name)
        return len(inp.shape) if inp is not None else None

    @staticmethod
    def _filter_inputs(
        args: Dict[str, np.ndarray],
        session: onnxruntime.InferenceSession,
    ) -> Dict[str, np.ndarray]:
        expected = graph_inputs(session)
        return {k: v for k, v in args.items() if k in expected}

    @staticmethod
    def _output_names(session: onnxruntime.InferenceSession) -> List[str]:
        return [o.name for o in session.get_outputs()]

    def _find_duration_output(
        self,
        outputs: List[np.ndarray],
        output_names: Optional[List[str]],
    ) -> Optional[np.ndarray]:
        """Locate a per-phoneme duration/frame-count tensor among ``outputs``
        by matching ``output_names`` against ``self.DURATION_OUTPUT_NAMES``.

        Returns the raw tensor (still in the model's native unit — mel
        frames for two-stage engines, audio-decoder frames for single-stage
        ones; converted to samples uniformly in ``TTSVoice.render``
        via ``VoiceConfig.hop_length``), or ``None`` if this particular
        export doesn't expose one. Never raises — callers degrade to "no
        alignment available" when this returns ``None``.
        """
        if not output_names or not self.DURATION_OUTPUT_NAMES:
            return None
        candidates = {c.lower() for c in self.DURATION_OUTPUT_NAMES}
        for name, arr in zip(output_names, outputs):
            if name and name.lower() in candidates and arr is not None:
                return np.asarray(arr)
        return None
