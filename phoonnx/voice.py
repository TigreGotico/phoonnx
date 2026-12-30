"""``TTSVoice``: load a voice, turn text into utterances, turn each utterance into audio.

The engine adapters of ``phoonnx.engines`` do the ONNX input and output, so one class serves every engine.
"""
import copy
import json
import os.path
import threading
import wave
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from functools import cached_property
from types import MappingProxyType
from typing import (Any, Callable, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple,
                    Union, Dict)

import numpy as np
import onnxruntime
from scriptconv.frontend import FrontendConfig, Stages, TextFrontend

from phoonnx.alignment import UNSET, as_written, ensure_alignment_session, fold_alignments
from phoonnx.audio import AudioChunk, PhonemeAlignment, level_audio, stretched_counts, write_wav
from phoonnx.config import VoiceConfig, SynthesisConfig, SpeakerReference, Alphabet, Engine, _voice_phonemizer, \
    check_lang_supported, get_text_casing, spoken_lang_id, voice_frontend, without_normalizer
from scriptconv.graph import DEFAULT_GRAPH
from phoonnx.engines import detect_engine, get_adapter
from phoonnx.engines.xvits import XVitsAdapter
from phoonnx.encoders import SIDE_STREAMS, Encoder, SymbolEncoder, Utterance, final_marks_of, stages_of
from phoonnx.engines.base import AdapterSynthesisRequest, BaseOnnxAdapter
from scriptconv.phonemizers.base import BasePhonemizer, PhonemizedChunks
from phoonnx.providers import ProviderSpec, make_session, resolve_providers, resolve_threads
from phoonnx.reference_audio import load_reference_audio
from phoonnx import audio_fx
from phoonnx.expression import dramatized
from phoonnx.sounds import Sounds
from phoonnx.ssml import Piece, parse_ssml, strip_ssml
from phoonnx.ssml.pieces import Mark
from phoonnx.ssml.reader import within_budget
from phoonnx.errors import FrontendMismatchError, NonFiniteAudioError, VoiceLoadError
from phoonnx.language_readers import LanguageReaders, reading_corrections
from phoonnx.line_breaks import pause_at_line_breaks
from phoonnx.loading import adapter_name, check_num_symbols, streaming_graphs
from phoonnx.pacing import LEADING_MARK, Join, is_known, joined, runs_on, stop_ms, with_last, with_pauses
from phoonnx.pauses import SENTENCE_ENDS, VERSE_LINE_END, between, edges, end_of, marks_of, passages, pauses_for
from phoonnx.phonemic import inline_blocks, phonemic_chunks, respell_rhotics
from phoonnx.postprocess import PostProcessing, PostRun
from phoonnx.provenance import check_provenance, has_provenance_block
from phoonnx.spellings import PhoneticSpellings
from phoonnx.tokenizer import TTSTokenizer
from phoonnx.util import LOG


@dataclass
class TTSVoice:
    session: onnxruntime.InferenceSession
    config: VoiceConfig
    phonetic_spellings: Optional[PhoneticSpellings] = None
    phonemizer: Optional[BasePhonemizer] = None
    adapter: Optional[BaseOnnxAdapter] = None

    # The file behind ``session``; None for a voice made from a session, which gets no alignment retrofit.
    model_path: Optional[str] = None
    # Mend the words and liaisons that eSpeak misreads in French and English (scriptconv's
    # ``espeak_corrections``). Off, an eSpeak voice gets the phonemes of eSpeak, as in training.
    # A voice of another phonemizer never reads it.
    correct_readings: bool = False
    # UNSET until the first request for alignments; then the patched session, or None if there is none.
    _alignment_session: Any = field(default=UNSET, repr=False, compare=False)
    # The built frontend, with the phonemizer and config values it was built from.
    _frontend: Optional[TextFrontend] = field(default=None, init=False, repr=False, compare=False)
    _frontend_phonemizer: Optional[BasePhonemizer] = field(default=None, init=False, repr=False,
                                                           compare=False)
    _frontend_key: Any = field(default=None, init=False, repr=False, compare=False)
    # Set by with_frontend; it replaces the frontend built from the phonemizer.
    _pinned_frontend: Optional[TextFrontend] = field(default=None, init=False, repr=False, compare=False)
    # The encoder, with the frontend, tokenizer and adapter it was built from.
    _encoder: Optional[Encoder] = field(default=None, init=False, repr=False, compare=False)
    _encoder_parts: Tuple[Any, ...] = field(default=(), init=False, repr=False, compare=False)
    # None when the voice has nothing to check.
    _provenance_thread: Optional[threading.Thread] = field(default=None, init=False, repr=False,
                                                           compare=False)

    @cached_property
    def _post(self) -> PostProcessing:
        return PostProcessing()

    @cached_property
    def _languages(self) -> LanguageReaders:
        return LanguageReaders()

    def __post_init__(self):
        try:
            self.phonetic_spellings = PhoneticSpellings.from_lang(self.config.lang_code)
        except FileNotFoundError:
            pass

        # The model file name, e.g. "tdt-TL_joao": the full path is a cache path.
        voice_name = Path(self.model_path).stem if self.model_path else "<voice>"

        # Made at load, so that concurrent first requests share one.
        self._post = PostProcessing()
        self._languages = LanguageReaders()

        # Phonemizer
        if self.phonemizer is None:
            # A language with no backend fails here with a typed error, not at the first synthesis.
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

        # Engine runtime state, e.g. the vocoder of Matcha.
        self.adapter.configure(self.config)
        self._provenance_thread = self._start_provenance_check(voice_name)

    def _start_provenance_check(self, voice_name: str) -> Optional[threading.Thread]:
        """Start :func:`check_provenance` in a daemon thread, or return None when there is nothing to check.

        The frontend is built here, so that the thread and a first synthesis never build it
        twice. Only its ``identity()``, which can take seconds, runs in the thread. A frontend
        that fails to build is built again in the thread, which reports it.
        """
        if not has_provenance_block(self):
            return None
        try:
            frontend = self.frontend
        except Exception:
            frontend = None
        thread = threading.Thread(target=check_provenance, args=(self, voice_name, frontend),
                                  name=f"phoonnx-provenance-{voice_name}", daemon=True)
        thread.start()
        return thread

    def warmup(self) -> None:
        """Run one inference of a single id, to pay ONNX Runtime's first-call cost before a request.

        An engine that cannot read such a request is skipped with a debug log.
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
        """The tokenizer of the voice config."""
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
        """Load the ONNX model at *model_path* with its config into a voice.

        :param model_path: The ONNX voice model.
        :param config_path: The JSON voice config, by default ``model_path + ".json"``.
            A voice with no config file raises :class:`~phoonnx.errors.VoiceLoadError`.
        :param vocab_path: A JSON vocabulary file.
        :param tokenizer_config_path: A JSON tokenizer config, read together with *vocab_path*.
        :param phonemes_txt: A tokens file (``.txt`` or ``.json``) that replaces the config's phoneme list.
        :param phoneme_map: Not read.
        :param lang_code: Language code that replaces the config's.
        :param phoneme_type_str: Phoneme type that replaces the config's, e.g. "ipa".
        :param alphabet_str: Alphabet that replaces the config's.
        :param engine_params: Engine settings that win over the config's. A path here is used as
            written; a relative ``*_path`` in the config is relative to the config folder.
        :param providers: Ordered ONNX Runtime providers for every graph of the voice. By default
            ``PHOONNX_ONNX_PROVIDERS``, else the best one the runtime offers.
        :param warmup: Run :meth:`warmup` before returning.
        :param phonemizer_lang: The language the phonemizer reads when it differs from *lang_code*.
        :param threads: Threads per graph operator in every session of the voice. By default
            ``PHOONNX_ORT_THREADS``, else ONNX Runtime's one per core.
        :param frontend: A text frontend for :meth:`with_frontend`.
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
        # The copy shares the loaded engines and keeps its own conversion slot.
        voice._post = copy.copy(self._post)
        return voice

    @property
    def frontend(self) -> TextFrontend:
        """The text frontend that takes this voice's text to phonemes.

        It reads :attr:`phonemizer`, whose ``normalizer`` becomes the normalisation hook, so it
        runs before diacritization. A backend that owns ``normalize`` normalises itself. A
        change to the phoneme type, language, text casing, ``keep_punctuation`` or
        ``normalizer`` builds a new frontend. Another :attr:`phonemizer` object, as the Vosk
        voices assign, replaces the backend only.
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
                                            corrections=reading_corrections(self, self.config.phoneme_type))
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
        """Text to phonemes grouped by sentence, with no diacritizer.

        Inline ``[[phoneme]]`` blocks reach the output as written.

        :param text: Text to phonemize.
        :param lang: Language code to phonemize in; defaults to the voice's own
            ``lang_code``. Used to phonemize a cloning reference transcription in
            *its* language (which may differ from the target's).
        :return: List of phonemes for each sentence.
        """
        name = self._languages.entry(self, lang or self.config.lang_code)
        if name is None:
            return self.frontend.phonemize(text, Stages(diacritize=False, lang=lang))
        return self._languages.encoder(self, name).frontend.phonemize(text, Stages(diacritize=False, lang=name))

    def _iter_phonemes(
            self, text: str, src_alphabet: Alphabet, tgt_alphabet: Alphabet, stages: Stages,
    ) -> Iterable[Tuple[List[str], Dict[str, List[int]], Optional[str]]]:
        """Yield ``(phonemes, streams, text)`` per chunk of *text*, converted as its alphabet asks.

        ``streams`` holds the per-symbol values a phonemizer gives beside its symbols, keyed by
        ``AdapterSynthesisRequest`` field. Phonemic input has no streams, and its text is None.
        """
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
                text = respell_rhotics(text, self.tokenizer.vocabulary.char2idx,
                                       self.config.phoneme_type)
            for phonemes in phonemic_chunks(text, tgt_alphabet):
                yield phonemes, {}, None
            return

        # Graphemes: the text frontend reads the whole text, then yields one chunk at a time.
        for segment in self.frontend.segments(text, stages):
            yield list(segment.phonemes), {name: list(values) for name, values in segment.streams.items()
                                           if name in SIDE_STREAMS}, segment.text

    @property
    def _voice_name(self) -> str:
        return Path(self.model_path).stem if self.model_path else "<voice>"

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
        elif (name := self._languages.entry(self, language_id)) is not None:
            encoder = self._languages.encoder(self, name)
            config = replace(config, stages=replace(stages_of(config), lang=name))
        for utterance in self._read(text, config, encoder):
            yield replace(utterance, language_id=language_id)

    def _read(self, text: str, config: SynthesisConfig, encoder: Encoder) -> Iterator[Utterance]:
        """The utterances of :meth:`prepare`, with no language id."""
        LOG.debug("text=%s", text)
        spoken = text
        if self.phonetic_spellings and config.phonetic_spellings:
            spoken = self.phonetic_spellings.apply(spoken)

        src_alphabet = config.input_alphabet if config.input_alphabet is not None else Alphabet.GRAPHEMES
        if src_alphabet == Alphabet.GRAPHEMES:
            spoken = inline_blocks(pause_at_line_breaks(spoken), self.config.alphabet, self.adapter.takes_symbols,
                                   self.config.lang_code, self._voice_name)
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

    def synthesize(
            self,
            text: str,
            syn_config: Optional[SynthesisConfig] = None,
            include_alignments: bool = False,
            *,
            _post_run: Optional[PostRun] = None,
            _join: Optional[Join] = None,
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
        if syn_config.audio.expression and _join is None and syn_config.input_alphabet in (None, Alphabet.GRAPHEMES):
            self._language_id(syn_config.language)  # a language that the voice does not speak is refused as without expression
            whole = [Piece(text, self._text_lang(syn_config))]
            pieces = dramatized(whole, whole[0].lang, self._sound_length(syn_config))
            if pieces != whole:
                yield from self.synthesize_ssml(text, syn_config, include_alignments=include_alignments, _pieces=pieces)
                return
        # Loaded before the text is read, so a missing extra or reference fails first.
        post = _post_run or self._post.start(syn_config)
        join = _join or Join(pauses_for(syn_config.audio.pauses, text))
        if join.pauses is not None and syn_config.input_alphabet in (None, Alphabet.GRAPHEMES):
            yield from self._paused(text, syn_config, include_alignments, post, join)
            return
        for utterance in self.prepare(text, syn_config):
            yield self._render(utterance, syn_config, include_alignments, post)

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

    def _paused(self, text: str, config: SynthesisConfig, include_alignments: bool, post: PostRun,
                join: Join) -> Iterator[AudioChunk]:
        """:meth:`synthesize` with the pauses of *join*: the silence at each mark has the length it asks for.

        The silence between two sentences is at the start of the second one, so a chunk never waits for the next."""
        pauses = join.pauses
        if pauses.pace != 1.0:
            length = config.length_scale if config.length_scale is not None else self._voice_length_scale()
            config = replace(config, length_scale=length / pauses.pace)
        if runs_on(text):
            join.runs_on()
        lead = LEADING_MARK.match(text)
        if lead:  # "<emphasis>oui</emphasis>, puis": the mark belongs to the words before it
            for kind in marks_of(lead[0] + " "):
                join.at_least(getattr(pauses, kind, 0))
            text = text[lead.end():]
        for passage in passages(text):
            kind = ""
            # Only the corrections of the readings know the mark of a line of verse.
            words = passage.text if self.correct_readings else passage.text.replace(VERSE_LINE_END, "")
            ended: Optional[Tuple[np.ndarray, int, str]] = None
            for utterance, last in with_last(self.prepare(words, config)):
                if ended:
                    join.at_least(stop_ms(*ended, pauses, utterance.text))
                chunk = self._render(utterance, config, True, post)
                chunk = with_pauses(chunk, utterance, pauses, self.config, include_alignments)
                kind = end_of(utterance.text, chunk.phonemes)
                if last:
                    kind = end_of(passage.text, ())
                chunk = joined(chunk, join, trailing=not kind and join.shared and (last or is_known(utterance)))
                yield chunk
                audio, rate = np.asarray(chunk.audio_float_array), chunk.sample_rate
                join.follows(edges(audio, rate)[1] / rate)
                ended = (audio, rate, kind) if kind else None
            if ended:
                join.at_least(stop_ms(*ended, pauses))
                if kind in ("question", "exclamation") and not passage.after:
                    join.aside = between(audio, rate, "aside", pauses) / rate
            if passage.after:
                # A blank line after "langage :" sets the words apart, and the sentence goes on.
                join.at_least(getattr(pauses, passage.after if kind in SENTENCE_ENDS else "line"))

    def stream(self, text: str, config: Optional[SynthesisConfig] = None) -> Iterator[AudioChunk]:
        """Synthesize *text* and yield its audio as the engine makes it.

        An engine with ``synthesize_stream`` yields parts of a sentence, and any other
        engine one chunk per sentence. The parts join to the audio of :meth:`synthesize`.
        Peak normalisation, a loudness target, pauses (``audio.pauses``), ``audio.expression``, voice conversion
        and super-resolution need the whole sentence, so with any of them on each sentence is one chunk. The first
        part of a sentence carries its phonemes and ids.
        """
        config = self._resolve_reference(config or SynthesisConfig())
        post = self._post.start(config)
        if config.audio.expression or pauses_for(config.audio.pauses, text) is not None:
            yield from self.synthesize(text, config, _post_run=post)
            return
        whole_sentence = (config.audio.normalize or config.audio.target_loudness is not None
                          or post.active or self._pace_stretch(config) != 1.0)
        for utterance in self.prepare(text, config):
            if whole_sentence:
                yield self._render(utterance, config, False, post)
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
        return self._render(utterance, config, alignments, self._post.start(config))

    def _render(self, utterance: Utterance, syn_config: SynthesisConfig, include_alignments: bool,
                post: PostRun) -> AudioChunk:
        """:meth:`render` with the post-processing already loaded."""
        if include_alignments:
            # BPE-style tokenizers have no vocabulary: no alignments, no error.
            tokenizer = self.config.tokenizer
            include_alignments = tokenizer is not None and tokenizer.vocabulary is not None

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
                phoneme_id_samples = stretched_counts(phoneme_id_samples,
                                                       len(stretched) / max(1, mono.size))
            audio = stretched

        audio = self._level(audio, syn_config)

        # VC and SR each change the rate of the samples, so the chunk must
        # report the rate that came back with them, not the voice's native one
        spoken = np.size(audio)
        audio, chunk_sr = post.apply(audio, self.config.sample_rate)
        if phoneme_id_samples is not None and np.size(audio) != spoken:
            # The counts are samples of the audio that leaves, as sample_rate is.
            phoneme_id_samples = stretched_counts(phoneme_id_samples, np.size(audio) / max(1, spoken))

        ids = list(utterance.ids)
        phoneme_alignments = None
        if include_alignments and phoneme_id_samples is not None:
            phoneme_alignments = as_written(fold_alignments(ids, phoneme_id_samples, tokenizer), utterance, self.config)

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

    def _ensure_alignment_session(self) -> Optional[onnxruntime.InferenceSession]:
        """A session of this model with a duration output, or None. Tried once per voice, the
        negative result included."""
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

    def synthesize_wav(
            self,
            text: str,
            wav_file: wave.Wave_write,
            syn_config: Optional[SynthesisConfig] = None,
            set_wav_format: bool = True,
    ) -> None:
        """Synthesize *text* and write it to *wav_file*.

        :param set_wav_format: Set the WAV format of *wav_file* from the audio.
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
        words a manner of :mod:`phoonnx.expression`; ``<audio src="sound:laugh">`` plays a sound of the
        voice; ``<amazon:auto-breaths>`` and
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
        post = self._post.start(base)  # one for all pieces: one rate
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
        join = Join(pauses_for(base.audio.pauses, strip_ssml(ssml) if _pieces is None else ssml), shared=True)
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

        def lead_in(pause_ms: int, marks: Sequence[Mark], at_rate: int) -> Iterable[AudioChunk]:
            """A pause with its marks inside it, each at the millisecond it was written at."""
            done_ms = 0
            for mark in marks:
                at = min(max(mark.at_ms, done_ms), pause_ms)
                if at > done_ms:
                    yield passed(silence(at_rate * at // 1000 - at_rate * done_ms // 1000, at_rate))
                    done_ms = at
                if on_mark is not None:
                    on_mark(mark.name, elapsed())
            if pause_ms > done_ms:
                yield passed(silence(at_rate * pause_ms // 1000 - at_rate * done_ms // 1000, at_rate))

        def sound(piece: Piece, at_rate: int) -> Iterable[AudioChunk]:
            """A piece with no words: its pause and marks, then its sound if it has one."""
            yield from lead_in(piece.pause_ms, piece.marks, at_rate)
            if piece.sound is not None:
                yield passed(tone(piece.sound.kind, piece.sound.ms, piece.sound.volume, at_rate))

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
            lead = [piece.pause_ms, piece.marks]

            def before_audio(at_rate: int) -> Iterable[AudioChunk]:
                """The sounds still waiting, then the pause and the marks, ahead of a piece's audio."""
                while waiting:
                    yield from sound(waiting.popleft(), at_rate)
                pause_ms, marks = lead
                lead[:] = [0, ()]
                yield from lead_in(pause_ms, marks, at_rate)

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
                                     include_alignments=include_alignments, _post_run=post, _join=join)
            if piece.duration_ms is not None or piece.max_duration_ms is not None:
                spoken = self._fitted(list(spoken), piece)
                if spoken and join.pauses is not None:
                    last = np.asarray(spoken[-1].audio_float_array)
                    join.resized(edges(last, spoken[-1].sample_rate)[1] / spoken[-1].sample_rate)
            for index, chunk in enumerate(spoken):
                # Silence is made at the rate of the speech that follows it, which post-processing
                # (e.g. super-resolution) may have moved off the model's native rate.
                yield from before_audio(chunk.sample_rate)
                if piece.breaths and index and index % piece.breaths.every == 0:
                    yield passed(tone("breath", piece.breaths.ms, piece.breaths.volume, chunk.sample_rate))
                chunk = self._with_effects(chunk, effects_piece,
                                           seed=None if seed is None else seed + 1000 + index)
                yield passed(self._declicked(chunk))
            # A piece that made no audio still owes its pause and its marks.
            yield from before_audio(rate or self.config.sample_rate)
        for piece in waiting:  # no words at all: the model's own rate
            yield from sound(piece, self.config.sample_rate)

    def _native_pitch(self, piece: Piece, base: SynthesisConfig) -> Tuple[Dict[str, Any], bool]:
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

    @staticmethod
    def _declicked(chunk: AudioChunk) -> AudioChunk:
        """`chunk`, faded in or out where it would start or stop on a loud sample (else itself)."""
        samples = np.asarray(chunk.audio_float_array, dtype=np.float32)
        smoothed = audio_fx.declick(samples, chunk.sample_rate)
        if smoothed is samples or len(samples) < 2:
            return chunk
        return replace(chunk, audio_float_array=smoothed, _audio_int16_array=None, _audio_int16_bytes=None)

    @staticmethod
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
