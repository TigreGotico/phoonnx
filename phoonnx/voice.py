"""``TTSVoice``: load a voice, turn text into utterances, turn each utterance into audio.

The engine adapters of ``phoonnx.engines`` do the ONNX input and output, so one class serves every engine.
"""
import copy
import json
import numbers
import threading
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path
from functools import cached_property
from types import MappingProxyType
from typing import (Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence, Tuple,
                    Union, Dict)

import numpy as np
import onnxruntime
from scriptconv.frontend import FrontendConfig, Stages, TextFrontend

from phoonnx.alignment import UNSET, ensure_alignment_session, fold_alignments
# level_audio is a public name of this module
from phoonnx.audio import (AudioChunk, PhonemeAlignment as PhonemeAlignment, level_audio as level_audio,
                           stretched_counts, write_wav)
# voice_frontend is a public name of this module
from phoonnx.config import (VoiceConfig, SynthesisConfig, Alphabet, _voice_phonemizer, check_lang_supported,
                            spoken_lang_id, voice_frontend as voice_frontend)
from phoonnx.engines import detect_engine, get_adapter
from phoonnx.encoders import Encoder, Utterance, stages_of
from phoonnx.engines.base import AdapterSynthesisRequest, BaseOnnxAdapter
from scriptconv.phonemizers.base import BasePhonemizer, PhonemizedChunks
from phoonnx.providers import ProviderSpec
from phoonnx.request import build_request, language_id
from phoonnx.ssml import parse_ssml
from phoonnx.ssml.render import Renderer
from phoonnx.language_readers import LanguageReaders
# streaming_graphs is a public name of this module
from phoonnx.loading import (adapter_name, check_num_symbols, open_session, read_voice_files,
                             streaming_graphs as streaming_graphs)
from phoonnx.pauses import paused, pauses_for
from phoonnx.postprocess import (PostProcessing, PostRun, level_engine_audio, pace_stretch,
                                 with_params)
from phoonnx.provenance import check_revision_packages, start_provenance_check
from phoonnx.reading import (build_encoder, checked_frontend, current_frontend, read_utterances, resolve_reference,
                             with_voice_defaults)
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
        spellings = PhoneticSpellings.from_lang(self.config.lang_code)
        if spellings.replacements:
            self.phonetic_spellings = spellings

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

        # a None in engine_params is not set, for every reader of the voice
        self.config.engine_params = {key: value for key, value in self.config.engine_params.items() if value is not None}
        # Engine runtime state, e.g. the vocoder of Matcha.
        self.adapter.configure(self.config)
        check_revision_packages(self, voice_name)
        self._provenance_thread = start_provenance_check(self, voice_name)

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
                # the adapter's defaults only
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
            ``PHOONNX_ORT_THREADS``, else :func:`~phoonnx.providers.default_threads`.
        :param frontend: A text frontend for :meth:`with_frontend`.
        """
        if config_path is None:
            config_path = f"{model_path}.json"
        config_dict, vocab_dict, tokenizer_dict = read_voice_files(config_path, vocab_path, tokenizer_config_path)
        session, adapter, model_path, engine_params = open_session(
            model_path, config_path, config_dict, engine_params, providers, threads)

        try:
            voice_config = VoiceConfig.from_dict(
                config_dict, vocab=vocab_dict, tokenizer_config=tokenizer_dict, alphabet=alphabet_str,
                tokens_txt=phonemes_txt, lang_code=lang_code, phonemizer_lang=phonemizer_lang,
                phoneme_type=phoneme_type_str, engine=adapter.ENGINE, engine_params=engine_params)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise  # an unreadable tokens file, not a fault of the config
        except ValueError as e:
            raise ValueError(f"{config_path}: {e}") from e
        if "num_symbols" in config_dict:
            check_num_symbols(voice_config, adapter, config_path)

        voice = TTSVoice(config=voice_config, session=session, adapter=adapter, model_path=str(model_path))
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
        frontend = checked_frontend(self, frontend, probe_text)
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
        self._frontend, self._frontend_key = current_frontend(
            self.config, phonemizer, self._frontend, self._frontend_key, self._frontend_phonemizer)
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
            self._encoder = build_encoder(self.config, *parts)
            self._encoder_parts = parts
        return self._encoder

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
        config = with_voice_defaults(self.config, config or SynthesisConfig())
        # An unknown language code fails here, before the phonemizer reads it.
        language = language_id(self.config, config.language, self.model_path)
        if language is None and config.input_alphabet in (None, Alphabet.GRAPHEMES):
            # Plain text with no language is read in the voice's own language. Phonemic
            # input keeps None: id 0 of a multi-language model is its IPA mode.
            language = spoken_lang_id(self.config.lang_id_map, self.config.lang_code)
        encoder = self.encoder
        if (self.config.phonemizer_identity_by_lang and language == 0
                and config.input_alphabet in (None, Alphabet.GRAPHEMES)):
            # id 0 of a multi-language model reads IPA: no phonemizer
            config = replace(config, input_alphabet=Alphabet.IPA)
        elif (name := self._languages.entry(self, language)) is not None:
            encoder = self._languages.encoder(self, name)
            config = replace(config, stages=replace(stages_of(config), lang=name))
        for utterance in read_utterances(self, text, config, encoder):
            yield replace(utterance, language_id=language)

    def synthesize(
            self,
            text: str,
            syn_config: Optional[SynthesisConfig] = None,
            include_alignments: bool = False,
            *,
            _post_run: Optional[PostRun] = None,
    ) -> Iterable[AudioChunk]:
        """One float32 mono AudioChunk per sentence: :meth:`render` over :meth:`prepare`.

        The voice conversion and super-resolution of *syn_config* load once per call.
        With *include_alignments*, each chunk also carries ``phoneme_id_samples`` and
        ``phoneme_alignments`` when the model exposes durations; the audio is the same
        either way, and both fields stay ``None`` when it does not.

        With ``syn_config.audio.pauses``, :mod:`phoonnx.pauses` sets the silence at each punctuation mark,
        and a chunk starts with the silence after the sentence before it.
        """
        syn_config = resolve_reference(self, syn_config or SynthesisConfig())
        # Loaded before the text is read, so a missing extra or reference fails first.
        post = _post_run or self._post.start(syn_config)
        pauses = pauses_for(syn_config.audio.pauses, text)
        if pauses is not None:
            yield from paused(self, text, syn_config, include_alignments, post, pauses)
            return
        for utterance in self.prepare(text, syn_config):
            yield self._render(utterance, syn_config, include_alignments, post)

    def stream(self, text: str, config: Optional[SynthesisConfig] = None) -> Iterator[AudioChunk]:
        """Synthesize *text* and yield its audio as the engine makes it.

        An engine with ``synthesize_stream`` yields parts of a sentence, and any other
        engine one chunk per sentence. The parts join to the audio of :meth:`synthesize`.
        Peak normalisation, a loudness target, ``audio.pauses``, voice conversion and super-resolution need
        the whole sentence, so with any of them on each sentence is one chunk. The first
        part of a sentence carries its phonemes and ids.
        """
        config = resolve_reference(self, config or SynthesisConfig())
        post = self._post.start(config)
        pauses = pauses_for(config.audio.pauses, text)
        if pauses is not None:
            yield from paused(self, text, config, False, post, pauses)
            return
        whole_sentence = (config.audio.normalize or config.audio.target_loudness is not None
                          or post.active or pace_stretch(self, config) != 1.0)
        for utterance in self.prepare(text, config):
            if whole_sentence:
                yield self._render(utterance, config, False, post)
                continue
            phonemes, ids = list(utterance.symbols or []), list(utterance.ids)
            request = build_request(self.config, self.adapter, utterance.ids, with_params(config, utterance),
                                    utterance.streams, utterance.text,
                                    defaults=self._engine_defaults, model_path=self.model_path)
            for part in self.adapter.synthesize_stream(request, self.session):
                yield AudioChunk(sample_rate=self.config.sample_rate, sample_width=2,
                                 sample_channels=1, phonemes=phonemes, phoneme_ids=ids,
                                 audio_float_array=level_engine_audio(
                                     part.audio, self.config, self.adapter, config, self.model_path,
                                     defaults=self._engine_defaults))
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
        config = resolve_reference(self, config or SynthesisConfig())
        return self._render(utterance, config, alignments, self._post.start(config))

    def _render(self, utterance: Utterance, syn_config: SynthesisConfig, include_alignments: bool,
                post: PostRun) -> AudioChunk:
        """:meth:`render` with the post-processing already loaded."""
        if include_alignments:
            # BPE-style tokenizers have no vocabulary: no alignments, no error.
            tokenizer = self.config.tokenizer
            include_alignments = tokenizer is not None and tokenizer.vocabulary is not None

        syn_config = with_params(syn_config, utterance)
        factor = pace_stretch(self, syn_config)
        engine_config = syn_config
        if factor != 1.0 and self.adapter.PACE_CONTROL:
            # The stretch is the whole change of pace: the engine speaks at the voice's own.
            engine_config = replace(syn_config, length_scale=None, extra={
                key: value for key, value in syn_config.extra.items() if key != "length_scale"})
        audio, phoneme_id_samples = self._infer(
            utterance.ids, engine_config, include_alignments, utterance.streams,
            text=utterance.text)

        spoken = np.size(audio)
        audio = level_engine_audio(audio, self.config, self.adapter, syn_config, self.model_path, factor,
                                   defaults=self._engine_defaults)

        # VC and SR each change the rate of the samples, so the chunk must
        # report the rate that came back with them, not the voice's native one
        audio, chunk_sr = post.apply(audio, self.config.sample_rate)
        if phoneme_id_samples is not None and np.size(audio) != spoken:
            # the counts are samples of the audio that leaves, as chunk_sr is its rate
            phoneme_id_samples = stretched_counts(phoneme_id_samples, np.size(audio) / max(1, spoken))

        ids = list(utterance.ids)
        phoneme_alignments = None
        if include_alignments and phoneme_id_samples is not None:
            phoneme_alignments = fold_alignments(ids, phoneme_id_samples, tokenizer)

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

    @cached_property
    def _engine_defaults(self) -> Mapping[str, Any]:
        """The adapter's default params, which are fixed once the adapter is configured."""
        return MappingProxyType(self.adapter.default_params())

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
    ) -> Iterable[AudioChunk]:
        """Synthesize SSML, yielding silence, speech and sound chunks in order.

        A text that is not SSML is synthesized as it is. What each element does is in
        ``docs/ssml.md``.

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
        base = resolve_reference(self, syn_config or SynthesisConfig())
        post = self._post.start(base)  # one for all pieces: one rate
        renderer = Renderer(self, base, post, lang, include_alignments, on_mark, seed)
        yield from renderer.chunks(parse_ssml(ssml, renderer.voice_lang, self.frontend,
                                              self.adapter.takes_symbols))

    def takes_language(self, code: Union[int, str, None]) -> bool:
        """Whether this voice speaks the language *code* when a call asks for it as
        ``SynthesisConfig.language``, through an engine that is told the tag itself
        (SuperTonic). A voice with a ``lang_id_map`` takes the codes that :func:`spoken_lang_id` finds in it, and
        the ids of the map, 0 included."""
        if code is None or code == "":
            return False
        if self.config.lang_id_map:
            if isinstance(code, numbers.Integral) and not isinstance(code, bool):
                return code in self.config.lang_id_map.values()
            return isinstance(code, str) and spoken_lang_id(self.config.lang_id_map, code) is not None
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
        request = build_request(self.config, self.adapter, phoneme_ids, syn_config, streams, text,
                                defaults=self._engine_defaults, model_path=self.model_path)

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
