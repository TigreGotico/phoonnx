"""The text side of a voice: its frontend and encoder, the utterances of a text and the cloning reference."""
import copy
from dataclasses import replace
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any, Dict, Iterable, Iterator, List, Optional, Tuple, Union

from linguatag import standardize_lang
from scriptconv.frontend import FrontendConfig, Stages, TextFrontend
from scriptconv.graph import DEFAULT_GRAPH
from scriptconv.phonemizers.base import BasePhonemizer
from scriptconv.phonemizers.registry import PHONEMIZER_REGISTRY

from phoonnx.config import Alphabet, SynthesisConfig, VoiceConfig, get_text_casing, spoken_lang_id, voice_frontend, without_normalizer
from phoonnx.encoders import SIDE_STREAMS, Encoder, SymbolEncoder, Utterance, stages_of
from phoonnx.engines.base import BaseOnnxAdapter
from phoonnx.errors import FrontendMismatchError, HookError
from phoonnx.hooks import HookContext, resolve_hooks, run_symbol_hooks, run_text_hooks
from phoonnx.phonemic import inline_blocks, outside_blocks, phonemic_chunks
from phoonnx.reference_audio import load_reference_audio
from phoonnx.tokenizer import TTSTokenizer
from phoonnx.util import LOG

if TYPE_CHECKING:
    from phoonnx.voice import TTSVoice


def current_frontend(config: VoiceConfig, phonemizer: BasePhonemizer, frontend: Optional[TextFrontend], key: Any,
                     built_from: Optional[BasePhonemizer]) -> Tuple[TextFrontend, Any]:
    """``(frontend, key)`` for *config* and *phonemizer*: *frontend*, built with *key* from
    *built_from*, when neither changed; with another backend when only the phonemizer
    object did; else a new one."""
    new_key = (config.phoneme_type, config.lang_code, config.phonemizer_lang,
               config.text_casing, phonemizer.keep_punctuation, phonemizer.normalizer)
    if frontend is None or new_key != key:
        casing = None if config.text_casing == "ignore" else get_text_casing(config.text_casing)
        return voice_frontend(phonemizer, config.lang_code, Stages(casing=casing),
                              phonemizer_lang=config.phonemizer_lang), new_key
    if phonemizer is not built_from:
        return frontend.with_backend(without_normalizer(phonemizer)), key
    return frontend, key


def build_encoder(config: VoiceConfig, frontend: TextFrontend, tokenizer: TTSTokenizer,
                 adapter: BaseOnnxAdapter) -> Encoder:
    """The adapter's encoder, or a :class:`SymbolEncoder` for an object that is not a ``BaseOnnxAdapter``."""
    if isinstance(adapter, BaseOnnxAdapter):
        return adapter.make_encoder(config, frontend, tokenizer)
    return SymbolEncoder(frontend, tokenizer)


def checked_frontend(voice: "TTSVoice", frontend: Union[FrontendConfig, TextFrontend],
                     probe_text: Optional[str] = None) -> TextFrontend:
    """*frontend* as a :class:`TextFrontend` that gives the symbols *voice* was trained on.

    Raises:
        FrontendMismatchError: as :meth:`TTSVoice.with_frontend`.
    """
    if isinstance(frontend, FrontendConfig):
        frontend = TextFrontend(frontend)
    own = voice.frontend
    for name, new, old in (("alphabet", frontend.backend.alphabet, own.backend.alphabet),
                           ("keep_punctuation", frontend.config.keep_punctuation,
                            own.config.keep_punctuation)):
        if new != old:
            raise FrontendMismatchError(f"the frontend gives {name} {new!r}, and the voice reads {old!r}")
    if probe_text and voice.adapter.takes_symbols:
        tokenizer = copy.copy(voice.tokenizer)
        tokenizer.not_found_characters = set()
        encoder = build_encoder(voice.config, frontend, tokenizer, voice.adapter)
        for _ in encoder.encode(probe_text, SynthesisConfig()):
            pass
        if tokenizer.not_found_characters:
            raise FrontendMismatchError(
                f"the frontend gives symbols that the voice vocabulary lacks: "
                f"{sorted(tokenizer.not_found_characters)}")
    return frontend


def with_voice_defaults(config: VoiceConfig, syn_config: SynthesisConfig) -> SynthesisConfig:
    """*syn_config* with the voice's own text settings where it sets none.

    Raises:
        HookError: a text hook on plain text that ``TTSVoice.prepare`` reads as IPA, which is
            language id 0 of a voice with ``phonemizer_identity_by_lang``.
    """
    if (syn_config.hooks and config.phonemizer_identity_by_lang
            and syn_config.input_alphabet in (None, Alphabet.GRAPHEMES)):
        language = config.lang_code if syn_config.language is None else syn_config.language
        if isinstance(language, str):
            language = spoken_lang_id(config.lang_id_map, language)
        text_hooks = resolve_hooks(syn_config.hooks)[0]
        if language == 0 and text_hooks:
            raise HookError(f"hook {text_hooks[0].name}: no text hook runs on language id 0 of this voice, "
                            f"which reads plain text as IPA")
    stages = syn_config.stages
    diacritize = stages.diacritize
    if diacritize is None:
        diacritize = config.add_diacritics
    return replace(syn_config, stages=replace(
        stages, diacritize=diacritize,
        diacritizer_model=stages.diacritizer_model or config.diacritizer_model))


def iter_phonemes(
        voice: "TTSVoice", text: str, src_alphabet: Alphabet, tgt_alphabet: Alphabet, stages: Stages,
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
                                         lang=voice.config.lang_code)
        except ValueError:
            LOG.debug("no conversion path %s -> %s; passing through", src_alphabet, tgt_alphabet)
        for phonemes in phonemic_chunks(text, tgt_alphabet):
            yield phonemes, {}, None
        return

    # Graphemes: the text frontend reads the whole text, then yields one chunk at a time.
    for segment in voice.frontend.segments(text, stages):
        yield list(segment.phonemes), {name: list(values) for name, values in segment.streams.items()
                                       if name in SIDE_STREAMS}, segment.text


@lru_cache(maxsize=None)
def phoneme_type_of(backend: type) -> str:
    """The name of the phonemizer class *backend* in the scriptconv registry, or its class name."""
    names = {name: member.value for member, (_, name, _) in PHONEMIZER_REGISTRY.items()}
    return next((names[cls.__name__] for cls in backend.__mro__ if cls.__name__ in names), backend.__name__)


def phonemizer_of(frontend: TextFrontend, lang: Optional[str]) -> Tuple[str, str]:
    """``(phoneme type, language code)`` of the phonemizer call of *frontend* for a call in *lang*."""
    config = frontend.config
    lang = lang or config.stages.lang or config.lang
    same = standardize_lang(lang) == standardize_lang(config.lang)
    return phoneme_type_of(type(frontend.backend)), config.phonemizer_lang if config.phonemizer_lang and same else lang


def read_utterances(voice: "TTSVoice", text: str, config: SynthesisConfig,
                    encoder: Encoder) -> Iterator[Utterance]:
    """The utterances of :meth:`TTSVoice.prepare`, with no language id."""
    LOG.debug("text=%s", text)
    src_alphabet = config.input_alphabet if config.input_alphabet is not None else Alphabet.GRAPHEMES
    graphemes = src_alphabet == Alphabet.GRAPHEMES
    spoken = text
    # the encoder of phonemic input is the voice's own, whatever language reads the text
    symbol_encoder = None
    if config.hooks:
        text_hooks, symbol_hooks = resolve_hooks(config.hooks)
        lang = stages_of(config).lang
        # the frontend of a SymbolEncoder phonemizes; another encoder and a READS_TEXT engine read the text themselves
        phonemizer, phonemizer_lang = (phonemizer_of(encoder.frontend, lang) if graphemes and isinstance(
            encoder, SymbolEncoder) and voice.adapter.READS_TEXT is not True else (None, None))
        context = HookContext(lang=lang or voice.config.lang_code, voice_name=voice._voice_name,
                              engine=voice.config.engine.value, alphabet=voice.config.alphabet.value,
                              sample_rate=voice.config.sample_rate, phonemizer=phonemizer,
                              phonemizer_lang=phonemizer_lang)
        if symbol_hooks:
            symbol_encoder = encoder if graphemes else voice.encoder
            if not isinstance(symbol_encoder, SymbolEncoder) or (graphemes and voice.adapter.READS_TEXT is True):
                raise HookError(f"hook {symbol_hooks[0].name}: the engine {context.engine} takes no symbols")
            symbol_encoder = replace(symbol_encoder, rewrite=partial(
                run_symbol_hooks, symbol_hooks, context, symbol_encoder.tokenizer))
        if graphemes:
            spoken = run_text_hooks(text_hooks, context, spoken)
    if graphemes and voice.phonetic_spellings and config.phonetic_spellings:
        spoken = outside_blocks(spoken, voice.phonetic_spellings.apply)

    if graphemes:
        spoken = inline_blocks(spoken, voice.config.alphabet, voice.adapter.takes_symbols,
                               voice.config.lang_code, voice._voice_name)
        if voice.adapter.READS_TEXT is True:
            yield from voice.adapter.read_text(spoken, voice, config, stages_of(config))
        else:
            yield from (symbol_encoder or encoder).encode(spoken, config)
        return

    if not voice.adapter.takes_symbols:
        LOG.warning("Voice %s takes no symbol input: phonetic input in %s is not supported",
                    voice._voice_name, src_alphabet.value)
    for symbols, _, _ in iter_phonemes(voice, spoken, src_alphabet, voice.config.alphabet,
                                       stages_of(config)):
        if symbols:
            for utterance in (symbol_encoder or voice.encoder).encode_symbols(symbols, config):
                if utterance.ids:
                    yield utterance


def prompt_token_ids(voice: "TTSVoice", text: str, lang: Optional[str] = None) -> list[int]:
    """Tokenize a cloning reference transcription into prompt token ids, reusing
    the voice's own phonemizer + tokenizer (for in-context engines like ZipVoice).

    ``lang`` phonemizes the transcription in the reference's own language (which
    may differ from the target's); defaults to the voice's ``lang_code``.
    """
    ids: list[int] = []
    for phonemes in voice.phonemize(text, lang):
        if phonemes:
            ids.extend(voice.tokenizer.tokenize(phonemes))
    return ids


def resolve_reference(voice: "TTSVoice", config: SynthesisConfig) -> SynthesisConfig:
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
                 "prompt_tokens": prompt_token_ids(voice, reference.text, reference.lang),
                 "speaker_reference_text": voice.frontend.prepare(
                     reference.text, Stages(diacritize=False, lang=reference.lang))}
    audio = None if reference.audio is None else load_reference_audio(reference.audio)
    return replace(config, reference=replace(reference, audio=audio, text=None), extra=extra)
