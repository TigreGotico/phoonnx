import copy
import json
import os
import threading
from dataclasses import asdict, dataclass, field, fields, replace
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, List, Any, Sequence, Tuple
import requests
from json_database import JsonStorageXDG, JsonStorage

from phoonnx import downloads
from phoonnx.config import PhonemeType, VoiceConfig, Engine, Alphabet, check_lang_supported
from phoonnx.util import lookup_distance, normalize_lang, LOG
from phoonnx.providers import ProviderSpec, make_session, resolve_providers, resolve_threads
from phoonnx.engines import get_adapter
from phoonnx.loading import (check_num_symbols, config_files, reads_tokenizer_json, splits_to_stream,
                             streaming_graphs)
from phoonnx.voice import TTSVoice
from phoonnx.errors import PrecisionUnavailable as PrecisionUnavailable, UnknownVoice
from phoonnx.precision import (PRECISIONS as PRECISIONS, DEFAULT_PRECISION as DEFAULT_PRECISION,
                               PRECISION_ENV_VAR as PRECISION_ENV_VAR, choose_precision, resolve_precision)


def _read_json(path: Path) -> Any:
    """Parse the JSON at ``path``."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


# Index keys this release does not know, already named in the log.
_LOGGED_UNKNOWN_KEYS: set = set()


@dataclass
class TTSModelInfo:
    voice_id: str
    lang: str  # not always present in config.json and often wrong if present
    model_url: str
    config_url: Optional[str] = None
    vocab_url: Optional[str] = None  # transformers provides vocab.json with tokens
    tokenizer_config_url: Optional[str] = None  # transformers provides tokenizer_config.json with metadata
    tokens_url: Optional[str] = None  # mimic3/sherpa provide phoneme_map in this format
    dictionary_url: Optional[str] = None  # vosk: word -> phonemes pronunciation dictionary
    phoneme_type: Optional[PhonemeType] = None
    phonemizer_model: Optional[str] = None  # per-phonemizer variant (e.g. AhoTTS classic/modern/northern)
    alphabet: Optional[Alphabet] = None
    engine: Optional[Engine] = None
    vocab_override: Optional[Dict[str, int]] = field(default_factory=dict)

    # Two-stage engines (Matcha-TTS) pair the acoustic model with a *separate*
    # vocoder published as its own artifact.  These fields link the tested
    # vocoder for this voice; the manager downloads it alongside the model.
    vocoder_url: Optional[str] = None
    vocoder_config_url: Optional[str] = None
    vocoder_type: Optional[str] = None  # "vocos" | "wavenext" | "hifigan"

    # StyleTTS2/Kokoro carry a per-voice *style* embedding (Kokoro: a [510, 256]
    # pack indexed by token length). The manager downloads it alongside the model
    # and the StyleTTS2 adapter loads it from engine_params["style_path"].
    style_url: Optional[str] = None

    # Cloning models (YourTTS) carry a separate speaker-encoder ONNX (reference audio
    # -> d-vector); the manager downloads it and the adapter loads it from
    # engine_params["speaker_encoder_path"].
    speaker_encoder_url: Optional[str] = None
    speaker_encoder_type: Optional[str] = None

    # Multi-graph iterative engines (F5-TTS) split inference across several
    # ONNX files beyond the primary model.onnx. Each entry maps an
    # engine_params key (e.g. "preprocess_path", "decode_path") to the URL of
    # that graph; the manager downloads each one alongside the model and
    # injects the local path under the same key.
    aux_model_urls: Optional[Dict[str, str]] = field(default_factory=dict)
    # Chatterbox (autoregressive codec-LM) splits inference across four graphs: the
    # language_model is `model_url`; these three aux graphs load from engine_params
    # (speech_encoder_path / embed_tokens_path / conditional_decoder_path).
    speech_encoder_url: Optional[str] = None
    embed_tokens_url: Optional[str] = None
    conditional_decoder_url: Optional[str] = None

    # Free-form engine settings that are plain values rather than downloadable files
    # (``aux_model_urls`` covers the files). Merged into ``engine_params()`` as-is, so an
    # index entry can pin a per-voice knob the adapter reads — e.g. NeuTTS voices, which
    # all share one checkpoint and differ only by which ``voices.json`` preset they use.
    engine_options: Optional[Dict[str, Any]] = field(default_factory=dict)

    # Optional BCP47 -> language-token map: how this voice's lang_code becomes the model's
    # language token. A dialect model can reuse another language's token (lahgtna reads
    # Egyptian Arabic under "ms"), so the token is mapped here rather than derived from the lang code.
    lang_tokens: Optional[Dict[str, str]] = None

    # user-friendly name for UIs/CLIs; may contain "{engine}"/"{phoneme_type}"
    # placeholders that get resolved once those fields are known
    display_name: Optional[str] = None

    # True when this voice cannot synthesize from a bare (text, lang) request:
    # it needs a caller-supplied reference (e.g. a cloning engine's
    # ``reference_audio``, or a StyleTTS2/Kokoro graph with no baked-in style
    # and no ``engine_params['style_path']``). A catalog sweep can use this to
    # skip these voices instead of rediscovering the same failures every run.
    requires_reference: bool = False

    # The phonemizer's language, when it differs from the catalogue ``lang``: an entry
    # may carry a code no phonemizer serves ("tdt-TL") for a model trained with another
    # phonemizer voice (Portuguese espeak).
    phonemizer_lang: Optional[str] = None

    # Whether the model was trained with clause punctuation, for a voice whose
    # config.json does not say. A config.json that states ``keep_punctuation`` wins.
    # Unset leaves the default of the config format, which is False for a phoonnx config.
    keep_punctuation: Optional[bool] = None

    # Every language a multi-language voice speaks, ``lang`` included; unset for a
    # voice that speaks only ``lang``. A lookup finds the voice under each of them.
    langs: Optional[List[str]] = None

    # The precision of the files this entry names: "int8" for an entry that has
    # only int8 files, unset for full files.
    precision: Optional[str] = None
    # Other precisions of the same voice. ``{"int8": {...}}`` holds only the URL
    # fields that differ from this entry, and ``"auto": true`` when the
    # ``auto`` precision may pick it. See :meth:`with_precision`.
    variants: Optional[Dict[str, Dict[str, Any]]] = None

    # The licence of the voice: an SPDX id from index_schema.LICENSES, or "other".
    license: Optional[str] = None
    # The http(s) URL of the model card or licence file that states the licence.
    license_source: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Every field as in the bundled voice-index JSON files, enums as their values."""
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, Enum):
                d[k] = v.value
        return d

    @property
    def config(self) -> VoiceConfig:
        """The voice's VoiceConfig, loaded on first access.

        A voice with a config.json takes its engine, phoneme_type, alphabet and
        phonemizer_model from that file; the index copies of these fields are
        catalogue data. A voice with no config.json takes them from the index.
        The index gives ``keep_punctuation`` only where config.json does not.
        """
        if not self._config:
            options: Dict[str, Any] = {
                "lang_code": normalize_lang(self.lang, default_region=False) if self.lang else None,
                "phonemizer_lang": self.phonemizer_lang,
            }
            if self.config_url:
                config = self.download_config()
                if not config.get("engine") and self.engine:
                    options["engine"] = self.engine
                # some published piper voices (es_MX-ald-medium) store the enum repr
                if config.get("phoneme_type", "") == "PhonemeType.ESPEAK":
                    config["phoneme_type"] = "espeak"
            else:
                config = {"phoneme_type": self.phoneme_type or "graphemes", "alphabet": "unicode"}
                if self.phonemizer_model:
                    config["phonemizer_model"] = self.phonemizer_model
                options.update(engine=self.engine, alphabet=self.alphabet, phoneme_type=self.phoneme_type)
            if self.keep_punctuation is not None and config.get("keep_punctuation") is None:
                config["keep_punctuation"] = self.keep_punctuation
            # A vosk pronunciation dictionary is a file of the index entry, and its
            # local path is the phonemizer_model. A failed fetch leaves it unset.
            if self.dictionary_url and not config.get("phonemizer_model"):
                dict_path = self.download_dictionary()
                if dict_path:
                    config["phonemizer_model"] = self.phonemizer_model = str(dict_path)
            if reads_tokenizer_json(self.engine) or reads_tokenizer_json(config.get("engine")):
                # the engine's own subword BPE (tokenizer.json); no vocab/tokens
                tok_json = self.hub_path(self.tokenizer_config_url)
                options["bpe_tokenizer_json"] = str(tok_json) if tok_json else None
                options["lang_tokens"] = self.lang_tokens
            elif self.vocab_override:
                options["vocab"] = self.vocab_override
            elif self.vocab_url:
                options["vocab"] = self.download_vocab()
                options["tokenizer_config"] = self.download_tokenizer_config()
            elif self.tokens_url:
                self.download_tokens_txt()
                options["tokens_txt"] = str(self.hub_path(self.tokens_url))
            try:
                self._config = VoiceConfig.from_dict(config, **options)
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise  # an unreadable tokens file, not a fault of the config
            except ValueError as e:
                raise ValueError(f"{self.voice_id}: {e}") from e
            if self.config_url:
                loaded_engine = config.get("engine")
                if (loaded_engine and self.engine and loaded_engine != self.engine.value
                        and not (splits_to_stream(loaded_engine) and splits_to_stream(self.engine.value))):
                    LOG.warning(f"{self.voice_id}: the voice index lists engine {self.engine.value}, "
                                f"config.json gives {loaded_engine}; config.json wins")
                for name in ("phoneme_type", "alphabet", "phonemizer_model"):
                    listed, loaded = getattr(self, name), getattr(self._config, name)
                    if listed and listed != loaded:
                        listed, loaded = (v.value if isinstance(v, Enum) else v for v in (listed, loaded))
                        LOG.warning(f"{self.voice_id}: the voice index lists {name} {listed}, "
                                    f"config.json gives {loaded}; config.json wins")

            # populate any missing properties. The catalogue lang takes the
            # default region and the phonemizer lang_code does not, so a voice
            # whose lang comes from its config also records its phonemizer
            # language: a saved voice then reloads with the phonemes it had.
            if not self.lang:
                self.lang = normalize_lang(self._config.lang_code)
                self.phonemizer_lang = (self.phonemizer_lang or self._config.phonemizer_lang
                                        or self._config.lang_code)
            self.alphabet = self.alphabet or self._config.alphabet
            self.phoneme_type = self.phoneme_type or self._config.phoneme_type
            self.engine = self.engine or self._config.engine

        return self._config

    def __post_init__(self):
        self._config: Optional[VoiceConfig] = None

        # index entries hold the enum values as plain strings
        if isinstance(self.engine, str):
            self.engine = Engine(self.engine)
        if isinstance(self.alphabet, str):
            self.alphabet = Alphabet(self.alphabet)
        if isinstance(self.phoneme_type, str):
            self.phoneme_type = PhonemeType(self.phoneme_type)

        # fill the "{engine}"/"{phoneme_type}" placeholders only from fields already known,
        # so a label never starts a config download
        if self.display_name and "{" in self.display_name:
            try:
                self.display_name = self.display_name.format(
                    engine=self.engine.value if self.engine else "",
                    phoneme_type=self.phoneme_type.value if self.phoneme_type else "",
                )
            except (AttributeError, KeyError):
                LOG.warning(f"Could not format display_name for {self.voice_id}.")

    def with_precision(self, precision: Optional[str] = None,
                       providers: Optional[Sequence[ProviderSpec]] = None) -> "TTSModelInfo":
        """This entry as it loads under ``precision``.

        ``precision`` is ``int8``, ``full`` or ``auto``; unset, it comes from
        ``PHOONNX_PRECISION``, else ``auto``. ``providers`` matter only to
        ``auto``. When the int8 variant is chosen, the result is a new entry
        with the variant's URLs over this entry's, ``aux_model_urls`` merged
        key by key. Otherwise the result is this entry.

        Raises:
            ValueError: ``precision`` is not a known value.
            PrecisionUnavailable: the entry has no files for ``precision``.
        """
        chosen = choose_precision(self, resolve_precision(precision), providers)
        if chosen == "full" or self.precision == "int8":
            return self
        urls = {k: v for k, v in self.variants["int8"].items() if k in VARIANT_FIELDS}
        if "aux_model_urls" in urls:
            urls["aux_model_urls"] = {**(self.aux_model_urls or {}), **urls["aux_model_urls"]}
        return replace(self, **urls, precision="int8", variants=None)

    def hub_path(self, url: Optional[str]) -> Optional[Path]:
        """Give the local path of ``url``, downloading it if needed.

        The path is the one the file already lives at — the hub's, or the
        directory a self-hosted voice was streamed into. Nothing is copied out
        of either, because a graph only loads from the directory that also
        holds the sidecar it names.

        ``None`` only when there is no URL to fetch.
        """
        if not url:
            return None
        return downloads.resolve(url)

    @property
    def voice_path(self) -> Path:
        """The directory of this voice's graph: the hub snapshot, or the direct-download folder."""
        return self.download_model().parent

    def download_config(self) -> Dict[str, Any]:
        """Give the voice's model configuration, from the hub cache."""
        path = self.hub_path(self.config_url)
        return _read_json(path) if path else {}

    def download_tokenizer_config(self) -> Dict[str, Any]:
        """Give the tokenizer configuration, from the hub cache."""
        path = self.hub_path(self.tokenizer_config_url)
        return _read_json(path) if path else {}

    def download_vocab(self) -> Dict[str, Any]:
        """Give the vocabulary, from the cache or from the index entry."""
        if self.vocab_override:
            return self.vocab_override
        path = self.hub_path(self.vocab_url)
        return _read_json(path) if path else {}

    def download_tokens_txt(self) -> str:
        """Give the token list, from the hub cache."""
        path = self.hub_path(self.tokens_url)
        return path.read_text(encoding="utf-8") if path else ""

    def download_dictionary(self) -> Optional[Path]:
        """Give the path of the vosk pronunciation dictionary, if any.

        The dictionary is optional: when the fetch fails, the voice loads with
        rule-based g2p for every word.
        """
        if not self.dictionary_url:
            return None
        try:
            return self.hub_path(self.dictionary_url)
        except Exception as exc:
            LOG.warning(f"Could not fetch vosk pronunciation dictionary for "
                        f"{self.voice_id} ({exc}); falling back to "
                        f"rule-based g2p for every word")
            return None

    def _fetch_onnx(self, url: str) -> Path:
        """Give the local path of an ONNX graph, with the external-data files it names beside it.

        onnxruntime reads external data only from the graph's own directory, so each
        file comes from the same source. A graph that names a file outside its own
        folder raises ``ValueError``.

        The external data carries the weights: a failure mistaken for absence gives a
        graph that loads and synthesizes silence. Only a 404, and being offline with
        nothing cached, count as absence.
        """
        path = downloads.resolve(url)
        for sidecar in downloads.sidecar_urls(url, path):
            try:
                downloads.resolve(sidecar, graph_url=url)
            except (*downloads.NO_SUCH_FILE, requests.exceptions.ConnectionError,
                    requests.exceptions.Timeout) as e:
                LOG.debug(f"external-data sidecar unavailable for '{url}': {e}")
            except requests.exceptions.HTTPError as e:
                if e.response is None or e.response.status_code != 404:
                    raise
                LOG.debug(f"external-data sidecar unavailable for '{url}': {e}")
        return path

    @downloads.in_voice_scope
    def download_model(self) -> Path:
        """Give the ONNX graph's path in the hub cache."""
        return self._fetch_onnx(self.model_url)

    def download_vocoder(self) -> Optional[Path]:
        """Give the vocoder graph's path, for two-stage engines."""
        if not self.vocoder_url:
            return None
        return self._fetch_onnx(self.vocoder_url)

    def download_speaker_encoder(self) -> Optional[Path]:
        """Give the speaker encoder's path, if this voice has one."""
        if not self.speaker_encoder_url:
            return None
        return self._fetch_onnx(self.speaker_encoder_url)

    def download_aux_models(self) -> Dict[str, Path]:
        """Give the auxiliary graphs' paths, keyed as the engine expects."""
        out: Dict[str, Path] = {}
        for key, url in (self.aux_model_urls or {}).items():
            if not url:
                continue
            out[key] = (self._fetch_onnx(url) if str(url).endswith(".onnx")
                        else downloads.resolve(url))
        return out

    def engine_params(self) -> Dict[str, Any]:
        """The engine_options of this voice, plus the local paths of its auxiliary files."""
        params: Dict[str, Any] = dict(self.engine_options or {})
        for key, aux_path in self.download_aux_models().items():
            params[key] = str(aux_path)
        style_path = self.hub_path(self.style_url)
        if style_path:
            params["style_path"] = str(style_path)
        enc_path = self.download_speaker_encoder()
        if enc_path:
            params["speaker_encoder_path"] = str(enc_path)
            if self.speaker_encoder_type:
                params["speaker_encoder_type"] = self.speaker_encoder_type
        # a parametric vocoder (Griffin-Lim) has a type and a config but no graph
        vocoder_path = self.download_vocoder()
        if vocoder_path:
            params["vocoder_path"] = str(vocoder_path)
        if self.vocoder_type:
            params["vocoder_type"] = self.vocoder_type
        if (vocoder_path or self.vocoder_type) and self.vocoder_config_url:
            params["vocoder_config"] = _read_json(downloads.resolve(self.vocoder_config_url))

        # Chatterbox's three auxiliary graphs (the language_model is the primary model).
        for url, key in ((self.speech_encoder_url, "speech_encoder_path"),
                         (self.embed_tokens_url, "embed_tokens_path"),
                         (self.conditional_decoder_url, "conditional_decoder_path")):
            if url:
                params[key] = str(self._fetch_onnx(url))
        return params

    @downloads.in_voice_scope
    def download_all(self, precision: Optional[str] = None,
                     providers: Optional[Sequence[ProviderSpec]] = None) -> Path:
        """Download every file this voice needs to load offline, and give the graph's path.

        The one definition of "fully downloaded", for the CLI and
        :meth:`TTSModelManager.download_voice_by_id`. ``precision`` and
        ``providers`` pick the files as :meth:`load` does.
        """
        info = self.with_precision(precision, providers)
        if info is not self:
            return info.download_all(precision="int8")
        model_path = self.download_model()

        config = self.download_config()
        if reads_tokenizer_json(self.engine) or reads_tokenizer_json(config.get("engine")):
            self.hub_path(self.tokenizer_config_url)
        elif self.vocab_override:
            pass  # vocab ships inside the index entry
        elif self.vocab_url:
            self.download_vocab()
            self.download_tokenizer_config()
        elif self.tokens_url:
            self.download_tokens_txt()

        self.download_dictionary()
        self.engine_params()  # vocoder, style, speaker encoder, aux graphs
        return model_path

    def artifact_urls(self) -> List[str]:
        """Every graph this voice loads, each named once, in a stable order.

        Many voices name the same files (the omnivoice voices share one backbone), and two
        voices with the same list load the same weights.
        """
        urls = [self.model_url, self.vocoder_url, self.style_url,
                self.speaker_encoder_url, self.speech_encoder_url,
                self.embed_tokens_url, self.conditional_decoder_url,
                self.dictionary_url]
        urls += [u for u in (self.aux_model_urls or {}).values() if u]
        return list(dict.fromkeys(u for u in urls if u))

    def artifact_key(self) -> str:
        """Identity of the weights this voice loads, not of the voice.

        Voices that share a key share their memory, so a memory cache charges per key.
        """
        return "|".join(self.artifact_urls())

    @downloads.in_voice_scope
    def disk_size(self) -> int:
        """Bytes on disk of the cached files of :meth:`artifact_urls` and their external data.

        A proxy for the memory of the loaded voice: the weights dominate both. It leaves out
        onnxruntime allocations, weights dequantized at load, memory shared with other
        voices, and files not yet downloaded, which count as zero.
        """
        return downloads.file_bytes(*self.artifact_urls())

    def _fetch_config_graphs(self, config_dict: Dict[str, Any],
                             entry_params: Dict[str, Any]) -> Dict[str, Any]:
        """Download each file that the config names by a relative ``*_path`` in its engine_params.

        The file comes from the folder of ``config_url``, at its revision. A path that the
        index entry supplies wins, so it is not fetched.
        """
        params = config_dict.get("engine_params") or {}
        relative = {key: value for key, value in config_files(params).items() if key not in entry_params}
        if not relative:
            return config_dict
        folder = self.config_url.split("?")[0].rsplit("/", 1)[0]
        fetched = {key: str(downloads.resolve(f"{folder}/{value}")) for key, value in relative.items()}
        return {**config_dict, "engine_params": {**params, **fetched}}

    @downloads.in_voice_scope
    def load(self, providers: Optional[Sequence[ProviderSpec]] = None,
             precision: Optional[str] = None, threads: Optional[int] = None) -> TTSVoice:
        """Download this voice and load it, with the text path of its config.json.

        Parameters:
            providers (Sequence, optional): Ordered ONNX Runtime execution providers,
                e.g. ``["ROCMExecutionProvider", "CPUExecutionProvider"]``. When omitted the
                providers are resolved from the environment / auto-detection.
            precision (str, optional): ``int8``, ``full`` or ``auto``. When omitted it comes
                from ``PHOONNX_PRECISION``, else ``auto``. See :meth:`with_precision`.
            threads (int, optional): Threads per graph operator in every session of the voice.
                When omitted it comes from ``PHOONNX_ORT_THREADS``, else the CPU limit of the process
                or ONNX Runtime's default.

        Raises:
            PrecisionUnavailable: the voice has no files for ``precision``.
        """
        info = self.with_precision(precision, providers)
        if info is not self:
            return info.load(providers=providers, precision="int8", threads=threads)
        # self.config needs only the small config.json, so the language check
        # runs before the model download.
        check_lang_supported(self.voice_id, self.config.phonemizer_lang or self.config.lang_code,
                             self.config.phoneme_type)

        model_path = self.download_model()
        config_dict = self.download_config()
        config_dir = str(self.hub_path(self.config_url).parent) if config_dict else ""
        entry_params = self.engine_params()
        config_dict = self._fetch_config_graphs(config_dict, entry_params)
        model_path, config_params, streaming = streaming_graphs(model_path, config_dict, config_dir, entry_params)
        resolved_providers = resolve_providers(providers)
        resolved_threads = resolve_threads(threads)
        engine_params = {**(self.config.engine_params or {}), **config_params, **entry_params,
                         "providers": resolved_providers}
        if resolved_threads is not None:
            engine_params["threads"] = resolved_threads
        # each voice gets its own config, so one load never changes the settings of another
        config = copy.copy(self.config)
        config.engine_params = engine_params
        # Through make_session, so voices that name the same graph share one session.
        session = make_session(model_path, providers=resolved_providers, threads=resolved_threads)
        adapter = get_adapter(streaming) if streaming else None
        voice = TTSVoice(session=session, config=config, adapter=adapter, model_path=str(model_path))
        if "num_symbols" in config_dict:
            check_num_symbols(config, voice.adapter, self.config_url)
        return voice


_INDEX_FIELDS = frozenset(f.name for f in fields(TTSModelInfo))
#: Fields a precision variant may replace: the files of the voice.
VARIANT_FIELDS = frozenset(name for name in _INDEX_FIELDS
                           if name.endswith("_url") or name == "aux_model_urls")


def _known_fields(entry: Dict[str, Any]) -> Dict[str, Any]:
    """An index or cache record without the keys this release does not know.

    Each unknown key with a value is logged once as a warning, so a typo in a
    hand-written entry is seen, and a field that a newer index adds cannot stop
    the voice from loading. An unknown key with no value says nothing: a cache
    file of another release has such keys.
    """
    for key in sorted(entry.keys() - _INDEX_FIELDS):
        if entry[key] is not None and key not in _LOGGED_UNKNOWN_KEYS:
            _LOGGED_UNKNOWN_KEYS.add(key)
            LOG.warning(f"ignoring key {key!r} of voice {entry.get('voice_id')!r}: "
                        f"this phoonnx release does not know it")
    return {k: v for k, v in entry.items() if k in _INDEX_FIELDS}


class _VoiceRegistry(dict):
    """The voices by id; indexing an unknown id raises :class:`UnknownVoice`."""

    def __missing__(self, voice_id):
        raise UnknownVoice(voice_id)


def _voice_distance(voice_info: "TTSModelInfo", lang: str) -> Tuple[int, bool]:
    """How well ``voice_info`` serves ``lang``, as a sort key: the nearest of its languages,
    and at an equal distance its main ``lang`` before the other languages of ``langs``.

    A multi-language voice so comes after the voices made for the language, and before
    the voices of a more distant form of it.
    """
    best = (lookup_distance(voice_info.lang, lang), False)
    for other in voice_info.langs or ():
        best = min(best, (lookup_distance(other, lang), other != voice_info.lang))
    return best


class TTSModelManager:
    # Explicit merge order for the bundled indexes: later files win when two
    # sources publish the same voice_id. Any index file not listed here is
    # still picked up (appended, alphabetically) so a newly added index can
    # never silently go missing from either the catalog or the listing.
    _VOICE_INDEX_ORDER = (
        "OVOS.json", "MMS.json", "proxectonos.json", "piper.json",
        "phonikud.json", "neurlang.json", "mimic3.json",
        "transformers_community.json", "piper_community.json",
        "optispeech.json", "glowtts.json", "mixertts.json", "fastpitch.json",
        "coqui_community.json", "vits2.json", "styletts2.json", "f5tts.json",
        "coqui_vits.json", "BSC.json", "shami.json", "chatterbox.json",
        "supertonic.json", "neutts.json", "pockettts.json", "sparktts.json",
        "qwen3tts.json", "libratts.json",
        "outetts.json", "arktts.json", "omnivoice.json", "indic_parler.json",
        "parlertts.json", "llasa.json", "orpheus.json", "mosstts.json", "vosk.json",
        "ghananlp.json", "rapido.json", "pawp.json", "tinyvoca.json",
    )

    @classmethod
    def voice_index_path(cls) -> Path:
        """Directory holding the bundled voice-index JSON files."""
        return Path(os.path.dirname(__file__)) / "voice_index"

    @classmethod
    def voice_index_files(cls) -> List[Path]:
        """Every bundled voice-index file, in merge order.

        The single source of truth for both ``merge_default_voices`` and
        ``get_available_voice_ids_by_source`` - they cannot drift apart.
        """
        base_path = cls.voice_index_path()
        known = [base_path / f for f in cls._VOICE_INDEX_ORDER
                 if (base_path / f).is_file()]
        extra = sorted(p for p in base_path.glob("*.json") if p not in known)
        return known + extra

    def __init__(self, cache_path: Optional[str] = None):
        """``cache_path`` is the voice cache JSON file; unset, the XDG cache ``phoonnx/voices``."""
        # Replaced, never edited in place: get_lang_voices keys its answers on it.
        self.voices: Dict[str, TTSModelInfo] = {}
        # Other threads look voices up during a rebuild, and callers treat "unknown" as an
        # error. So a rebuild fills a local dict and publishes it in one assignment, under
        # this lock so that two rebuilds cannot interleave.
        self._registry_lock = threading.RLock()
        # get_lang_voices answers as (registry, {lang: voices}), replaced whole
        self._lang_voices_memo: Tuple[Optional[dict], dict] = (None, {})
        if cache_path:
            self.cache = JsonStorage(cache_path)
        else:
            self.cache = JsonStorageXDG("voices", subfolder="phoonnx")
        # Create the file, never write over an existing one: a cache that cannot be parsed
        # loads empty, and storing it replaces the index, and the evidence, with "{}".
        if not os.path.isfile(self.cache.path):
            self.cache.store()
        elif not self.cache and not downloads.parses(self.cache.path):
            LOG.error(f"voice index at {self.cache.path} could not be read and "
                      f"is being ignored; the catalog will look empty until it "
                      f"is rebuilt with 'phoonnx-voices update-cache'")

    @property
    def voices(self) -> Dict[str, TTSModelInfo]:
        return self._voices

    @voices.setter
    def voices(self, voices: Dict[str, TTSModelInfo]) -> None:
        self._voices = voices if isinstance(voices, _VoiceRegistry) else _VoiceRegistry(voices)

    @property
    def all_voices(self) -> List[TTSModelInfo]:
        return list(self.voices.values())

    @property
    def supported_langs(self) -> List[str]:
        return sorted({tag for voice in self.all_voices for tag in (voice.langs or [voice.lang])})

    def clear(self):
        with self._registry_lock:
            self.cache.clear()
            self.voices = {}

    def get_voice(self, voice_id: str) -> Optional[TTSModelInfo]:
        """The catalog entry for ``voice_id``, or ``None`` if it is unknown.

        The lookup readers should use: it sees the registry either as it was
        before a concurrent rebuild or as it is after, never mid-rebuild.
        """
        with self._registry_lock:
            return self.voices.get(voice_id)

    def load(self):
        """Reload the cache file and rebuild the registry; entries that do not parse are logged and skipped."""
        with self._registry_lock:
            self.cache.reload()
            self.voices = self._registry_from_cache()

    def save(self):
        """Write every voice of the registry to the cache file."""
        self.cache.clear()
        for voice_id, voice_info in self.voices.items():
            self.cache[voice_id] = voice_info.to_dict()
        self.cache.store()

    def add_voice(self, voice_info: TTSModelInfo):
        """Add or replace a voice in the registry and in the cache; :meth:`save` writes the file."""
        with self._registry_lock:
            self.voices = {**self.voices, voice_info.voice_id: voice_info}
            self.cache[voice_info.voice_id] = voice_info.to_dict()

    def get_lang_voices(self, lang: str) -> List[TTSModelInfo]:
        """The voices that speak ``lang``, nearest first, kept until ``voices`` is replaced."""
        registry, answers = self._lang_voices_memo
        if registry is not self.voices:
            registry, answers = self.voices, {}
            self._lang_voices_memo = (registry, answers)
        voices = answers.get(lang)
        if voices is None:
            # checked before the scan: a voice gets its lang when its config loads
            complete = all(voice_info.lang for voice_info in registry.values())
            ranked = sorted(((voice_info, _voice_distance(voice_info, lang))
                             for voice_info in registry.values()), key=lambda k: k[1])
            voices = [v[0] for v in ranked if v[1][0] <= 10]
            if complete:
                answers[lang] = voices
        return list(voices)

    def merge_default_voices(self, store=False):
        """Merge the bundled voice indexes into the cache and rebuild the registry.

        The bundled voices come first, in index order, and replace any cached copy; the
        voices only the cache holds follow. `get_lang_voices` breaks ties by this order, so
        a bundled voice wins a tie with a cached voice. ``store`` writes the cache file.
        """
        bundled = {}
        for f in self.voice_index_files():
            bundled.update(JsonStorage(str(f)))
        with self._registry_lock:
            # bundled voices first, in index order: get_lang_voices breaks ties by this order
            others = {k: v for k, v in self.cache.items() if k not in bundled}
            self.cache.clear()
            self.cache.update(bundled)
            self.cache.update(others)
            self.voices = self._registry_from_cache()
            if store:
                self.cache.store()

    def _registry_from_cache(self) -> Dict[str, TTSModelInfo]:
        """Build the registry from the cache, skipping entries that don't parse.

        Returned rather than assigned, so the caller publishes it in one
        assignment instead of leaving a half-filled registry visible.
        """
        voices: Dict[str, TTSModelInfo] = {}
        for voice_id, voice_dict in self.cache.items():
            try:
                voices[voice_id] = TTSModelInfo(**_known_fields(voice_dict))
            except Exception as e:
                LOG.error(f"Failed to load '{voice_id}': ({e})")
        return voices

    def get_available_voice_ids_by_source(self) -> Dict[str, List[str]]:
        """The bundled voice ids by source index, sorted. Reads no network."""
        result: Dict[str, List[str]] = {}
        for path in self.voice_index_files():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            result[path.stem.lower()] = sorted(data.keys())
        return result

    def _bundled_voice(self, voice_id: str) -> Optional[TTSModelInfo]:
        """The entry for ``voice_id`` read from the bundled indexes, or None."""
        for path in self.voice_index_files():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if voice_id in data:
                return TTSModelInfo(**_known_fields(data[voice_id]))
        return None

    def download_voice_by_id(self, voice_id: str, precision: Optional[str] = None) -> bool:
        """Download every file a voice needs to load offline (:meth:`TTSModelInfo.download_all`).

        The voice comes from the registry, else from the bundled indexes, so no catalog
        load is needed first. Returns False when the id is unknown.
        """
        voice_info = self.get_voice(voice_id)
        if not voice_info:
            voice_info = self._bundled_voice(voice_id)

        if not voice_info:
            LOG.error(f"Cannot find voice information for ID: {voice_id}")
            return False

        voice_info.download_all(precision=precision)
        return True
