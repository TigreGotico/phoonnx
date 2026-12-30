# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import hashlib
import json
import os
import tempfile
import wave
from contextlib import suppress
from collections import OrderedDict
from threading import RLock
from typing import Dict, List, Optional
from ovos_utils.log import LOG
from linguatag import standardize_lang
from ovos_plugin_manager.templates.tts import TTS, TTSContext
from scriptconv.frontend import Stages

from phoonnx.config import AudioPost, SpeakerReference
from phoonnx.model_manager import TTSModelManager, TTSModelInfo, choose_precision, resolve_precision
from phoonnx.ssml import SUPPORTED_TAGS, looks_like_ssml
from phoonnx.util import lookup_distance, normalize_lang
from phoonnx.voice import TTSVoice, SynthesisConfig
from phoonnx.voice_cache import VoiceCache, VoiceExceedsMemoryBudget, parse_pinned

# Bundled per-language defaults; each entry names the QA record that chose it.
with open(os.path.join(os.path.dirname(__file__), "default_voices.json"), encoding="utf-8") as _f:
    BUNDLED_DEFAULT_VOICES: Dict[str, str] = {tag: entry["voice_id"] for tag, entry in json.load(_f).items()}

__all__ = ["PhoonnxTTSPlugin", "VoiceExceedsMemoryBudget"]


class PhoonnxTTSPlugin(TTS):
    """Interface to Phoonnx TTS."""
    engines = {}

    def __init__(self, config=None):
        """
        Initialize the PhoonnxTTSPlugin and prepare its model manager and initial voice cache.
        
        Creates a TTSModelManager, loads models, merges default voices into the manager, and caches either the configured non-default voice or the default voice for the plugin language.
        
        Parameters:
        	config (dict | None): Optional configuration passed to the base TTS initializer.
        """
        super().__init__(config=config)
        # The base class keeps SSML whole (and strips tags it does not list) only when
        # "speak" is among the supported tags; synthesize_ssml reads them.
        self.ssml_tags = list(SUPPORTED_TAGS)
        self.model_manager = TTSModelManager()
        self.model_manager.load()
        self.model_manager.merge_default_voices()

        # Optional per-language default voices: {"lang2voice": {"pt-br": "...",
        # "gl": "proxectonos/celtia"}}. Keys are BCP-47 tags (full tag or
        # primary subtag; full tags win, regardless of which table names them -
        # a config's own primary-subtag entry still beats a more specific
        # PHOONNX_DEFAULT_VOICE_<LANG> full-tag env var, because the config
        # table is tried whole before the env table is looked at at all).
        # The env vars let a container image whose config carries no
        # lang2voice entry for a language be re-pointed per deployment without
        # editing mycroft.conf; they never override a language the config
        # already names. Keys are kept in standard form with no region added,
        # so that a bare key stays the primary subtag every region falls back
        # to; "pt-br"/"pt_BR" and similar spellings agree.
        self.lang2voice: Dict[str, str] = {
            standardize_lang(k).lower(): v
            for k, v in (self.config.get("lang2voice") or {}).items()
        }

        # The cache holds each voice with the files the precision setting
        # loads, so its memory accounting measures those files.
        self.voice_cache = VoiceCache(
            resolve=lambda voice_id: self._as_loaded(self.get_voice_info(voice_id)),
            load=self._load,
            max_loaded_voices=self.config.get("max_loaded_voices"),
            max_loaded_bytes=self.config.get("max_loaded_bytes"),
            pinned_voices=self._pinned_catalog_ids(self.config.get("pinned_voices")),
            load_wait_timeout=self.config.get("load_wait_timeout"))
        # Cloned cache identities, most recent last. Bounded because the
        # reference that creates one comes from the request.
        self._cloned_caches: "OrderedDict[str, bool]" = OrderedDict()
        self._cloned_lock = RLock()
        # A bad precision key or an unknown named voice is a configuration error and
        # raises here. The voice loads at the first synthesis, so a model fetch never
        # decides whether the TTS service can start.
        resolve_precision(self.config.get("precision"))
        if self.voice and self.voice != "default":
            self.voice_info = self.get_voice_info(self.voice)
        else:
            self.voice_info = self.get_default_voice(self.lang)

        self.voice_cache.preload_pinned()

    def _load(self, info: TTSModelInfo) -> TTSVoice:
        """Load the voice of *info* with the settings of the config."""
        voice = info.load(providers=self._providers(), precision=self.config.get("precision"),
                          threads=self.config.get("onnx_threads"))
        if self._cfg_opt(False, "correct_readings"):
            voice.correct_readings = True
        return voice

    def _pinned_catalog_ids(self, pinned) -> List[str]:
        """The catalog id of each pinned voice, resolved the way :meth:`get_tts` resolves a request.

        ``get_tts`` leases a voice by its catalog id, so a pin written the way a Piper client
        names the voice (``lessac-medium``) must reach the cache under that id too: under its own
        spelling it would be a second entry that a request never finds, loading the voice twice.
        A pin that does not resolve is reported like a pin that fails to load, and left out.
        """
        resolved = []
        for name in parse_pinned(pinned):
            try:
                resolved.append(self.get_voice_info(name, self.lang).voice_id)
            except Exception as e:
                LOG.error(f"pinned voice '{name}' failed to load: {e}")
        return resolved

    def _cfg_opt(self, default, *keys):
        """
        Read a synthesis option from the plugin config, accepting any of the
        given key aliases.

        Historically some option keys drifted from what the docs advertise
        (e.g. ``noise-scale`` vs ``noise_scale``). The documented underscore
        names are listed first; legacy hyphenated names are kept as fallbacks
        so existing configs keep working.

        Parameters:
            default: Value returned when none of the keys are present.
            *keys (str): Config keys to try, in priority order.

        Returns:
            The first present config value, otherwise ``default``.
        """
        for key in keys:
            if key in self.config:
                return self.config[key]
        return default

    def _providers(self) -> Optional[List[str]]:
        """
        Read the ONNX Runtime execution providers from the plugin config.

        ``onnx_providers`` (or ``providers``) takes an ordered list, e.g.
        ``["ROCMExecutionProvider", "CPUExecutionProvider"]``; a bare string is
        accepted for a single provider. Unset, providers come from
        ``PHOONNX_ONNX_PROVIDERS`` or auto-detection.
        """
        providers = self._cfg_opt(None, "onnx_providers", "providers")
        if isinstance(providers, str):
            return [providers]
        return list(providers) if providers else None

    def _loads_int8_variant(self, info: TTSModelInfo) -> bool:
        """Whether ``info`` loads its int8 variant instead of its own files."""
        return info.precision != "int8" and choose_precision(
            info, resolve_precision(self.config.get("precision")), self._providers()) == "int8"

    def _as_loaded(self, info: TTSModelInfo) -> TTSModelInfo:
        """``info`` with the files the precision setting loads."""
        if self._loads_int8_variant(info):
            return info.with_precision("int8")
        return info

    def _resolve_speaker(self, voice_info, requested=None) -> Optional[int]:
        """
        Resolve the speaker index for multi-speaker voices from the request, or
        else from the plugin config.

        Accepts either ``speaker_id`` (an integer index, or its digit string) or
        ``speaker`` (a name resolved against the voice's ``speaker_id_map``). The
        name may be given bare (``"elia"``) or accent-qualified
        (``"central/elia"``); the trailing segment is tried when the full string
        is not a map key.

        Returns:
            int | None: The speaker index, or None for single-speaker voices /
            when nothing is configured (the engine then uses the voice's own
            speaker, or speaker 0 when the voice names none).
        """
        spk = requested if requested is not None else self._cfg_opt(
            None, "speaker_id", "speaker")
        if spk is None or isinstance(spk, bool):  # bools are ints in python
            return None
        if isinstance(spk, int):
            return spk
        if isinstance(spk, str):
            if spk.lstrip("-").isdigit():
                return int(spk)
            smap = voice_info.config.speaker_id_map
            if spk in smap:
                return smap[spk]
            bare = spk.split("/")[-1]
            if bare in smap:
                return smap[bare]
            LOG.warning(f"Unknown speaker '{spk}' for voice "
                        f"{voice_info.voice_id}; known speakers: "
                        f"{sorted(smap.keys())}")
        return None

    def refresh_voices(self, force=False):
        """
        Refresh available voices from the model manager when none are loaded or when forcing an update.
        
        Parameters:
        	force (bool): If True, force a refresh even if voices are already present.
        """
        if not self.model_manager.voices or force:
            try:
                self.model_manager.merge_default_voices()
            except Exception as exc:
                LOG.warning(f"Voice refresh failed: {exc}")

    ENV_PREFIX = "PHOONNX_DEFAULT_VOICE_"

    @staticmethod
    def env_lang_voices() -> Dict[str, str]:
        """
        Read per-language default voices from ``PHOONNX_DEFAULT_VOICE_<LANG>``
        environment variables.

        The suffix is a lang tag with underscores in place of dashes, so
        ``PHOONNX_DEFAULT_VOICE_PT`` sets ``pt`` and
        ``PHOONNX_DEFAULT_VOICE_PT_BR`` sets ``pt-br``. The tag is normalised
        to its standard form, as a ``lang2voice`` key is, so it matches
        regardless of region-tag casing.
        """
        voices = {}
        for key, val in os.environ.items():
            if key.startswith(PhoonnxTTSPlugin.ENV_PREFIX) and val:
                tag = key[len(PhoonnxTTSPlugin.ENV_PREFIX):].replace("_", "-").lower()
                if tag:
                    voices[standardize_lang(tag).lower()] = val
        return voices

    def configured_voice_for_lang(self, lang: str) -> Optional[str]:
        """
        Resolve an explicitly configured voice id for ``lang``, if any.

        Checks the ``lang2voice`` plugin config first, then
        ``PHOONNX_DEFAULT_VOICE_<LANG>`` environment variables, trying the full
        BCP-47 tag before the primary subtag in each - so a primary-subtag
        entry in ``lang2voice`` still beats a full-tag entry in the env table,
        because the whole config table is tried before the env table is
        looked at at all. ``lang`` is tried in standard form, then with its
        default region (a bare ``en`` also matches an ``en-GB`` key), then as
        its primary subtag. Returns None when nothing is configured, leaving
        the voice index to pick the language default.
        """
        standard = standardize_lang(lang or "").lower()
        regional = normalize_lang(lang or "").lower()
        tags = dict.fromkeys((standard, regional, regional.split("-")[0]))
        for table in (self.lang2voice, self.env_lang_voices()):
            for tag in tags:
                if tag in table:
                    return table[tag]
        return None

    def get_default_voice(self, lang: str) -> TTSModelInfo:
        """
        Selects the default TTS model for the given language: the configured
        voice, then the bundled ``default_voices.json`` entry, then the first
        voice of the voice index.

        Parameters:
        	lang (str): Language tag used to look up available voices (e.g., "en-US", "pt-PT").

        Returns:
        	TTSModelInfo: The first/default voice model info for the specified language.

        Raises:
        	ValueError: If no voices are available for the given language.
        """
        voice_id = self.configured_voice_for_lang(lang)
        if voice_id:
            try:
                LOG.debug(f"using configured default voice for {lang}: {voice_id}")
                return self.get_voice_info(voice_id)
            except Exception as exc:
                # A typo'd or since-removed lang2voice/env voice id is a
                # deployment mistake, not a reason to refuse to serve the
                # language at all - fall through to the voice index's own
                # default the same as an unconfigured language would.
                LOG.warning(f"configured default voice '{voice_id}' for "
                            f"{lang} is unknown ({exc}); falling back to "
                            f"the voice index default")
        for tag, voice_id in BUNDLED_DEFAULT_VOICES.items():
            if lookup_distance(tag, lang) == 0:
                return self.get_voice_info(voice_id)
        voices = self.model_manager.get_lang_voices(lang)
        if not voices:
            LOG.info(f"{lang} voices not found - refreshing voice list")
            self.refresh_voices(force=True)
            voices = self.model_manager.get_lang_voices(lang)
            if not voices:
                raise ValueError(f"No voices available for language: {lang}")
        return voices[0]

    def get_model(self, voice_id: str) -> TTSVoice:
        """
        Retrieve and cache the TTSVoice instance for a given voice identifier.

        Parameters:
            voice_id (str): Identifier of the voice to load.

        Returns:
            TTSVoice: The loaded voice model corresponding to `voice_id`.

        Raises:
            VoiceExceedsMemoryBudget: The voice cannot fit `max_loaded_bytes`
                even on its own.
            Exception: If `voice_id` is not found after refreshing available
                voices.
        """
        return self.voice_cache.get(voice_id)

    def piper_alias(self, name: str, lang: Optional[str] = None) -> Optional[str]:
        """The catalog id of the Piper voice that a Piper client means by ``name``, or None.

        Piper clients (``ovos-tts-plugin-piper``, Home Assistant, ``piper`` itself) name a voice
        ``en_US-lessac-medium`` or ``lessac-medium``; the catalog calls it
        ``piper/en_US-lessac-medium``. A speaker suffix (``#3``) is dropped from any of the three
        spellings. A short name that several languages share (``mls-medium``)
        goes to the one that fits ``lang`` (default: the plugin's language): the same locale, then
        the same language. A tie below the locale rank is ambiguous and nothing is chosen.
        """
        name = str(name or "").split("#", 1)[0].strip()      # "name#3" is a Piper speaker suffix
        voices = self.model_manager.voices
        if name.startswith("piper/"):                        # "piper/en_US-lessac-medium#3"
            return name if name in voices else None
        if not name or "/" in name:
            return None
        if f"piper/{name}" in voices:
            return f"piper/{name}"
        candidates = [vid for vid in voices
                      if vid.startswith("piper/") and vid.split("-", 1)[-1] == name
                      and "-" in vid]
        if not candidates:
            return None
        wanted = standardize_lang(lang or self.lang).lower().replace("_", "-")

        def rank(vid: str) -> int:
            locale = vid[len("piper/"):].split("-", 1)[0].lower().replace("_", "-")
            if locale == wanted:
                return 0
            return 1 if locale.split("-")[0] == wanted.split("-")[0] else 2

        best = min(rank(vid) for vid in candidates)
        chosen = sorted(vid for vid in candidates if rank(vid) == best)
        if best > 0 and len(chosen) > 1:
            return None
        return chosen[0]

    def get_voice_info(self, voice_id: str, lang: Optional[str] = None) -> TTSModelInfo:
        """
        Look up a voice in the catalog without loading it, refreshing the
        catalog once if the id is not already known. A Piper client's own name
        for a voice (``lessac-medium``, ``en_US-lessac-medium``) is accepted
        (see :meth:`piper_alias`).

        Parameters:
            voice_id (str): Identifier of the voice to look up.
            lang (str, optional): Language that settles a short Piper name several
                languages share. Default: the plugin's language.

        Returns:
            TTSModelInfo: Catalog entry for the voice.

        Raises:
            Exception: If `voice_id` is still unknown after a refresh.
        """
        info = self.model_manager.get_voice(voice_id)
        if info is None and (alias := self.piper_alias(voice_id, lang)):
            return self.model_manager.get_voice(alias)
        if info is None:
            LOG.info(f"{voice_id} not found - refreshing voice list")
            self.refresh_voices(force=True)
            info = self.model_manager.get_voice(voice_id)
            if info is None and (alias := self.piper_alias(voice_id, lang)):
                return self.model_manager.get_voice(alias)
            if info is None:
                raise Exception(f"Unknown voice: {voice_id}")
        return info

    def _get_ctxt(self, kwargs=None):
        """Keep cloned audio out of the shared voice's cache entry.

        The cache identifies a voice by ``plugin_id/voice/lang`` and then keys
        audio by the sentence alone, so two requests that clone different
        people saying the same sentence with the same base voice collide: the
        second caller is served the first one's cloned audio. On a shared
        server that is both the wrong voice and a leak of someone else's
        cloned speech, and it is silent — the audio plays perfectly.

        The reference is therefore folded into the cache identity, and so are
        a requested speaker and the speech-variation scales, which change the
        audio of a sentence in the same way. Only the
        identity changes; ``synth_kwargs`` still carries the real voice id, so
        the model that gets loaded is unaffected.

        A voice that loads its int8 variant gets ``#int8`` in its identity, so
        its audio and the audio of its full files never share an entry. A voice
        that loads its full files, or has int8 files only, keeps its identity.
        """
        # The base class fills in the configured voice only when the key is absent.
        kwargs = dict(kwargs or {})
        if not kwargs.get("voice"):
            kwargs.pop("voice", None)
        ctxt = super()._get_ctxt(kwargs)
        info = (self.get_voice_info(ctxt.voice, ctxt.lang) if ctxt.voice and ctxt.voice != "default"
                else self.get_default_voice(ctxt.lang))
        if self._loads_int8_variant(info):
            ctxt.voice = f"{ctxt.voice}#int8"
        reference = tuple(
            kwargs.get(key) for key in
            ("speaker_reference", "ref_wav",
             "speaker_reference_text", "ref_text",
             "speaker_reference_lang", "ref_lang",
             "speaker_id", "speaker",
             "length_scale", "noise_scale", "noise_w_scale"))
        # added only when set, so the identity of a call without a style stays the same
        if kwargs.get("style"):
            reference += (kwargs["style"],)
        if any(value or (isinstance(value, (int, float)) and not isinstance(value, bool))
               for value in reference):
            digest = hashlib.sha1(
                repr(reference).encode("utf-8")).hexdigest()[:12]
            ctxt.voice = f"{ctxt.voice}#{digest}"
            self._remember_cloned_cache(ctxt.tts_id)
        return ctxt

    #: How many cloned identities keep a cache object in memory. Each distinct
    #: reference makes one, and the reference comes from the request, so the
    #: count is whatever a caller decides it is; the files on disk are already
    #: bounded by the cache's own free-space curation, but this dictionary is
    #: not bounded by anything.
    MAX_CLONED_CACHES = 32

    def _remember_cloned_cache(self, tts_id: str) -> None:
        """Keep only the most recent cloned caches in memory."""
        with self._cloned_lock:
            self._cloned_caches.pop(tts_id, None)
            self._cloned_caches[tts_id] = True
            while len(self._cloned_caches) > self.MAX_CLONED_CACHES:
                oldest, _ = self._cloned_caches.popitem(last=False)
                # Only the in-memory handle is dropped. The audio stays on
                # disk for the cache's own curation to reclaim; deleting a
                # directory another request may be reading from would trade a
                # bounded dictionary for a much worse bug.
                TTSContext._caches.pop(oldest, None)

    def validate_ssml(self, utterance: str) -> str:
        """An SSML document goes to :meth:`get_tts` as it was written.

        phoonnx reads SSML itself and never says a tag. The base class tidies a document for
        an engine that cannot: it looks for ``<speak>`` written exactly so, and one with
        attributes (``<speak xml:lang="fr-FR">``, or the namespace and version of SSML 1.1)
        gets a second, unclosed ``<speak>`` in front of it. That document does not parse, so
        all of its markup was lost: no pause, pace or ``say-as`` was heard.

        Parameters:
            utterance (str): Text or SSML to speak.

        Returns:
            str: A document unchanged; anything else as the base class leaves it.
        """
        if looks_like_ssml(utterance):
            return utterance
        return super().validate_ssml(utterance)

    def get_tts(self, sentence, wav_file, lang=None, voice=None,
                speaker_reference=None, speaker_reference_text=None,
                speaker_reference_lang=None,
                ref_wav=None, ref_text=None, ref_lang=None,
                speaker_id=None, speaker=None,
                length_scale=None, noise_scale=None, noise_w_scale=None, style=None):
        """
        Synthesize the given text into speech and write the result to the specified WAV file.

        Parameters:
            sentence (str): Text to synthesize.
            wav_file (str): Path where the WAV audio will be written.
            lang (str, optional): Language hint used to select a default voice when `voice` is not provided.
            voice (str, optional): Specific voice identifier to use; treat `None` or `"default"` as no explicit selection.
            speaker_reference (str, optional): Reference clip to clone, as a URL
                or a path readable by the server. Cloning engines (chatterbox,
                f5tts, zipvoice, styletts2, ...) cannot synthesize without one.
            speaker_reference_text (str, optional): What the reference clip says.
                In-context engines such as ZipVoice need it.
            speaker_reference_lang (str, optional): Language of that transcription.
            ref_wav, ref_text, ref_lang: short aliases for the three above,
                matching the config key aliases.
            speaker_id (int or str, optional): Speaker index of a multi-speaker
                voice; ``speaker`` names one through the voice's speaker map.
            length_scale, noise_scale, noise_w_scale (float or str, optional):
                Speaking rate and the two sampling noises of engines that
                expose them. Query parameters arrive as strings.
            style (str, optional): Speaking style of a voice that has styles
                (x-vits, LibraTTS). Other voices ignore it.

        Every caller-supplied value overrides the configured default, so one
        server can clone a different voice per request. These are named
        explicitly rather than collected with ``**kwargs`` because the plugin
        manager forwards only parameters it can see in this signature.

        Returns:
            tuple: (`wav_file`, `phonemes`) where `wav_file` is the path to the written WAV file and `phonemes` is `None` when no phoneme output is produced.
        """
        # The caller wins over the config; the aliases are equal citizens, so
        # whichever of the pair was sent is the one that counts.
        speaker_reference = speaker_reference or ref_wav
        speaker_reference_text = speaker_reference_text or ref_text
        speaker_reference_lang = speaker_reference_lang or ref_lang
        # The voice info is read from the manager only after the load, which
        # refreshes it: a configured voice that has never been fetched is not
        # in the catalog until then.
        # the configured voice serves its own language when the call names no voice
        if ((not voice or voice == "default") and self.voice and self.voice != "default"
                and standardize_lang(lang or self.lang) == standardize_lang(self.lang)):
            voice = self.voice
        voice_info = (None if voice and voice != "default"
                      else self.get_default_voice(lang or self.lang))
        # A Piper client's own name for the voice is the catalog id from here on, so that two
        # spellings of one voice share one loaded model.
        voice_id = (self.get_voice_info(voice, lang or self.lang).voice_id
                    if voice_info is None else voice_info.voice_id)
        # Leased for the whole synthesis: the cache may evict the entry
        # meanwhile, but the weights this call is using stay charged to the
        # memory budget, so no concurrent load is admitted against them.
        with self.voice_cache.lease(voice_id) as model:
            voice_info = voice_info or self.get_voice_info(voice_id)

            # zero-shot voice cloning. A path to a reference wav; cloning engines turn
            # it into the conditioning signal. In-context engines (ZipVoice) also need
            # the reference's transcription + its language, e.g.:
            #   {"ref_wav": "ref.wav", "ref_text": "olá tudo bem",
            #    "ref_lang": "pt"}   ->   clone a Portuguese voice speaking English
            reference = SpeakerReference(
                audio=speaker_reference or self._cfg_opt(
                    None, "speaker_reference", "ref_wav", "clone_voice"),
                text=speaker_reference_text or self._cfg_opt(
                    None, "speaker_reference_text", "ref_text"),
                lang=speaker_reference_lang or self._cfg_opt(
                    None, "speaker_reference_lang", "ref_lang"))
            spoken = lang or (self.lang if voice_info.langs else None)
            asked_of_many = lang and voice_info.langs
            style = style or self._cfg_opt(None, "style")
            synth_params = SynthesisConfig(
                extra={"style": style} if style else {},
                # A voice of a model that is told its language as a tag (SuperTonic), or a
                # multi-language voice, speaks the language of the call. A multi-language
                # voice refuses a call language that it lacks. With no call language, only
                # a voice with `langs` takes the plugin language: any other voice keeps its own.
                language=spoken if asked_of_many or spoken and model.takes_language(spoken) is True else None,
                # speaker selection for multi-speaker voices (e.g. the Catalan
                # multiaccent matxa model). ``speaker_id`` (int) or ``speaker``
                # (name via the voice's speaker_id_map); ignored by single-speaker
                # voices, which only have speaker 0.
                speaker=self._resolve_speaker(
                    voice_info, speaker_id if speaker_id is not None else speaker),
                phonetic_spellings=self._cfg_opt(
                    True,
                    "enable_phonetic_spellings", "enable_phonetic_spelling"),
                stages=Stages(
                    diacritize=self._cfg_opt(
                        voice_info.config.add_diacritics,  # arabic and hebrew only
                        "add_diacritics"),
                    chunk=self._cfg_opt(None, "chunk")),
                noise_scale=float(noise_scale) if noise_scale is not None else self._cfg_opt(
                    None,  # unset: the loaded voice's own default
                    "noise_scale", "noise-scale"),
                length_scale=float(length_scale) if length_scale is not None else self._cfg_opt(
                    None,  # unset: the loaded voice's own default
                    "length_scale", "length-scale"),
                noise_w_scale=float(noise_w_scale) if noise_w_scale is not None else self._cfg_opt(
                    None,  # unset: the loaded voice's own default
                    "noise_w_scale", "noise_w", "noise-w"),
                reference=reference if reference != SpeakerReference() else None,
                # optional post-synthesis audio super-resolution (audiosronnx), off unless
                # switched on in mycroft.conf. The core TTSVoice loads the engine lazily and
                # upscales each chunk; synthesize_wav takes the sample rate from the first
                # chunk, so the WAV header follows.
                # stretch_pace: an engine that cannot change its pace (Orpheus, Llasa, ...)
                # follows length_scale and SSML rate by a time stretch; off unless asked for.
                audio=AudioPost(
                    super_resolution=bool(self._cfg_opt(False, "super_resolution")),
                    super_resolution_model=self._cfg_opt(None, "super_resolution_model"),
                    # pauses: "auto", "natural", "story" or the time of each mark (phoonnx.pauses).
                    pauses=self._cfg_opt(None, "pauses"),
                    # expression: act a tale and a joke (phoonnx.expression).
                    expression=bool(self._cfg_opt(False, "expression")),
                    stretch_pace=bool(self._cfg_opt(False, "stretch_pace"))),
            )
            # Written beside the target and moved into place only once the
            # synthesis has finished. Opening the target directly creates it
            # before the audio exists, so a failure part-way leaves a valid but
            # empty WAV — 44 bytes of header — where the cache expects the
            # finished file. The cache decides by existence, so every later
            # request for that sentence is then served silence with a 200, and
            # nothing ever retries it.
            # Written to a private temporary file and moved into place only once
            # the synthesis has finished. Opening the destination directly creates
            # it before the audio exists, so a failure part-way left a valid but
            # empty WAV — 44 bytes of header — exactly where the cache looks. The
            # cache decides by existence, so every later request for that sentence
            # was answered with that silence and an HTTP 200, and nothing retried.
            #
            # The name is unique per call rather than "<target>.part": two requests
            # for the same sentence and voice would otherwise share one temporary
            # file, and whichever lost the race found it already renamed away.
            directory = os.path.dirname(wav_file) or "."
            handle, tmp_file = tempfile.mkstemp(dir=directory, suffix=".part")
            os.close(handle)
            try:
                wav_out = wave.open(tmp_file, "wb")
                try:
                    if looks_like_ssml(sentence):
                        model.synthesize_ssml_wav(sentence, wav_out, synth_params, lang=lang)
                    else:
                        model.synthesize_wav(sentence, wav_out, synth_params)
                    # Closed inside the try: the final flush is where a full disk
                    # surfaces, and swallowing that would publish a truncated file
                    # as a finished one — the very bug this avoids.
                    wav_out.close()
                except BaseException:
                    # Now the failure is already on its way out. Closing a wave
                    # file that never got its parameters raises "# channels not
                    # specified", which would replace the engine's own exception
                    # and hide why the synthesis actually failed.
                    with suppress(Exception):
                        wav_out.close()
                    raise
                # A sentence with nothing to say (punctuation only) yields a WAV
                # with no frames. Callers wait on the audio file, so it gets a
                # short silence instead of an error.
                with wave.open(tmp_file, "rb") as written:
                    params = written.getparams()
                if params.nframes == 0:
                    with wave.open(tmp_file, "wb") as silent:
                        silent.setnchannels(params.nchannels)
                        silent.setsampwidth(params.sampwidth)
                        silent.setframerate(params.framerate)
                        silent.writeframes(
                            bytes(params.nchannels * params.sampwidth
                                  * round(0.1 * params.framerate)))
                os.replace(tmp_file, wav_file)
            except BaseException:
                with suppress(OSError):
                    os.remove(tmp_file)
                raise

        return wav_file, None
