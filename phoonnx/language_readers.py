"""The languages of ``phonemizer_identity_by_lang``: each one has its own phonemizer and encoder."""
import threading
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

from scriptconv.frontend import Stages, TextFrontend

from phoonnx.config import PhonemeType, _voice_phonemizer, get_text_casing, spoken_lang_id, voice_frontend
from phoonnx.encoders import Encoder
from phoonnx.provenance import check_provenance

if TYPE_CHECKING:
    from phoonnx.voice import TTSVoice


def reading_corrections(correct_readings: bool, phoneme_type: PhonemeType) -> Any:
    """The corrections of the readings of *phoneme_type*: those of eSpeak with
    :attr:`TTSVoice.correct_readings`, else none."""
    if not correct_readings or phoneme_type != PhonemeType.ESPEAK:
        return None
    try:
        from scriptconv.frontend import espeak_corrections
    except ImportError as e:
        raise ImportError("correct_readings needs a scriptconv with espeak_corrections") from e
    return espeak_corrections()


def _corrects(frontend: TextFrontend) -> bool:
    """True when *frontend* corrects the readings of its phonemizer."""
    return getattr(frontend.config, "corrections", None) is not None


class LanguageReaders:
    """The encoder of each language of the map that a voice has read, by language code.

    It holds no voice: a voice that owned an object that points back at it would wait for the
    cycle collector, with its ONNX session still in memory.
    """

    def __init__(self):
        self.encoders: Dict[str, Encoder] = {}
        # The provenance check of each language other than the voice's own, started at its first read.
        self.checks: Dict[str, threading.Thread] = {}
        self._lock = threading.Lock()

    def entry(self, voice: "TTSVoice", language: Optional[Union[int, str]]) -> Optional[str]:
        """The key of the ``phonemizer_identity_by_lang`` entry that reads *language*, an id or
        a code. None when the phonemizer of the voice reads it."""
        entries = voice.config.phonemizer_identity_by_lang
        if not entries or voice.adapter.READS_TEXT is True:
            return None
        ident = spoken_lang_id(voice.config.lang_id_map, language) if isinstance(language, str) else language
        return next((code for code, i in voice.config.lang_id_map.items()
                     if i == ident and code in entries), None)

    def encoder(self, voice: "TTSVoice", name: str) -> Encoder:
        """The encoder that reads language *name* through the phonemizer of its
        ``phonemizer_identity_by_lang`` entry. One phonemizer serves each entry, until
        :attr:`TTSVoice.correct_readings` changes for an entry of eSpeak."""
        with self._lock:
            entry = voice.config.phonemizer_identity_by_lang[name]
            corrects = voice.correct_readings and PhonemeType(entry["backend"]) == PhonemeType.ESPEAK
            encoder = self.encoders.get(name)
            if encoder is None or corrects != _corrects(encoder.frontend):
                phonemizer = _voice_phonemizer(PhonemeType(entry["backend"]), voice.config.alphabet,
                                               voice.config.phonemizer_model,
                                               keep_punctuation=voice.config.keep_punctuation)
                text_casing = voice.config.text_casing
                casing = None if text_casing == "ignore" else get_text_casing(text_casing)
                frontend = voice_frontend(phonemizer, name, Stages(casing=casing), phonemizer_lang=entry["lang"],
                                          corrections=reading_corrections(voice.correct_readings, PhonemeType(entry["backend"])))
                encoder = voice.adapter.make_encoder(voice.config, frontend, voice.tokenizer)
                self.encoders[name] = encoder
                if name != self.entry(voice, voice.config.lang_code) and name not in self.checks:
                    # The load checks the voice's own language; another language is checked at its first read.
                    thread = threading.Thread(target=check_provenance,
                                              args=(voice, voice._voice_name, None, name),
                                              name=f"phoonnx-provenance-{voice._voice_name}-{name}",
                                              daemon=True)
                    self.checks[name] = thread
                    thread.start()
            return encoder
