"""
GlowTTS (Larynx) ↔ phoonnx config bridge.

Larynx GlowTTS voices ship a training ``config.json`` (audio + model params)
and a ``phonemes.txt`` symbol table (``id phoneme`` per line, gruut IPA). This
module turns those into a phoonnx :class:`VoiceConfig` whose tokenizer
reproduces the ids that Larynx gives (gruut phonemes, a word separator, pauses).

The vocoder (Larynx HiFi-GAN) is supplied separately via
``engine_params['vocoder_path']`` / the voice-index ``vocoder_url``.

The generic Coqui-TTS bridge (GlowTTS/VITS/FastPitch) lives in
:mod:`phoonnx.engines.coqui_config`; ``voice_config_from_coqui`` is re-exported
here for backwards compatibility.
"""
from typing import Any, Dict

from phoonnx.config import Alphabet, Engine, PhonemeType, VoiceConfig
from phoonnx.formats import from_tokens_txt
from phoonnx.tokenizer import BlankBetween, TTSTokenizer, Vocabulary
from phoonnx.engines.coqui_config import voice_config_from_coqui  # noqa: F401  (re-export)

_PAD = "_"
_WORD_BLANK = "#"
# gruut gives "|" at a minor break and "‖" at a major break. phoonnx keeps the
# mark of the text there, so each mark takes the ids of its break.
_BREAKS = {",": "|", ":": "|", ";": "|", ".": "‖", "?": "‖", "!": "‖"}


def voice_config_from_larynx(
    config: Dict[str, Any],
    phonemes_txt: str,
    *,
    lang_code: str,
    phoneme_type: PhonemeType = PhonemeType.GRUUT,
) -> VoiceConfig:
    """Build a :class:`VoiceConfig` from a Larynx GlowTTS config + phonemes.txt.

    Larynx calls ``phonemes2ids`` with ``blank="#"`` and the default
    ``blank_between="words"`` (``larynx/__init__.py``): a ``#`` before the first
    word and after each word, a pause counted as a word, and nothing between the
    symbols of a word.

    Raises:
        KeyError: If phonemes.txt lacks ``#``, ``|`` or ``‖``.
    """
    audio = config.get("audio", {})
    model = config.get("model", {})

    # phonemes.txt is "<id> <phoneme>" per line
    tok = from_tokens_txt(phonemes_txt, id_first=True)
    ids = tok.vocabulary.char2idx
    num_symbols = model.get("num_symbols", len(ids))
    ids.update({mark: [ids[_WORD_BLANK], ids[pause]] for mark, pause in _BREAKS.items()})
    tok.vocabulary.blank = tok.vocabulary.blank_word = _WORD_BLANK
    tok.add_blank_char = False
    tok.add_blank_word = True

    return VoiceConfig(
        tokenizer=tok,
        num_symbols=num_symbols,
        num_speakers=max(model.get("n_speakers", 1), 1),
        num_langs=1,
        sample_rate=audio.get("sample_rate", 22050),
        lang_code=lang_code,
        phoneme_type=phoneme_type,
        alphabet=Alphabet.IPA,
        phonemizer_model=None,
        engine=Engine.GLOWTTS,
        add_diacritics=False,
        blank_between=BlankBetween.WORDS,
        blank_at_start=True,
        blank_at_end=True,
        pad_token=_PAD,
        blank_token=_WORD_BLANK,
        bos_token=None,
        eos_token=None,
        word_sep_token=_WORD_BLANK,
        keep_punctuation=True,
    )
