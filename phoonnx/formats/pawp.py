"""PAWP-TTS voices."""
from scriptconv.phonemizers.enums import Alphabet

from phoonnx.config import Engine
from phoonnx.formats.raw_text import RawTextLoader


class PawpLoader(RawTextLoader):
    """PAWP-TTS: the adapter reads IPA tokens from the ``pawp`` phonemizer and holds the model's vocabulary."""

    ENGINE = Engine.PAWP
    ALPHABET = Alphabet.IPA
