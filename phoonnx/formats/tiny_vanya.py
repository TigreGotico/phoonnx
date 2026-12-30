"""Tiny Vanya voices."""
from scriptconv.phonemizers.enums import Alphabet, Phonemizer as PhonemeType

from phoonnx.config import Engine
from phoonnx.formats.base import ConfigLoader, LoadedFields, LoadRequest
from phoonnx.tokenizer import TTSTokenizer


class TinyVanyaLoader(ConfigLoader):
    """The ``onnx/*.json`` metadata of region23/tiny-vanya.

    A token id is its index in ``symbols``; ``<bos>`` and ``<eos>`` wrap each
    utterance and ``<sp>`` separates words. The ``tiny_vanya`` phonemizer gives
    these ids and the stress stream itself. A speaker id is its index in ``voices``.
    """

    @classmethod
    def detect(cls, request: LoadRequest) -> bool:
        config = request.config
        return (str(config.get("frontend", "")).startswith("espeak-ru-dizione")
                and "symbols" in config and "voices" in config)

    @classmethod
    def load(cls, request: LoadRequest) -> LoadedFields:
        config = request.config
        symbols, voices = config["symbols"], config["voices"]
        config.update({
            "audio": {"sample_rate": config["sample_rate"]},
            "hop_length": config["hop"],
            "num_symbols": len(symbols),
            "num_speakers": len(voices),
            "speaker_id_map": {voice: i for i, voice in enumerate(voices)},
            "keep_punctuation": True,
            "phoneme_id_map": {symbol: i for i, symbol in enumerate(symbols)},
            "pad": "<pad>", "blank": "<pad>", "bos": "<bos>", "eos": "<eos>",
            "add_blank_char": False, "add_blank_word": False, "use_eos_bos": False,
            "blank_at_start": False, "blank_at_end": False, "fold_compounds": False,
            "word_sep_token": "<sp>",
        })
        return LoadedFields(
            tokenizer=TTSTokenizer.from_phoonnx_config(config),
            engine=Engine.TINYVOCA,
            lang_code="ru-RU",
            phoneme_type=PhonemeType.TINY_VANYA,
            alphabet=Alphabet.IPA,
            keep_punctuation=True,
            pinned=frozenset({"engine", "phoneme_type", "alphabet"}),
        )
