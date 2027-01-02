"""Voices with a tokens file, such as sherpa-onnx ones."""
import json
from typing import Dict

from phoonnx.formats.base import ConfigLoader, LoadedFields, LoadRequest
from phoonnx.tokenizer import TTSTokenizer, Vocabulary


def vocabulary_from_tokens_txt(tokens_txt: str, id_first: bool = False) -> 'Vocabulary':
    """
    Creates a Vocabulary instance by parsing a tokens.txt style string (ID token per line).

    Parameters:
        tokens_txt: A string where each line is formatted as "ID token" (e.g., "0 <pad>").

    Returns:
        A Vocabulary instance with character-to-index mapping.
    """
    char2idx: Dict[str, int] = {}
    blank_tok = None
    for line in tokens_txt.split("\n"):
        try:
            if id_first:
                idx_str, token = line.split(" ", 1)
            else:
                token, idx_str = line.split(" ", 1)
            char2idx[token] = int(idx_str)
            if int(idx_str) == 0:
                blank_tok = token
        except ValueError:
            # Skip empty lines or malformed lines
            pass

    return Vocabulary(char2idx=char2idx, blank=blank_tok)


def from_tokens_txt(tokens_txt: str, id_first=False) -> 'TTSTokenizer':
    """
    Create a TTSTokenizer from the contents of a tokens.txt file using conservative defaults.

    Parameters:
        tokens_txt (str): Contents of a tokens.txt file that maps token strings to IDs.

    Returns:
        TTSTokenizer: A tokenizer built from the parsed vocabulary configured with
        add_blank_char=True, add_blank_word=True, blank_at_end=True, blank_at_start=True,
        and use_eos_bos=True.
    """
    voc: Vocabulary = vocabulary_from_tokens_txt(tokens_txt, id_first)
    add_blank_word: bool = False
    add_blank: bool = True
    blank_at_end: bool = True
    blank_at_start: bool = True
    use_eos_bos: bool = False
    return TTSTokenizer(voc, add_blank_char=add_blank, add_blank_word=add_blank_word,
                        blank_at_end=blank_at_end, blank_at_start=blank_at_start,
                        use_eos_bos=use_eos_bos)


class TokensTxtLoader(ConfigLoader):
    """sherpa-onnx style models that ship only a tokens file."""

    @classmethod
    def detect(cls, request: LoadRequest) -> bool:
        return bool(request.tokens_txt)

    @classmethod
    def load(cls, request: LoadRequest) -> LoadedFields:
        path = request.tokens_txt
        with open(path, "r", encoding="utf-8") as ids_file:
            if path.endswith(".txt"):
                # mimic3 / MMS / sherpa
                vocabulary = vocabulary_from_tokens_txt(ids_file.read())
            elif path.endswith(".json"):
                vocabulary = Vocabulary(char2idx=json.load(ids_file), pad=request.config["pad"])
            else:
                raise ValueError(f"unsupported tokens file (expected .txt or .json): {path}")

        tokenizer = TTSTokenizer(
            vocabulary,
            add_blank_char=True,
            add_blank_word=False,
            use_eos_bos=True,
            blank_at_end=True,
            blank_at_start=True,
        )
        return LoadedFields(
            tokenizer=tokenizer,
            lang_code=request.lang_code,
            phoneme_type=request.phoneme_type,
            alphabet=request.alphabet,
        )
