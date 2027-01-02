"""The request a loader reads, the fields it gives, and the loader base class."""
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Optional, Union

from scriptconv.phonemizers.enums import Alphabet, Phonemizer as PhonemeType

from phoonnx.config import Engine
from phoonnx.tokenizer import TTSTokenizer, BlankBetween


@dataclass
class LoadRequest:
    """Everything a loader may look at.

    ``lang_code``, ``phoneme_type`` and ``alphabet`` arrive pre-merged: the
    caller's kwarg if it gave one, else the config's own value, so a loader
    that needs to branch on the effective value (piper's ``text`` models,
    mimic3's ``symbols`` models) sees what the caller asked for.  ``engine`` is
    the caller's kwarg alone — the config's ``engine`` key is a per-format
    concern and each loader decides what to do with it.
    """

    config: Dict[str, Any]
    vocab: Optional[Dict[str, Any]] = None
    tokenizer_config: Optional[Dict[str, Any]] = None
    tokens_txt: Optional[str] = None
    bpe_tokenizer_json: Optional[str] = None
    lang_code: Optional[str] = None
    phonemizer_lang: Optional[str] = None
    phoneme_type: Optional[Union[str, PhonemeType]] = None
    alphabet: Optional[Union[str, Alphabet]] = None
    engine: Optional[Union[str, Any]] = None


@dataclass
class LoadedFields:
    """The format-specific half of a :class:`~phoonnx.config.VoiceConfig`.

    Every value may be ``None``; the dataclass' own ``__post_init__`` owns the
    final defaulting (alphabet, lang code, diacritics).  ``pinned`` names the
    fields the format fixes for correctness — see :func:`resolve_overrides`.
    """

    tokenizer: Optional[TTSTokenizer] = None
    engine: Optional[Any] = None
    lang_code: Optional[str] = None
    phonemizer_lang: Optional[str] = None
    phoneme_type: Optional[Union[str, PhonemeType]] = None
    alphabet: Optional[Union[str, Alphabet]] = None
    add_diacritics: Optional[bool] = False
    diacritizer_model: Optional[str] = None
    blank_between: Union[str, BlankBetween] = BlankBetween.TOKENS_AND_WORDS
    keep_punctuation: bool = False
    pinned: FrozenSet[str] = field(default_factory=frozenset)


def resolve_overrides(loaded: LoadedFields, request: LoadRequest) -> LoadedFields:
    """Apply the caller's overrides to a loader's output, in place.

    The precedence, for ``lang_code``, ``phoneme_type``, ``alphabet`` and
    ``engine``:

    1. a field the loader **pinned** wins over everything — the format binds it
       to its tokenizer vocabulary, so honouring the caller would produce
       wrong token ids (piper's ``text``/``pygoruut`` models, mimic3's
       ``symbols`` models and its ``text_language``, a transformers
       ``tokenizer_config`` language, a codec-LM engine named by the config);
    2. otherwise the caller's kwarg wins;
    3. otherwise the loader's value, which already folded in the config's own.

    Every step is null-safe by ``or``: a config carrying an explicit ``null``
    falls through to the next source rather than pinning ``None``.
    ``engine`` additionally defaults to :data:`~phoonnx.config.Engine.PHOONNX`
    when nothing supplies one.
    """
    if "lang_code" not in loaded.pinned:
        loaded.lang_code = request.lang_code or loaded.lang_code
    loaded.phonemizer_lang = request.phonemizer_lang or loaded.phonemizer_lang
    if "phoneme_type" not in loaded.pinned:
        loaded.phoneme_type = request.phoneme_type or loaded.phoneme_type
    if "alphabet" not in loaded.pinned:
        loaded.alphabet = request.alphabet or loaded.alphabet
    if "engine" not in loaded.pinned:
        loaded.engine = request.engine or loaded.engine or Engine.PHOONNX
    return loaded


class ConfigLoader:
    """Base class for a per-format loader."""

    @classmethod
    def detect(cls, request: LoadRequest) -> bool:
        """Whether this loader owns *request*.

        Takes the whole request rather than just the config because two
        formats (transformers, sherpa) are identified by the companion files
        the caller passed, not by the config's own keys.
        """
        raise NotImplementedError

    @classmethod
    def load(cls, request: LoadRequest) -> LoadedFields:
        """Build the format-specific fields, without applying caller overrides.

        May mutate ``request.config`` — several formats normalise their special
        tokens or fold a nested section into the top level, and the values are
        read back out of the config when the VoiceConfig is assembled.

        Raises ``ValueError`` when the format needs a companion file the caller
        did not pass.
        """
        raise NotImplementedError
