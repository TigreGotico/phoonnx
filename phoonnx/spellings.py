"""Phonetic spellings: words that a voice reads better when they are written another way."""
import os
from typing import Optional

from linguatag import closest_lang
from scriptconv import Spellings

# Directory of the user's phonetic spellings (``<lang>.txt``).
USER_SPELLINGS_DIR_ENV = "PHOONNX_PHONETIC_SPELLINGS_DIR"


class PhoneticSpellings(Spellings):
    """The spellings table of a voice. See ``scriptconv.spellings``."""

    @classmethod
    def from_lang(cls, lang: str, locale_path: Optional[str] = None,
                  user_dir: Optional[str] = None) -> "PhoneticSpellings":
        """The rows of *lang* in the user directory: *user_dir*, else ``$PHOONNX_PHONETIC_SPELLINGS_DIR``.

        *locale_path* is a folder of ``<language>/phonetic_spellings.txt`` tables. The user's rows win
        over them. With no table, the result is empty.
        """
        user_dir = user_dir if user_dir is not None else os.environ.get(USER_SPELLINGS_DIR_ENV)
        # from_dir("") reads the current directory
        user = cls.from_dir(user_dir, lang) if user_dir else cls({})
        if not locale_path or not os.path.isdir(locale_path):
            return user
        folder = closest_lang(lang, os.listdir(locale_path))
        if folder is None:
            return user
        path = os.path.join(locale_path, folder, "phonetic_spellings.txt")
        if not os.path.isfile(path):
            return user
        # the key of from_dir: a later word replaces an earlier one that differs only in case
        rows = {(len(word), word.casefold()): (word, spelling)
                for table in (cls.from_path(path), user)
                for word, spelling in table.replacements.items()}
        return cls(dict(rows.values()))
