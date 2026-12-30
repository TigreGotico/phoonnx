"""Phonetic spellings: words that a voice reads better when they are written another way."""
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Optional

from linguatag import closest_lang

from phoonnx.util import LOG

# Directory of user phonetic spellings (``<lang>.txt``) applied over the packaged ones.
USER_SPELLINGS_DIR_ENV = "PHOONNX_PHONETIC_SPELLINGS_DIR"


@dataclass
class PhoneticSpellings:
    replacements: Dict[str, str] = field(default_factory=dict)

    @staticmethod
    def from_lang(lang: str, locale_path: str = f"{os.path.dirname(__file__)}/locale",
                  user_dir: Optional[str] = None):
        """The spellings for *lang*: the packaged file, then the user's.

        A user directory (``user_dir``, or ``$PHOONNX_PHONETIC_SPELLINGS_DIR``) may hold
        ``<lang>.txt`` files in the same ``word: spelling`` format, named by primary language
        (``fr.txt``) and/or full tag (``fr-CA.txt``). They are applied over the packaged file,
        the full tag over the primary language, so a name, a brand or a place the voice gets
        wrong can be respelled without touching the package."""
        replacements: Dict[str, str] = {}
        found = False
        lang2 = closest_lang(lang, os.listdir(locale_path))
        if lang2 is not None:
            replacements.update(
                PhoneticSpellings.from_path(f"{locale_path}/{lang2}/phonetic_spellings.txt").replacements)
            found = True
        user_dir = user_dir if user_dir is not None else os.environ.get(USER_SPELLINGS_DIR_ENV)
        if user_dir:
            tag = lang.replace("_", "-")
            for name in dict.fromkeys((tag.split("-")[0], tag)):
                for candidate in dict.fromkeys((name, name.lower())):
                    path = os.path.join(user_dir, f"{candidate}.txt")
                    if not os.path.isfile(path):
                        continue
                    try:
                        user = PhoneticSpellings.from_path(path).replacements
                    except UnicodeDecodeError as e:
                        LOG.warning(f"Skipping phonetic spellings file that is not UTF-8: {path} ({e})")
                        break
                    # apply() matches ignoring case, so a user word replaces every packaged
                    # word that differs from it only in case
                    for word, spelling in user.items():
                        for key in [k for k in replacements if k.lower() == word.lower()]:
                            del replacements[key]
                        replacements[word] = spelling
                    found = True
                    break
        if not found:
            raise FileNotFoundError(f"Spellings file for '{lang}' not found")
        return PhoneticSpellings(replacements)

    @staticmethod
    def from_path(spellings_file: str):
        replacements = {}
        with open(spellings_file, encoding="utf-8-sig") as f:
            lines = f.read().split("\n")
            for l in lines:
                l = l.strip()
                if not l or l.startswith("#"):
                    continue
                if ":" not in l:
                    LOG.warning(f"Skipping malformed phonetic spelling line: {l!r}")
                    continue
                word, spelling = l.split(":", 1)
                replacements[word.strip()] = spelling.strip()
        return PhoneticSpellings(replacements)

    def apply(self, text: str) -> str:
        for k, v in self.replacements.items():
            # Use regex to ensure word boundaries
            pattern = r'\b' + re.escape(k) + r'\b'
            # Replace using regex with case insensitivity
            text = re.sub(pattern, v, text, flags=re.IGNORECASE)
        return text
