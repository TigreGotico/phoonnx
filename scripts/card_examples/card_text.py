"""The card text around an example: the packages it needs and the lines that prepare the text."""
from typing import Any, Dict, List, NamedTuple, Optional

from scriptconv.phonemizers import get_phonemizer

from . import frontend
from .common import UnsupportedExample
from .frontend import RAW_TEXT
from .index_templates import INDEX_TEMPLATES


TEXT2SPOKEN = "https://github.com/TigreGotico/text2spoken"


ADDING_A_LANGUAGE = TEXT2SPOKEN + "/blob/dev/docs/adding-a-language.md"


BIFONIA = "https://github.com/TigreGotico/bifonia"


TEXT2TASHKEEL = "https://github.com/TigreGotico/text2tashkeel"


# the accented letters that bifonia writes on a homograph in every lect; context_free_marks adds the lect's own
BIFONIA_LETTERS = "áéêóô"


# the tags of no single language: text2spoken takes the tag of the text's language instead
UNNAMED_LANGUAGES = ("und", "mul", "mis", "zxx")


# the phonemizers that read bifonia's acute and circumflex as the open and closed vowel, measured on each marked form
READS_PT_MARKS = ("espeak",)


def without_phoonnx(config: Dict[str, Any], *, lang: Optional[str] = None,
                    overrides: Optional[Dict[str, str]] = None, voice_lang: Optional[str] = None) -> str:
    """The card text above the example of :func:`standalone_example`, which takes the same arguments.

    It names the packages of the example, gives the lines that prepare the text, and says what the
    example leaves out of phoonnx's path. The text is normalised with text2spoken, in *voice_lang*:
    the language of the voice index entry, which can differ from the language the phonemizer reads
    (a Tetum voice on a Portuguese phonemizer). Without it, the language of the text in the config
    stands for it. A language with no text2spoken file gets a request for one. A Portuguese voice whose input reads
    bifonia's marks gets them after the normalisation, unless its phonemizer owns the ``diacritize``
    stage. A voice that phoonnx diacritizes gets the vowel marks in the example itself.
    """
    stack = _text_stack(config, lang, overrides, voice_lang)
    if stack.diacritized and stack.diacritizer is None and not stack.own_tokenizer:
        raise UnsupportedExample(f"phoonnx diacritizes the {stack.phonemizer_lang} text before the phonemizer")
    text = ["### Without phoonnx", "",
            "This code runs the voice without phoonnx. Its first line names the packages it needs.", "",
            "#### Prepare the text", ""]
    if "normalize" in stack.owned:
        text += [f"The {stack.voice['phoneme_type']} phonemizer of this voice normalises the text itself, as in "
                 "phoonnx, so the code needs no step that prepares the text.", ""]
    else:
        text += _preparation(stack, with_phoonnx=False)
    text += ["This code reads the whole text as one piece, in one run of the model. phoonnx splits the text into "
             "sentences or chunks and runs the model once for each piece. Its sentence splitter also cuts the "
             "text after some abbreviations, such as \"ul.\" in Polish, when normalisation keeps them. So give "
             "this code one sentence at a time. For a sentence that phoonnx reads as one piece and does not "
             "rewrite, this code builds the same model input as phoonnx.", "",
             "This code takes plain text. phoonnx reads an inline `[[...]]` block as phonemes, but this code gives "
             "the brackets and their contents to the phonemizer as text.", "", ""]
    return "\n".join(text)


def with_phoonnx(config: Dict[str, Any], *, lang: Optional[str] = None,
                 overrides: Optional[Dict[str, str]] = None, voice_lang: Optional[str] = None) -> str:
    """The card text beside the phoonnx usage of a voice that has no standalone example.

    It takes the arguments of :func:`without_phoonnx` and recommends the same text stack, before the text
    goes to phoonnx: text2spoken, the request for a language file, and bifonia. phoonnx runs its own
    vowel-mark step, so the text names the text2tashkeel model of that step for an Arabic voice, and a
    Portuguese voice that phoonnx diacritizes gets no bifonia step.
    """
    stack = _text_stack(config, lang, overrides, voice_lang)
    text = ["### Prepare the text", ""]
    if "normalize" in stack.owned:
        text += [f"The {stack.voice['phoneme_type']} phonemizer of this voice normalises the text itself, so the "
                 "text needs no step before phoonnx.", ""]
    else:
        text += _preparation(stack, with_phoonnx=True)
    return "\n".join(text).rstrip("\n")


class _TextStack(NamedTuple):
    """What decides the text stack of a voice: the voice, the tags, the stages its backend owns, and phoonnx's
    vowel-mark step (*diacritized*, with its text2tashkeel model for an Arabic voice)."""
    voice: Dict[str, Any]
    tag: Optional[str]
    phonemizer_lang: Optional[str]
    owned: frozenset
    diacritized: bool
    diacritizer: Optional[str]
    own_tokenizer: bool


def _text_stack(config: Dict[str, Any], lang: Optional[str], overrides: Optional[Dict[str, str]],
                voice_lang: Optional[str]) -> _TextStack:
    """The :class:`_TextStack` of a voice, from the arguments of :func:`without_phoonnx`.

    An engine of :data:`INDEX_TEMPLATES` reads the text with its own tokenizer, and its config is the index
    entry. Of those engines, phoonnx's loader turns the vowel-mark step on only for Chatterbox, in Arabic and
    Hebrew.
    """
    engine = config.get("engine") or "piper"
    if engine in INDEX_TEMPLATES:
        tag = voice_lang or config.get("lang")
        diacritized = engine == "chatterbox" and (frontend.is_arabic(tag) or (tag or "").lower().startswith("he"))
        diacritizer = frontend.diacritizer_model(config, False) if diacritized and frontend.is_arabic(tag) else None
        return _TextStack(config, tag, tag, frozenset(), diacritized, diacritizer, True)
    voice = {**config, **(overrides or {})}
    phoneme_type = frontend.phoneme_type_of(voice)
    phonemizer_lang = frontend.lang(config, lang) or ("und" if phoneme_type in RAW_TEXT else None)
    owned = frontend.owned_stages(phoneme_type)
    piper = frontend.is_piper(config)
    diacritized = frontend.phoonnx_diacritizes(config, phonemizer_lang, piper) and "diacritize" not in owned
    diacritizer = frontend.diacritizer_model(config, piper) if diacritized and frontend.is_arabic(phonemizer_lang) else None
    tag = voice_lang or lang or frontend.text_lang(config) or phonemizer_lang
    return _TextStack(voice, tag, phonemizer_lang, owned, diacritized, diacritizer, False)


def _preparation(stack: _TextStack, *, with_phoonnx: bool) -> List[str]:
    """The text and the lines that prepare the text: text2spoken, then bifonia when it applies.

    *with_phoonnx* words the text for the phoonnx usage of the card, and otherwise for the standalone example,
    whose own vowel-mark step uses the text2tashkeel model of *stack*.
    """
    from importlib.metadata import metadata

    from text2spoken import Form, supports
    from text2spoken.core.language import language_file

    voice, owned = stack.voice, stack.owned
    support = supports(stack.tag or "und")
    extra = support.code if support.code in (metadata("text2spoken").get_all("Provides-Extra") or ()) else None
    package = f'"text2spoken[{extra}]"' if extra else "text2spoken"
    imports = ["from text2spoken import normalize"]
    steps = [f'text = normalize(text, "{support.tag}")  # numbers, dates, money and abbreviations as words']
    prose = [f"[text2spoken]({TEXT2SPOKEN}) writes numbers, dates, times, money, units and abbreviations as the "
             "words that a speaker says."]
    if support.code in UNNAMED_LANGUAGES:
        steps = ['text = normalize(text, "en")  # the tag of the language of the text']
        prose.append("This voice does not name one language, so give text2spoken the tag of the language of "
                     "the text.")
    elif language_file(support.code) is None:
        reads = ("so it reads only numbers in this language" if Form.CARDINAL in support.forms
                 else "so it leaves text in this language as it is written")
        prose.append(f"text2spoken has no language file for `{support.tag}`, {reads}. To add the language, follow "
                     f"[Adding a language]({ADDING_A_LANGUAGE}) and open a pull request.")
    portuguese = support.tag.split("-")[0] == "pt"
    if portuguese and not stack.diacritized and _bifonia(voice, support.tag, owned):
        package += " bifonia"
        imports.insert(0, "from bifonia import add_extra_diacritics")
        steps.append(f'text = add_extra_diacritics(text, lang="{support.tag}")  # open and closed vowels of homographs')
        prose.append(f"[bifonia]({BIFONIA}) then puts an accent on a word whose sound depends on its sense, such as "
                     "\"sede\" (\"sêde\", thirst, or \"séde\", seat). This voice reads the accent as an open or a "
                     "closed vowel.")
        if not with_phoonnx:
            prose.append("phoonnx does not run bifonia for this voice, so with this step some words sound "
                         "different from phoonnx.")
    elif portuguese and "diacritize" in owned:
        prose.append(f"The {voice['phoneme_type']} phonemizer of this voice puts the accents on homographs itself, "
                     "so the code has no bifonia step.")
    elif portuguese and stack.diacritized:
        prose.append("phoonnx runs its own vowel-mark step on the text of this voice, so the code has no bifonia "
                     "step.")
    if stack.diacritizer and (with_phoonnx or not stack.own_tokenizer):
        prose.append(f"phoonnx then adds the Arabic vowel marks with [text2tashkeel]({TEXT2TASHKEEL}) and its "
                     f"`{stack.diacritizer}` model." if with_phoonnx else
                     f"The code then adds the Arabic vowel marks to each sentence with "
                     f"[text2tashkeel]({TEXT2TASHKEEL}) and its `{stack.diacritizer}` model, as phoonnx does.")
    elif frontend.is_arabic(stack.tag) and "diacritize" in owned:
        prose.append(f"The {voice['phoneme_type']} phonemizer of this voice adds the Arabic vowel marks itself.")
    where = ("Run these lines on the text before it goes to `voice.synthesize_wav`:" if with_phoonnx else
             "Put these lines into the code below, after the line that sets `text` to the sample sentence:")
    return [where, "", "```python", f"# uv pip install --prerelease=allow {package}", *imports, "", *steps, "```", "",
            " ".join(prose), ""]


def _bifonia(voice: Dict[str, Any], tag: str, owned: frozenset) -> bool:
    """True when the Portuguese voice reads bifonia's marks and runs no homograph stage of its own.

    A voice that reads its text reads them when its phonemizer turns each accented letter that bifonia writes
    for *tag* into symbols of the voice's map; a ``unicode`` voice reads a letter as its base and a combining
    mark. A phonemizer reads them when it is in :data:`READS_PT_MARKS`. The voice of an engine with its own
    text tokenizer has no vocabulary in the config, so it gets no marks.
    """
    if "diacritize" in owned or voice.get("engine") in INDEX_TEMPLATES:
        return False
    phoneme_type = frontend.phoneme_type_of(voice)
    if phoneme_type not in RAW_TEXT:
        return phoneme_type in READS_PT_MARKS
    from bifonia import context_free_marks

    letters = set(BIFONIA_LETTERS) | {c for word, marked in context_free_marks(tag).items()
                                      for c in marked if c not in word}
    symbols = get_phonemizer(phoneme_type, "unicode").phonemize_to_list(" ".join(sorted(letters)), tag)
    ids = voice.get("phoneme_id_map") or {}
    return all(symbol in ids or symbol.lower() in ids for symbol in symbols if symbol != " ")
