"""The line breaks of a text: a line that ends with no mark still ends in a pause."""
import re

_LINE_END = re.compile(r"(\w[\u0300-\u036f]*)([)\"'”’»]*)([^\S\n]*)\n(\s*)(?=(\S))")
_WRAPPED_LINE = 50
"""A line of this many characters or more can be a line that an editor or an e-mail wrapped."""


def pause_at_line_breaks(text: str) -> str:
    """End each line that has no mark at its end, so that a list or a title is not read in one breath.

    ``Milk\\nEggs`` becomes ``Milk.\\nEggs``. A line takes a full stop, or a comma when it ends in a digit, because
    ``1.`` is an ordinal in German, or when the next line starts in lower case, as in ``milk\\neggs``. A line of
    ``_WRAPPED_LINE`` characters or more before a single line break can be wrapped prose, and it stays as it is, as
    does a line whose last letter belongs to a script with no case, such as Chinese, whose marks are not these."""
    def ended(match: "re.Match[str]") -> str:
        last, closing, spaces, blank, following = match.groups()
        line = match.end(2) - (text.rfind("\n", 0, match.start()) + 1)
        paragraph = "\n" in blank
        if not (last.isdigit() or last[0].lower() != last[0].upper()) or line >= _WRAPPED_LINE and not paragraph:
            return match[0]
        mark = "," if last.isdigit() or following.islower() and not paragraph else "."
        return f"{last}{closing}{mark}{spaces}\n{blank}"

    return _LINE_END.sub(ended, text)
