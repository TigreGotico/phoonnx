"""Markup as people write it, made into a tree, or into its words alone."""
from __future__ import annotations

import html
import html.entities
import re
import xml.etree.ElementTree as ET
from xml.parsers import expat

# Elements nested deeper than this are not a document, they are an attack on the recursion limit.
_MAX_DEPTH = 100
_SSML_NAMESPACE = "http://www.w3.org/2001/10/synthesis"
# Characters XML 1.0 cannot carry (control characters, lone surrogates, U+FFFE/U+FFFF).
_ILLEGAL_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_XML_ENTITIES = frozenset({"amp", "lt", "gt", "quot", "apos"})
# A start or end tag as a person writes it: a name, then attributes whose quoted values may hold '>'.
_MARKUP = re.compile(r"""</?[A-Za-z_][^<>"']*(?:(?:"[^"]*"|'[^']*')[^<>"']*)*>""")


def _without_tags(text: str) -> str:
    """`text` with every tag -- a '<' straight onto a name, '/', '!' or '?', then up to the next
    '>' -- a space. A '<' before a space or a digit ("1 < 2") is a word, and a CDATA section
    keeps its content.

    A walk, not the pattern <[^>]*>: from every '<' the pattern ran to the end
    looking for a '>' that was not there, which on text with many '<' and no
    '>' is quadratic.
    """
    out: list[str] = []
    start = 0
    search = 0
    while True:
        opening = text.find("<", search)
        if opening < 0:
            break
        if text.startswith("<![CDATA[", opening):
            end = text.find("]]>", opening + 9)
            if end >= 0:
                out.append(text[start:opening])
                out.append(html.escape(text[opening + 9:end], quote=False))  # unescaped again by the caller
                start = search = end + 3
                continue
        if not (text[opening + 1: opening + 2].isalpha() or text[opening + 1: opening + 2] in ("/", "!", "?")):
            search = opening + 1
            continue
        closing = text.find(">", opening + 1)
        if closing < 0:
            break
        out.append(text[start:opening])
        out.append(" ")
        start = search = closing + 1
    out.append(text[start:])
    return "".join(out)


def strip_ssml(text: str | None) -> str:
    """The words of an SSML string, for a screen, a log or a speaker that cannot read markup."""
    if not text:
        return ""
    words = " ".join(html.unescape(_without_tags(text)).split())
    # A tag removed before a full stop or comma leaves a space no one wrote.
    return re.sub(r"\s+([.,;)])", r"\1", words)


class _TooDeep(ValueError):
    """Elements nested past :data:`_MAX_DEPTH`."""


def _entity(match: re.Match) -> str:
    """What to write for the entity in `match` so that an XML parser accepts it (or "&amp;" if it was no entity)."""
    body = match.group(1)
    if body is None:  # a bare '&': "AT&T"
        return "&amp;"
    if body[0] == "#":
        number = int(body[2:], 16) if body[1] in "xX" else int(body[1:])
        legal = number in (9, 10, 13) or 0x20 <= number <= 0xD7FF or 0xE000 <= number <= 0xFFFD \
            or 0x10000 <= number <= 0x10FFFF
        return f"&#{number};" if legal else ""
    if body in _XML_ENTITIES:
        return f"&{body};"
    named = html.entities.html5.get(f"{body};")  # &nbsp; &eacute; ...: HTML's, not XML's
    if named is not None:
        return html.escape(named, quote=False)
    return f"&amp;{body};"


_ENTITY_OR_AMP = re.compile(r"&(?:(#[0-9]+|#[xX][0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]*);)?")


def repair(source: str) -> str:
    """`source` with what a person (or a language model) writes and XML refuses made legal.

    A bare ``&`` ("AT&T") and a bare ``<`` ("1 < 2"), HTML's named entities (``&nbsp;``), control
    characters, an XML declaration, comments and a ``<!DOCTYPE>`` (whose entities could be made to
    expand into a megabyte). Linear: every search for a closer that was once missing is not repeated.
    """
    source = _ILLEGAL_XML.sub("", source)
    missing: dict[str, int] = {}  # closer -> position after which there is none

    def find(closer: str, start: int) -> int:
        if closer in missing and start >= missing[closer]:
            return -1
        found = source.find(closer, start)
        if found < 0:
            missing[closer] = start
        return found

    def text(chunk: str) -> str:
        return _ENTITY_OR_AMP.sub(_entity, chunk).replace("]]>", "]]&gt;")

    out: list[str] = []
    pos = 0
    while True:
        k = source.find("<", pos)
        if k < 0:
            out.append(text(source[pos:]))
            break
        out.append(text(source[pos:k]))
        pos = k + 1
        if source.startswith("<![CDATA[", k):
            end = find("]]>", k + 9)
            if end >= 0:
                out.append(source[k: end + 3])
                pos = end + 3
                continue
        elif source.startswith("<!--", k):
            end = find("-->", k + 4)
            if end >= 0:
                pos = end + 3
                continue
        elif source.startswith("<?", k):
            end = find("?>", k + 2)
            if end >= 0:
                pos = end + 2
                continue
        elif source.startswith("<!", k):
            end = find(">", k + 2)
            if end >= 0 and source.find("[", k, end) >= 0:  # an internal subset ends in "]>"
                end = find("]>", k + 2)
                end = end + 1 if end >= 0 else -1
            if end >= 0:
                pos = end + 1
                continue
        else:
            tag = _MARKUP.match(source, k)
            if tag:
                out.append("<" + text(tag.group()[1:]).replace("<", "&lt;"))
                pos = tag.end()
                continue
        out.append("&lt;")  # a '<' that opens nothing
    return "".join(out)


def _tag_name(name: str, ssml_prefixes: set[str]) -> str:
    """The lower-case name of an element: ``ssml:break`` (the prefix declared as SSML's) is ``break``."""
    name = name.lower()
    prefix, colon, local = name.partition(":")
    return local if colon and prefix in ssml_prefixes else name


def build(source: str) -> ET.Element:
    """The tree of `source`, read without namespaces: ``amazon:effect`` is a name whether or not
    anything declared ``amazon``, and ``amazon:max-duration`` an attribute like any other."""
    builder = ET.TreeBuilder()
    parser = expat.ParserCreate()
    parser.buffer_text = True
    # "ssml:" is the prefix everyone uses for the SSML namespace, declared or not.
    prefixes: set[str] = {"ssml"}
    names: list[str] = []

    def start(name: str, attrs: dict) -> None:
        if len(names) >= _MAX_DEPTH:
            raise _TooDeep(name)
        for key, value in attrs.items():
            if key.startswith("xmlns:") and value == _SSML_NAMESPACE:
                prefixes.add(key[6:])
        names.append(_tag_name(name, prefixes))
        builder.start(names[-1], attrs)

    def end(_name: str) -> None:
        builder.end(names.pop())

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = builder.data
    parser.Parse(source, True)
    return builder.close()
