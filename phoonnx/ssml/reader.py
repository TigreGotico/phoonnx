"""The walk of the tree into pieces."""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import replace
from xml.parsers import expat

from scriptconv.frontend import TextFrontend

from phoonnx.ssml import values
from phoonnx.ssml.lenient import build, repair, strip_ssml
from phoonnx.ssml.pieces import Breaths, Mark, Piece, Sound
from phoonnx.xsampa import xsampa_to_ipa

LOG = logging.getLogger("phoonnx.ssml")

# What a paragraph or sentence edge adds.
_PARAGRAPH_MS = 750
_SENTENCE_MS = 150
# A thousand breaks of ten seconds is asking for a hang too: the silence and the sounds of one document
# (pauses, breaths, bleeps) share this budget; what does not fit is dropped, marks are kept.
_MAX_NONSPEECH_MS = 120_000
_SOUND = re.compile(r"\s*sound:([a-z][a-z0-9_]*)\s*", re.IGNORECASE)
_BLANK_LINE = re.compile(r"\n[^\S\n]*\n\s*")


def _language(element: ET.Element) -> str | None:
    """The language an element says its content is in: ``xml:lang`` anywhere, ``lang`` on <lang>."""
    value = element.get("xml:lang")
    if not value and element.tag == "lang":
        value = element.get("lang")
    return value.strip() or None if value else None


def _voice_language(element: ET.Element) -> str | None:
    """The first language of ``languages`` on <voice>, without its ``:accent``."""
    if element.tag != "voice":
        return None
    first = (element.get("languages") or "").split()
    return first[0].split(":")[0] or None if first else None


class _Reader:
    """Walks the tree once, gathering text into pieces."""

    def __init__(self, lang: str | None, frontend: TextFrontend | None = None,
                 symbols: bool = True, length_of: Callable[[str], int | None] | None = None) -> None:
        self.frontend = frontend
        self.length_of = length_of or (lambda _name: None)
        self.symbols = symbols
        self.pieces: list[Piece] = []
        self.text: list[str] = []
        self.style = Piece("", lang)
        self.pause = 0
        # A <break> written before the first words: kept, unlike the edge of
        # an opening <p> or <s>, which has nothing before it to pause from.
        self.lead_break = 0
        # <mark> events wait here, with the pending pause that came before each, for the next piece.
        self.marks: list[Mark] = []
        self.broke = False
        self.edge = ""

    def _carried(self) -> dict:
        """The pause and marks pending, as the fields of the piece that takes them."""
        fields = {"pause_ms": self.pause,
                  "marks": tuple(Mark(mark.name, min(mark.at_ms, self.pause)) for mark in self.marks),
                  "broke": self.broke, "edge": self.edge}
        self.pause, self.marks, self.broke, self.edge = 0, [], False, ""
        return fields

    def sound(self, kind: str, ms: int, volume: float = 1.0) -> None:
        """A piece that is only a sound: a breath, or a bleep over an expletive."""
        self.flush()
        self.pieces.append(Piece("", self.style.lang, sound=Sound(kind, ms, volume), **self._carried()))

    def flush(self) -> None:
        written = " ".join(self.text)
        self._blank_line(written[:len(written) - len(written.lstrip())])
        self._flush(written)
        self._blank_line(written[len(written.rstrip()):] if written.strip() else "")

    def _blank_line(self, space: str) -> None:
        """A blank line beside a tag ends a paragraph as one between two words does."""
        if self.pieces and _BLANK_LINE.search(space):
            self.edge = "p"

    def _flush(self, written: str) -> None:
        paragraphs = _BLANK_LINE.split(written)
        text = "\n\n".join(" ".join(paragraph.split()) for paragraph in paragraphs if paragraph.strip())
        # A tag between a word and its full stop leaves a space nobody wrote.
        text = re.sub(r"\s+([.,;:!?])", r"\1", text)
        self.text = []
        if not text or self.style.volume <= 0:
            return
        if not any(ch.isalnum() for ch in text):
            # A lone "." left behind by a language switch: nothing to say, and
            # a synthesiser asked to say it anyway answers with a click.
            return
        self.pieces.append(replace(self.style, text=text, **self._carried()))

    def silence(self, ms: int, *, boundary: bool = False) -> None:
        """Pause before whatever comes next. A <break> adds to what is pending;
        a paragraph or sentence edge only makes sure there is at least `ms`,
        so the end of one paragraph and the start of the next pause once."""
        self.flush()
        ms = max(0, ms)
        self.pause = min(values.MAX_BREAK_MS, max(self.pause, ms) if boundary else self.pause + ms)
        self.broke = self.broke or not boundary
        if not self.pieces and not boundary:
            self.lead_break = min(values.MAX_BREAK_MS, self.lead_break + ms)

    def styled(self, element, style: Piece) -> None:
        """Read `element`'s children in `style`, then carry on as before."""
        self.flush()
        before, self.style = self.style, style
        self.read(element)
        self.flush()
        self.style = before

    def read(self, element) -> None:
        """The words of `element` and its children: what speak, w, token, lookup, seq, par, alexa:name
        and anything unknown give."""
        if element.text:
            self.text.append(element.text)
        for child in element:
            self.visit(child)
            if child.tail:
                self.text.append(child.tail)

    def fit(self, start: int, duration_ms: int | None, longest_ms: int | None) -> None:
        """Ask the text pieces from `start` on to take `duration_ms` between them (and at most
        `longest_ms`), the time of the pauses and sounds among them taken out, shared by length."""
        inside = self.pieces[start:]
        spoken = [i for i, piece in enumerate(inside, start) if piece.text]
        if not spoken:
            return
        away = sum(piece.pause_ms for piece in inside[1:]) + sum(
            piece.sound.ms for piece in inside if piece.sound)
        for limit, key in ((duration_ms, "duration_ms"), (longest_ms, "max_duration_ms")):
            if not limit:  # none, or 0: nothing was asked
                continue
            open_ = [i for i in spoken if getattr(self.pieces[i], key) is None]  # the inner one wins
            is_open = set(open_)  # a list here made `not in` quadratic in the number of pieces
            taken = sum(getattr(self.pieces[i], key) or 0 for i in spoken if i not in is_open)
            budget = limit - away - taken
            weight = sum(len(self.pieces[i].text) for i in open_)
            if not open_ or not weight:
                continue
            for i in open_:  # pauses longer than the time asked leave the least: the speech is squeezed
                share = int(max(budget, 0) * len(self.pieces[i].text) / weight)
                self.pieces[i] = replace(self.pieces[i], **{key: max(1, share)})

    def visit(self, element) -> None:
        changes = {}
        lang = _language(element)
        if lang and lang != self.style.lang:
            changes["lang"] = lang
        voice_lang = _voice_language(element)
        if voice_lang and voice_lang != self.style.voice_lang:
            changes["voice_lang"] = voice_lang
        if not changes:
            self.visit_tag(element)
            return
        self.flush()
        before, self.style = self.style, replace(self.style, **changes)
        try:
            self.visit_tag(element)
            self.flush()
        finally:
            self.style = before

    def visit_tag(self, element) -> None:
        _TAGS.get(element.tag, _Reader.read)(self, element)

    def _silent(self, element) -> None:
        """Say nothing: the element is about the document, not for the listener."""

    def _break(self, element) -> None:
        ms = values.duration_ms(element.get("time"))
        if ms is None:
            ms = values.STRENGTH_MS.get((element.get("strength") or "medium").strip().lower(), 500)
        self.silence(ms)

    def _edge(self, element) -> None:
        edge = _PARAGRAPH_MS if element.tag == "p" else _SENTENCE_MS
        for inside in (True, False):
            self.silence(edge, boundary=True)
            self.edge = "p" if "p" in (element.tag, self.edge) else "s"
            if inside:
                self.read(element)

    def _prosody(self, element) -> None:
        style = replace(
            self.style,
            rate=values.clamp(values.rate(element.get("rate"), self.style.rate), 0.5, 2.0),
            volume=values.clamp(values.volume(element.get("volume"), self.style.volume), 0.0, 2.0),
            pitch=values.pitch(element.get("pitch"), self.style.pitch),
            own_pitch=self.style.own_pitch or element.get("pitch") is not None,
            pitch_range=values.pitch_range(element.get("range"), self.style.pitch_range),
        )
        duration = values.duration_ms(element.get("duration"), values.MAX_DURATION_MS)
        longest = values.duration_ms(element.get("amazon:max-duration"), values.MAX_DURATION_MS)
        self.flush()
        start = len(self.pieces)
        self.styled(element, style)
        if duration is not None or longest is not None:
            self.fit(start, duration, longest)

    def _emphasis(self, element) -> None:
        rate, volume = values.EMPHASIS.get((element.get("level") or "moderate").strip().lower(),
                                            values.EMPHASIS["moderate"])
        self.styled(element, replace(
            self.style, rate=values.clamp(self.style.rate * rate, 0.5, 2.0),
            volume=values.clamp(self.style.volume * volume, 0.0, 2.0),
        ))

    def _lang(self, element) -> None:
        self.styled(element, self.style)  # the language, if it said one, is read by visit()

    def _say_as(self, element) -> None:
        kind = (element.get("interpret-as") or "").lower()
        written = "".join(element.itertext())
        if kind == "expletive":
            self.sound("beep", 350)
        elif self.frontend is None:
            LOG.warning("ssml: say-as %r needs a text frontend; reading %.60r as written", kind, written)
            self.text.append(written)
        else:
            self.text.append(self.frontend.say_as(written, kind, element.get("format"),
                                                  element.get("detail"), self.style.lang))

    def _sub(self, element) -> None:
        alias = element.get("alias")
        self.text.append(alias if alias is not None else "".join(element.itertext()))

    def _phoneme(self, element) -> None:
        # phoonnx reads [[ ... ]] as phonemes in the voice's own (espeak, IPA) alphabet;
        # an alphabet it cannot convert is read as the written word.
        ph = re.sub(r"[\[\]]", "", element.get("ph") or "").strip()
        alphabet = (element.get("alphabet") or "ipa").lower()
        written = "".join(element.itertext())
        if ph and not self.symbols:
            LOG.warning("ssml: <phoneme ph=%r> needs a voice that takes symbol input; "
                        "reading %.60r as written", ph, written)
            self.text.append(written)
        elif ph and alphabet == "ipa":
            self.text.append(f"[[ {ph} ]]")
        elif ph and alphabet in ("x-sampa", "xsampa", "sampa"):
            self.text.append(f"[[ {xsampa_to_ipa(ph)} ]]")
        else:
            self.text.append(written)

    def _mark(self, element) -> None:
        # A <mark> splits the piece so the event lands where the author put it.
        self.flush()
        name = element.get("name")
        if name:
            self.marks.append(Mark(name, self.pause))
        self.read(element)

    def _effect(self, element) -> None:
        effects = self.style.effects
        name = (element.get("name") or "").lower()
        if name in ("whispered", "whisper") and "whisper" not in effects:
            effects += ("whisper",)
        if name == "drc" and "drc" not in effects:
            effects += ("drc",)
        if name in ("shouted", "shout") and "shout" not in effects:
            effects += ("shout",)
        phonation = element.get("phonation") or (element.get("value") if name == "phonation" else "")
        if (phonation or "").lower() == "soft" and "soft" not in effects:
            effects += ("soft",)
        tract = element.get("vocal-tract-length") or (
            element.get("value") if name == "vocal-tract-length" else None)
        shift = values.tract_semitones(tract)
        self.styled(element, replace(
            self.style, effects=effects,
            pitch=values.clamp(self.style.pitch + shift, -values.MAX_SEMITONES, values.MAX_SEMITONES),
            tract=values.clamp(self.style.tract + shift, -values.MAX_SEMITONES, values.MAX_SEMITONES)))

    def _auto_breaths(self, element) -> None:
        volume = values.volume(element.get("volume"), 1.0)
        ms = values.BREATH_MS.get((element.get("duration") or "medium").lower(), 350)
        every = values.BREATH_EVERY.get((element.get("frequency") or "medium").lower(), 3)
        off = (element.get("frequency") or "").lower() == "off"
        self.styled(element, replace(self.style, breaths=None if off else Breaths(volume, ms, every)))

    def _emotion(self, element) -> None:
        """The words in the manner of :mod:`phoonnx.expression` that fits the emotion."""
        from phoonnx.expression import MANNERS

        name = values.EMOTIONS.get((element.get("name") or "").strip().lower())
        if name is None:
            self.read(element)
            return
        manner = MANNERS[name]
        much = values.INTENSITIES.get((element.get("intensity") or "medium").strip().lower(), 1.0)
        style = self.style
        self.styled(element, replace(
            style, rate=values.clamp(style.rate * manner.rate ** much, 0.5, 2.0),
            volume=values.clamp(style.volume * manner.volume ** much, 0.0, 2.0),
            pitch=values.clamp(style.pitch + manner.pitch * much, -values.MAX_SEMITONES, values.MAX_SEMITONES),
            effects=style.effects + tuple(effect for effect in manner.effects if effect not in style.effects)))

    def _audio(self, element) -> None:
        # A file on the network is not fetched. The text inside stands for any sound that cannot play.
        sound = _SOUND.fullmatch(element.get("src") or "")
        ms = self.length_of(sound[1].lower()) if sound else None
        if ms:
            self.sound(sound[1].lower(), ms, values.volume(element.get("soundLevel"), 1.0) * self.style.volume)
        else:
            self.read(element)

    def _domain(self, element) -> None:
        name = (element.get("name") or "").strip().lower()
        if name in values.READINGS:
            self.styled(element, replace(self.style, reading=values.READINGS[name]))
        else:
            self.read(element)

    def _breath(self, element) -> None:
        ms = values.BREATH_MS.get((element.get("duration") or "medium").lower(), 350)
        self.sound("breath", ms, values.volume(element.get("volume"), 1.0))


_TAGS: dict[str, Callable[[_Reader, ET.Element], None]] = {
    "speak": _Reader.read,
    "break": _Reader._break,
    "prosody": _Reader._prosody,
    "emphasis": _Reader._emphasis,
    "say-as": _Reader._say_as,
    "phoneme": _Reader._phoneme,
    "lang": _Reader._lang,
    "voice": _Reader._lang,
    "p": _Reader._edge,
    "s": _Reader._edge,
    "sub": _Reader._sub,
    "w": _Reader.read,
    "token": _Reader.read,
    "lookup": _Reader.read,
    "mark": _Reader._mark,
    "audio": _Reader._audio,
    "seq": _Reader.read,
    "par": _Reader.read,
    "media": _Reader._edge,
    "desc": _Reader._silent,
    "metadata": _Reader._silent,
    "meta": _Reader._silent,
    "lexicon": _Reader._silent,
    "amazon:effect": _Reader._effect,
    "amazon:auto-breaths": _Reader._auto_breaths,
    "amazon:breath": _Reader._breath,
    "amazon:domain": _Reader._domain,
    "amazon:emotion": _Reader._emotion,
    "alexa:name": _Reader.read,
}

#: The tags :func:`parse_ssml` reads. Everything else in a document is read as its text.
SUPPORTED_TAGS = tuple(_TAGS)

# Tags that are HTML's or generic too: an answer about HTML ("a paragraph goes between <p> and
# </p>") is words, so these count as markup only inside a <speak>.
_NOT_ONLY_SSML = frozenset({"p", "s", "sub", "mark", "audio", "token", "lookup", "seq", "par", "media",
                            "desc", "metadata", "meta", "lexicon"})
# A complete tag: '<' straight onto the name (so "1 < w and w > 0" is not one), then
# optional attributes and the closing '>'.
_TAG = re.compile(
    r"</?(?:ssml:)?(?:"
    + "|".join(name for name in SUPPORTED_TAGS if ":" not in name and name not in _NOT_ONLY_SSML)
    + r"|(?:amazon|alexa):[a-z-]+)(?:\s[^<>]*)?/?>", re.IGNORECASE)


def looks_like_ssml(text: str | None) -> bool:
    """Whether `text` carries SSML markup rather than just a '<' in a sentence."""
    return bool(text) and bool(_TAG.search(text))


def within_budget(pieces: list[Piece]) -> list[Piece]:
    """`pieces` with the silence and sounds that do not fit :data:`_MAX_NONSPEECH_MS` cut (marks stay).

    A piece with nothing to say or to report goes, and the piece after it takes its pause."""
    left = _MAX_NONSPEECH_MS
    kept: list[Piece] = []
    empty: Piece | None = None
    for piece in pieces:
        if empty is not None:
            piece = replace(piece, pause_ms=piece.pause_ms + empty.pause_ms, broke=piece.broke or empty.broke,
                            edge=piece.edge or empty.edge,
                            marks=tuple(Mark(mark.name, mark.at_ms + empty.pause_ms) for mark in piece.marks))
            empty = None
        if not (piece.text or piece.sound is not None or piece.marks):
            empty = piece
            continue
        pause = min(piece.pause_ms, left)
        left -= pause
        sound = piece.sound
        if sound is not None:
            if sound.ms > left:
                sound = None
            else:
                left -= sound.ms
        if pause != piece.pause_ms or sound is not piece.sound:
            piece = replace(piece, pause_ms=pause, sound=sound,
                            marks=tuple(Mark(mark.name, min(mark.at_ms, pause)) for mark in piece.marks))
        if piece.text or piece.sound is not None or piece.marks:
            kept.append(piece)
    return kept


def _plain(ssml: str, lang: str | None) -> list[Piece]:
    text = strip_ssml(ssml)
    return [Piece(text, lang)] if text else []


def parse_ssml(ssml: str, lang: str | None = None,
               frontend: TextFrontend | None = None, symbols: bool = True,
               length_of: Callable[[str], int | None] | None = None) -> list[Piece]:
    """Read `ssml` into pieces to synthesise one after another.

    `frontend` reads each ``<say-as>`` with :meth:`scriptconv.frontend.TextFrontend.say_as`, in
    the language in force at the element. Without a frontend, a ``<say-as>`` reads as written.
    `length_of` gives the length in milliseconds of a sound of the voice, for ``<audio src="sound:laugh">``;
    the text inside is read for a sound that it answers ``None`` for.
    A voice with no symbol input sets `symbols` to False, and a ``<phoneme>`` then reads its written word.

    Silence after the last piece is dropped, and so is the pause an opening
    <p> or <s> implies. A <break> before the first words is kept: a story
    read a sentence at a time puts the pause between two paragraphs at the
    start of the second one's sentence.
    """
    source = (ssml or "").strip()
    if not source:
        return []
    try:
        # Always inside a <speak> of its own: a nested <speak> is only its words, and a document
        # with two roots or text after the root still reads.
        root = build(f"<speak>{repair(source)}</speak>")
    except (expat.ExpatError, ET.ParseError, ValueError) as error:
        LOG.info("ssml: not well-formed (%s); reading the text without it", error)
        return _plain(ssml, lang)
    reader = _Reader(lang, frontend, symbols, length_of)
    try:
        reader.visit(root)
        reader.flush()
        if reader.marks:  # marks after the last words: an event with nothing to say
            reader.pieces.append(Piece("", lang, **reader._carried()))
    except Exception as error:  # noqa: BLE001 - a value nothing above foresaw
        LOG.info("ssml: could not be read (%s); reading the text without it",
                 type(error).__name__)
        return _plain(ssml, lang)
    if reader.pieces:
        first = reader.pieces[0]
        lead = reader.lead_break
        reader.pieces[0] = replace(first, pause_ms=lead,
                                   marks=tuple(Mark(mark.name, min(mark.at_ms, lead)) for mark in first.marks))
    return within_budget(reader.pieces)
