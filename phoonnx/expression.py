"""How a tale or a joke is acted: who whispers, shouts, sobs or laughs, read from the words themselves.

A story says how its characters speak: "« Approche », murmura le loup." is whispered, and "he burst out laughing" has a
laugh after it. :func:`dramatized` finds these words and gives the quotation its manner, a change of pitch, pace and
effect, or puts a :mod:`sound <phoonnx.sounds>` of the voice where the text has one. The narrator's words stay as they are.

French and English are read. Any other language, and any text without such words, comes back unchanged.
"""
from __future__ import annotations

import bisect
import itertools
import re
from dataclasses import dataclass, replace
from typing import Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from phoonnx.ssml import Piece
from phoonnx.ssml.pieces import Sound


@dataclass(frozen=True)
class Manner:
    """A way to say a quotation, against the voice's own."""

    pitch: float = 0.0
    """Semitones."""
    rate: float = 1.0
    volume: float = 1.0
    effects: Tuple[str, ...] = ()
    """Names of :mod:`phoonnx.audio_fx` effects."""
    before: str = ""
    """The sound that comes before the words, when the voice has it."""


MANNERS: Dict[str, Manner] = {
    "whispered": Manner(effects=("whisper",), rate=0.95),
    "soft": Manner(effects=("soft",), rate=0.95),
    "shouted": Manner(effects=("shout",), pitch=2.0, rate=1.03),
    "excited": Manner(pitch=1.5, rate=1.05, volume=1.1),
    "sobbing": Manner(effects=("tremble",), pitch=0.5, rate=0.9, before="sob"),
    "trembling": Manner(effects=("tremble",), pitch=0.5, rate=0.95),
    "laughing": Manner(pitch=1.0, rate=1.05, before="giggle"),
    "sighing": Manner(pitch=-0.7, rate=0.92, before="sigh"),
    "deep": Manner(pitch=-2.5, rate=0.94, volume=1.1),
    "small": Manner(pitch=2.5, rate=1.03),
}
"""The manners that :func:`dramatized` gives, and that ``<amazon:emotion>`` and ``<amazon:effect>`` name."""


class _Language(NamedTuple):
    says: "re.Pattern[str]"
    """A verb of saying: it marks the words of the narrator inside a quotation."""
    manners: Sequence[Tuple[str, "re.Pattern[str]"]]
    """The words that name a manner. The first that matches wins, so "cria à voix basse" is whispered."""
    sounds: Sequence[Tuple[str, "re.Pattern[str]"]]
    """The words of the narrator that name a sound."""
    negated: "re.Pattern[str]"
    """What comes right before words that did not happen: "sans crier"."""
    calls: Sequence[Tuple[str, "re.Pattern[str]"]]
    """A sound written with letters: "Ha ha ha !"."""
    joke: "re.Pattern[str]"
    """How a joke starts."""
    goes_on: "re.Pattern[str]"
    """How a part after a comma starts when it still says how the words are spoken: ", d'une voix douce"."""
    elsewhere: "re.Pattern[str]"
    """How a clause after a quotation starts when it is about something else: ", lorsque la porte s'ouvrit"."""


def _words(*patterns: str) -> "re.Pattern[str]":
    return re.compile(r"(?<![\w'’-])(?:" + "|".join(patterns) + r")(?!\w)", re.IGNORECASE)


# The endings of a verb in -er that a tale uses: present, imperfect and simple past. The past participle is left out:
# "a crié le ministre" is the news.
_ER = r"(?:e|es|ent|ais|ait|aient|a|ai|as|èrent)"
_ING = r"(?:s|es|ed|ing)?"

_FR_SAYS = (r"di(?:t|s|rent|sent|sait|saient)", r"fi(?:t|rent)", r"répond(?:it|irent|ait|aient)?", r"repri(?:t|rent)",
            r"demand" + _ER, r"ajout" + _ER, r"répliqu" + _ER, r"continu" + _ER, r"expliqu" + _ER, r"annon[cç]" + _ER,
            r"appel" + _ER, r"pens" + _ER, r"supplia?i?t?", r"poursuiv(?:it|irent|ait)", r"murmur" + _ER,
            r"chuchot" + _ER, r"souffl" + _ER, r"cri" + _ER, r"hurl" + _ER, r"rug(?:it|irent|issait)", r"tonn" + _ER,
            r"vocifér" + _ER, r"tonitru" + _ER, r"grond" + _ER, r"grogn" + _ER, r"gémi(?:t|rent|ssait)",
            r"sanglot" + _ER, r"pleurnich" + _ER, r"soupir" + _ER, r"ri(?:t|rent|cana|canait)", r"glouss" + _ER,
            r"s['’](?:écri|exclam)" + _ER, r"s['’]étonn" + _ER)
_FR = _Language(
    says=_words(*_FR_SAYS),
    manners=(
        ("whispered", _words(r"(?:à|a) voix basse", r"à mi-voix", r"tout bas", r"à l['’]oreille", r"dans un (?:souffle|murmure)",
                             r"en (?:chuchotant|murmurant)")),
        ("soft", _words(r"(?:d['’]une|de sa) voix (?:très |toute |si )?(?:douce|tendre|caressante)", r"en adoucissant (?:un peu )?sa voix",
                        r"(?:tout )?(?:doucement|tendrement)")),
        ("deep", _words(r"d['’]une (?:grosse|voix (?:très )?(?:grave|profonde|caverneuse|rauque|terrible|sourde))(?: voix)?",
                        r"de sa grosse voix")),
        ("small", _words(r"d['’]une (?:toute )?petite voix", r"de sa petite voix", r"d['’]une voix (?:fluette|aiguë|flûtée)")),
        ("sobbing", _words(r"en (?:pleurant|sanglotant|larmes|pleurs|sanglots)", r"tout en larmes", r"(?:entre|à travers) (?:deux sanglots|ses larmes)",
                           r"les larmes aux yeux", r"en fondant en larmes", r"sanglot" + _ER, r"pleurnich" + _ER,
                           r"éclat" + _ER + r" en sanglots", r"fond(?:it|irent) en larmes")),
        ("trembling", _words(r"d['’]une (?:petite )?voix (?:tremblante|brisée|chevrotante)", r"en tremblant", r"tout tremblant")),
        ("laughing", _words(r"en (?:riant|pouffant|gloussant|éclatant de rire|ricanant)", r"éclat" + _ER + r" de rire",
                            r"ri(?:t|rent)", r"ricana(?:it|ient)?", r"glouss" + _ER, r"pouff" + _ER, r"dans un éclat de rire")),
        ("shouted", _words(r"(?:à|a) tue-tête", r"d['’]une voix (?:forte|tonnante|de tonnerre)", r"en (?:criant|hurlant)",
                           r"de toutes ses forces", r"cri" + _ER, r"hurl" + _ER, r"rug(?:it|irent|issait)", r"tonn" + _ER,
                           r"vocifér" + _ER, r"tonitru" + _ER)),
        ("whispered", _words(r"murmur" + _ER, r"chuchot" + _ER, r"souffl" + _ER)),
        ("sighing", _words(r"en soupirant", r"dans un soupir", r"soupir" + _ER, r"gémi(?:t|rent|ssait)")),
        ("deep", _words(r"grond" + _ER, r"grogn" + _ER)),
        ("excited", _words(r"s['’](?:écri|exclam)" + _ER)),
    ),
    sounds=(
        ("sob", _words(r"éclat" + _ER + r" en sanglots", r"fond(?:it|irent|ait) en larmes",
                       r"se m(?:it|irent|et|ettent) à (?:pleurer|sangloter)", r"pleur" + _ER + r" à chaudes larmes")),
        ("laugh", _words(r"éclat" + _ER + r" de rire", r"se m(?:it|irent|et|ettent) à rire", r"ri(?:t|rent) (?:aux éclats|de bon cœur)",
                         r"part(?:it|irent) d['’]un (?:grand |bon |gros )?(?:éclat de )?rire")),
        ("giggle", _words(r"pouff" + _ER + r"(?: de rire)?", r"glouss" + _ER)),
        ("scream", _words(r"pouss" + _ER + r" un (?!petit |léger |faible )(?:\w+ )?(?:cri|hurlement)(?! (?:de (?:joie|surprise|victoire|guerre|rire)|joyeux))",
                          r"hurl" + _ER + r" de (?:peur|terreur|douleur)")),
        ("gasp", _words(r"pouss" + _ER + r" un (?:petit|léger|faible) cri(?! de (?:joie|rire))")),
        ("sigh", _words(r"pouss" + _ER + r" un (?:\w+ )?soupir")),
    ),
    negated=re.compile(r"(?:(?<!\w)(?:ne|n['’]|sans|jamais|faillit|voulut|allait)\s*(?:\w+\s+)?)$", re.IGNORECASE),
    calls=(
        ("scream", re.compile(r"(?<!\w)(?:a{4,}h*|a{2,}h{2,}|argh+)(?!\w)[\s!.…]*", re.IGNORECASE)),
        ("cry", re.compile(r"(?<!\w)ou+(?:i+)n+(?:[\s,!.…-]+ou+i+n+)*(?!\w)[\s!.…]*", re.IGNORECASE)),
        ("sob", re.compile(r"(?<!\w)sni+f+(?:[\s,!.…-]+sni+f+)*(?!\w)[\s!.…]*", re.IGNORECASE)),
        ("giggle", re.compile(r"(?<!\w)(?:hi[\s,!-]*){3,}(?!\w)[\s!.…]*", re.IGNORECASE)),
        ("laugh", re.compile(r"(?<!\w)(?:mou?a+h?)?(?:(?:ha[\s,!-]*){2,}h?|(?:ah[\s,!-]*){3,})(?!\w)[\s!.…]*", re.IGNORECASE)),
        ("sigh", re.compile(r"(?<!\w)pf{2,}(?!\w)[\s!.…]*", re.IGNORECASE)),
    ),
    joke=re.compile(r"\s*(?:(?:voici|tu connais|vous connaissez|connais-tu|connaissez-vous) (?:une |la |cette )?(?:petite )?(?:blague|histoire drôle)"
                    r"|quel est le comble |que dit une? .{2,60} à une? |qu['’]est-ce qu['’]une? .{2,60} qui .{2,60}\?"
                    r"|pourquoi les .{2,80} \?.{2,}|c['’]est l['’]histoire d['’]une? .{2,60} qui (?:rentre|entre|arrive)|toc,? toc)",
                    re.IGNORECASE | re.DOTALL),
    goes_on=re.compile(r"\s*(?:et |mais |puis )?(?:toujours |encore |tout |presque )*(?:en|d['’]une?|de sa|de son|à|dans un|les larmes|entre|bas|doucement"
                       r"|tendrement|tremblant)(?!\w)", re.IGNORECASE),
    elsewhere=re.compile(r"\s*,?\s*(?:lorsqu|quand|comme|tandis|pendant|si|mais|car|et|puis|alors|dont|qui|que|au moment)(?!\w)", re.IGNORECASE),
)

_EN_SAYS = (r"sa(?:id|ys)", r"ask" + _ING, r"answer" + _ING, r"repl(?:ied|ies)", r"add(?:ed|s)", r"went on", r"thought", r"call(?:ed|s)",
            r"whisper" + _ING, r"murmur" + _ING, r"breath(?:ed|es)", r"shout" + _ING, r"yell" + _ING, r"scream" + _ING, r"roar" + _ING,
            r"bellow" + _ING, r"cr(?:ied|ies)", r"exclaim" + _ING, r"sob(?:bed|s)", r"weep(?:s)?", r"wept", r"whimper" + _ING, r"wail" + _ING,
            r"laugh" + _ING, r"giggl(?:ed|es)", r"chuckl(?:ed|es)", r"cackl(?:ed|es)", r"sigh" + _ING, r"growl" + _ING, r"grunt" + _ING)
_EN = _Language(
    says=_words(*_EN_SAYS),
    manners=(
        ("whispered", _words(r"in a (?:low |soft )?whisper", r"under (?:his|her|their|my) breath", r"in (?:his|her|my) ear")),
        ("soft", _words(r"(?:softly|gently|tenderly)", r"in a (?:very )?(?:soft|gentle|sweet) voice")),
        ("deep", _words(r"in a (?:great )?(?:deep|gruff|rough|terrible) voice", r"in (?:his|her) (?:great )?gruff voice", r"gruffly")),
        ("small", _words(r"in a (?:tiny|small|little|squeaky|high)(?:, \w+)?(?: little)? voice", r"in (?:his|her) (?:little|tiny),? ?(?:small|wee)? voice")),
        ("sobbing", _words(r"(?:sobbing|weeping|crying(?!\s*:)|in tears)", r"through (?:his|her|their|my) tears", r"between sobs",
                           r"sob(?:bed|s)", r"wept", r"whimper(?:ed|s)", r"wail(?:ed|s)", r"burst into tears")),
        ("trembling", _words(r"in a (?:trembling|broken|shaking|shaky|frightened) (?:voice|tone)", r"trembling")),
        ("laughing", _words(r"(?:laughing|giggling|chuckling|cackling)", r"with a (?:laugh|giggle|chuckle)", r"laugh(?:ed|s)", r"giggl(?:ed|es)",
                            r"chuckl(?:ed|es)", r"cackl(?:ed|es)")),
        ("shouted", _words(r"at the top of (?:his|her|their|my) (?:voice|lungs)", r"in a loud voice", r"(?:shouting|screaming|yelling)",
                           r"shout(?:ed|s)", r"yell(?:ed|s)", r"scream(?:ed|s)", r"roar(?:ed|s)", r"bellow(?:ed|s)", r"cried out")),
        ("whispered", _words(r"whisper(?:ed|s)", r"murmur(?:ed|s)", r"breath(?:ed|es)")),
        ("sighing", _words(r"with a (?:\w+ )?sigh", r"sigh(?:ed|s|ing)")),
        ("deep", _words(r"growl(?:ed|s)", r"grunt(?:ed|s)")),
        ("excited", _words(r"exclaim(?:ed|s)", r"cr(?:ied|ies)")),
    ),
    sounds=(
        ("sob", _words(r"burst into tears", r"beg[au]n to (?:cry|weep|sob)", r"(?:started|starts) (?:to cry|crying|sobbing|weeping)",
                       r"(?:cried|wept|sobbed) bitterly", r"broke down in tears")),
        ("laugh", _words(r"(?:burst|bursts) out laughing", r"beg[au]n to laugh", r"(?:started|starts) (?:to laugh|laughing)",
                         r"roared with laughter", r"laughed (?:out loud|aloud|heartily)")),
        ("giggle", _words(r"(?:started|beg[au]n) (?:to giggle|giggling)", r"giggled")),
        ("scream", _words(r"(?:gave|let out) an? (?!little |small |faint )(?:\w+ )?(?:scream|shriek|cry)(?! of (?:joy|surprise|delight|laughter|triumph))",
                          r"screamed (?:in|with) (?:fear|terror|pain)")),
        ("gasp", _words(r"gave a (?:little |small |faint )(?:scream|shriek|cry)(?! of (?:joy|delight|laughter))", r"(?:gave|let out) a gasp", r"gasped")),
        ("sigh", _words(r"(?:gave|heaved|let out) an? (?:\w+ )?sigh")),
    ),
    # "she could only hear whispers", "the shouts of the crowd": a noun.
    negated=re.compile(r"(?:(?:(?<!\w)(?:not|never|without|almost|nearly|to)|n['’]t)\s+(?:\w+\s+)?"
                       r"|(?<!\w)(?:hear|heard|the|of|their|loud|low|these|those)\s+)$", re.IGNORECASE),
    calls=(
        ("scream", _FR.calls[0][1]),
        ("cry", re.compile(r"(?<!\w)wa{2,}h*(?:[\s,!.…-]+wa{2,}h*)*(?!\w)[\s!.…]*|(?<!\w)(?:boo[\s-]?hoo[\s,!-]*)+(?!\w)[\s!.…]*", re.IGNORECASE)),
        ("giggle", re.compile(r"(?<!\w)(?:(?:hee|teehee)[\s,!-]*){2,}(?!\w)[\s!.…]*|(?<!\w)tee-?hee(?!\w)[\s!.…]*", re.IGNORECASE)),
        ("laugh", re.compile(r"(?<!\w)(?:mu?[wu]?a+h?)?(?:ha[\s,!-]*){2,}h?(?!\w)[\s!.…]*", re.IGNORECASE)),
        ("sigh", _FR.calls[5][1]),
    ),
    joke=re.compile(r"\s*(?:(?:here(?:'|’)s|here is|want to hear|do you know|have you heard) (?:a |the |this )?(?:one|joke|good one)"
                    r"|what do you call |what did (?:the|one) .{2,60} say to |why (?:did|was|were|do|does|don['’]t|can['’]t|couldn['’]t|are) .{2,120}\?.{2,}"
                    r"|knock,? knock|an? \w+(?: and an? \w+)* walks? into a bar)", re.IGNORECASE | re.DOTALL),
    goes_on=re.compile(r"\s*(?:and |but |though )?(?:still |almost |half |all )*(?:in|with|at|under|between|through|softly|gently|tenderly|gruffly"
                       r"|(?:sobb|weep|cry|laugh|giggl|chuckl|cackl|sigh|trembl|shout|scream|yell|whisper)ing)(?!\w)", re.IGNORECASE),
    elsewhere=re.compile(r"\s*,?\s*(?:(?:when|as|while|if|but|for|and|then|so|which|who|at that)(?!\w)|(?:The|A|An|She|He|They|It|His|Her|This|There|All|One)\s)"),
)
_LANGUAGES: Dict[str, _Language] = {"fr": _FR, "en": _EN}

_QUOTATION = re.compile(r"«[^«»]{1,1500}»|“[^“”]{1,1500}”|(?<!\w)\"[^\"\n]{1,1500}\"|(?<!\w)‘(?:[^‘’\n]|’(?=\w)){1,1500}’(?!\w)"
                        r"|(?:^|(?<=\n))[ \t]*[—–][ \t][^\n]{1,1500}")
_CLAUSE_END = re.compile(r"[.!?;:…\n«“\"»”‘]")
_LONGEST_CLAUSE = 300
_SENTENCE_END = re.compile(r"(?<![.!?…])[.!?…]+[»”\"]?(?=\s|$)|\n\s*\n|$")
_SAME_SPEAKER = re.compile(r"[^.!?…\n]{0,120}[.,;]?\s*")
"""What stands between two quotations of one speaker: "« Viens », murmura-t-elle. « Approche. »"."""
_EMPTY = " \t\n\u00a0\u202f,.;:!?…«»“”‘’\"—–"
_LONGEST_JOKE = 90
"""Words. A longer text that starts as a joke does is an article about it."""
_SAME_SOUND_APART = 200
"""Characters between two times the same sound is made: a storyteller does not laugh at each sentence."""


_DENIAL = 60
"""Characters before a word in which another one can deny it, or lead to it."""
_LED_TO = re.compile(r"[,!?…]\s*(?:lui |leur |me |te |se |s['’])?$")
_ITS_PRONOUN = re.compile(r"(?:(?:lui|leur|me|te|se) |s['’])?$")
_ITS_SUBJECT = re.compile(r"(?:-t)?-(?:il|elle|on|ils|elles|je)\b|\s+(?:le|la|les|un|une|son|sa|mon|ma|the|a|his|her)\s|\s+l['’]|\s+[A-ZÀ-Ý]")
_ASIDE_END = re.compile(r"[,.!?;:…»”\"]|\s+[—–]")


def language_of(lang: Optional[str]) -> Optional[_Language]:
    """The words that :func:`dramatized` looks for in *lang*, or ``None`` for a language it does not read."""
    return _LANGUAGES.get(re.split(r"[-_]", (lang or "").lower())[0])


def _found(pattern: "re.Pattern[str]", clause: str, words: _Language) -> Optional["re.Match[str]"]:
    """The first match of *pattern* in *clause* that the words before it do not deny."""
    clause = " ".join(clause.split())  # so that _DENIAL counts words, however wide the space between them is
    for match in pattern.finditer(clause):
        if not words.negated.search(clause, max(0, match.start() - _DENIAL), match.start()):
            return match
    return None


def _manner_of(clause: str, words: _Language, *, before: bool = False) -> str:
    """The manner that *clause*, the words of the narrator beside a quotation, names, or ``""``.

    Only the part that has the verb of saying counts, with the parts after it that still say how: in "said the king, and
    everybody laughed" the king does not laugh. *before* takes the last verb, the one that leads to the quotation.
    """
    parts = clause.lstrip(" \u00a0\u202f,").split(",")
    said = [index for index, part in enumerate(parts) if words.says.search(part)]
    if not said or not before and said[0] > 0:
        return ""
    at = said[-1 if before else 0]
    end = at + 1
    while end < len(parts) and words.goes_on.match(parts[end]):
        end += 1
    if before and end < len(parts) and parts[end].strip(" :"):
        return ""
    spoken = ",".join(parts[at:end])
    return next((name for name, pattern in words.manners if _found(pattern, spoken, words)), "")


def _asides(quote: str, words: _Language) -> Iterator[Tuple[int, int]]:
    """Where the narrator speaks inside *quote*: "« Viens, murmura-t-elle, approche-toi. »"."""
    # Wide spaces are read as one, so that _DENIAL counts words. *places* gives each character its place in *quote*.
    places = [at for at, char in enumerate(quote) if not (at and char.isspace() and quote[at - 1].isspace())]
    if len(places) < len(quote):
        for start, end in _asides("".join(quote[at] for at in places), words):
            yield places[start], [*places, len(quote)][end]
        return
    for verb in words.says.finditer(quote):
        near = max(0, verb.start() - _DENIAL)
        if not _LED_TO.search(quote, near, verb.start()):
            continue
        # The verb comes before its subject, as it does nowhere in the speech itself.
        if not _ITS_SUBJECT.match(quote, verb.end()):
            continue
        end = _ASIDE_END.search(quote, verb.end())
        yield _ITS_PRONOUN.search(quote, near, verb.start()).start(), end.start() if end else len(quote)


def _acted(text: str, words: _Language) -> Tuple[List[Tuple[int, int, str]], List[Tuple[int, int]]]:
    """``(start, end, manner)`` of each part of a quotation that has one, and ``(start, end)`` of each quotation."""
    spans: List[Tuple[int, int, str]] = []
    quotes: List[Tuple[int, int]] = []
    last, held = 0, ""  # the end of the quotation before, and the manner that the words after it gave its speaker
    for match in _QUOTATION.finditer(text):
        start, end = match.span()
        quotes.append((start, end))
        quote = match[0]
        asides = list(_asides(quote, words))
        manner = next(filter(None, (_manner_of(quote[a:b], words) for a, b in asides)), "")
        after = text[end:end + _LONGEST_CLAUSE]
        stop = _CLAUSE_END.search(after)
        clause = after[:stop.start()] if stop else after
        closing = quote.rstrip("»”\"’ \u00a0\u202f")[-1:]
        # "« Qui est là ? » demanda le loup": in French the clause goes on in lower case. In English a name can start it.
        beside = re.match(r"\s*,?\s*[a-zà-ÿœ]" if words is _FR or closing == "." else r"\s*,?\s*\w", clause)
        leads = stop is not None and stop[0] == ":" and closing not in (",", "»")
        follows = "" if manner or leads or not beside or words.elsewhere.match(clause) else _manner_of(clause, words)
        if not manner and not follows:
            between = text[max(last, start - _LONGEST_CLAUSE):start].rstrip()
            begins = 0
            if between.endswith((":", ",")):
                begins = max((m.end() for m in re.finditer(r"[.!?…\n]\s", between)), default=0)
                manner = _manner_of(between[begins:], words, before=True)
            if between.endswith(",") and manner in ("laughing", "sobbing") and words.says.search(between[begins:].rpartition(",")[0].rpartition(",")[0]):
                manner = ""  # "said the king, and everybody laughed, « ... »"
            # Words of the narrator after this quotation too: somebody else answers.
            if not manner and held and _SAME_SPEAKER.fullmatch(text[last:start]) and not (beside and words.says.search(clause)):
                manner = held
        manner = manner or follows
        # Only the words between two quotations carry a manner on to the second one.
        last, held = end, "" if manner == "excited" else follows
        if not manner:
            continue
        at = start
        for a, b in asides + [(len(quote), len(quote))]:
            if text[at:start + a].strip(_EMPTY):
                spans.append((at, start + a, manner))
            at = start + b
    return spans, quotes


def is_joke(text: str, lang: Optional[str]) -> bool:
    """Whether *text* tells a joke: it is short and starts as one does."""
    words = language_of(lang)
    return words is not None and len(text.split()) <= _LONGEST_JOKE and words.joke.match(text) is not None


def dramatized(pieces: Sequence[Piece], lang: Optional[str], length_of: Callable[[str], Optional[int]]) -> List[Piece]:
    """*pieces* with the manners and the sounds that their own words ask for.

    Parts that follow each other are read as one text, so that a ``<break>`` between a quotation and the words of the
    narrator, or before the end of a joke, hides nothing.

    :param pieces: The parts of a document, as :func:`phoonnx.ssml.parse_ssml` reads them. A part with a pitch, a length
        or an effect of its own stays as the author wrote it. A rate or a volume is the pace of the reader, and a manner
        changes it by as much as it changes plain text.
    :param lang: The language of a part that names none.
    :param length_of: The length in milliseconds of a sound of the voice, or ``None`` for one that it does not have.
        Such a sound is left out, and words that write it with letters are then read.
    """
    done: List[Piece] = []
    run: List[Piece] = []
    joke = _told(pieces, lang)
    for piece in pieces:
        if joke and piece.text and not piece.reading:
            piece = replace(piece, reading="joke")
        if not _is_plain(piece) or language_of(piece.lang or lang) is None:
            done.extend(_performed(run, lang, length_of))
            run = []
            done.append(piece)
            continue
        if run and language_of(piece.lang or lang) is not language_of(run[-1].lang or lang):
            done.extend(_performed(run, lang, length_of))
            run = []
        run.append(piece)
    done.extend(_performed(run, lang, length_of))
    if joke and length_of("giggle") and not any(piece.sound for piece in done):
        last = max(index for index, piece in enumerate(done) if piece.text)
        giggle = Piece("", done[last].lang, sound=Sound("giggle", length_of("giggle"), 0.8 * done[last].volume), reading="joke")
        done.insert(last + 1, giggle)
    return done


def _is_plain(piece: Piece) -> bool:
    """Whether the author of *piece* left the way to say it open."""
    return bool(piece.text) and "[[" not in piece.text and not (
        piece.effects or piece.pitch or piece.own_pitch or piece.sound or piece.duration_ms or piece.max_duration_ms)


def _told(pieces: Sequence[Piece], lang: Optional[str]) -> bool:
    """Whether *pieces* together tell a joke."""
    said = [piece for piece in pieces if piece.text.strip()]
    return bool(said) and all(_is_plain(piece) for piece in said) \
        and is_joke(" ".join(piece.text.strip() for piece in said), said[0].lang or lang)


def _performed(run: Sequence[Piece], lang: Optional[str], length_of: Callable[[str], Optional[int]]) -> Iterator[Piece]:
    """The plain parts of *run*, one after the other in one language, each cut where its manner changes or a sound comes."""
    if not run:
        return
    words = language_of(run[0].lang or lang)
    text, starts = "", []
    for piece in run:
        text += "\n\n" if text and piece.edge == "p" else " " if text and not text[-1].isspace() else ""
        starts.append(len(text))
        text += piece.text
    cuts, first = _cuts(text, words, length_of), 0
    for piece, start, following in zip(run, starts, starts[1:] + [len(text) + 1]):
        end = start + len(piece.text)
        # A sound between two words has no length: it belongs to the part that ends or starts there.
        own = []
        while first < len(cuts) and cuts[first][1] < start:
            first += 1
        for a, b, what, name in itertools.islice(cuts, first, None):
            if a >= following:
                break
            if a < end and b > start if a < b else a >= start:
                # The sound is made once, by the part where its letters start: the next parts only lose their letters.
                own.append((max(a, start) - start, min(b, end) - start, what, None if what == "sound" and a < start else name))
        yield from _parts(piece, own)


def _cuts(text: str, words: _Language, length_of: Callable[[str], Optional[int]]) -> List[Tuple[int, int, str, object]]:
    """``(start, end, "manner", name)`` and ``(start, end, "sound", (name, length))`` of *text*, in their order.

    A sound stands in the place of the letters that write it, or between two words."""
    spans, quotes = _acted(text, words)
    sounds: List[Tuple[int, int, str]] = []
    for name, pattern in words.calls:
        if length_of(name):
            free = []
            for match in pattern.finditer(text):
                written = (match.start(), match.end(), name)
                place = bisect.bisect_left(sounds, written)  # none of *sounds* overlap, so only two can meet this one
                if not (place and sounds[place - 1][1] > written[0]) \
                        and not (place < len(sounds) and sounds[place][0] < written[1]):
                    free.append(written)
            sounds = sorted(sounds + free)
    if any(length_of(name) for name, _ in words.sounds):
        for start, end in _narrated(text, quotes):
            sentence = text[start:end]
            name = next((n for n, pattern in words.sounds if length_of(n) and _found(pattern, sentence, words)), "")
            if name:
                sounds.append((end, end, name))
    for start, _, manner in spans:
        name = MANNERS[manner].before
        if name and length_of(name):
            sounds.append((start, start, name))
    heard: Dict[str, int] = {}
    kept = []
    for start, end, name in sorted(sounds):
        if start - heard.get(name, -_SAME_SOUND_APART) >= _SAME_SOUND_APART or end > start:
            kept.append((start, end, "sound", (name, length_of(name))))
            heard[name] = start
    return sorted([(a, b, "manner", m) for a, b, m in spans] + kept, key=lambda cut: (cut[0], cut[2] == "manner", cut[1]))


def _parts(piece: Piece, cuts: Sequence[Tuple[int, int, str, object]]) -> Iterator[Piece]:
    """*piece* cut at each of *cuts*, whose places are those of its own text."""
    if not cuts:
        yield piece
        return
    text, first = piece.text, True

    def part(written: str, **changes: object) -> Iterator[Piece]:
        nonlocal first
        if not written.strip() and "sound" not in changes:
            return
        # The pause and the marks of the piece come before its first part only.
        base = piece if first else replace(piece, pause_ms=0, marks=(), broke=False, edge="")
        first = False
        yield replace(base, text=written, **changes)

    def noise(sound: Optional[Tuple[str, int]]) -> Iterator[Piece]:
        if sound:
            yield from part("", sound=Sound(sound[0], sound[1], piece.volume))

    at = number = 0
    while number < len(cuts):
        start, end, what, name = cuts[number]
        number += 1
        if start < at:
            continue
        yield from part(text[at:start])
        at = start
        if what == "sound":
            yield from noise(name)
            at = end
            continue
        manner = MANNERS[name]
        inside = []
        while number < len(cuts) and cuts[number][0] < end:
            inside.append(cuts[number])
            number += 1
        for a, b, _, sound in inside + [(end, end, "", None)]:
            yield from part(text[at:a], effects=manner.effects, pitch=manner.pitch, rate=piece.rate * manner.rate,
                            volume=piece.volume * manner.volume)
            yield from noise(sound)
            at = max(at, b)  # a sound can end after the manner around it does
    yield from part(text[at:])
    if first and (piece.pause_ms or piece.marks):
        yield replace(piece, text="")  # all its letters wrote a sound that a part before it made


def _narrated(text: str, quotes: Sequence[Tuple[int, int]]) -> Iterator[Tuple[int, int]]:
    """``(start, end)`` of each sentence of the narrator, the quotations left out."""
    edges = [0] + [edge for quote in quotes for edge in quote] + [len(text)]
    for start, end in zip(edges[::2], edges[1::2]):
        at = start
        while at < end:
            stop = _SENTENCE_END.search(text, at, end)
            finish = stop.end() if stop else end
            if finish <= at:
                break
            # What leads to a quotation names the manner of the quotation.
            if text[at:finish].strip() and not text[at:finish].rstrip().endswith((":", ",")):
                yield at, finish
            at = finish
