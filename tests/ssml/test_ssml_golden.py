"""The pieces and the audio of a fixed list of SSML documents, compared with a stored copy.

``tests/fixtures/ssml_golden.json`` holds the copy. ``PHOONNX_WRITE_GOLDEN=1`` makes it again
from the code under test. The say-as readings in it are text2spoken's.
"""
from __future__ import annotations

import json
import os
import types
import warnings
from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from phoonnx.config import Alphabet, PhonemeType, VoiceConfig
from phoonnx.ssml import parse_ssml
from phoonnx.voice import AudioChunk, TTSVoice

GOLDEN = Path(__file__).parent.parent / "fixtures" / "ssml_golden.json"


def doc(body: str) -> str:
    return f"<speak>{body}</speak>"


# name -> document; each is read with the language "en-US" and no frontend
DOCUMENTS: dict[str, str] = {
    "empty string": "",
    "blank": "   \n\t ",
    "empty speak": "<speak></speak>",
    "self closed speak": "<speak/>",
    "plain text": "just words, no markup",
    "plain text with specials": "AT&T says 1 < 2 and 3 > 2",
    "leading break": doc('<break time="750ms"/>Once upon a time there lived a man.'),
    "break between": doc('but on one condition only <break time="200ms"/> that you give me the child.'),
    "paragraph": doc("<p>Il était une fois.</p>"),
    "paragraph with break": doc('<p><break time="600ms"/>Il était une fois.</p>'),
    "two paragraphs": doc("<p>words</p><p>words</p>"),
    "two sentences": doc("<s>words</s><s>words</s>"),
    "paragraph then sentence": doc('<p><s>a</s></p><break time="10ms"/><p>b</p>'),
    "trailing break": doc('one<break time="2s"/>'),
    "break only": doc('<break time="1s"/>'),
    "breaks add up": doc('a<break time="200ms"/><break time="300ms"/>b'),
    "break over the cap": doc('a<break time="99999s"/>b'),
    "break strengths": doc('a<break strength="strong"/>b<break strength="x-weak"/>c<break strength="x-strong"/>d'
                           '<break strength="weak"/>e<break strength="medium"/>f<break strength="odd"/>g'),
    "break none": doc('a<break strength="none"/>b'),
    "break plain": doc("a<break/>b"),
    "break without a unit": doc('a<break time="5"/>b'),
    "break bad number": doc('<break time="1.2.3s"/>x'),
    "break huge number": doc("a<break time='" + "9" * 400 + "s'/>b"),
    "rate keyword": doc('<prosody rate="slow">x</prosody>'),
    "rate relative": doc('<prosody rate="+20%">x</prosody>'),
    "rate percent": doc('<prosody rate="150%">x</prosody>'),
    "rate number": doc('<prosody rate="1.5">x</prosody>'),
    "rate clamped": doc('<prosody rate="1000%">x</prosody> <prosody rate="0%">y</prosody>'),
    "rate bad": doc('<prosody rate="..%">x</prosody>'),
    "volume keyword": doc('<prosody volume="soft">x</prosody>'),
    "volume dB": doc('<prosody volume="-6dB">x</prosody>'),
    "volume number": doc('<prosody volume="50">x</prosody>'),
    "volume relative": doc('<prosody volume="+20%">x</prosody>'),
    "volume huge": doc('<prosody volume="99999999999999999999dB">x</prosody>'),
    "volume silent": doc('a <prosody volume="silent">hush</prosody> b'),
    "pitch forms": doc('<prosody pitch="+2st">a</prosody> <prosody pitch="-50%">b</prosody> '
                       '<prosody pitch="x-high">c</prosody> <prosody pitch="200Hz">d</prosody> '
                       '<prosody pitch="+1000st">e</prosody>'),
    "range forms": doc('<prosody range="x-high">a</prosody> <prosody range="-50%">b</prosody> '
                       '<prosody range="+2st">c</prosody> <prosody range="-500%">d</prosody>'),
    "nested prosody": doc('<prosody rate="fast" pitch="+2st" volume="loud" range="high">a '
                          '<prosody rate="fast" pitch="+1st" volume="loud" range="high">b '
                          '<prosody rate="x-fast" volume="x-loud" range="x-high">c</prosody></prosody> d</prosody> e'),
    "nested prosody clamped": doc("<prosody rate='fast'>" * 20 + "x" + "</prosody>" * 20),
    "nested prosody down": doc("<prosody rate='slow' volume='-6dB'>" * 6 + "x" + "</prosody>" * 6),
    "emphasis levels": doc('<emphasis level="strong">a</emphasis> <emphasis>b</emphasis> '
                           '<emphasis level="reduced">c</emphasis> <emphasis level="none">d</emphasis> '
                           '<emphasis level="odd">e</emphasis>'),
    "nested emphasis": doc("<emphasis level='strong'>" * 8 + "x" + "</emphasis>" * 8),
    "duration": doc('<prosody duration="3s">Hello world</prosody>'),
    "max duration": doc('<prosody amazon:max-duration="2s">Hello world</prosody>'),
    "duration shared": doc('<prosody duration="4s">one<break time="1s"/>three words here</prosody>'),
    "duration nested": doc('<prosody duration="10s">a <prosody duration="1s">b</prosody> c</prosody>'),
    "duration shorter than pauses": doc('<prosody duration="1s">a<break time="5s"/>b</prosody>'),
    "duration zero": doc('<prosody duration="0s">a</prosody>'),
    "duration with a sound": doc('<prosody duration="2s">a<amazon:breath/>b</prosody>'),
    "lang": doc('I say <lang xml:lang="fr-FR">bonjour</lang> often.'),
    "lang attribute": doc('<lang lang="de-DE">Haus</lang>'),
    "speak xml:lang": '<speak xml:lang="de-DE">Haus</speak>',
    "xml:lang on p s w": doc('<p xml:lang="es-ES">hola</p><s xml:lang="it-IT">ciao</s><w xml:lang="pt-PT">ola</w>'),
    "voice languages": doc('<voice languages="de-DE:fr en-US">Hallo</voice> there'),
    "voice languages and lang": doc('<voice languages="fr" xml:lang="pt-PT">olá</voice>'),
    "voice attributes": doc('<voice name="Celine" gender="female" age="30">x</voice>'),
    "voice languages nested": doc('<voice languages="fr">a <voice languages="es:ca">b<break time="1s"/></voice> c</voice>'),
    "w token lookup": doc('<w role="amazon:VB">a</w> <token>x</token> <lookup ref="l">y</lookup>'),
    "sub": doc('<sub alias="World Wide Web">WWW</sub>'),
    "sub empty alias": doc('a <sub alias="">gone</sub> b'),
    "sub without alias": doc("a <sub>kept</sub> b"),
    "sub attribute with angle": doc('<sub alias="a > b">x</sub>'),
    "phoneme ipa": doc('<phoneme alphabet="ipa" ph="həˈloʊ">hello</phoneme>'),
    "phoneme x-sampa": doc("""<phoneme alphabet="x-sampa" ph='h@"l@U'>hello</phoneme>"""),
    "phoneme brackets": doc('<phoneme ph="[[ a ]]">b</phoneme>'),
    "phoneme other alphabet": doc('<phoneme alphabet="x-amazon-pinyin" ph="ni3">你</phoneme>'),
    "phoneme without ph": doc("<phoneme>words</phoneme>"),
    "mark between words": doc('one <mark name="a"/>two <mark name="b"/>three <mark name="end"/>'),
    "mark before break": doc('a<mark name="before"/><break time="1s"/>b'),
    "mark after break": doc('a<break time="1s"/><mark name="after"/>b'),
    "mark around breaks": doc('a<mark name="x"/><break time="1s"/><mark name="y"/><break time="2s"/>'
                              '<mark name="z"/>b'),
    "marks only": doc('<mark name="a"/><mark name="b"/>'),
    "mark after trailing break": doc('one<break time="2s"/><mark name="end"/>'),
    "mark with leading break": doc('<mark name="a"/><break time="1s"/><mark name="b"/>x'),
    "mark without name": doc("a<mark/>b"),
    "mark with words inside": doc('<mark name="m">inside</mark> after'),
    "mark in silent prosody": doc('<prosody volume="silent"><mark name="m"/>hush</prosody>'),
    "audio": doc('<audio src="https://x/y.mp3">fallback</audio>after <audio src="z"/>end'),
    "silent elements": doc('<desc>a cat</desc><metadata><rdf:RDF xmlns:rdf="u">secret</rdf:RDF></metadata>'
                           '<meta name="a" content="b"/><lexicon uri="u"/>words'),
    "seq par media": doc("<seq><media><speak>hi</speak></media><par><media>one</media><media>two</media></par></seq>"),
    "amazon whispered": doc('<amazon:effect name="whispered">a</amazon:effect> b'),
    "amazon whisper drc soft": doc('<amazon:effect name="whisper"><amazon:effect name="drc">'
                                   '<amazon:effect phonation="soft"><amazon:effect name="drc">a</amazon:effect>'
                                   '</amazon:effect></amazon:effect></amazon:effect>'),
    "amazon phonation value": doc('<amazon:effect name="phonation" value="soft">a</amazon:effect>'),
    "amazon vocal tract": doc('<amazon:effect vocal-tract-length="-20%">a <amazon:effect '
                              'name="vocal-tract-length" value="+50%">b</amazon:effect></amazon:effect> '
                              '<amazon:effect vocal-tract-length="bad">c</amazon:effect>'),
    "amazon vocal tract clamped": doc('<amazon:effect vocal-tract-length="-50%">' * 4 + "x"
                                      + "</amazon:effect>" * 4),
    "amazon auto breaths": doc('<amazon:auto-breaths volume="soft" frequency="high" duration="short">a. b.'
                               '</amazon:auto-breaths>'),
    "amazon auto breaths off": doc('<amazon:auto-breaths>a <amazon:auto-breaths frequency="off">b'
                                   '</amazon:auto-breaths> c</amazon:auto-breaths>'),
    "amazon breath": doc('words<amazon:breath duration="long" volume="x-soft"/>x<amazon:breath/>'),
    "amazon domain emotion": doc('<amazon:domain name="news">a</amazon:domain> '
                                 '<amazon:emotion name="excited" intensity="high">b</amazon:emotion>'),
    "alexa name": doc('hello <alexa:name type="first" personId="amzn1.ask.person.X"/>'),
    "amazon prefix declared": '<speak xmlns:amazon="urn:x"><amazon:effect name="whispered">a</amazon:effect></speak>',
    "upper case": '<SPEAK><Amazon:Effect name="whispered">a</Amazon:Effect><BREAK time="1s"/>b</SPEAK>',
    "ssml prefix": '<ssml:speak><ssml:p>a</ssml:p><ssml:p>b</ssml:p></ssml:speak>',
    "declared prefix": '<s:speak xmlns:s="http://www.w3.org/2001/10/synthesis">a<s:break time="1s"/>b</s:speak>',
    "say-as without a frontend": doc('<say-as interpret-as="ordinal">3</say-as>'),
    "expletive": doc('oh <say-as interpret-as="expletive">darn</say-as> well'),
    "expletive in a mark and pause": doc('<break time="1s"/><mark name="m"/><say-as interpret-as="expletive">x</say-as>'),
    "unknown element": doc('<bogus attr="1">words</bogus><unknown/> end'),
    "lone punctuation": doc('Say <lang xml:lang="fr-FR">bonjour</lang>.'),
    "punctuation after a tag": doc("<w>a</w> , <w>b</w> ."),
    "unclosed tag": "<speak>unclosed <break time='1s'/> words",
    "mismatched tags": "<speak><p>a</speak>",
    "unquoted attribute": "<speak a=1>x</speak>",
    "bare ampersand": doc("AT&T<break time='1s'/>R&D"),
    "bare less than": doc("1 < 2 <break time='1s'/> 3 > 2"),
    "entities": doc("Tom &amp; Jerry &lt;3 &#65;&#x42; a&nbsp;b caf&eacute; &bogus; &#0; ]]>"),
    "doctype": '<!DOCTYPE speak [<!ENTITY a "xxxx">]><speak>&a; words</speak>',
    "xml declaration": '<?xml version="1.0" encoding="UTF-8"?><speak>declared</speak>',
    "cdata": doc("<![CDATA[1 < 2 && 3 > 2]]>"),
    "cdata in broken markup": "<speak><p><![CDATA[a < b]]></speak>",
    "comment": doc("hello <!-- a comment with <speak> in it --> world"),
    "illegal characters": doc("a\x00b\x0bc\ud800d\ufffe"),
    "illegal characters in broken markup": "<speak><p>a\x00b</speak>",
    "text after the root": "<speak>one</speak> trailing words",
    "two roots": "<speak>one</speak><speak>two</speak>",
    "nesting at 150": doc("<emphasis>" * 150 + "x" + "</emphasis>" * 150),
    "nesting at the limit": doc("<emphasis>" * 98 + "x" + "</emphasis>" * 98),
    "nesting past the limit": doc("<emphasis>" * 99 + "x" + "</emphasis>" * 99),
    "over the budget": doc('a<break time="10s"/><mark name="m"/>' * 15),
    "over the budget with sounds": doc('<break time="10s"/>' * 3 + 'a<break time="10s"/><amazon:breath/>'
                                       '<mark name="m"/>' * 14),
    "sounds over the budget": doc('a<break time="10s"/>' * 13 + '<mark name="m"/><amazon:breath/>b'),
}

# name -> (document, language); each is read with the voice's own frontend
SAY_AS: dict[str, tuple[str, str]] = {
    f"say-as {kind} {value} {lang}": (doc(f'<say-as interpret-as="{kind}"{extra}>{value}</say-as>'), lang)
    for kind, value, extra, lang in [
        ("cardinal", "1,234", "", "en-US"),
        ("number", "3.14", "", "en-US"),
        ("ordinal", "123", "", "en-US"),
        ("digits", "007", "", "en-US"),
        ("fraction", "3/4", "", "en-US"),
        ("unit", "5 km", "", "en-US"),
        ("date", "2026-11-09", "", "en-US"),
        ("date", "01/02/1960", ' format="dmy"', "en-US"),
        ("time", "14:30", ' format="hms24"', "en-US"),
        ("time", "9 pm", ' detail="1"', "en-US"),
        ("currency", "$12.50", "", "en-US"),
        ("address", "221B Baker St.", "", "en-US"),
        ("telephone", "555-0199", "", "en-US"),
        ("characters", "XK7", "", "en-US"),
        ("spell-out", "abc", "", "en-US"),
        ("letters", "b2", "", "en-US"),
        ("verbatim", "XK7", "", "en-US"),
        ("interjection", "wow", "", "en-US"),
        ("expletive", "darn", "", "en-US"),
        ("no-such-value", "12 cats", "", "en-US"),
        ("ordinal", "21", "", "pt-PT"),
    ]
}
SAY_AS["say-as in lang"] = (doc('It is <lang xml:lang="pt-PT"><say-as interpret-as="ordinal">21</say-as></lang>.'),
                            "en-US")

# name -> document; each is synthesized with seed=7
RENDERED: dict[str, str] = {
    "pauses": doc('<break time="100ms"/>One.<break time="500ms"/>Two.<break time="50ms"/>'),
    "marks": doc('<mark name="a"/><break time="333ms"/><mark name="b"/>one<mark name="c"/>'
                 '<break time="200ms"/><mark name="d"/>two<break time="100ms"/><mark name="end"/>'),
    "sounds first": doc('<amazon:breath duration="short"/><mark name="m"/>'
                        '<say-as interpret-as="expletive">x</say-as>hello'),
    "sounds only": doc('<mark name="a"/><amazon:breath volume="soft"/><say-as interpret-as="expletive">x</say-as>'),
    "auto breaths": doc('<amazon:auto-breaths frequency="x-high" volume="loud" duration="x-short">a. b. c.'
                        '</amazon:auto-breaths><amazon:auto-breaths frequency="high">d</amazon:auto-breaths>'),
    "effects": doc('<amazon:effect name="whispered">a</amazon:effect><amazon:effect phonation="soft">b'
                   '</amazon:effect><amazon:effect name="drc">c</amazon:effect>'),
    "pitch": doc('<prosody pitch="+3st">a</prosody> <amazon:effect vocal-tract-length="-20%">b</amazon:effect>'),
    "duration": doc('<prosody duration="500ms">one<break time="100ms"/>two</prosody>'
                    '<prosody amazon:max-duration="100ms">three</prosody>'),
    "over the budget": doc('<break time="10s"/>' * 3 + 'a<break time="10s"/><amazon:breath/>'
                           '<mark name="m"/>' * 14),
    "plain text": "just words, no markup",
    "nothing": doc(""),
}


def frontend():
    """The text frontend of a voice that normalises with text2spoken."""
    config = VoiceConfig(num_symbols=1, num_speakers=1, num_langs=1, sample_rate=22050,
                         lang_code="en-US", phoneme_type=PhonemeType.UNICODE, alphabet=Alphabet.UNICODE,
                         phonemizer_model=None, add_diacritics=False, keep_punctuation=False)
    voice = TTSVoice(config=config, session=MagicMock(), adapter=MagicMock())
    voice.config.tokenizer = types.SimpleNamespace(tokenize=lambda phonemes: list(range(len(phonemes))))
    return voice.frontend


class RampVoice(TTSVoice):
    """A voice with no model: each synthesize() call yields three equal ramps."""

    frontend = None
    adapter = MagicMock(**{"default_params.return_value": {}})
    session = object()

    def __init__(self):  # no model: skip TTSVoice.__init__
        self.config = types.SimpleNamespace(sample_rate=22050, length_scale=1.0, lang_code="en-US",
                                            lang_id_map={}, engine_params={}, num_speakers=1,
                                            default_speaker_id=None,
                                            noise_scale=None, noise_w_scale=None)

    def synthesize(self, text, syn_config=None, include_alignments=False, **_):
        for _ in range(3):
            yield AudioChunk(sample_rate=22050, sample_width=2, sample_channels=1,
                             audio_float_array=np.linspace(-0.5, 0.5, 2205, dtype=np.float32))


ONLY_SET = {"broke", "edge", "reading"}
"""The fields that most pieces leave at their default."""


def plain(pieces) -> list[dict]:
    """The pieces as the JSON file holds them: a sound and breaths as lists of their values, the
    marks as one list of names and one of their times, and the fields of :data:`ONLY_SET` where they are set."""
    out = []
    for piece in pieces:
        fields = asdict(piece)
        fields["sound"] = piece.sound and list(fields["sound"].values())
        fields["breaths"] = piece.breaths and list(fields["breaths"].values())
        fields["marks"] = [mark.name for mark in piece.marks]
        fields["mark_pauses"] = [mark.at_ms for mark in piece.marks]
        out.append({key: value for key, value in fields.items() if value or key not in ONLY_SET})
    return json.loads(json.dumps(out))


def read_documents() -> dict[str, list[dict]]:
    got = {name: plain(parse_ssml(ssml, "en-US")) for name, ssml in DOCUMENTS.items()}
    got["phoneme ipa, no symbols"] = plain(parse_ssml(DOCUMENTS["phoneme ipa"], "en-US", symbols=False))
    got["phoneme x-sampa, no symbols"] = plain(parse_ssml(DOCUMENTS["phoneme x-sampa"], "en-US", symbols=False))
    got["no language"] = plain(parse_ssml(DOCUMENTS["lang"]))
    voice = frontend()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, (ssml, lang) in SAY_AS.items():
            got[name] = plain(parse_ssml(ssml, lang, voice))
    return got


def levels(samples) -> list[float]:
    """The mean level, the peak and the balance between start and end of a chunk.

    A float sample differs in its last bit between CPU instruction sets, so the file holds
    these three numbers and not a hash of the samples.
    """
    samples = np.asarray(samples, dtype=np.float64)
    if not samples.size:
        return [0.0, 0.0, 0.0]
    return [float(np.abs(samples).mean()), float(np.abs(samples).max()),
            float(samples @ np.linspace(-1.0, 1.0, samples.size) / samples.size)]


def render(ssml: str) -> dict:
    marks: list[list] = []
    chunks = RampVoice().synthesize_ssml(ssml, seed=7, on_mark=lambda name, at: marks.append([name, at]))
    return {
        "chunks": [[len(c.audio_float_array), c.sample_rate, *levels(c.audio_float_array)] for c in chunks],
        "marks": marks,
    }


def write_golden() -> None:
    golden = {"pieces": read_documents(), "audio": {name: render(ssml) for name, ssml in RENDERED.items()}}
    GOLDEN.write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def golden() -> dict:
    if os.environ.get("PHOONNX_WRITE_GOLDEN") == "1":
        write_golden()
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_the_documents_give_the_stored_pieces(golden):
    got = read_documents()
    assert got.keys() == golden["pieces"].keys()
    for name, pieces in got.items():
        assert pieces == golden["pieces"][name], name


def test_the_documents_give_the_stored_audio_and_marks(golden):
    assert RENDERED.keys() == golden["audio"].keys()
    for name, ssml in RENDERED.items():
        got, stored = render(ssml), golden["audio"][name]
        assert got["marks"] == stored["marks"], name
        assert [chunk[:2] for chunk in got["chunks"]] == [chunk[:2] for chunk in stored["chunks"]], name
        for chunk, (*_, mean, peak, balance) in zip(got["chunks"], stored["chunks"]):
            assert chunk[2:] == pytest.approx([mean, peak, balance], abs=2e-6), name
