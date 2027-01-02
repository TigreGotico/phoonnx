# Alphabet conversion model

<!-- agent-hint
covers: how VoiceConfig.alphabet, VoiceConfig.phoneme_type and SynthesisConfig.input_alphabet select the conversion of input text, the scriptconv conversion graph, and the symbol that stands in for one the voice does not have
source: phoonnx/reading.py:iter_phonemes, phoonnx/closest_symbol.py:ClosestSymbols, phoonnx/config.py:SynthesisConfig, scriptconv.graph:DEFAULT_GRAPH, pyproject.toml:cjk
generated: no
verify: .venv/bin/python -m doctest -o ELLIPSIS -o NORMALIZE_WHITESPACE docs/alphabet_model.md && .venv/bin/python -c "import re,sys,tomllib; p=open('docs/alphabet_model.md').read(); cjk=tomllib.load(open('pyproject.toml','rb'))['project']['optional-dependencies']['cjk']; doc=re.search(chr(10)+'# installs: (.*)',p).group(1).split(', '); print(doc,cjk); sys.exit(0 if doc==cjk else 1)"
see: phonemizers.md, architecture.md, configuration.md
-->

This page explains how phoonnx turns the text of a call into the symbols that a model reads. It is for voice authors and developers who give phonemes, not plain text, to a voice.

## The three alphabet fields

Three fields decide the conversion:

| Field | Tells | Example |
|---|---|---|
| `VoiceConfig.alphabet` | The symbols that the model reads | `Alphabet.IPA` |
| `VoiceConfig.phoneme_type` | The phonemizer that makes those symbols from text, and the tokenizer rules that go with it | `PhonemeType.ESPEAK` |
| `SynthesisConfig.input_alphabet` | The symbols of the text that the caller gives | `None`, which is plain text |

`SynthesisConfig.input_alphabet` is `None` by default, and phoonnx reads `None` as `Alphabet.GRAPHEMES`, plain text. Set it only when you give text that is already phonemic, such as an IPA or ARPABET string.

## How a call reaches the model alphabet

`TTSVoice.prepare` and `synthesize` select one of two paths from `SynthesisConfig.input_alphabet`:

- Plain text goes through `TTSVoice.frontend`, the scriptconv `TextFrontend` of the voice. The frontend normalizes the text, splits it into sentences and runs the phonemizer of `phoneme_type`. A phonemizer that gives side streams, such as the language ids of Shami, gives them here.
- Phonemic text goes through the scriptconv conversion graph, from `SynthesisConfig.input_alphabet` to `VoiceConfig.alphabet`. When the two are equal, the text stays as it is. When the graph has no path, phoonnx keeps the text as written and logs a debug message. phoonnx then splits the text into sentences. ARPABET splits on spaces, and each other alphabet splits into characters.

This example gives ARPABET to an IPA voice. The graph converts `B ER D` to `bɝd`:

```python
>>> from phoonnx.config import Alphabet, SynthesisConfig, VoiceConfig
>>> from phoonnx.voice import TTSVoice
>>> symbols = {"_": [0], "^": [1], "$": [2], " ": [3], "b": [4], "d": [5], "ɝ": [6]}
>>> config = VoiceConfig.from_dict({"phoonnx_version": "1.0", "lang_code": "en-US",
...                                 "phoneme_type": "espeak", "alphabet": "ipa",
...                                 "phoneme_id_map": symbols,
...                                 "audio": {"sample_rate": 22050}})
>>> voice = TTSVoice(session=None, config=config)
>>> [u.symbols for u in voice.prepare("B ER D", SynthesisConfig(input_alphabet=Alphabet.ARPA))]
[('b', 'ɝ', 'd')]

```

## A symbol that the voice does not have

The `phoneme_id_map` of a voice can lack a symbol that the text gives. On a voice whose tokens are IPA phones, phoonnx reads the phone of the map with the smallest [phonematcher](https://github.com/TigreGotico/phonematcher) feature distance to that symbol. When two phones are equally close, the smaller id wins. So `t̪` reads as `t` on a voice that has no `t̪`.

A voice has IPA phones when its `alphabet` is `ipa` and its `phoneme_type` is not `graphemes`, `unicode` or `leokani`. A combining mark, a modifier letter, a tone letter, punctuation and a diphthong in one token are not phones. The tokenizer drops them and logs a warning. It does the same on each other voice. An F5-TTS voice gives its unknown id to each symbol that its map lacks.

The r-coloured vowels `ɝ` and `ɚ` follow the same rule. A voice with neither `ɝ` nor `ɚ` reads them as a plain vowel, so the r colour is lost for that voice. A `misaki*` map writes some diphthongs as capital letters. These letters are not phones, so they are never candidates.

phoonnx chooses the stand-in once for each voice and symbol, and logs one warning that names both.

## Training counts

A voice config can carry `phoneme_counts`, an object from symbol to the number of times training saw it. Piper writes the key from version 1.9.0, and `python3 -m piper_tts.train.phoneme_counts` adds it to an older voice. A `config.json` that [preprocess](training/preprocess.md#phoneme-counts) writes carries the key in most runs. It does not for PhoneVITS, for a fine-tune of a voice without counts, and for a resume of a dataset that has no counts.

- With a `phoneme_counts` that is not empty, a phone outside the map, and a phone in the map without a count, reads as the closest phone with a count. A symbol with a count is trained, whatever the number is. A symbol that reads as the ids of counted symbols, such as a precomposed `ç`, is also trained. A symbol that is not a phone keeps its id. Two cases still reach a symbol without a count: a multi-character key of the map, such as a diphthong with its own id, keeps its id, and the lowercase or decomposed form of a symbol outside the map is not checked against the counts.
- With no `phoneme_counts`, or an empty one, every phone of the map is a candidate, and only a symbol outside the map is replaced. The map of a Piper voice holds every eSpeak symbol, also those that the voice never had in training. phoonnx cannot know these symbols, so the model reads them.

The [x-vits training stages](training/engines/xvits.md#the-stage-scripts) are different: they read text as preprocess writes it and replace no symbol (`VoiceText` — `phoonnx_train/xvits/text.py`). Synthesis with the trained voice replaces symbols as this section states.

## The scriptconv conversion graph

phoonnx does not convert between alphabets itself. The conversion graph of [scriptconv](https://github.com/TigreGotico/scriptconv) does it. `scriptconv.graph.DEFAULT_GRAPH` is a `ConversionGraph`. Its nodes are notations and scripts, such as `ipa`, `arpa`, `hira` and `hanzi`. Its edges are the transforms from one node to another. `scriptconv.phonemizers.register` adds the phonemizer edges from `text` to `ipa`:

```python
>>> from scriptconv.graph import DEFAULT_GRAPH
>>> from scriptconv import phonemizers
>>> from scriptconv.phonemizers.enums import Phonemizer
>>> graph = DEFAULT_GRAPH.extend(phonemizers.register)
>>> graph.convert("hello world", "text", "ipa", lang="en", override=Phonemizer.ESPEAK)
'həlˈəʊ wˈɜːld'
>>> DEFAULT_GRAPH.convert("h ə l oʊ", "ipa", "arpa")
'HH AX L OW'

```

The `override` argument selects the phonemizer of the `text` to `ipa` edge. Without it, the default phonemizer of the language runs. A voice selects its phonemizer with `VoiceConfig.phoneme_type` in the same way. The espeak example needs the `espeak` extra. When the `espeak-ng` program is not on `PATH`, scriptconv uses espyak, a Python port of espeak-ng from the same extra, and the output is the same.

`convert(text, src, dst, **context)` finds the path of edges with the lowest cost and runs each edge in turn. An edge that loses information costs more, so the graph prefers lossless paths. `route(src, dst)` gives the path and does not run it. Each notation converts to and from IPA, so the graph joins two notations through IPA:

```python
>>> [(edge.src, edge.dst) for edge in DEFAULT_GRAPH.route("x-sampa", "arpa")]
[('x-sampa', 'ipa'), ('ipa', 'arpa')]
>>> DEFAULT_GRAPH.convert("h ə l oʊ", "ipa", "hanzi")
Traceback (most recent call last):
...
ValueError: no conversion path 'ipa' -> 'hanzi'; reachable from 'ipa': arpa, cotovia, kirshenbaum, lexique, rfe, x-sampa

```

When there is no path, `convert` and `route` raise `ValueError`, and the message names the nodes that the source reaches. `convert` gives a `str` for each edge, the phonemizer edges included. `TTSVoice.phonemize` gives one list of symbols for each sentence, which is the shape that the tokenizer reads.

These are the edges of the extended graph:

```python
>>> sorted({(edge.src, edge.dst) for edge in graph.edges})
[('arabic', 'buckwalter'), ('arpa', 'ipa'), ('buckwalter', 'arabic'), ('cotovia', 'ipa'), ('halabi', 'ipa'), ('hangul', 'jamo'), ('hanzi', 'bopomofo'), ('hanzi', 'cangjie'), ('hanzi', 'pinyin'), ('hira', 'kana'), ('ipa', 'arpa'), ('ipa', 'cotovia'), ('ipa', 'kirshenbaum'), ('ipa', 'lexique'), ('ipa', 'rfe'), ('ipa', 'x-sampa'), ('japanese', 'hira'), ('japanese', 'kana'), ('kana', 'hira'), ('kirshenbaum', 'ipa'), ('lexique', 'ipa'), ('misaki', 'ipa'), ('rfe', 'ipa'), ('text', 'ipa'), ('text-diacritized', 'ipa'), ('x-sampa', 'ipa')]

```

An edge that needs an optional dictionary raises `ImportError` with an install hint when the dictionary is not installed. The Japanese and Chinese script edges need the `cjk` extra, which the `all` extra also installs:

```
pip install phoonnx[cjk]
# installs: pykakasi>=2.3.0, spacy-pkuseg
```

---

[← Phonemizers](phonemizers.md) · [Home](index.md) · [OVOS plugin →](ovos_plugin.md)
