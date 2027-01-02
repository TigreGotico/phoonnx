# Hooks

<!-- agent-hint
covers: the text and symbols hooks of a synthesis call, how to name one, how a package registers one and the errors
source: phoonnx/hooks.py, phoonnx/reading.py:read_utterances, phoonnx/reading.py:with_voice_defaults, phoonnx/encoders.py:SymbolEncoder, phoonnx/errors.py:HookError
generated: no
verify: .venv/bin/python -W ignore -m doctest -o NORMALIZE_WHITESPACE docs/hooks.md
see: configuration.md, architecture.md, api.md
-->

A hook is a callable that changes a value during a synthesis call. This page is for users who change how a voice reads, and for authors of a package that ships hooks.

## The two points

| `point` | Signature | Where it runs |
|---------|-----------|---------------|
| `"text"` | `hook(text, context) -> str` | Once on the text of a call, before the [phonetic spellings](usage.md) and the text front end |
| `"symbols"` | `hook(symbols, context) -> list`, or `-> (list, values)` | Once for each utterance, after the phonemizer and before the ids |

A hook declares its point in its `point` attribute. The hooks of one point run in the order of the list. Each one gets the result of the one before it.

The `pieces` and `audio` points are not in this version.

### Text hooks

A text hook gets the text as the caller wrote it, with any inline `[[...]]` blocks. It returns a `str`. It does not run on phonemic input (`input_alphabet` other than graphemes).

The hook runs before the text front end, so the normalizer has not read the text: a number is still in digits. The `text` of an [`Utterance`](api.md) comes from the text that the hook returns, and not from the text of the caller.

[SSML](ssml.md) gives each piece of a document as one call, so a text hook runs once for each piece.

A voice with `phonemizer_identity_by_lang` reads plain text as IPA for language id 0. A text hook on such a call raises `HookError`.

### Symbols hooks

A symbols hook gets a list of the symbols of one utterance and returns a list. It also runs on phonemic input. The `symbols` of an [`Utterance`](api.md) are the result. An utterance with no symbols left gives no audio.

- A symbol that a hook adds is a key of the `phoneme_id_map` of the voice. A symbol outside the map is refused, so the closest phone never stands in for it. A map symbol that has no training count still reads as its closest phone, as it does without a hook.
- On a voice with `add_blank_word`, a hook can also add a space.
- A symbol that the hook gets and keeps can be outside the map. The tokenizer reads it as it does without a hook.

A symbols hook runs only through a `SymbolEncoder`. An engine that has another encoder, such as a `TextEncoder`, raises `HookError`. An engine that reads plain text with its own rules (`READS_TEXT`) raises `HookError` for plain text. On phonemic input, such an engine with a `SymbolEncoder`, such as x-vits, runs the symbols hook.

### A value for each symbol

Some phonemizers give a value for each symbol, beside the symbols: dizione and Tiny Vanya give a `stress`, and the Shami phonemizer gives `language_ids`. The model reads these values together with the symbols. `context.symbol_values` holds them by name, with one value for each symbol that the hook gets. It is empty for a voice with no such value.

When such a phonemizer gives symbols for the text of a call, the symbols of each utterance start with `<bos>` and end with `<eos>`. They are symbols like the others, with the value 0, and a hook keeps them in their places. When the phonemizer gives no symbol for the call, there is no `<bos>` and no `<eos>`: that is phonemic input, and a text where only its inline `[[...]]` blocks give symbols, such as `[[ana]]!`.

A hook that returns a list leaves the values to phoonnx:

- With the same number of symbols, each place keeps its value. So a hook that changes a symbol in its place changes no value.
- With another number, phoonnx compares the list with the symbols that the hook got. A symbol that stays keeps its value, and a symbol that goes takes its value with it. A group of symbols that gives place to a group of the same length keeps its values, place for place. Each other added symbol gets the value 0, as a blank of the tokenizer does.

```python
>>> from phoonnx.hooks import kept_values
>>> kept_values(list("stop!"), [0, 0, 1, 0, 0], list("stap!"))
[0, 0, 1, 0, 0]
>>> kept_values(list("stop!"), [0, 0, 1, 0, 0], list("stop.!"))
[0, 0, 1, 0, 0, 0]
>>> kept_values(list("stop!"), [0, 0, 1, 0, 0], list("stap.!"))
[0, 0, 1, 0, 0, 0]

```

The comparison sees only the symbols. Where symbols repeat, it can take one for another, and then a symbol can get the value of its neighbour or the value 0. A hook that must be exact returns `(symbols, values)`. `values` has each name of `context.symbol_values`, with one value for each symbol of the result. This hook removes each `ʔ` with its values:

```python
>>> def no_glottal_stop(symbols, context):
...     kept = [i for i, symbol in enumerate(symbols) if symbol != "ʔ"]
...     values = {name: [found[i] for i in kept] for name, found in context.symbol_values.items()}
...     return [symbols[i] for i in kept], values
>>> no_glottal_stop.point = "symbols"

```

## The context

Each hook gets a `HookContext` from `phoonnx.hooks`:

| Field | Value |
|-------|-------|
| `lang` | The language code of the call, or else that of the voice |
| `voice_name` | The name of the model file without its extension, or `<voice>`. It is not the id of the voice index |
| `engine` | The engine name of the voice config |
| `alphabet` | The alphabet of the voice, such as `ipa` |
| `sample_rate` | The sample rate of the model, in Hz |
| `phonemizer` | The phonemizer that reads the text of the call: its name in the scriptconv registry, such as `espeak`, or its class name when the registry does not hold it. It is the phonemizer of the front end that reads, also for a voice from `with_frontend` and for a language of `phonemizer_identity_by_lang`. `None` for phonemic input, and for an engine that reads the text itself: a `READS_TEXT` engine or an engine with a `TextEncoder` |
| `phonemizer_lang` | The language code that this phonemizer gets. It is the `phonemizer_lang` of the front end when the call is in the language of the front end, else the language of the call. `None` where `phonemizer` is `None` |
| `symbol_values` | For a symbols hook, the [values](#a-value-for-each-symbol) that the phonemizer gives for each symbol, by name. Empty for a voice with no such value, and for a text hook |
| `text` | For a symbols hook, the text of the utterance. It is `""` when the text of the utterance before covers it, and `None` for phonemic input. `None` for a text hook |

## How to name a hook

`SynthesisConfig.hooks` holds a list of items. An item is:

- a name, such as `"my-hook"`.
- a name with options, such as `{"name": "my-hook", "options": {"mark": "!"}}`. The options reach the hook as keyword arguments.
- a callable.

The [OVOS plugin](ovos_plugin.md) reads the same list from its config key `hooks`. A JSON config holds names and names with options.

`hooks` is a list: a single name, mapping or callable raises `HookError`. `to_dict` writes names and options, and it writes no `hooks` key for an empty list. It raises `ValueError` for a callable. A voice config or a voice index entry never names a hook: only the caller does. A call with no hooks looks up no entry point.

## Where no hook runs

- `TTSVoice.phonemize`.
- The transcription of a cloning reference.
- `TTSVoice.render`, which reads ids.

## Example

This voice reads characters. No model runs: `prepare` gives the model input.

```python
>>> from phoonnx.config import SynthesisConfig, VoiceConfig
>>> from phoonnx.engines.vits import VitsAdapter
>>> from phoonnx.voice import TTSVoice
>>> symbols = " abcdefghijklmnopqrstuvwxyz."
>>> voice = TTSVoice(config=VoiceConfig.from_dict({
...     "phoonnx_version": "1.0", "engine": "phoonnx", "phoneme_type": "unicode", "alphabet": "unicode",
...     "lang_code": "en-US", "audio": {"sample_rate": 16000}, "num_symbols": 64,
...     "phoneme_id_map": {"_": [0], "^": [1], "$": [2], **{c: [i + 3] for i, c in enumerate(symbols)}}}),
...     session=None, adapter=VitsAdapter())
>>> def expand(text, context, short="btw", full="by the way"):
...     return text.replace(short, full)
>>> expand.point = "text"
>>> def w_as_v(symbols, context):
...     return ["v" if s == "w" else s for s in symbols]
>>> w_as_v.point = "symbols"
>>> utterance, = voice.prepare("btw", SynthesisConfig(hooks=[expand, w_as_v]))
>>> "".join(utterance.symbols)
'by the vay'

```

### Another mark at the end

This hook gives the model other symbols in place of the last mark of an utterance. Its table is an option, so one
hook serves each voice that reads a mark better as another:

```python
>>> def final_marks(symbols, context, table):
...     if symbols and symbols[-1] in table:
...         symbols[-1:] = table[symbols[-1]]
...     return symbols
>>> final_marks.point = "symbols"
>>> final_marks(list("wait! stop!"), None, table={"!": ".!"})[-6:]
['s', 't', 'o', 'p', '.', '!']

```

- The last symbol of an utterance is not always the end of a sentence: an SSML tag inside a sentence also ends one.
- `Utterance.symbols` and the alignments show the marks that the model got, `.` and `!`.
- On a voice with a [value for each symbol](#a-value-for-each-symbol), the symbols end with `<eos>` when the phonemizer gives symbols for the text of the call, so this hook changes nothing there. A hook for such a voice looks for the mark before `<eos>`. Phonemic input, and a text where only its inline blocks give symbols, have no `<eos>`, and the hook changes the last mark.

### English words that eSpeak misreads

eSpeak misreads some English words: it gives `husband` the `s` of `sit`, and `algorithm` the `th` of `thin`.
`correct` of `scriptconv_copyleft.espeak_corrections` gives these words their right phonemes. It needs the text and the
phonemes of an utterance, and a symbols hook has both. The function is in scriptconv-copyleft 0.9.0a1 and later. Its
English words are for two eSpeak voices, `en-us` and `en-gb-x-rp`:

```text
from scriptconv_copyleft.espeak_corrections import correct
from scriptconv_copyleft.phonemizers.mul import EspeakPhonemizer

def espeak_sounds(symbols, context):
    if context.phonemizer != "espeak" or not context.text or any(len(symbol) != 1 for symbol in symbols):
        return symbols
    return list(correct(context.text, "".join(symbols), EspeakPhonemizer.get_lang(context.phonemizer_lang)))

espeak_sounds.point = "symbols"

SynthesisConfig(hooks=[espeak_sounds])
```

The hook leaves an utterance as it is:

- when another phonemizer reads the text.
- when `context.text` is empty or `None`, or when a symbol has more than one character: the words and the phonemes
  cannot be matched then.
- when `correct` has nothing for the eSpeak voice. Of the English ones it has `en-us` and `en-gb-x-rp`, which read
  `en-US` and `en-GB`. `en`, `en-AU` and `en-IN` read with `en-gb`, and nothing is corrected there.

It takes the language from `context.phonemizer_lang`, because a voice config can give eSpeak another language than the
one of the voice.

A correction can need a symbol that eSpeak does not give for that word, such as the `ɒ` of `Conley`. A voice with no
such symbol in its symbol map raises `HookError`.

Some words need another spelling before eSpeak reads them, such as the past tense `read` or the liaison of `cent ans`.
Do not respell in a text hook: it runs before the normalizer, so it does not see the words of a number, and the
respelled text becomes the text of the utterance. That step belongs to the text front end of scriptconv.

## How a package registers a hook

A package registers each hook in the entry-point group `phoonnx.hooks`. The entry-point name is the name of the hook.

```toml
[project.entry-points."phoonnx.hooks"]
my-hook = "my_package.hooks:my_hook"
```

```text
def my_hook(text, context, mark="."):
    return text if text.endswith(mark) else text + mark

my_hook.point = "text"
```

A hook gets its options as keyword arguments, so a wrong option name raises the `TypeError` of the hook.

phoonnx loads a hook at the first call that names it, and keeps it for the life of the process.

## Errors

`HookError`, from `phoonnx.errors`, is a `ValueError`. It comes when the `SynthesisConfig` is made, when the first utterance of the call is read, or when the hook runs:

- `hooks` that is a single name, mapping or callable, or `None`.
- a name that no installed package registers. The message lists the names that exist.
- an item that is not a name, a mapping with `name` and `options`, or a callable.
- a mapping whose `name` is not a `str`, or whose `options` is not a mapping.
- a `point` attribute that is not `text` or `symbols`, or no `point` attribute.
- a text hook that does not return a `str`.
- a symbols hook that returns `None` or a `str`.
- a text hook on plain text that a voice reads as IPA (language id 0 with `phonemizer_identity_by_lang`).
- a symbols hook that adds a symbol that the voice does not have. The message names the hook and the symbol.
- a symbols hook whose `values` do not have each name of `context.symbol_values` with one value for each symbol.
- a symbols hook on an engine that takes no symbols.

---

[← Configuration reference](configuration.md) · [Home](index.md) · [Phonemizers →](phonemizers.md)
