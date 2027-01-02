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
| `"symbols"` | `hook(symbols, context) -> list` | Once for each utterance, after the phonemizer and before the ids |

A hook declares its point in its `point` attribute. The hooks of one point run in the order of the list. Each one gets the result of the one before it.

The `pieces` and `audio` points are not in this version.

### Text hooks

A text hook gets the text as the caller wrote it, with any inline `[[...]]` blocks. It returns a `str`. It does not run on phonemic input (`input_alphabet` other than graphemes).

[SSML](ssml.md) gives each piece of a document as one call, so a text hook runs once for each piece.

A voice with `phonemizer_identity_by_lang` reads plain text as IPA for language id 0. A text hook on such a call raises `HookError`.

### Symbols hooks

A symbols hook gets a list of the symbols of one utterance and returns a list. It also runs on phonemic input. The `symbols` of an [`Utterance`](api.md) are the result. An utterance with no symbols left gives no audio.

- A symbol that a hook adds is a key of the `phoneme_id_map` of the voice. A symbol outside the map is refused, so the closest phone never stands in for it. A map symbol that has no training count still reads as its closest phone, as it does without a hook.
- On a voice with `add_blank_word`, a hook can also add a space.
- A symbol that the hook gets and keeps can be outside the map. The tokenizer reads it as it does without a hook.
- Some phonemizers give a value for each symbol, such as a stress or a language id. On such a voice, a hook keeps the number of symbols and the place of each symbol: the values do not move with a symbol.

A symbols hook runs only through a `SymbolEncoder`. An engine that has another encoder, such as a `TextEncoder`, raises `HookError`. An engine that reads plain text with its own rules (`READS_TEXT`) raises `HookError` for plain text. On phonemic input, such an engine with a `SymbolEncoder`, such as x-vits, runs the symbols hook.

## The context

Each hook gets a `HookContext` from `phoonnx.hooks`:

| Field | Value |
|-------|-------|
| `lang` | The language code of the call, or else that of the voice |
| `voice_name` | The name of the model file without its extension, or `<voice>`. It is not the id of the voice index |
| `engine` | The engine name of the voice config |
| `alphabet` | The alphabet of the voice, such as `ipa` |
| `sample_rate` | The sample rate of the model, in Hz |
| `text` | For a symbols hook, the text of the utterance. It is `""` when the text of the utterance before covers it, and `None` for phonemic input. `None` for a text hook |

## How to name a hook

`SynthesisConfig.hooks` holds a list of items. An item is:

- a name, such as `"my-hook"`.
- a name with options, such as `{"name": "my-hook", "options": {"mark": "!"}}`. The options reach the hook as keyword arguments.
- a callable.

`hooks` is a list: a single name, mapping or callable raises `HookError`. `to_dict` writes names and options, and it writes no `hooks` key for an empty list. It raises `ValueError` for a callable. A voice config or a voice index entry never names a hook: only the caller does. A call with no hooks looks up no entry point.

## Where no hook runs

- `TTSVoice.phonemize`.
- The transcription of a cloning reference.
- `TTSVoice.render`, which reads ids.
- The [OVOS plugin](ovos_plugin.md). It builds its own `SynthesisConfig` with no `hooks`.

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

A model learns the melody of a mark from the sentences of its training that end with it. A voice with few
exclamations can end them on a rise, as a question does. This hook gives the model other symbols in place of the
last mark, and its table is an option:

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
- The symbols of the utterance and the alignments show the marks that the model got, `.` and `!`.
- A voice with a value for each symbol refuses this hook with `HookError`, because it adds a symbol.

### English words that eSpeak misreads

eSpeak misreads some English words: it gives `husband` the `s` of `sit`, and `algorithm` the `th` of `thin`.
`correct` of `scriptconv_copyleft.espeak_corrections` gives these words their right phonemes. It needs the text and the
phonemes of an utterance, and a symbols hook has both:

```text
from scriptconv_copyleft.espeak_corrections import correct
from scriptconv_copyleft.phonemizers.mul import EspeakPhonemizer

def espeak_sounds(symbols, context):
    if not context.text or any(len(symbol) != 1 for symbol in symbols):
        return symbols
    return list(correct(context.text, "".join(symbols), EspeakPhonemizer.get_lang(context.lang)))

espeak_sounds.point = "symbols"

SynthesisConfig(hooks=[espeak_sounds])
```

The hook leaves an utterance as it is when `context.text` is empty or `None`, or when a symbol has more than one
character: the words and the phonemes cannot be matched then.

Name it only for a voice that reads through eSpeak in IPA: the context does not say which phonemizer a voice has. It
changes nothing in a language other than English.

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
- a symbols hook that changes the number of symbols on a voice with a value for each symbol.
- a symbols hook on an engine that takes no symbols.

---

[← Configuration reference](configuration.md) · [Home](index.md) · [Phonemizers →](phonemizers.md)
