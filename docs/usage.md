# Usage guide

<!-- agent-hint
covers: install phoonnx, download one voice, speak a WAV from Python, tune it, and add an extra for a voice that needs one; loading a voice, synthesis to WAV or a stream, SynthesisConfig, inline phonemes, phonetic spellings, SSML, multi-speaker voices and the low-level prepare, render, phonemize and tokenize calls
source: phoonnx/voice.py:TTSVoice, phoonnx/audio.py:AudioChunk, phoonnx/spellings.py:PhoneticSpellings, phoonnx/encoders.py:Utterance, phoonnx/config.py:SynthesisConfig, phoonnx/ssml/, phoonnx/providers.py, phoonnx/cli.py, phoonnx/model_manager.py:TTSModelManager, phoonnx/voice.py:TTSVoice.load, phoonnx/voice.py:TTSVoice.synthesize_wav, phoonnx/audio.py:write_wav, pyproject.toml, phoonnx/voice_index/*.json, phoonnx/tokenizer.py, phoonnx/engines/vocoders/griffinlim.py
generated: no
verify: diff <(XDG_CACHE_HOME=.venv/verify-cache HF_HUB_OFFLINE=1 .venv/bin/phoonnx-voices update-cache | sed -E 's/: [0-9]+$/: .../') <(sed -n '/^\$ phoonnx-voices update-cache$/,/^\x60\x60\x60$/{//!p}' docs/usage.md) && [ $(sed -n '/^\$ phoonnx-voices list-voices --lang pt-PT$/,/^\x60\x60\x60$/{//!p}' docs/usage.md | wc -l) -gt 3 ] && ! grep -vxF -e '...' -f <(XDG_CACHE_HOME=.venv/verify-cache HF_HUB_OFFLINE=1 .venv/bin/phoonnx-voices list-voices --lang pt-PT | sed -E 's/^Found [0-9]+ /Found ... /') <(sed -n '/^\$ phoonnx-voices list-voices --lang pt-PT$/,/^\x60\x60\x60$/{//!p}' docs/usage.md) && .venv/bin/python -I -c "import re, sys, json, glob, tomllib; t = open('docs/usage.md').read().split(chr(10) + '-' + '->', 1)[1]; ids = set(); [ids.update(json.load(open(f))) for f in glob.glob('phoonnx/voice_index/*.json')]; x = tomllib.load(open('pyproject.toml', 'rb'))['project']['optional-dependencies']; used = set(re.findall(r'phoonnx-voices download (\S+)', t) + re.findall(r'voices\[\"([^\"]+)\"\]', t)); named = set(re.findall(r'phoonnx\[([a-z0-9-]+)\]', t)); bad = sorted(used - ids) + sorted(named - set(x)); print(bad); sys.exit(bool(bad) or not used)" && .venv/bin/python -m doctest -o NORMALIZE_WHITESPACE docs/usage.md
see: installation.md, voice_manager.md, configuration.md, streaming.md, offline.md
-->

This page takes you from an empty Python environment to a spoken WAV file. It is for anyone who wants speech out of phoonnx quickly.

The rest of the guide is for Python developers who use phoonnx directly. It shows how to load a
voice, synthesize to a WAV file or a stream, tune synthesis, and use the low-level
`prepare` and `render` calls.

## 1. Install

```bash
pip install --pre phoonnx
```

phoonnx ships as alpha releases, so the `--pre` flag is necessary. Without it, pip installs
an old stable release whose voice commands fail (see
[Which version to install](installation.md#which-version-to-install)). With uv, use
`uv pip install --prerelease=allow phoonnx`.

The base install gives the `phoonnx-voices` command line. It runs voices of the phoneme types
`unicode`, `graphemes`, `f5tts_char`, `f5tts_pinyin`, `vosk`, `shami` and `matoub_kab`. Some
voices of these types need a package for their engine.
[Voice manager](voice_manager.md#2-read-what-the-voice-needs) lists them. A voice of another
phoneme type needs an extra, as step 5 shows.

## 2. Find and download a voice

Fill the local catalog. The command reads the voice index files that ship with phoonnx, so it
needs no network:

```
$ phoonnx-voices update-cache
Clearing local voice cache...
Loading bundled voice indexes...

Cache updated successfully!
Total voices available: ...
Total languages supported: ...
```

The last two lines give the number of voices and language tags in the bundled index.

List the voices for a language. The list starts like this:

```
$ phoonnx-voices list-voices --lang pt-PT

Found ... voices for language 'pt-PT':
* OpenVoiceOS/phoonnx_pt-PT_miro_unicode (pt-PT)
* OpenVoiceOS/phoonnx_pt-PT_dii_tugaphone (pt-PT)
* TigreGotico/IberianVITS_dii_o2i (pt-PT)
* TigreGotico/phoonnx_pt-multilect_dii_tugaphone (pt-PT)
* OpenVoiceOS/pipertts_pt-PT_miro (pt-PT)
...
```

Download one voice:

```
$ phoonnx-voices download OpenVoiceOS/phoonnx_pt-PT_miro_unicode
Attempting to download files for: OpenVoiceOS/phoonnx_pt-PT_miro_unicode (pt-PT)
-> Downloading ONNX model and side files (this may take a while)...

Download complete. Files saved to: ~/.cache/huggingface/hub/models--OpenVoiceOS--phoonnx_pt-PT_miro_unicode/snapshots/aec14a0428e6b67a47eb54b2baa4a604d42c0063
```

The command prints the full path of your home folder in place of `~`.

The download is 63 MB. The Hugging Face client can also print a warning about
unauthenticated requests. You can ignore it.

`download` puts the model and its config into the shared Hugging Face cache, which is
`~/.cache/huggingface/hub/` by default.

The full command set is in the [CLI reference](cli.md). The [Voice manager](voice_manager.md)
page shows the same tasks from Python.

## 3. Synthesize from Python

The voice manager loads a downloaded voice by its id and finds all of its files for you.
Save this as `hello.py`:

```python
import wave
from phoonnx.model_manager import TTSModelManager

manager = TTSModelManager()
manager.load()
manager.merge_default_voices()

voice = manager.voices["OpenVoiceOS/phoonnx_pt-PT_miro_unicode"].load()

with wave.open("hello.wav", "wb") as wav_file:
    voice.synthesize_wav("Olá, isto é um teste.", wav_file)
```

Run it, then check the file:

```
$ python hello.py
$ python -c "import wave; w = wave.open('hello.wav'); print(w.getframerate(), w.getnchannels(), w.getsampwidth())"
22050 1 2
```

`hello.wav` is a mono 16-bit PCM file at the sample rate of the voice. This voice has a
sample rate of 22050 Hz. Play the file with any audio player.

## 4. Tune the output

`SynthesisConfig` sets the speed, the variation and the volume of each call. Add this to the
end of `hello.py`:

```python
from phoonnx.config import AudioPost, SynthesisConfig

cfg = SynthesisConfig(
    length_scale=1.1,   # >1 slower, <1 faster
    noise_scale=0.667,  # generator noise / variation
    audio=AudioPost(volume=1.0),
)
with wave.open("hello.wav", "wb") as wav_file:
    voice.synthesize_wav("Olá, isto é um teste.", wav_file, cfg)
```

With `length_scale=1.1` the voice speaks the sentence more slowly. The length of the audio
changes a little from run to run, because the voice adds random variation.
[SynthesisConfig](#synthesisconfig) and the [Configuration reference](configuration.md) describe each setting.

## 5. Use a voice that needs an extra

Many voices need a language-specific phonemizer. The `tugaphone` voices for European
Portuguese need the `pt` extra. Without it, the voice load stops:

```
ImportError: tugaphone is required for the Tugaphone phonemizer. Install it with 'pip install tugaphone' (or 'pip install scriptconv[pt-phonemizers]').
```

Install the extra and download the voice:

```bash
pip install --pre "phoonnx[pt]"
phoonnx-voices download OpenVoiceOS/phoonnx_pt-PT_dii_tugaphone
```

Then change the voice id in `hello.py` and run it again:

```python
voice = manager.voices["OpenVoiceOS/phoonnx_pt-PT_dii_tugaphone"].load()
```

To find the extra for another voice, see [Voice manager](voice_manager.md#2-read-what-the-voice-needs).

## Loading a Voice

Load a voice from the catalog by its id. This English voice uses the eSpeak phonemizer, so
install the `espeak` extra first:

```bash
pip install --pre "phoonnx[espeak]"
```

Then save this script as `speak.py` and run it:

```python
import wave
from phoonnx.model_manager import TTSModelManager

manager = TTSModelManager()
manager.load()
manager.merge_default_voices()

voice = manager.voices["OpenVoiceOS/pipertts_en-US_miro"].load()

with wave.open("output.wav", "wb") as wav_file:
    voice.synthesize_wav("Hello, world!", wav_file)
```

The first `load()` downloads the voice, about 64 MB, into the Hugging Face cache. Later loads
read it from the cache. The script writes `output.wav`, at the 22050 Hz rate of the voice,
mono, 2 bytes per sample:

```
$ python speak.py
$ python -c "import wave; w = wave.open('output.wav'); print(w.getframerate(), w.getnchannels(), w.getsampwidth())"
22050 1 2
```

The examples on the rest of this page continue this script and use its `voice`.

### Choosing execution providers

Pass an ordered list of ONNX Runtime execution providers to run on a GPU. The list also sets
the providers of the auxiliary graphs that an engine loads (vocoders, speaker encoders):

```python
voice = manager.voices["OpenVoiceOS/pipertts_en-US_miro"].load(
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
```

When you omit `providers`, phoonnx reads the `PHOONNX_ONNX_PROVIDERS` environment variable,
and then detects the providers that the installed ONNX Runtime has. See the
[Configuration reference](configuration.md#execution-providers).

The `threads` argument sets the threads per graph operator in each session of the voice.
When you omit it, phoonnx reads `PHOONNX_ORT_THREADS`, and then uses the count of ONNX
Runtime, or the CPU limit of the process when that is lower. See
[Thread count](configuration.md#thread-count).

Set `PHOONNX_ORT_CACHE_DIR` to a writable directory to cache the graph that ONNX Runtime
optimizes. Later processes load the optimized graph and skip the optimization pass.

### Loading from files

A voice you trained, or any `model.onnx` with its JSON config, loads with `TTSVoice.load()`:

```python
from phoonnx.voice import TTSVoice

voice = TTSVoice.load(
    model_path="model.onnx",
    config_path="model.json",   # defaults to model_path + ".json" if omitted
)
```

Without `config_path`, `TTSVoice.load` looks for `<model_path>.json`, for example
`model.onnx.json`. If that file is missing, it raises `phoonnx.errors.VoiceLoadError`. Use this call for
your own files only. Do not load a downloaded voice this way. In the Hugging Face cache, the
file names change from voice to voice: one voice holds `miro_pt-PT.onnx`, another holds
`miro_en-US.onnx`. The config of both voices has the name `phoonnx.json`.
`manager.voices[voice_id].load()` finds the right files.

`TTSVoice.load` also takes overrides for the phonemizer and the language:

```python
voice = TTSVoice.load(
    model_path="model.onnx",
    config_path="model.json",
    lang_code="en-US",
    phoneme_type_str="espeak",   # override phonemizer
    alphabet_str="ipa",
)
```

Pass `warmup=True` to `TTSVoice.load` to run one inference during the load. The first
`synthesize` call then does not pay the kernel selection cost of ONNX Runtime.
### Reading text through another frontend

A voice reads text through the frontend that its config describes. To give it another
frontend, for example another phonemizer of the same alphabet, call `with_frontend`. It
returns a new voice that shares the ONNX session, the tokenizer and the engine adapter. The
old voice does not change.

1. Make a `FrontendConfig` or a `TextFrontend` from scriptconv:

   ```python
   from scriptconv.frontend import FrontendConfig
   from scriptconv.phonemizers.enums import Alphabet, Phonemizer

   frontend = FrontendConfig(lang="en-US", phonemizer=Phonemizer.GRAPHEMES, alphabet=Alphabet.UNICODE)
   ```

2. Give it to the voice. Pass a probe text to check the symbols that the frontend gives:

   ```python
   voice = voice.with_frontend(frontend, probe_text="The quick brown fox.")
   ```

   You can also pass it to the load: `TTSVoice.load("model.onnx", frontend=frontend)`.

The frontend must give the symbols that the voice was trained on. A different alphabet, a
different `keep_punctuation`, or a probe symbol that the voice vocabulary lacks raises
`FrontendMismatchError`:

```text
phoonnx.errors.FrontendMismatchError: the frontend gives alphabet <Alphabet.IPA: 'ipa'>, and the voice reads <Alphabet.UNICODE: 'unicode'>
phoonnx.errors.FrontendMismatchError: the frontend gives symbols that the voice vocabulary lacks: ['q', 'u']
```

The returned voice keeps its frontend. A later change to `voice.phonemizer` does not reach it.

## Synthesizing Speech

### To a WAV File

`synthesize_wav()` writes the whole text to an open WAV file, as `speak.py` does above:

```python
with wave.open("output.wav", "wb") as wav_file:
    voice.synthesize_wav("Hello, world!", wav_file)
```

### Streaming Audio Chunks

`synthesize()` is a generator that yields one `AudioChunk` per sentence. You can play the
first sentence while the voice makes the next one. The text frontend of the voice splits the
text into sentences. You can see the split without a voice:

```python
>>> from scriptconv.phonemizers import get_phonemizer
>>> from phoonnx.config import PhonemeType, voice_frontend
>>> frontend = voice_frontend(get_phonemizer(PhonemeType.UNICODE), "en-US")
>>> [segment.text for segment in frontend.segments("Hello! How are you today?")]
['Hello!', 'How are you today?']
>>> len(list(frontend.segments("Hello world. How are you today?")))
2

```

Each of these texts thus gives two chunks.

```python
from phoonnx.config import SynthesisConfig

syn_config = SynthesisConfig(length_scale=1.2)  # slightly slower speech

for chunk in voice.synthesize("Hello world. How are you today?", syn_config=syn_config):
    print(f"Sample rate: {chunk.sample_rate}")
    print(f"Audio shape: {chunk.audio_float_array.shape}")
    # chunk.audio_int16_bytes holds raw PCM bytes for playback
```

`SynthesisConfig(stages=Stages(chunk=...))` sets how much text one engine call reads: `"sentence"` (the
default), `"clause"`, `"paragraph"` or `"none"` (the whole text). Any other value raises a
`ValueError`. `voice.stream()` yields parts of a sentence as soon as the engine makes them,
for engines that can stream. See [Streaming](streaming.md).

### From Phoneme IDs Directly

If you have token IDs for the voice already, put them in an `Utterance` and render it:

```python
from phoonnx.voice import Utterance

chunk = voice.render(Utterance(text="", symbols=None, ids=(1, 5, 23, 7, 2)))
audio = chunk.audio_float_array
```

An utterance that you build has no language id, so a multi-language voice feeds id 0 unless `config.language` names a language. An utterance from `prepare` carries the id of the language of its text.

### Phoneme Alignment

Every `AudioChunk` carries the `phonemes` and `phoneme_ids` that produced it.
Pass `include_alignments=True` to also get the timing of each phoneme, as the number of
audio samples that it spans, when the model has a duration output:

```python
for chunk in voice.synthesize("Hello world.", include_alignments=True):
    for align in chunk.phoneme_alignments or []:
        ms = align.num_samples / chunk.sample_rate * 1000
        print(f"{align.phoneme!r:6s} {ms:6.1f} ms")
```

`include_alignments=False` (the default) does not change the audio. For a model
with no duration output, `phoneme_alignments` is `None`. If a VITS model has no duration
output but has a duration tensor inside it, the first `include_alignments=True` call adds
the output with graph surgery. This needs the `onnx` package from
`pip install --pre "phoonnx[streaming]"`. Without it, phoonnx logs an INFO message and
`phoneme_alignments` is `None`. See [Phoneme alignment](alignment.md) for the engine
support table and how to export a VITS model with alignment.

## SynthesisConfig

`SynthesisConfig` controls synthesis parameters at runtime. Each field has a default. Some
defaults are `None`, which lets the voice config decide. The other defaults are fixed values:

```python
>>> from phoonnx.config import SynthesisConfig
>>> config = SynthesisConfig()
>>> config.speaker, config.language, config.length_scale, config.noise_scale, config.noise_w_scale
(None, None, None, None, None)
>>> config.stages.diacritize, config.stages.diacritizer_model
(None, None)
>>> config.audio.normalize, config.audio.volume, config.phonetic_spellings
(True, 1.0, True)

```

This example sets each field explicitly:

```python
from phoonnx.config import AudioPost, SynthesisConfig
from scriptconv.frontend import Stages

syn_config = SynthesisConfig(
    speaker=0,              # for multi-speaker voices: an id or a name
    language=0,             # for multi-language voices: an id or a code
    length_scale=1.0,       # 1.0 = normal speed, <1 faster, >1 slower
    noise_scale=0.667,      # generator noise (affects naturalness/variation)
    noise_w_scale=0.8,      # phoneme duration noise
    audio=AudioPost(normalize=True, volume=1.0),  # full amplitude range, volume multiplier
    phonetic_spellings=True,  # apply user-defined word replacements
    stages=Stages(diacritize=None),  # None defers to the voice config (Arabic/Hebrew)
)
```

`speaker`, `language`, `length_scale`, `noise_scale` and `noise_w_scale` default to `None`,
which uses the value of the voice config. `stages.diacritize` defaults to `None`, which uses the
setting of the voice. Set it to `True` or `False` only to force diacritization on or off for
this call. `stages.diacritizer_model` (default `None`) also uses the choice of the voice config. Set
it to override the Arabic `text2tashkeel` model for this call. Cloning and autoregressive
engines use more fields, such as `reference` (a `SpeakerReference` with `audio`, `text` and
`lang`), `exaggeration`, `temperature`, `top_p` and `extra`. The config is frozen: build a
changed copy with `dataclasses.replace`. See
[Cloning](cloning.md) and the [Configuration reference](configuration.md#synthesisconfig).

## Inline Phoneme Input

You can bypass the phonemizer for specific words by embedding phonemes directly in double brackets:

```python
text = "The word [[θɪs]] is phonemized manually."
for chunk in voice.synthesize(text):
    ...
```

A block holds IPA. A voice that reads another alphabet, such as X-SAMPA, gets the block
converted to that alphabet. A voice that takes no symbol input, such as tiny-voca or an
engine that reads raw text, logs one warning that names the voice and the blocks, and
leaves the blocks out. An ARPA voice gets the block as IPA, which its vocabulary does not
hold, so the tokenizer drops the block with an out-of-vocabulary warning.

A skipped block leaves one space between the words around it, or the line break next to it
when there is one. Before a punctuation mark, it leaves nothing. An SSML `<phoneme>` on such
a voice reads its written word.

## Pauses

Most voices learned from single sentences. They stop for about as long at a full stop as at a comma,
and no longer between two paragraphs. `SynthesisConfig.audio.pauses` gives each mark its own time:

```python
from phoonnx.config import AudioPost, SynthesisConfig

config = SynthesisConfig(audio=AudioPost(pauses="auto"))
```

| Setting | What it does |
| --- | --- |
| `None`, `False`, `"off"` | the pauses that the voice makes, the default |
| `"natural"` | the times of an answer |
| `"story"` | the times of a tale read aloud, at 80 % of the pace, with a breath in the long pauses |
| `"auto"`, `True` | `"story"` for a text of 90 words or more, and `"natural"` for the rest |
| a mapping | a `style`, `"auto"` when it is left out, with other times: `{"style": "story", "comma": 300}` |

| Mark, in milliseconds | `natural` | `story` |
| --- | --- | --- |
| `comma` | 300 | 420 |
| `semicolon` | 550 | 800 |
| `colon` | 500 | 700 |
| `dash`: `—` or `–` | 420 | 600 |
| `bracket` | 300 | 420 |
| `stop` | 750 | 1100 |
| `question` | 800 | 1150 |
| `exclamation` | 750 | 1100 |
| `ellipsis` | 900 | 1300 |
| `aside`: the mark of an end that the sentence runs past, as in `"Stop!" he said.` | 260 | 380 |
| `line`: a blank line after words that end no sentence, such as a title | 500 | 700 |
| `paragraph`: a blank line after a sentence | 1200 | 1800 |

A mapping can also set `pace` (0.9 is slower than the voice) and `breath` (the level of a breath, 0
for none). A short phrase takes a shorter pause: `Oui, merci.` does not stop as long as a clause of
three seconds.

`"auto"` counts the words by the spaces of the text. A text in a script with no spaces between words,
such as Chinese, is never a `"story"`: name the style for it.

phoonnx reads the kind of a mark from the symbols that the voice reads (`phoonnx.pauses.MARKS`), and it
changes no text:

* A mark that the text frontend does not give to the voice has no time of its own. A voice that reads no
  punctuation has only the pauses between its sentences and its paragraphs.
* The text frontend, scriptconv, decides where a sentence and a paragraph end. A single line break ends
  nothing.
* An engine that reads text has the characters of its text as symbols. An engine that cuts a long text
  itself and does not say which words are in a part keeps its own pauses between the parts.

Inside a sentence, a pause makes the silence longer that the voice left at the mark. A mark where the voice
left no silence stays as it is, because a stop there would cut a sound. The duration of each phoneme
says where a mark is, as [Phoneme Alignment](#phoneme-alignment) has it: a VITS voice gives it when the `onnx`
package is installed. For an engine that gives none, `phoonnx.pauses.heard` looks for a silence near the place
where the mark comes at an even pace. The closed lips of a `p` are also silent, so a silence under 0.2 s
counts only close to that place.

With `pauses` on, `stream()` gives one chunk for each model call.

`synthesize()`, `stream()` and `synthesize_ssml()` apply the pauses, because a pause needs the sentence before
it. `render()` reads one utterance alone, so it applies neither the pauses nor the `pace` of the style.

## Phonetic Spellings

A voice can read a name, a brand or a place wrong. A spellings table gives such a word another
spelling before phonemization. The table is [the spellings step of scriptconv](https://github.com/TigreGotico/scriptconv/blob/dev/docs/spellings.md),
and `PhoneticSpellings` is that step for a voice. phoonnx packages no table: you give the words.

The `phonetic_spellings` setting turns the step on, and it is on by default. Input in a phonemic
alphabet (`input_alphabet`) has no phonemization, so the spellings do not change it. They also leave
an inline `[[...]]` block and an SSML `<phoneme>` element as written.

Put `<lang>.txt` files in a directory and set `PHOONNX_PHONETIC_SPELLINGS_DIR` to it. Each line
holds one row, `word: spelling`, and a `#` starts a comment. You can also give the directory to
`PhoneticSpellings.from_lang` as `user_dir`:

```python
>>> import pathlib, tempfile
>>> from phoonnx.voice import PhoneticSpellings
>>> user_dir = tempfile.mkdtemp()
>>> _ = pathlib.Path(user_dir, "fr.txt").write_text("Thalovant: Talovant\nd'accord: dakor\n")
>>> spellings = PhoneticSpellings.from_lang("fr-CA", user_dir=user_dir)
>>> spellings.apply("Bonjour THALOVANT, d'accord?")
'Bonjour Talovant, dakor?'

```

Name a file by the primary language (`fr.txt`) or by the full tag (`fr-CA.txt`), or both.
The full tag wins over the primary language. A match is a whole word, case does not matter,
and the longest word wins. The step makes one pass, so it does not change a spelling again. It
writes the spelling as literal text.

With no file for the language, the table is empty.
`voice.phonetic_spellings` holds the `PhoneticSpellings` of a voice, or `None` when the
directory has no row for its language. To change the words of a loaded voice, give it a new table:
`voice.phonetic_spellings = PhoneticSpellings({"gif": "jif"})`. A row that you add to
`replacements` after the first call has no effect.

## SSML

`TTSVoice.synthesize_ssml()` and `synthesize_ssml_wav()` read SSML. They turn it into
silence, pace, loudness, pitch, language and sound effects. Input that is not SSML is
synthesized as it is.

```python
marks = []
with wave.open("out.wav", "wb") as wav:
    voice.synthesize_ssml_wav(
        '<speak>Six degrees. <break time="400ms"/> <mark name="rain"/>'
        '<prosody rate="slow" pitch="-2st">Feels like <say-as interpret-as="cardinal">4</say-as>.</prosody>'
        '</speak>', wav, on_mark=lambda name, seconds: marks.append((name, seconds)))
```

`on_mark(name, seconds)` is called for each `<mark>` as the audio after it is produced.
The text frontend of the voice reads `<say-as>` with `TextFrontend.say_as` from scriptconv,
in the language of the text:

```python
voice.frontend.say_as("3", "ordinal", lang="en-US")  # 'third'
```

The [SSML](ssml.md) page lists each element and attribute that phoonnx supports, with its
limits and its cost. The OVOS plugin (`phoonnx.opm`) sends SSML input to these methods.

## Multi-Speaker Voices

For voices with multiple speakers, set `speaker` in `SynthesisConfig`, as an id or as a name in
the voice's `speaker_id_map`:

```python
syn_config = SynthesisConfig(speaker=2)
for chunk in voice.synthesize("Hello!", syn_config=syn_config):
    ...
```

## Audio Output Format

An `AudioChunk` holds the audio as a float32 array in `[-1.0, 1.0]`, and it converts the
array to int16 samples on request:

```python
>>> import numpy as np
>>> from phoonnx.voice import AudioChunk
>>> chunk = AudioChunk(sample_rate=22050, sample_width=2, sample_channels=1,
...                    audio_float_array=np.array([0.0, 0.5, -1.0], dtype=np.float32))
>>> chunk.audio_int16_array
array([     0,  16383, -32767], dtype=int16)
>>> len(chunk.audio_int16_bytes)
6

```

| Attribute | Description |
|-----------|-------------|
| `audio_float_array` | `np.ndarray` (float32), values in `[-1.0, 1.0]` |
| `audio_int16_array` | `np.ndarray` (int16), the float array scaled by 32767 and clipped |
| `audio_int16_bytes` | Raw PCM bytes (int16, in the byte order of the machine) |
| `sample_rate` | Sample rate in Hz (e.g. 22050) |
| `sample_width` | Bytes per sample (always 2) |
| `sample_channels` | Number of channels (always 1, mono) |

## Low-level API

`synthesize()` has two steps that you can call yourself: `prepare()` turns text into model
input, and `render()` turns model input into audio.

```python
from phoonnx.config import SynthesisConfig

config = SynthesisConfig(length_scale=1.1)
for utterance in voice.prepare("Hello world. How are you?", config):
    print(utterance.symbols)  # the phonemes of one sentence, or None
    print(utterance.ids)      # the token IDs that the engine reads
    chunk = voice.render(utterance, config)
```

`prepare()` yields one `Utterance` for each engine call, usually one for each sentence. An
`Utterance` cannot be changed after it is made:

```python
>>> from phoonnx.voice import Utterance
>>> utterance = Utterance(text="", symbols=None, ids=(1, 5, 23, 7, 2))
>>> utterance.ids = (1,)
Traceback (most recent call last):
    ...
dataclasses.FrozenInstanceError: cannot assign to field 'ids'

```

It has eight fields:

| Field | Value |
|-------|-------|
| `text` | The text of the chunk of this engine call. `""` when the text of the previous utterance covers this chunk, and `None` when it is unknown |
| `symbols` | The phonemes or characters that the tokenizer read. `None` for an engine that reads text, such as Pocket TTS. Its adapter makes the IDs from the text |
| `ids` | The token IDs |
| `streams` | Values that some phonemizers give for each ID, such as `language_ids` from Shami |
| `params` | Values that the engine adapter learned from the text of this utterance. They join the request parameters of the engine call |
| `language_id` | The language ID that `prepare()` chose for the text. A call that names a language overrides it. `None` for an utterance that you build yourself, for a voice with no language map, and for phonemic input with no `config.language` |
| `ends_paragraph` | `True` when a paragraph of the text, or the text itself, ends with this utterance. `False` for an engine that cuts the text itself |
| `continues` | `True` when the engine reads one sentence in several calls and this utterance is not the first part |

`render()` runs the engine and then does the same audio steps as `synthesize()`: level,
volume, clip, voice conversion and super-resolution. It always returns one `AudioChunk`.
Use `render(utterance, config, alignments=True)` to get the durations of the phonemes in the
chunk.

The two steps let you do work between them. For example, you can keep the utterances of a
text and render them again with another speaker or another length scale. The text settings
of `SynthesisConfig` (diacritics, phonetic spellings, input alphabet, chunk) apply in
`prepare()`, and the engine and audio settings apply in `render()`. The exception is `audio.pauses`:
`render()` [does not apply it](#pauses).

`phonemize()` gives the phonemes of a text with no diacritizer, one list for each sentence.
It accepts an optional `lang`, so that a cloning reference can be phonemized in its own
language. `voice.tokenizer.tokenize(phonemes)` turns one such list into token IDs.

## Common problems

`list-voices` prints `No voices found in cache. Run 'update-cache' first.` when the catalog
is empty. Run `phoonnx-voices update-cache`, or call `manager.merge_default_voices()` in
Python. `download` does not need the catalog: when the id is not in the catalog, `download`
looks it up in the bundled index files.

`download` prints `Error: Voice ID '...' not found.` for an id that no index file holds.
Copy the exact id from `phoonnx-voices list-available`.

A partial download of a model fails to load. Run `download` again to complete it.

With no network, a voice that is not in the cache stops with `LocalEntryNotFoundError`.
Download the voice while the machine is online. See [Use phoonnx offline](offline.md).

[Errors you may see](installation.md#errors-you-may-see) lists the Python errors for a missing
extra, an unknown voice id, a language with no voice, and a voice that is not downloaded.

---

[← Installation](installation.md) · [Home](index.md) · [Voice manager →](voice_manager.md)
