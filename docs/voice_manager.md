# Voice manager

<!-- agent-hint
covers: how to find the voices for a language, which extra each voice needs, how large its download is, how to hear it first, and how to list, look up, download and load voices from Python with TTSModelManager and TTSModelInfo
source: phoonnx/model_manager.py:TTSModelManager, phoonnx/model_manager.py:TTSModelInfo, phoonnx/voice_index/*.json, phoonnx/cli.py:voices_for_lang, phoonnx/model_manager.py:TTSModelManager.get_lang_voices, phoonnx/model_manager.py:TTSModelInfo.disk_size, pyproject.toml, phoonnx/tokenizer.py, phoonnx/engines/vocoders/griffinlim.py, scripts/index_licenses.py
generated: no
verify: XDG_CACHE_HOME=.venv/verify-cache HF_HUB_OFFLINE=1 .venv/bin/python -c "import re, sys, tomllib; from phoonnx.model_manager import TTSModelManager; m = TTSModelManager(); m.merge_default_voices(); q = chr(96); names = lambda s: re.findall(q + '([^' + q + ']+)' + q, s); x = tomllib.load(open('pyproject.toml', 'rb'))['project']['optional-dependencies']; p = open('docs/voice_manager.md').read().split(chr(10) + '-' + '->', 1)[1]; sec = lambda a, b: [l.split('|')[1:-1] for l in p.split(a, 1)[1].split(b, 1)[0].splitlines() if l.startswith('| ' + q)]; prow = sec('## 2.', '## 3.'); erow = sec('## 3.', '## 4.'); ptypes = {n for r in prow for n in names(r[0])}; extras = [e for r in prow for e in names(r[1]) if e not in x]; engines = {names(r[0])[0] for r in erow}; wrong = [names(r[1])[0] for r in erow if m.voices.get(names(r[1])[0]) is None or m.voices[names(r[1])[0]].engine.value != names(r[0])[0]]; pt = {v.phoneme_type.name for v in m.all_voices if v.phoneme_type}; en = {v.engine.value for v in m.all_voices}; bad = [ptypes ^ pt, engines ^ en, extras, wrong]; print(bad); sys.exit(1 if any(bad) else 0)" && diff <(XDG_CACHE_HOME=.venv/verify-cache HF_HUB_OFFLINE=1 .venv/bin/phoonnx-voices update-cache | sed -E 's/(: |^Found )[0-9]+/\1.../') <(sed -n '/^\$ phoonnx-voices update-cache$/,/^\x60\x60\x60$/{//!p}' docs/voice_manager.md) && [ $(sed -n '/^\$ phoonnx-voices list-voices --lang pt-PT$/,/^\x60\x60\x60$/{//!p}' docs/voice_manager.md | wc -l) -gt 3 ] && ! grep -vxF -e '...' -f <(XDG_CACHE_HOME=.venv/verify-cache HF_HUB_OFFLINE=1 .venv/bin/phoonnx-voices list-voices --lang pt-PT | sed -E 's/(: |^Found )[0-9]+/\1.../') <(sed -n '/^\$ phoonnx-voices list-voices --lang pt-PT$/,/^\x60\x60\x60$/{//!p}' docs/voice_manager.md) && [ $(sed -n '/^\$ phoonnx-voices list-voices --lang en-AU$/,/^\x60\x60\x60$/{//!p}' docs/voice_manager.md | wc -l) -gt 3 ] && ! grep -vxF -e '...' -f <(XDG_CACHE_HOME=.venv/verify-cache HF_HUB_OFFLINE=1 .venv/bin/phoonnx-voices list-voices --lang en-AU | sed -E 's/(: |^Found )[0-9]+/\1.../') <(sed -n '/^\$ phoonnx-voices list-voices --lang en-AU$/,/^\x60\x60\x60$/{//!p}' docs/voice_manager.md) && XDG_CACHE_HOME=.venv/verify-cache HF_HUB_OFFLINE=1 .venv/bin/python -m doctest -o ELLIPSIS -o NORMALIZE_WHITESPACE docs/voice_manager.md
see: installation.md, precision.md, offline.md, cli.md
-->

This page helps you pick a voice for your language. It shows how to list the voices, what each voice needs installed, how large its download is, and how to hear it before you decide.

The numbered steps use the `phoonnx-voices` command and the base install from the [Usage guide](usage.md#1-install).

The sections from [Where voices come from](#where-voices-come-from) show how to find, download and load voices from Python. They are for developers who use phoonnx as a library.

`TTSModelManager` holds the voice catalog. The catalog comes from voice index files inside the package, so listing the voices needs no network.

## 1. List the voices for your language

Fill the local catalog:

```
$ phoonnx-voices update-cache
Clearing local voice cache...
Loading bundled voice indexes...

Cache updated successfully!
Total voices available: ...
Total languages supported: ...
```

The last two lines give the number of voices and language tags in the bundled index.

Then list the voices for a language tag. The list starts like this:

```
$ phoonnx-voices list-voices --lang pt-PT

Found ... voices for language 'pt-PT':
* OpenVoiceOS/phoonnx_pt-PT_miro_unicode (pt-PT)
* OpenVoiceOS/phoonnx_pt-PT_dii_tugaphone (pt-PT)
* TigreGotico/IberianVITS_dii_o2i (pt-PT)
* TigreGotico/phoonnx_pt-multilect_dii_tugaphone (pt-PT)
* OpenVoiceOS/pipertts_pt-PT_miro (pt-PT)
* OpenVoiceOS/pipertts_pt-PT_dii (pt-PT)
* piper/pt_PT-tugão-medium (pt-PT)
...
```

The tag decides which voices you see:

| Tag | Result |
|---|---|
| A tag with a region, `pt-PT` | The voices of that region only. A voice with the tag `pt` and no region counts as `pt-PT`, the default region of Portuguese. |
| A tag with no region, `pt` | The voices of every region, nearest first. |
| A region that has no voice, `en-AU` | The voices of the nearest regions, nearest first. |
| An Arabic tag with a region, `ar-EG` | The Arabic voices, nearest first. A dialect voice of that region, such as Egyptian Arabic (`arz-EG`), ranks as a voice of that region. |
| `ar` | The Arabic voices of every region, nearest first. A dialect voice (`arz-EG`) answers only its own region or its own dialect tag. |

The `en-AU` list starts with British English, because the default region of English is `en-GB`:

```
$ phoonnx-voices list-voices --lang en-AU

Found ... voices for language 'en-AU':
* OpenVoiceOS/pipertts_en-GB_miro (en-GB)
* OpenVoiceOS/pipertts_en-GB_dii (en-GB)
* facebook/mms-tts-eng-English (en)
...
```

Voices at the same distance keep the order of the bundled index files. The OpenVoiceOS voices come first.

## 2. Read what the voice needs

Add `--verbose` to see the engine and the phonemizer of each voice:

```
$ phoonnx-voices list-voices --verbose | grep -A6 'ID:          OpenVoiceOS/phoonnx_pt-PT_dii_tugaphone'
  ID:          OpenVoiceOS/phoonnx_pt-PT_dii_tugaphone
  Language:    pt-PT
  Engine:      phoonnx
  Phoneme Type: Phonemizer.TUGAPHONE
  Model URL:   https://huggingface.co/TigreGotico/phoonnx_pt-PT_dii_tugaphone/resolve/1c5c4006b20d2e84edfbca42c8fb4bfbddcf6693/model.onnx
  Config URL:  https://huggingface.co/TigreGotico/phoonnx_pt-PT_dii_tugaphone/resolve/1c5c4006b20d2e84edfbca42c8fb4bfbddcf6693/config.json
----------------------------------------
```

The `Phoneme Type` line tells you which extra the phonemizer needs. The table lists each phoneme type in the index:

| Phoneme Type | Extra to install |
|---|---|
| `UNICODE` | none |
| `GRAPHEMES` | none |
| `ESPEAK` | `espeak` |
| `MISAKI_ZH`, `MISAKI_EN`, `MISAKI_JA` | `zh`, `en`, `ja` |
| `GRUUT` | the language extra, for example `de` |
| `COTOVIA` | `gl` |
| `AHOTTS` | `eu` |
| `F5TTS_CHAR`, `F5TTS_PINYIN` | none |
| `TUGAPHONE` | `pt` |
| `EPITRAN` | the language extra, for example `yo` |
| `GORUUT` | `all` |
| `MANTOQ` | `ar` |
| `VOSK` | none |
| `ORTHOGRAPHY2IPA` | `o2i` |
| `PHONIKUD` | `he` |
| `SHAMI` | none |
| `MATOUB_KAB` | none |
| `PAWP` | `espeak` |
| `TINY_VANYA` | `espeak` |

`none` means that the phonemizer needs no extra. The engine of a voice can need a package.
These voices have a phoneme type with no extra, and their engine needs a package:

| Voices | The engine needs |
| :--- | :--- |
| The Indic Parler voices | the `indic-parler` extra |
| The voices `coqui-it-mai_female-glow-tts` and `coqui-it-mai_male-glow-tts` | `librosa` |
| The OuteTTS voices | `scipy`, which the `cloning` extra installs |
| The NeuTTS voices | the `espeak` extra |
| The voice `libratts/maya/ja` | the `ja` extra |

To count the voices of one type, filter the verbose list. For example, `phoonnx-voices list-voices --verbose | grep -c 'Phonemizer.ESPEAK$'` counts the eSpeak voices.

A voice that shows `None` names its phonemizer in its own config file.

A voice that needs a missing extra stops at load with an `ImportError`. The message names the package. [Installation](installation.md#errors-you-may-see) shows these errors and the fix for each one.

Some voices clone a speaker and need a reference clip. For those voices, `--verbose` adds the line `Requires reference: yes (needs a SynthesisConfig.reference / a style path)`. These are the Chatterbox voices and the zero-shot BSC StyleTTS2 voices, such as `bsc/es-styletts2`. To list them, run `phoonnx-voices list-voices --verbose | grep -B6 'Requires reference' | grep 'ID:'`. See [Voice cloning](cloning.md).

## 3. Check the download size

The engine of a voice sets the size of its download. The table gives the download of one voice of each engine family, read from the Hugging Face Hub. Voices of one family share some files, so a second voice of the same family downloads less.

| Engine | Example voice | Download |
|---|---|---|
| `transformers` | `facebook/mms-tts-abi-Abidji` | 114 MB |
| `omnivoice` | `omnivoice/aae` | 3204 MB |
| `supertonic` | `supertonic/F1/en` | 399 MB |
| `piper` | `OpenVoiceOS/pipertts_en-GB_miro` | 64 MB |
| `styletts2` | `ddatt/en-styletts2` | 330 MB |
| `pockettts` | `pockettts/en/alba` | 446 MB |
| `coqui` | `proxectonos/brais` | 132 MB |
| `glowtts` | `larynx/de-de-eva_k-glow_tts` | 120 MB |
| `chatterbox` | `chatterbox/base/en` | 1548 MB |
| `mimic3` | `mimic3/af_ZA/google-nwu_low` | 76 MB |
| `indic_parler` | `indic_parler/amit/as` | 5183 MB |
| `magpie` | `magpie/Aria/ar` | 1476 MB |
| `arktts` | `arktts/zortzi-maider/eu` | 1501 MB |
| `phoonnx` | `OpenVoiceOS/phoonnx_oc_miro_unicode` | 63 MB |
| `outetts` | `outetts/0.6B/en` | 2649 MB |
| `mosstts` | `mosstts/nano/zh` | 762 MB |
| `f5tts` | `f5tts/v1-base` | 1453 MB |
| `qwen3tts` | `qwen3tts/vivian/zh` | 4417 MB |
| `libratts` | `libratts/nina/en` | 1754 MB |
| `matcha` | `proxectonos/icia-matcha-phonemes` | 131 MB |
| `neutts` | `neutts/akiti/twi/abena` | 1307 MB |
| `orpheus` | `orpheus/canopylabs/en/tara` | 13339 MB |
| `mixertts` | `nipponjo/mixer-tts-ljspeech-80` | 61 MB |
| `fastpitch` | `nipponjo/tts-arabic-fastpitch` | 244 MB |
| `sparktts` | `sparktts/female/en` | 3432 MB |
| `llasa` | `llasa/HKUST/en/en_female_a` | 6275 MB |
| `optispeech` | `hf_community/mush42/optispeech-lightspeech-en-us-emily` | 40 MB |
| `vosk` | `vosk/tamara` | 171 MB |
| `shami` | `Tushe/shami-tts` | 113 MB |
| `rapido` | `edwixx/pt-BR-rapido` | 267 MB |
| `pawp` | `pawp-tts-300k/en` | 1 MB |
| `tinyvoca` | `tiny-vanya/M1/ru` | 154 MB |
| `xvits` | `fdemelo/x-vits` | 113 MB |

`scripts/download_sizes.py` writes these sizes to `docs/data/download_sizes.json` from the pinned files of each voice, and `tests/docs/test_docs_verify.py` compares the table with that file.

The download size is also a guide to the memory that the loaded voice takes, because the weights fill most of both. Some large voices have smaller int8 files. See [Precision variants](precision.md).

## 4. Hear the voices before you decide

Speak the same sentence with each voice on your short list. This script writes one WAV file for each voice and prints what it loaded. The second voice uses eSpeak, so install the `espeak` extra first.

```python
import wave
from phoonnx.model_manager import TTSModelManager

manager = TTSModelManager()
manager.load()
manager.merge_default_voices()

sentence = "Olá, isto é um teste."
for voice_id in ["OpenVoiceOS/phoonnx_pt-PT_miro_unicode", "OpenVoiceOS/pipertts_pt-PT_miro"]:
    info = manager.voices[voice_id]
    voice = info.load()
    out = voice_id.split("/")[-1] + ".wav"
    with wave.open(out, "wb") as wav_file:
        voice.synthesize_wav(sentence, wav_file)
    print(f"{out}: {info.engine.value}, {info.phoneme_type.value}, {info.disk_size() / 1e6:.0f} MB")
```

```
phoonnx_pt-PT_miro_unicode.wav: phoonnx, unicode, 63 MB
pipertts_pt-PT_miro.wav: piper, espeak, 64 MB
```

The first load of each voice downloads it. Play the WAV files and keep the voice you like.

To see voices that the base install runs, filter on the phoneme type. This filter keeps the
`unicode` and `graphemes` voices. It drops the other types that need no extra. It can keep a
voice whose engine needs a package (see [step 2](#2-read-what-the-voice-needs)). This step
reads the catalog only, so it downloads nothing:

```python
>>> from phoonnx.model_manager import TTSModelManager
>>> manager = TTSModelManager()
>>> manager.merge_default_voices()
>>> base = [info.voice_id for info in manager.get_lang_voices("pt-PT")
...         if info.lang == "pt-PT" and info.phoneme_type and info.phoneme_type.value in ("unicode", "graphemes")]
>>> "OpenVoiceOS/phoonnx_pt-PT_miro_unicode" in base, "chatterbox/multilingual/pt" in base
(True, True)

```

`base` holds the `pt-PT` voices of these two types. Print it to see them all. The small `phoonnx` voice is one of them. The list also holds large voices from step 3, such as the Chatterbox voice, which also needs a reference clip.

## Where voices come from

`merge_default_voices()` loads the bundled `phoonnx/voice_index/*.json` files, one file per
source. It fetches nothing from the network. The package holds 43 sources:

```python
>>> from phoonnx.model_manager import TTSModelManager
>>> sorted((path.stem for path in TTSModelManager.voice_index_files()), key=str.lower)
['arktts', 'BSC', 'chatterbox', 'coqui_community', 'coqui_vits', 'f5tts', 'fastpitch',
 'ghananlp', 'glowtts', 'indic_parler', 'inflect', 'libratts', 'llasa', 'magpie', 'mimic3', 'mixertts',
 'MMS', 'mosstts', 'neurlang', 'neutts', 'omnivoice', 'optispeech', 'orpheus', 'outetts',
 'OVOS', 'parlertts', 'pawp', 'phonikud', 'piper', 'piper_community', 'pockettts', 'proxectonos',
 'qwen3tts', 'rapido', 'shami', 'sparktts', 'styletts2', 'supertonic', 'tinyvoca',
 'transformers_community', 'vits2', 'vosk', 'xvits']

```

`phoonnx-voices list-available` prints the voice ids of each source.

Each JSON entry becomes a `TTSModelInfo`. phoonnx fetches the model, config and vocoder
files of a voice only when you download it, load it or read its `config`.

## Load the catalog

```python
>>> from phoonnx.model_manager import TTSModelManager
>>> manager = TTSModelManager()
>>> manager.load()                  # read the catalog file into memory
>>> manager.merge_default_voices()  # merge the bundled voice indexes in
>>> "OpenVoiceOS/phoonnx_pt-PT_miro_unicode" in manager.voices
True

```

`TTSModelManager(cache_path=...)` sets the location of the catalog file. By default the
catalog is `phoonnx/voices.json` in the XDG cache directory, which is
`~/.cache/phoonnx/voices.json` on most Linux systems.

### List the voices

```python
>>> for voice in manager.all_voices[:2]:
...     print(voice.voice_id, voice.lang)
OpenVoiceOS/phoonnx_oc_miro_unicode oc-FR
OpenVoiceOS/phoonnx_oc_dii_unicode oc-FR
>>> pt_voices = manager.get_lang_voices("pt-PT")  # the voices for a language, nearest first
>>> pt_voices[0].voice_id
'OpenVoiceOS/phoonnx_pt-PT_miro_unicode'
>>> "pt-PT" in manager.supported_langs           # the language codes of the catalog
True

```

`get_lang_voices("pt-PT")` gives every Portuguese voice, nearest first. A voice with the tag
`pt` is as near as a `pt-PT` voice. The `phoonnx-voices list-voices --lang pt-PT` command
keeps the `pt-PT` voices and the `pt` voices.

### Multi-language voices

A voice that speaks more than one language has the field `langs` in its index entry. The list
holds every language of the voice, and `lang` is its first item. Each item is a key of the
`lang_id_map` of the voice config. `get_lang_voices` and `supported_langs` use every item of the
list. At an equal distance, a voice comes after the voices whose `lang` is the language of the
request:

```python
>>> [v.voice_id for v in manager.get_lang_voices("mwl")]
['TigreGotico/IberianVITS_dii_o2i']

```

The OVOS plugin then tells the voice the language of the call, and the voice picks the language id
and the phonemizer of that language. A call that names no language gives a voice with `langs` the
plugin language. A voice without `langs` keeps its own language.

A near form of a language of the voice gets the id of that language: `es-MX` gets the id of
`es-CO`. The section [Language codes](configuration.md#language-codes) gives the rule. A call that
names a language that the voice does not speak gives a `ValueError` that lists the languages of
the voice. OVOS sends the session language with each utterance, so it then uses the fallback TTS.
With no fallback TTS set, the utterance is not spoken.

### List without the catalog

`get_available_voice_ids_by_source()` reads the bundled index files directly. It builds no
`TTSModelInfo` and reads no network. It returns a `{source: [voice_id, ...]}` mapping, with
each source name in lowercase. Use it for a quick list of what is available before you
download anything:

```python
>>> by_source = manager.get_available_voice_ids_by_source()
>>> len(by_source), "OpenVoiceOS/phoonnx_an_dii_unicode" in by_source["ovos"]
(43, True)

```

### Get one voice

```python
>>> voice_info = manager.voices["OpenVoiceOS/phoonnx_eu-ES_dii_espeak"]
>>> voice_info.engine.value, voice_info.phoneme_type.value
('phoonnx', 'espeak')

```

An id that is not in the catalog raises `UnknownVoice`, a `KeyError`. `manager.get_voice(voice_id)`
gives `None` instead.

### Download one voice

`download_voice_by_id(voice_id)` downloads every file of one voice. It looks the id up in
the catalog first, then in the bundled indexes, so it works before you load the catalog. It
returns `True` when it finds the voice, and `False` when the id is unknown:

```python
manager.download_voice_by_id("OpenVoiceOS/phoonnx_es-ES_dii_espeak")
```

### Load a voice for inference

```python
voice_info = manager.voices["OpenVoiceOS/phoonnx_ar_miro_espeak_V2"]
tts_voice = voice_info.load()   # downloads the model if it is not cached, returns a TTSVoice

# optional: set the ONNX Runtime execution providers
tts_voice = voice_info.load(providers=["ROCMExecutionProvider", "CPUExecutionProvider"])
```

This Arabic voice uses the eSpeak phonemizer, so it needs `pip install --pre "phoonnx[espeak]"`.

Some voices also have int8 files, which are smaller and run faster on a CPU. Load them with
`precision`:

```python
# Pocket TTS needs no extra
tts_voice = manager.voices["pockettts/it/alba"].load(precision="int8")
```

`precision` is `auto` (the default), `int8` or `full`. A voice with no int8 files raises
`PrecisionUnavailable` for `precision="int8"`. See [Precision variants](precision.md).

## Update the catalog file

`merge_default_voices(store=True)` merges the bundled indexes and writes the result to the
catalog file. The `phoonnx-voices update-cache` command calls it:

```python
manager = TTSModelManager()
manager.clear()                          # optional: empty the catalog first
manager.merge_default_voices(store=True) # merge the bundled indexes and write the file
```

`clear()` empties the catalog in memory and in the storage object, but it does not write the
file. The file changes when `save()` or `merge_default_voices(store=True)` writes the catalog.
`load()` reads the file.

## Where the voice files go

phoonnx does not keep voice files in a folder of its own. It fetches them with
`huggingface_hub` and uses them where the hub client puts them: the shared Hugging Face hub
cache. That is `~/.cache/huggingface/hub/` by default. `HF_HUB_CACHE` names a different
folder. If only `HF_HOME` is set, the cache is `$HF_HOME/hub`. A file that many voices name, or that another program already
downloaded, is stored once.

The hub client puts each file in the snapshot folder of its repository and commit. The model
file, config, tokenizer files, vocoder and other graphs of one voice can thus be in more than
one folder.

A voice in a private Hugging Face repository needs the environment variable `HF_TOKEN`.
The hub client reads it.

A voice whose URL is not a Hugging Face file URL, such as a self-hosted voice, gets a
private copy under the hub cache. Other programs do not share that copy.

`TTSModelInfo.voice_path` gives the folder that holds the main graph of the voice: the hub
snapshot folder, or the private-copy folder for a URL that is not on the Hub. Getting the
path downloads the model. The file names in the folder change from voice to voice, so load a
voice with `load()`, not by file name.

The catalog file holds only the voice index. It holds no model files.

## TTSModelInfo

Each voice in the catalog is a `TTSModelInfo` dataclass. It holds the URLs and the metadata
of one voice, and it reads the `VoiceConfig` of the voice on first access.

A `TTSModelInfo` can also describe a voice that is not in the index. This one points at the
files of an index voice:

```python
from phoonnx.model_manager import TTSModelInfo

base = "https://huggingface.co/OpenVoiceOS/phoonnx_pt-PT_miro_unicode/resolve/aec14a0428e6b67a47eb54b2baa4a604d42c0063"
info = TTSModelInfo(
    voice_id="my-copy-of-miro",
    lang="pt-PT",
    model_url=f"{base}/miro_pt-PT.onnx",
    config_url=f"{base}/phoonnx.json",
    engine="phoonnx",  # optional override
)

print(info.config.sample_rate)   # the VoiceConfig, read on first access
print(info.download_model().name)
voice = info.load()
print(type(voice).__name__)
```

```
22050
miro_pt-PT.onnx
TTSVoice
```

The methods and properties that you use most are `config` (the `VoiceConfig`, read on first
access), `voice_path`, `download_model()`, `download_vocoder()`, `download_all()`,
`load(providers=None, precision=None, threads=None)`, `disk_size()` and
`with_precision(precision)`. `download_all()` downloads the model, the config, the tokenizer
files and every vocoder, style, speaker encoder and auxiliary graph. `with_precision()` gives
the entry with the files that a precision loads.

### Hub revisions in the bundled index

Each Hugging Face URL in a bundled index file names a commit sha, never a branch:
`https://huggingface.co/<repo>/resolve/<40-hex sha>/<path>`. An installed phoonnx loads the
files of that commit. The index schema check rejects a Hub URL that names a branch or a tag.
[Use phoonnx offline](offline.md#why-a-cached-voice-keeps-working-after-an-upgrade) shows what
happens when the cache holds another commit of the voice.

### Fields

`TTSModelInfo` has 34 fields:

```python
>>> from dataclasses import fields
>>> from phoonnx.model_manager import TTSModelInfo
>>> len(fields(TTSModelInfo))
34

```

The table lists the fields that you use most. Many of them apply only to some engine
families. See [Engine architecture](engines.md), [Voice cloning](cloning.md) and
[Vocoders](vocoders.md).

| Field | Type | Description |
|-------|------|-------------|
| `voice_id` | `str` | Unique identifier |
| `lang` | `str` | BCP-47 language tag, for example `en-US`. The index value wins over the source config, which can lack the tag or hold a wrong one. |
| `langs` | `list` \| `None` | Every language of a multi-language voice, `lang` first. Unset for a voice that speaks only `lang`. See [Multi-language voices](#multi-language-voices). |
| `model_url` | `str` | URL to the primary `.onnx` file |
| `config_url` | `str` \| `None` | URL to the JSON config. A voice that ships only `tokens.txt` needs a config that states its [sample rate](configuration.md#the-sample-rate), `phoneme_type` and `alphabet`. |
| `vocab_url` | `str` \| `None` | URL to `vocab.json` (Transformers style) |
| `tokens_url` | `str` \| `None` | URL to `tokens.txt` (Mimic3/Sherpa style) |
| `tokenizer_config_url` | `str` \| `None` | Transformers tokenizer config, or the Chatterbox BPE `tokenizer.json` |
| `phoneme_type` | `PhonemeType` \| `None` | Phonemizer type. A voice with a `config_url` reads it from its config, and the index value is for search only. A voice with no config reads it here. |
| `alphabet` | `Alphabet` \| `None` | Phoneme alphabet. The same rule as `phoneme_type` applies. |
| `engine` | `Engine` \| `None` | TTS engine the voice was trained with |
| `keep_punctuation` | `bool` \| `None` | `true` for a model trained with clause punctuation whose config does not say so, as the Kokoro voices. Without it, such a voice reads a question as a statement and no comma as a pause. A config that states `keep_punctuation` wins. Do not set it when the text cleaner of the training changed a mark, as the Coqui cleaners that write `:` and `;` as `,`: the model did not learn the id of that mark. |
| `vocoder_url` | `str` \| `None` | Separate vocoder ONNX (two-stage engines) |
| `vocoder_config_url` | `str` \| `None` | Vocoder `vocoder.json` parameters |
| `vocoder_type` | `str` \| `None` | Vocoder implementation (`vocos`, `wavenext`, `hifigan`, `melgan`, `raw`, `griffinlim`) |
| `style_url` | `str` \| `None` | Per-voice StyleTTS2/Kokoro style embedding |
| `dictionary_url` | `str` \| `None` | Vosk pronunciation dictionary (word → phonemes), downloaded as the voice's `phonemizer_model` |
| `speaker_encoder_url` / `speaker_encoder_type` | `str` \| `None` | Cloning speaker-encoder ONNX (reference audio → d-vector) |
| `aux_model_urls` | `dict` \| `None` | The other graphs and files of a multi-graph engine, keyed by the engine parameter that receives the local path. Examples are the F5-TTS graphs, the SuperTonic graphs and `tts.json`, and the MOSS-TTS-Nano graphs with their `.data` weight files. |
| `engine_options` | `dict` \| `None` | Per-voice engine settings that are not files, merged into `engine_params` as they are, for example the NeuTTS `voice` preset name |
| `display_name` | `str` \| `None` | Name for UIs and the CLI. It can hold `{engine}` and `{phoneme_type}` placeholders. |
| `vocab_override` | `dict` \| `None` | Custom token-to-ID mapping |
| `precision` | `str` \| `None` | `int8` for an entry that has only int8 files, unset for full files |
| `variants` | `dict` \| `None` | `{"int8": {...}}`: the URL fields of the int8 files that differ, and `"auto": true` when `auto` may pick them |
| `license` | `str` \| `None` | The licence of the voice. See [Licence fields](#licence-fields). |
| `license_source` | `str` \| `None` | The http(s) URL of the model card or licence file that states the licence |

### Licence fields

An entry can state the licence of the voice in two optional fields. One licence applies to the full entry: the model, the vocoder and the training data.

- `license` is one of these SPDX licence ids: `MIT`, `Apache-2.0`, `GPL-3.0-only`, `GPL-3.0-or-later`, `LGPL-3.0-only`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, `CC-BY-NC-4.0`, `CC-BY-SA-4.0`, `CC-BY-NC-SA-4.0`, `CC-BY-NC-ND-4.0`, `CC-BY-3.0`, `GPL-2.0-only` or `Unlicense`.
- Use the value `other` for a licence that is not in this list. Then `license_source` must name the licence text. For example, a voice under an OpenRAIL licence uses `other`, because OpenRAIL is a family of licences with no SPDX id.
- `license_source` is the http(s) URL of the model card or the licence file. It must have a host and no whitespace.
- A `license_source` with no `license` is not valid, because a source says nothing without a licence.

The index schema (`phoonnx.index_schema`) rejects each value that breaks these rules. An entry with no licence fields is valid.

#### Licence report

The file `docs/data/index_licenses_report.json` has one record for each Hub repo of the index. The key of a record is the repo id. All entries of one repo share its record. The proposal comes from the `license` tag of the model card of the repo. The report does not change the index.

- `license` is the allowed value for the Hub tag. A tag that has no SPDX id in the list gives `other`.
- `raw_tag` is the Hub tag as the model card states it.
- A record does not store `license_source`. The source of a proposal is the model card URL, `https://huggingface.co/<repo>`. An entry of the index can name a different source.
- A repo gets no proposal when it has no tag, when the Hub refuses the request, or when the request fails twice. Then `reason` holds `no tag`, the HTTP status or the network error.

To make the report again, run this command from the repo root:

```bash
python scripts/index_licenses.py
```

The script sends one anonymous request for each Hub repo and reads no model file. It waits when the Hub rate limit stops it.

`python scripts/index_licenses.py --remap` computes each `license` in the report again from its `raw_tag`, with no Hub request. `python scripts/index_licenses.py --apply` writes the `license` of the report, and the model card URL as `license_source`, into each index entry that has a proposal and no `license`. The value is the tag of the Hub model card, as the uploader states it. It is not a legal review.

---

[← Usage guide](usage.md) · [Home](index.md) · [CLI reference →](cli.md)
