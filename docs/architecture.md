# Architecture

<!-- agent-hint
covers: how text becomes audio in phoonnx, which component owns each step, and where the extension points are
source: phoonnx/voice.py:TTSVoice (prepare, render, synthesize, frontend), phoonnx/reading.py:read_utterances, phoonnx/phonemic.py:inline_blocks, phoonnx/closest_symbol.py:ClosestSymbols, phoonnx/request.py:build_request, phoonnx/settings.py:call_settings, phoonnx/postprocess.py:level_engine_audio, phoonnx/loading.py:open_session, phoonnx/formats/registry.py, phoonnx/ssml/render.py:Renderer, phoonnx/config.py:voice_frontend, phoonnx/encoders.py, phoonnx/tokenizer.py:TTSTokenizer, phoonnx/engines/__init__.py:detect_engine, phoonnx/engines/vocoders/, phoonnx/model_manager.py, phoonnx/downloads.py, phoonnx/audio.py:write_wav
generated: no
verify: .venv/bin/python -m doctest -o ELLIPSIS -o NORMALIZE_WHITESPACE docs/architecture.md
see: engines.md, phonemizers.md, vocoders.md, api.md
-->

This page explains how a string of text becomes audio inside phoonnx. It is for contributors and advanced users, and it names the component that owns each step and the place to add a phonemizer, an engine or a vocoder.

## The synthesis pipeline

`TTSVoice` in `phoonnx/voice.py` runs the text front end and gives everything that is specific to one ONNX model to an engine adapter. The same class serves a VITS voice with one graph and a flow-matching voice with many graphs.

```mermaid
flowchart TD
    T[Input text] --> PS[Phonetic spellings<br/>word-level overrides]
    PS --> P[scriptconv TextFrontend<br/>blocks, normalize, sentences,<br/>diacritize, phonemizer]
    P --> TK[Tokenizer<br/>phonemes / graphemes to IDs]
    TK --> A[Engine adapter<br/>build feed dict]
    A --> S[(ONNX Runtime session<br/>+ auxiliary graphs)]
    S --> AU[Adapter parses outputs]
    AU --> N[Normalize + volume + clip]
    N --> C[AudioChunk per sentence]
```

`TTSVoice.synthesize` has two public steps. `TTSVoice.prepare` does steps 1 to 3 below. It yields one `Utterance` for each engine call, with the text, the symbols, the token ids, the side streams and the parameters. `TTSVoice.render` does steps 4 and 5 for one `Utterance` and returns one `AudioChunk`. `synthesize` renders each utterance when `prepare` yields it, so the first sentence becomes audio before the second sentence is phonemized. For SSML, `TTSVoice.synthesize_ssml` reads the document with `parse_ssml` (`phoonnx/ssml/`), and `Renderer.chunks` — `phoonnx/ssml/render.py` makes the audio of each piece. See [SSML](ssml.md).

1. **Phonetic spellings.** When `SynthesisConfig.phonetic_spellings` is set, phoonnx replaces words in the raw text. This is [the spellings step of scriptconv](https://github.com/TigreGotico/scriptconv/blob/dev/docs/spellings.md). The rows come from the `<lang>.txt` files of the directory that `PHOONNX_PHONETIC_SPELLINGS_DIR` names (`PhoneticSpellings.from_lang` — `phoonnx/spellings.py`). phoonnx packages no table.
2. **Text front end.** `TTSVoice.frontend` is a scriptconv `TextFrontend` over the [phonemizer](phonemizers.md) of the voice. Before the front end, `inline_blocks` — `phoonnx/phonemic.py` converts the IPA of each inline `[[...]]` block to the alphabet of the voice, where `scriptconv` has a path. An ARPA voice keeps the IPA. For a voice that takes no symbols, it removes the blocks and logs a warning. The front end runs a fixed order. It splits out inline `[[...]]` blocks, normalizes the whole text, applies the text casing of the voice, and splits the text into sentences. For each sentence, it adds diacritics when the voice or the call asks for them, and then runs the phonemizer. The symbols of a block go into the output without a phonemizer. A `SynthesisConfig.stages.diacritize` value on the call wins. When the call does not set it, the voice config decides, so phoonnx never adds diacritics for a model that was trained without them. A text engine that reads through the front end gets the text after the same normalization and diacritics. LibraTTS does not use the front end for plain text: its `read_text` reads the text with its own rules (`LibraTTSAdapter.plan` — `phoonnx/engines/libratts.py`). Input in a phonemic alphabet (`SynthesisConfig.input_alphabet`) does not go through the front end. `read_utterances` — `phoonnx/reading.py` converts it to the alphabet of the voice. It gives the symbols to `encode_symbols` of the encoder.
3. **Encode.** The encoder of the voice (`TTSVoice.encoder`, from `phoonnx/encoders.py`) turns the front end output into integer ids. The adapter builds it in `make_encoder`. For a phoneme or grapheme engine, it is a `SymbolEncoder`: the `TTSTokenizer` maps each symbol to an id with the `phoneme_id_map` of the voice, and adds the blank, pad, start and end tokens that the voice config asks for. On an IPA voice, a phone that the voice cannot say reads as the closest phone that it can say (`ClosestSymbols.ids` — `phoonnx/closest_symbol.py`). For a text-token engine, such as Chatterbox, it is a `TextEncoder`: Chatterbox overrides `make_encoder`, and its BPE tokenizer reads each normalized chunk of the front end. An adapter that overrides only `encode_text` gets the whole text from `TextFrontend.prepare` and cuts it itself (`BaseOnnxAdapter.make_encoder` — `phoonnx/engines/base.py`). An adapter that sets `READS_TEXT` does not use the encoder for plain text: its `read_text` yields the utterances.
4. **Adapter synthesis.** `render` merges the engine parameters, and a later source wins: the adapter defaults, the `inference` scales of the voice config, the `engine_params` of the voice, the scales of the `SynthesisConfig` of the call, and its `extra`. Above the adapter defaults, a `None` is not set. `call_settings` — `phoonnx/settings.py` holds this order. `build_request` — `phoonnx/request.py` then sets the speed keys of the engine, the reference clip, `exaggeration`, `temperature` and `top_p` on top. It builds an `AdapterSynthesisRequest`, and `render` gives it to the engine adapter. The adapter runs the ONNX sessions and returns a float32 waveform.
5. **Post-processing.** When the call sets `audio.stretch_pace` and the engine takes its pace from a stretch, `pace_stretch` — `phoonnx/postprocess.py` gives the factor, and `time_stretch` — `phoonnx/audio_fx.py` stretches the waveform. The stretch writes silence for a NaN sample and full scale for an infinite sample. Then `level_engine_audio` — `phoonnx/postprocess.py` levels it. A waveform with NaN or infinite samples raises `NonFiniteAudioError`. phoonnx peak-normalizes the waveform or brings it to the `audio.target_loudness`, when the call asks for it. It then applies `audio.volume` and the `output_gain` of the adapter, and clips the waveform to `[-1, 1]`. Voice conversion and super-resolution run last, when the call asks for them. With `audio.pauses` set, `phoonnx/pauses.py` then makes the silence at each punctuation mark longer. The result is one `AudioChunk` per utterance. `phoonnx.audio.write_wav` writes a stream of chunks to a WAV file, and `synthesize_wav` and `synthesize_ssml_wav` use it.

Some phonemizers give a value for each symbol, beside the symbols, in the `streams` of each segment from `phonemize_segments`. The Shami phonemizer gives a language id, and dizione gives a stress value. Each stream reaches the engine as the request field of the same name, with one value per phoneme id:

```python
>>> from phoonnx.encoders import SIDE_STREAMS
>>> SIDE_STREAMS
('language_ids', 'stress')

```

The normalization of numbers, dates and units is `text2spoken.normalize`. It runs in the text front end, for grapheme and text-token engines too, before diacritization. Plain text for LibraTTS does not go through it. The other adapters that set `READS_TEXT`, PAWP-TTS and x-vits, read through the front end. Dataset [preprocessing](training/preprocess.md) builds its front end with the same function, `phoonnx.config.voice_frontend`, so training text matches inference text. A phonemizer that names `normalize` in its `owned_stages` normalizes its own input, and the front end skips the step for it.

## Engine selection

The loaders in `phoonnx/formats/` read the config of a voice (`build_voice_config`). `TTSVoice.load` opens the graph and selects the adapter in `open_session` — `phoonnx/loading.py`. A split voice that streams gets its streaming adapter from the `graphs_to_open` of its engine adapter (`VitsAdapter.graphs_to_open` — `phoonnx/engines/vits.py`, `VitsStreamingAdapter.graphs_to_open` — `phoonnx/engines/vits_streaming.py`). For every other voice, `detect_engine()` in `phoonnx/engines/__init__.py` selects the adapter, in this order:

1. If the voice config names a registered engine in `engine`, phoonnx uses that adapter. A training-only engine, `phonevits`, raises `ValueError`.
2. If not, `detect_engine()` asks the registered adapters in order of `detect_priority`, lowest first. It returns the first adapter whose `detect()` accepts the config and the ONNX session.
3. If no adapter accepts, phoonnx logs a warning and uses the VITS adapter.

The format names `phoonnx`, `piper`, `mimic3`, `coqui` and `transformers` are not registered engines. These voices get the VITS adapter from detection, or from the fallback in step 3:

```python
>>> from phoonnx.engines import detect_engine, list_engines
>>> formats = ("phoonnx", "piper", "mimic3", "coqui", "transformers")
>>> [name in list_engines() for name in formats]
[False, False, False, False, False]
>>> sorted({type(detect_engine(config={"engine": name})).__name__ for name in formats})
['VitsAdapter']

```

[Engine architecture](engines.md) describes the adapter registry. The [Configuration reference](configuration.md#engine-enum) lists each member of the `Engine` enum, and it describes how phoonnx detects the Piper, Mimic3, Coqui and Transformers config shapes.

## Two-stage engines and auxiliary graphs

Single-stage engines, such as VITS and its Piper, Mimic3 and Coqui variants, give a waveform. Two-stage engines, such as Matcha, GlowTTS, MixerTTS and FastPitch, give a mel spectrogram and use a separate vocoder ONNX graph. Cloning engines and multi-graph engines load more graphs. Examples are the speaker encoder of YourTTS, the style encoder of StyleTTS2, the text encoder of ZipVoice, the preprocess and decode graphs of F5-TTS, the four graphs of Chatterbox, and the four flow-matching graphs of SuperTonic.

The voice manager downloads these graphs with the main model and gives their local paths to the adapter in `engine_params`. Each auxiliary session runs on the execution providers of the voice. Read [Vocoders](vocoders.md) and the engine pages under [training/engines/](training/engines/matcha.md).

## Where the extension points live

| Concern | Owner | Registry or hook |
|---|---|---|
| A change of the text or the symbols of a call | `phoonnx/hooks.py`, run by `read_utterances` | [Hooks](hooks.md): the `phoonnx.hooks` entry-point group, or a callable |
| Text to phonemes | `scriptconv.frontend.TextFrontend` and `scriptconv.phonemizers` | `TTSVoice.frontend`, with the phonemizer from the scriptconv registry by `phoneme_type` |
| Phonemes to ids | `phoonnx/tokenizer.py` | `TTSTokenizer`, built from the voice config |
| Text or symbols to model input | `phoonnx/encoders.py` | `BaseOnnxAdapter.make_encoder` |
| Voice config formats | `phoonnx/formats/` | the `LOADERS` list in `registry.py` |
| Ids to audio | `phoonnx/engines/` | `register_engine(name, adapter_cls, detect_priority=...)` |
| Mel to waveform | `phoonnx/engines/vocoders/` | the vocoder registry: `vocoder_type`. When it is not set, `build_vocoder` detects the vocoder from the model, except for ZipVoice, which uses `vocos` |
| Voice discovery and download | `phoonnx/model_manager.py`, `phoonnx/downloads.py` | `TTSModelManager` and the bundled `voice_index/*.json` |

---

[← Indic Parler-TTS](training/engines/indic_parler.md) · [Home](index.md) · [Engine architecture →](engines.md)
