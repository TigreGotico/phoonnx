# Libra-TTS Engine

<!-- agent-hint
covers: which Libra-TTS voices and languages exist, what the three upstream graphs do, the frontend and the control parameters
source: phoonnx/engines/libratts.py, phoonnx/voice_index/libratts.json
generated: no
verify: .venv/bin/python -c "import re,sys,json; import phoonnx.engines.libratts as L; p=open('docs/training/engines/libratts.md').read().replace(chr(96),''); d={k:float(v) for k,v in re.findall(r'^\| ([a-z_]+) \| ([\d.]+) \| [A-Z]',p,re.M)}; idx=json.load(open('phoonnx/voice_index/libratts.json')); ids=re.findall(r'^\| (libratts/[a-z]+/[a-z]{2}) \|',p,re.M); sys.exit(0 if d==L.LibraTTSAdapter().default_params() and sorted(ids)==sorted(idx) else 1)"
see: qwen3tts.md, ../../engines.md
-->

This page shows how to use the Libra-TTS voices, with their languages, frontend and sampling parameters.

## What it is

Libra-TTS is distilled from Qwen3-TTS-12Hz-1.7B-CustomVoice. It keeps the Qwen3-TTS layout:

* The talker has 14 low-rank decoder layers and writes code group 0 of each 80 ms frame.
* The residual predictor has 5 decoder layers and writes code groups 1 to 15 of the same frame.
* The Qwen3-TTS 12.5 Hz codec decoder turns the 16 code groups into 24 kHz audio.

The model has 8 voices and reads 16 languages: en, zh, ja, ko, de, fr, es, it, pt, ru, ar, hi, pa, bn, ur and id. Each voice can speak each language.

phoonnx loads the three ONNX graphs that the author publishes in `Ekam/Libra-TTS`, with no conversion:

| File | What it does |
| --- | --- |
| `onnx/talker.onnx` | Reads the prompt ids, or the codes of one frame, with a KV cache. Gives the hidden state and the code-0 logits. |
| `onnx/predictor.onnx` | Reads one position of the residual predictor. Gives the logits of the next code group. |
| `onnx/decoder.onnx` | Decodes up to 8 frames with an explicit causal state. Gives the waveform and the next state. |

The voice also reads `config.json`, `tokenizer.json` and the `frontend/` files of the same commit.

## Voices

Voice ids have the form `libratts/<voice>/<language>`. The bundled index holds the 13 voice and language pairs of the samples on the model card:

| Voice id |
| --- |
| `libratts/aliya/ar` |
| `libratts/aliya/zh` |
| `libratts/bob/en` |
| `libratts/bob/pa` |
| `libratts/jon/es` |
| `libratts/maya/ja` |
| `libratts/nina/en` |
| `libratts/nina/fr` |
| `libratts/omar/de` |
| `libratts/omar/hi` |
| `libratts/sam/ko` |
| `libratts/sofia/en` |
| `libratts/sofia/pt` |

To use a voice in another language, set `language` in `SynthesisConfig.extra`:

```python
from phoonnx.config import SynthesisConfig
from phoonnx.model_manager import TTSModelManager

manager = TTSModelManager()
manager.merge_default_voices()
voice = manager.voices["libratts/jon/es"].load()
for chunk in voice.synthesize("Guten Morgen.", SynthesisConfig(extra={"language": "de"})):
    audio = chunk.audio_float_array
```

With `language` set to `auto`, the adapter selects the language of each sentence by its script. Latin script counts as English, so give the language of Latin-script text other than English.

## Frontend

The model reads written text, with numbers, dates and units. Three steps prepare the text that the written form does not make clear:

* English: names, brands and loanwords from `frontend/en_lexicon.tsv`, and abbreviations from `frontend/en_acronyms.txt`, become `/IPA/` hints. An abbreviation is spelled letter by letter only in mixed-case text.
* Chinese: a rare multi-character token from `frontend/zh_rare_tokens.json` becomes one token for each character.
* Japanese: each kanji and number word becomes its hiragana reading. This step needs `pyopenjtalk-plus`, from the `phoonnx[ja]` extra. Without it, Japanese text gives an `ImportError`.

Inline tags such as `<laugh>` and `<sigh>` are read where they stand. The `tags` list of `config.json` gives the tags that the model knows.

## Control parameters

Defaults come from the `sampling` block of `config.json`:

| Parameter | Default | What it does |
| --- | --- | --- |
| `temperature` | 0.5 | Code-0 sampling temperature |
| `top_k` | 50 | Code-0 top-k |
| `repetition_penalty` | 1.05 | Penalty over the code-0 tokens already used |
| `sub_temperature` | 0.5 | Residual-predictor temperature |
| `sub_top_k` | 50 | Residual-predictor top-k |

The adapter also reads these keys from `SynthesisConfig.extra`:

* `seed`: the seed of the sampler. The default is 0. A seed gives the same codes as the upstream ONNX, MLX and CUDA backends, because the noise is a hash of the seed, the frame, the code group and the token.
* `style`: a style name from `config.json`, such as `warm` or `whispering`, or one of its phrasings.
* `pace`: `slow` or `fast`. It needs a style.
* `speaker` and `language`: they replace the values of the voice.

The model decides the length of the speech, so `length_scale` has no effect. Each utterance stops at the end-of-speech token or at a frame limit from its length. A long run of near-silence after the speech ends the utterance.

## Licence

The model is Apache-2.0. The weights and the frontend data are the work of the Libra-TTS author ([ekambrar100/Libra-TTS](https://github.com/ekambrar100/Libra-TTS)). The architecture and the codec decoder come from Qwen3-TTS by the Alibaba Qwen team ([arXiv 2601.15621](https://arxiv.org/abs/2601.15621)).

---

[← Qwen3-TTS](qwen3tts.md) · [Home](../../index.md) · [ArkTTS →](arktts.md)
