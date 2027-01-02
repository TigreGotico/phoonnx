# Engine check

<!-- agent-hint
covers: one voice per engine that voice_qa.md does not test, with its status, WER and open issue
source: docs/data/voice_sweep/engine_check.jsonl, scripts/build_engine_table.py, scripts/voice_sweep.py
generated: yes, by scripts/build_engine_table.py from docs/data/voice_sweep/engine_check.jsonl
verify: .venv/bin/python -I scripts/build_engine_table.py --check
see: voice_qa.md, voice_sweep.md, voice_manager.md
-->

This page shows if an engine speaks the right words. An engine is the program part that runs one type of voice model. Use the page to rule out an engine or to find its open fault, not to rank engines. The engines of the default voices are not here: see [Voice QA](voice_qa.md). No voice of `omnivoice` or `xvits` was spoken on either page.

The check asked one voice of each of 27 engines to speak, and 25 voices spoke. A speech recognition (ASR) model then wrote down what it heard. The columns of the table:

- **Status**: `ok` when each sentence gives audio with no signal fault, such as silence or clipping. Where the check has an ASR model for the language, the WER is also at most 0.5. An `ok` voice can still say some wrong words. `synth_failed` when no sentence gives audio.
- **WER**: the word error rate, the part of the words that the ASR model heard wrong. 0 is best, and 0.10 is about 10 wrong words in 100. **CER** is the same for characters.
- **ASR floor**: the WER of the same ASR model on 15 clips of human speech. A voice near or below this value is as clear to the ASR model as a person. When the WER is far above it, read the note and listen to the voice before you use it.
- **RTF**: the synthesis time divided by the audio time, on a GitHub runner with 4 CPUs. A value above 1 is slower than real time. A smaller CPU gives a higher value.
- **Note**: a known fault with its issue, or the reason for a high WER. A reference clip is a short recording of the voice to copy. The index is the list of voices in phoonnx.

| Engine | Voice | Language | Status | WER | CER | ASR floor | RTF | Note |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `arktts` | `arktts/audio8-maider/en` | en-US | `ok` | 0.01 | 0.01 | 0.05 | 13.06 |  |
| `chatterbox` | `chatterbox/base/en` | en-US | `ok` | 0.01 | 0.00 | 0.05 | 3.88 | Needs a reference clip, and had one. |
| `coqui` | `hitz/gl_brais-vits` | gl-ES | `ok` | 0.27 | 0.06 | 0.11 | 0.04 | Many errors are one letter in a word. |
| `f5tts` | `silma/v1-en` | en | `synth_failed` | not measured | not measured | 0.05 | not measured | Needs a reference clip and its text. The index does not say so: [#1422](https://github.com/TigreGotico/phoonnx/issues/1422). |
| `fastpitch` | `coqui/en-ljspeech-speedy-speech` | en-US | `ok` | 0.26 | 0.16 | 0.05 | 0.12 | Wrong words, from stress marks that were not in its training and from missing punctuation: [#1583](https://github.com/TigreGotico/phoonnx/issues/1583). |
| `glowtts` | `larynx/en-us-judy_bieber-glow_tts` | en-US | `ok` | 0.17 | 0.14 | 0.05 | 0.14 | The words run together: [#1582](https://github.com/TigreGotico/phoonnx/issues/1582). |
| `indic_parler` | `indic_parler/mary/en` | en-IN | `ok` | 0.20 | 0.17 | 0.05 | 5.95 | Two of the four sentences stop too early: [#1585](https://github.com/TigreGotico/phoonnx/issues/1585). |
| `libratts` | `libratts/bob/en` | en | `ok` | 0.00 | 0.00 | 0.05 | 2.02 |  |
| `llasa` | `llasa/HKUST/en/en_female_a` | en-US | `ok` | 0.01 | 0.01 | 0.05 | 10.23 |  |
| `magpie` | `magpie/Aria/en-US` | en-US | `ok` | 0.01 | 0.01 | 0.05 | 15.09 |  |
| `matcha` | `OpenVoiceOS/matxa-cat-multispeaker-wavenext` | ca | `ok` | 0.11 | 0.09 | 0.06 | 0.08 | Most errors come from the written form `1920s` in one sentence. |
| `mimic3` | `mimic3/en_UK/apope_low` | en-GB | `ok` | 0.00 | 0.00 | 0.05 | 0.07 |  |
| `mixertts` | `nipponjo/mixer-tts-ljspeech-80` | en-US | `ok` | 0.06 | 0.03 | 0.05 | 0.06 | An added sound at the end of a sentence: [#1584](https://github.com/TigreGotico/phoonnx/issues/1584). |
| `mosstts` | `mosstts/nano/en` | en | `synth_failed` | not measured | not measured | 0.05 | not measured | Needs a reference clip. The index does not say so: [#1422](https://github.com/TigreGotico/phoonnx/issues/1422). |
| `neutts` | `neutts/akiti/twi/abena` | tw | `ok` | not measured | not measured | not measured | 2.82 | No ASR model for Twi was checked, so nothing shows that the words are correct. |
| `optispeech` | `hf_community/mush42/optispeech-lightspeech-en-us-emily` | en-US | `ok` | 0.03 | 0.02 | 0.05 | 0.02 |  |
| `orpheus` | `orpheus/canopylabs/en/dan` | en | `ok` | 0.00 | 0.00 | 0.05 | 36.63 |  |
| `outetts` | `outetts/0.6B/en` | en-US | `ok` | 0.01 | 0.01 | 0.05 | 37.26 |  |
| `pawp` | `pawp-tts-300k/en` | en | `ok` | 0.00 | 0.00 | 0.05 | 0.04 |  |
| `pockettts` | `pockettts/en/7m/peter_yearsley` | en | `ok` | 0.02 | 0.01 | 0.05 | 0.33 |  |
| `qwen3tts` | `qwen3tts/aiden/en` | en-US | `ok` | 0.00 | 0.00 | 0.05 | 14.22 |  |
| `rapido` | `edwixx/pt-BR-rapido` | pt-BR | `ok` | 0.00 | 0.00 | 0.04 | 0.65 |  |
| `shami` | `Tushe/shami-tts` | apc | `ok` | 0.38 | 0.12 | 0.10 | 0.27 | A Levantine voice that reads Modern Standard Arabic sentences. |
| `sparktts` | `sparktts/male/en` | en-US | `ok` | 0.01 | 0.01 | 0.05 | 3.98 |  |
| `styletts2` | `kittentts/nano-0.2-expr-voice-2-f` | en-US | `ok` | 0.00 | 0.00 | 0.05 | 0.08 |  |
| `tinyvoca` | `tiny-vanya/F1/ru` | ru | `ok` | 0.15 | 0.04 | 0.05 | 0.42 | Most errors are in foreign words. |
| `vosk` | `vosk/tamara` | ru-RU | `ok` | 0.21 | 0.03 | 0.05 | 0.54 | Most errors are in foreign words. |

## Limits

Each voice speaks one to four sentences. That is enough to find a voice that says wrong words. It does not rate how natural a voice sounds, and one voice does not prove the other voices of its engine.

## Data

`scripts/voice_sweep.py` measured the voices with phoonnx 14.3.7a1 and 15.0.1a1, seed 0, through the voice index. [Voice sweep](voice_sweep.md) shows how to run it.

- `docs/data/voice_sweep/engine_check.jsonl` holds the text, the transcript and the package versions of each voice. The sentences with an id `fleurs_*` are from [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0).
- `docs/data/voice_sweep/engine_check_floor.json` holds the ASR models and their floors.

To update a voice, replace its line in `engine_check.jsonl` with the line that the sweep writes for it, without the `wav` fields. Correct its text in `NOTES` of `scripts/build_engine_table.py`, then run that script.

---

[← Benchmarking](benchmarking.md) · [Home](index.md) · [Voice sweep →](voice_sweep.md)
