# Voice QA

<!-- agent-hint
covers: the ASR round trip of the default voice of each leader language, through the manual, index and plugin load paths
source: scripts/voice_qa.py, docs/data/voice_qa.json, scripts/build_voice_table.py
generated: yes, by scripts/build_voice_table.py from docs/data/voice_qa.json
verify: .venv/bin/python -I scripts/build_voice_table.py --check
see: voice_sweep.md, voice_manager.md
-->

This table shows how well the default voice of each leader language speaks. `scripts/voice_qa.py` measured it with phoonnx 14.0.1a1 and wrote `docs/data/voice_qa.json`. The plugin picks each voice from the language tag alone. Each voice speaks two fixed sentences with a digit and punctuation through three load paths, except mwr, which has no sentence. A path cell gives the class and the mean WER of the two sentences. The result file holds the WER of each sentence.

The WER of each language comes from its own onnx-asr model, the one that the ovos-stt-plugin-onnx-asr registry names. The ASR floor is the WER of that model on real speech: two clips, or the set that the Note cell names. A WER of 0.35 or less passes, and 0.5 or less for kab, hi-IN and bn-IN. When the floor is above 0.25, the cell is ASR-UNVERIFIED and gives no WER.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/voice-qa-wer-dark.svg">
  <img alt="Mean WER of the plugin path for 11 voices, 11 at or under the pass limit. 2 voices score 0.00. The highest is kab at 0.39, against a limit of 0.5." src="img/voice-qa-wer.svg">
</picture>

`img/plot_voice_qa.py` makes this figure from `docs/data/voice_qa.json`. The WER of a voice says how well the ASR model recognizes the audio. It does not rate the voice. The ASR floor of pt-BR comes from FLEURS pt_br clips. The ASR floor of pt-PT is the corpus WER on the pt-PT set that its Note cell names.

| Language | Voice | Engine | Phonemes / alphabet | ASR model | ASR floor | Manual | Index | Plugin | Note |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| pt-PT | `OpenVoiceOS/phoonnx_pt-PT_miro_unicode` | phoonnx | unicode / unicode | `OpenVoiceOS/yuriyvnv-parakeet-tdt-0.6b-pt-onnx` | 0.12 | PASS 0.17 | PASS 0.17 | PASS 0.17 | fsicoli/common_voice_22_0@ae911de, pt locale, speakers with Brazilian spelling in their prompts removed |
| pt-BR | `OpenVoiceOS/pipertts_pt-BR_miro` | piper | espeak / ipa | `OpenVoiceOS/yuriyvnv-parakeet-tdt-0.6b-pt-onnx` | 0.02 | PASS 0.06 | PASS 0.06 | PASS 0.06 |  |
| es-CO | `OpenVoiceOS/phoonnx_es-CO_miro_espeak` | phoonnx | espeak / ipa | `OpenVoiceOS/stt_es_fastconformer_hybrid_large_pc_onnx` | 0.08 | PASS 0.06 | PASS 0.06 | PASS 0.06 |  |
| fr-FR | `OpenVoiceOS/pipertts_fr-FR_miro` | piper | espeak / ipa | `OpenVoiceOS/stt_fr_fastconformer_hybrid_large_pc_onnx` | 0.03 | PASS 0.04 | PASS 0.04 | PASS 0.04 |  |
| it-IT | `OpenVoiceOS/pipertts_it-IT_miro` | piper | espeak / ipa | `OpenVoiceOS/stt_it_fastconformer_hybrid_large_pc_onnx` | 0.02 | PASS 0.00 | PASS 0.00 | PASS 0.00 |  |
| de-DE | `OpenVoiceOS/pipertts_de-DE_miro` | piper | espeak / ipa | `OpenVoiceOS/stt_de_fastconformer_hybrid_large_pc_onnx` | 0.07 | PASS 0.00 | PASS 0.00 | PASS 0.00 |  |
| nl-NL | `OpenVoiceOS/pipertts_nl-NL_miro` | piper | espeak / ipa | `OpenVoiceOS/yuriyvnv-parakeet-tdt-0.6b-nl-onnx` | 0.07 | PASS 0.05 | PASS 0.05 | PASS 0.05 |  |
| da-DK | `supertonic/F1/da` | supertonic | unicode / graphemes | `nemo-parakeet-tdt-0.6b-v3` | 0.25 | [FAIL (load error)](https://github.com/TigreGotico/phoonnx/issues/1329) | PASS 0.12 | PASS 0.19 |  |
| kab | `OpenVoiceOS/phoonnx_kab-DZ_miro_o2i` | phoonnx | orthography2ipa / ipa | `OpenVoiceOS/nvidia-kab-conformer-transducer-large-onnx` | 0.10 | PASS 0.39 | PASS 0.39 | PASS 0.39 | sentences not checked by a native speaker |
| hi-IN | `facebook/mms-tts-hin-Hindi` | transformers | graphemes / unicode | `OpenVoiceOS/ai4bharat-indicconformer-hi-onnx` | 0.02 | PASS 0.07 | PASS 0.07 | PASS 0.07 |  |
| bn-IN | `facebook/mms-tts-ben-Bengali` | transformers | graphemes / unicode | `OpenVoiceOS/ai4bharat-indicconformer-bn-onnx` | 0.15 | PASS 0.21 | PASS 0.21 | PASS 0.21 |  |
| mwr | `omnivoice/mtr` | omnivoice | unicode / graphemes | ASR-UNVERIFIED | ASR-UNVERIFIED | [ASR-UNVERIFIED](https://github.com/TigreGotico/phoonnx/issues/1410) | [ASR-UNVERIFIED](https://github.com/TigreGotico/phoonnx/issues/1410) | [ASR-UNVERIFIED](https://github.com/TigreGotico/phoonnx/issues/1410) | no sentence set and no ASR model: nothing was spoken; the voice language is mtr (Mewari) |

---

[← Voice sweep](voice_sweep.md) · [Home](index.md) · [Training quickstart →](training/quickstart.md)
