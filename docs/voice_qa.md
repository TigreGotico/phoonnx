# Voice QA

<!-- agent-hint
covers: the ASR round trip of the default voice of each leader language, through the manual, index and plugin load paths
source: scripts/voice_sweep.py, docs/data/voice_qa_index.jsonl, docs/data/voice_qa_manual.jsonl, docs/data/voice_qa_plugin.jsonl, scripts/build_voice_table.py
generated: yes, by scripts/build_voice_table.py from the three docs/data/voice_qa_<path>.jsonl files
verify: .venv/bin/python -I scripts/build_voice_table.py --check
see: voice_sweep.md, voice_manager.md
-->

This table shows how well the default voice of each leader language speaks. `scripts/voice_sweep.py` measured it with phoonnx 15.7.0a1 and seed 0, once for each load path, and wrote one result file per path, `docs/data/voice_qa_<path>.jsonl`. The plugin picks each voice from the language tag alone (`--default-voices`). Each voice speaks the 20-sentence set of its language. A voice of a language with a verified ASR model also speaks the FLEURS sentences that the floor file holds for that language. A language with no sentences shows `no_sentences`. A path cell gives the class and the WER of all the sentences together. The result files hold the transcript, the WER and the audio hash of each sentence.

The ASR model of a language and its floor come from the `--asr-floor` files of the run. The floor is the WER of that model on human speech, on the set that the Note cell names. A WER of 0.35 or less passes, and 0.5 or less for kab, hi-IN and bn-IN. When the floor is above 0.25, or the language has no verified ASR model, the cell is ASR-UNVERIFIED and gives no WER. A FAIL with no WER names the sweep status, such as `load_failed` (see [voice_sweep.md](voice_sweep.md)).

The eSpeak phonemes came from espyak 0.1.0a1. `espyak` is the Python port of eSpeak, and `espeak-ng` is the binary.

A machine with the `espeak-ng` binary uses the binary, not `espyak`. For most of these sentences the binary (espeak-ng 1.52.0) gives other phonemes: 49 of 130 sentences give equal symbol sequences ([espyak#31](https://github.com/TigreGotico/espyak/issues/31)). The count is from the symbol sequences that the frontend of each voice gives for the sentences of its row. Thus the rows of pt-BR, es-CO, fr-FR, it-IT, de-DE, nl-NL hold for `espyak` only.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/voice-qa-wer-dark.svg">
  <img alt="WER of the plugin path for 8 voices, 8 at or under the pass limit. 0 voices score 0.00. The highest is nl-NL at 0.27, against a limit of 0.35." src="img/voice-qa-wer.svg">
</picture>

`img/plot_voice_qa.py` makes this figure from `docs/data/voice_qa_plugin.jsonl`. The WER of a voice says how well the ASR model recognizes the audio. It does not rate the voice.

| Language | Voice | Engine | Phonemes / alphabet | ASR model | ASR floor | Manual | Index | Plugin | Note |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| pt-PT | `OpenVoiceOS/phoonnx_pt-PT_miro_unicode` | phoonnx | unicode / unicode | `OpenVoiceOS-Model-Exports/yuriyvnv-parakeet-tdt-0.6b-pt-onnx` | 0.11 | PASS 0.19 | PASS 0.19 | PASS 0.19 | fsicoli/common_voice_22_0@ae911de250fe9375d08e2daa2105b671d659d446, pt locale, speakers with Brazilian spelling in their prompts removed |
| pt-BR | `OpenVoiceOS/pipertts_pt-BR_miro` | piper | espeak / ipa | `OpenVoiceOS-Model-Exports/yuriyvnv-parakeet-tdt-0.6b-pt-onnx` | 0.11 | PASS 0.12 | PASS 0.12 | PASS 0.11 | fsicoli/common_voice_22_0@ae911de250fe9375d08e2daa2105b671d659d446, pt locale, speakers with Brazilian spelling in their prompts removed; the floor is from the pt-PT set: both tags have the ASR language pt |
| es-CO | `OpenVoiceOS/phoonnx_es-CO_miro_espeak` | phoonnx | espeak / ipa | `nemo-parakeet-tdt-0.6b-v3` | 0.03 | PASS 0.06 | PASS 0.06 | PASS 0.06 | google/fleurs es_419 |
| fr-FR | `OpenVoiceOS/pipertts_fr-FR_miro` | piper | espeak / ipa | `nemo-parakeet-tdt-0.6b-v3` | 0.06 | PASS 0.07 | PASS 0.07 | PASS 0.07 | google/fleurs fr_fr |
| it-IT | `OpenVoiceOS/pipertts_it-IT_miro` | piper | espeak / ipa | `nemo-parakeet-tdt-0.6b-v3` | 0.02 | PASS 0.03 | PASS 0.03 | PASS 0.03 | google/fleurs it_it |
| de-DE | `OpenVoiceOS/pipertts_de-DE_miro` | piper | espeak / ipa | `nemo-parakeet-tdt-0.6b-v3` | 0.04 | PASS 0.10 | PASS 0.10 | PASS 0.09 | google/fleurs de_de |
| nl-NL | `OpenVoiceOS/pipertts_nl-NL_miro` | piper | espeak / ipa | `OpenVoiceOS-Model-Exports/yuriyvnv-parakeet-tdt-0.6b-nl-onnx` | 0.16 | PASS 0.27 | PASS 0.27 | PASS 0.27 | google/fleurs nl_nl |
| da-DK | `supertonic/F1/da` | supertonic | unicode / graphemes | `nemo-parakeet-tdt-0.6b-v3` | 0.21 | PASS 0.11 | PASS 0.11 | PASS 0.12 | google/fleurs da_dk |
| kab | `OpenVoiceOS/phoonnx_kab-DZ_miro_o2i` | phoonnx | orthography2ipa / ipa | ASR-UNVERIFIED | ASR-UNVERIFIED | no_sentences | no_sentences | no_sentences | no sentence set: kab is not in FLEURS |
| hi-IN | `facebook/mms-tts-hin-Hindi` | transformers | graphemes / unicode | `onnx-community/whisper-large-v3-turbo` | 0.29 | ASR-UNVERIFIED | ASR-UNVERIFIED | ASR-UNVERIFIED | google/fleurs hi_in |
| bn-IN | `facebook/mms-tts-ben-Bengali` | transformers | graphemes / unicode | `onnx-community/whisper-large-v3-turbo` | 0.97 | ASR-UNVERIFIED | ASR-UNVERIFIED | ASR-UNVERIFIED | google/fleurs bn_in |
| mwr | `omnivoice/mtr` | omnivoice | unicode / graphemes | ASR-UNVERIFIED | ASR-UNVERIFIED | [no_sentences](https://github.com/TigreGotico/phoonnx/issues/1410) | [no_sentences](https://github.com/TigreGotico/phoonnx/issues/1410) | [no_sentences](https://github.com/TigreGotico/phoonnx/issues/1410) | no sentence set and no ASR model; the voice language is mtr (Mewari) |

To measure again, run these commands from the repository root. `mwr` runs on its own, because its model is large. The runs write to a new folder under `docs/data`. The result files there change only when the new files hold every voice. The raw output of the runs stays in the folder.

```bash
out=$(mktemp -d docs/data/rerun.XXXXXX)
floors='--asr-floor docs/data/voice_qa_floor.json --asr-floor docs/data/asr_floor_pt-PT.json'
for path in index manual plugin; do
  python scripts/voice_sweep.py run --path $path --default-voices pt-PT pt-BR es-CO fr-FR it-IT de-DE nl-NL da-DK kab hi-IN bn-IN \
      --sentences docs/data/voice_qa_sentences.tsv --sentence-ids $(seq -f 'w%02.0f' 1 20) \
      $floors --seed 0 --out $out/most_$path.jsonl
  python scripts/voice_sweep.py run --path $path --default-voices mwr \
      --sentences docs/data/voice_qa_sentences.tsv --sentence-ids $(seq -f 'w%02.0f' 1 20) \
      $floors --seed 0 --out $out/mwr_$path.jsonl
  python scripts/voice_sweep.py merge $floors --out $out/voice_qa_$path.jsonl \
      $out/most_$path.jsonl $out/mwr_$path.jsonl
done
if [ "$(cat $out/voice_qa_*.jsonl | wc -l)" -eq 36 ]; then
  mv $out/voice_qa_*.jsonl docs/data/ && python scripts/build_voice_table.py
fi
```

`docs/data/voice_qa_floor.json` holds the ASR floors of es, fr, it, de, nl, da, hi, bn. To measure them again, run `python scripts/voice_sweep.py floor --out floor.json --lang es --lang fr --lang it --lang de --lang nl --lang da --lang hi --lang bn`.

---

[← Voice sweep](voice_sweep.md) · [Home](index.md) · [Training quickstart →](training/quickstart.md)
