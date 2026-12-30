# x-vits Engine (inference and training)

<!-- agent-hint
covers: the x-vits voices of the index, how to load one, choose a style, set its options and mark a stressed word, and how to train and export a voice
source: phoonnx/engines/xvits.py, phoonnx_train/xvits/recipe.py, phoonnx_train/xvits/export.py, phoonnx_train/engines/xvits.py, phoonnx/voice_index/xvits.json, phoonnx/model_manager.py:TTSModelInfo, phoonnx/compat.py:PiperLoader, phoonnx/ssml.py:parse_ssml
generated: no
verify: .venv/bin/python -c "import re,sys; from phoonnx.engines.xvits import XVitsAdapter as A, EMPHASIS_MODES as E; p=open('docs/training/engines/xvits.md').read().replace(chr(96),''); d={k:float(v) for k,v in re.findall(r'^\| ([a-z_]+) \| [a-z_]+ \| ([\d.]+) \|$',p,re.M)}; m=tuple(re.search(r'^\| emphasis \| ([^|]+) \|',p,re.M).group(1).replace(' ','').split(',')); sys.exit(0 if d==A().default_params() and m==E else 1)"
see: ../../engines.md, ../../configuration.md
-->

This page shows how to run an x-vits voice, with its styles and its stressed words, and how to train one, for anyone who uses phoonnx from Python.

x-vits is a Piper/VITS voice with a prosody model added. It speaks in several styles and stresses the words you mark.
phoonnx runs it with the `xvits` adapter, which reads the voices of the x-vits 0.4 runtime.

> Related: [adapter architecture](../../engines.md) · [configuration](../../configuration.md)

## Voices

The index file `phoonnx/voice_index/xvits.json` has three voices. Each entry names the files of one commit of the voice's repository on the Hugging Face Hub.

| Voice id | Language | Styles | Phonemizer | Licence |
| --- | --- | --- | --- | --- |
| `fdemelo/x-vits` | `en-US` | `confused`, `default`, `enunciated`, `happy`, `laughing`, `sad` | espeak, voice `en` | CC BY-NC 4.0 |
| `fdemelo/x-vits-thorsten-emotional` | `de-DE` | `amused`, `angry`, `disgusted`, `drunk`, `neutral`, `sleepy`, `surprised`, `whisper` | espeak, voice `de` | CC0 1.0 |
| `fdemelo/x-vits-clone496-emotional` | `nl-NL` | `enunciated`, `happy`, `neutral`, `sad` | orthography2ipa, with the word readings of the voice | CC BY-NC 4.0 |

The two espeak voices need the `espeak` extra, and the Dutch voice needs the `o2i` extra.

## Speak with it

```python
from phoonnx.config import SynthesisConfig
from phoonnx.model_manager import TTSModelManager

manager = TTSModelManager()
manager.load()
manager.merge_default_voices()
voice = manager.voices["fdemelo/x-vits"].load()

config = SynthesisConfig(extra={"style": "happy", "seed": 1})
for chunk in voice.synthesize("I *really* did not expect that.", config):
    print(chunk.sample_rate, len(chunk.audio_float_array))
```

The voice gives one chunk per sentence at 22050 Hz. The stressed word `really` is longer than with `"emphasis": "none"`, and its pitch moves.

## Load a voice folder

To load a folder that holds the files of a voice, name the files in `engine_params`:

```python
from pathlib import Path

from huggingface_hub import snapshot_download

from phoonnx.voice import TTSVoice

voice_dir = Path(snapshot_download("fdemelo/x-vits"))
engine_params = {
    "durations_path": voice_dir / "durations.onnx",
    "acoustic_path": voice_dir / "acoustic.onnx",
    "predictor_path": voice_dir / "predictor.onnx",
    "prominence_path": voice_dir / "prominence.onnx",
    "dp_cond_path": voice_dir / "dp_cond.npz",
    "speakers_path": voice_dir / "speakers.npz",
    "emphasis_template_path": voice_dir / "emphasis_template.json",
    "runtime_path": voice_dir / "runtime.json",
}
voice = TTSVoice.load(
    str(voice_dir / "encoder.onnx"),
    str(voice_dir / "config.json"),
    engine_params={key: str(path) for key, path in engine_params.items()},
)
```

The config of `fdemelo/x-vits` names the espeak voice `en`, and the voice folder phonemizes with it. The voice was trained on the IDs of that espeak voice. The language of the index entry is `en-US`, so the entry names the espeak voice with `phonemizer_lang`.

`durations_path`, `acoustic_path`, `predictor_path` and `runtime_path` are necessary. A voice without `prominence_path` stresses only marked words, and a voice without `emphasis_template_path` stresses no word. A voice of the x-vits 0.1 runtime has no `speakers.npz`.

A config with a `pronunciation` key names the word readings file of the voice, in the folder of the config. phoonnx gives that file to the orthography2ipa phonemizer as its `phonemizer_model`. The index entry names the same file as `dictionary_url`.

## Options

Pass the options in `SynthesisConfig.extra`. `length_scale` is a normal `SynthesisConfig` field. An option in the `engine_params` of the voice config is the default of the voice, and the option of the call replaces it.

| Option | Values | Effect |
| --- | --- | --- |
| `style` | a style of the voice, or none | The speaking style. A name that is not a style of the voice raises `ValueError`, and the message lists the valid names. With no style, or an empty string, the prosody model runs without a style and without guidance. |
| `style_strength` | a number, 1 by default | How far the style goes. Each guidance weight moves to `1 + style_strength * (weight - 1)`: 0 gives the style without guidance, and a number above 1 exaggerates it. |
| `guidance` | `"a"`, `"timing,rest"`, `"timing,pitch,energy"` or `"timing,pitch,energy,effort"` | The guidance weight of each prosody target. The default is the `style_guidance` of the style in `runtime.json`, or `pp_guidance`. |
| `prosody_temperature` | the same form as `guidance` | The size of the prosody noise of each target. The default is the `style_temperature` of the style, or `pp_temperature`. More noise gives more variety between two seeds. |
| `emphasis` | `auto`, `marked`, `none` | `auto` stresses the marked words, or the words the prominence model picks when the text has no marks. `marked` stresses only marked words. `none` turns emphasis off. |
| `emphasis_scale` | a number | The size of the emphasis. The default is the `template_scale` of `runtime.json`. |
| `steps` | an integer | The steps of the prosody ODE. The default is the `pp_steps` of `runtime.json`. Fewer steps run faster. |
| `seed` | an integer | The seed of the random generator. The same seed, text and options give the same audio. |

The noise scales and the length scale default to the values in `runtime.json`, not to the numbers in the Piper `config.json`. `SynthesisConfig.noise_scale`, `noise_w_scale` and `length_scale` change them for one call. When `runtime.json` lacks a key, the adapter uses the default in this table:

| Setting | `runtime.json` key | Default |
| --- | --- | --- |
| `noise_scale` | `noise_scale` | 0.667 |
| `noise_w_scale` | `noise_scale_w` | 0.4 |
| `length_scale` | `length_scale` | 1.08 |
| `steps` | `pp_steps` | 16 |
| `emphasis_scale` | `template_scale` | 1.5 |

## What the voice sets for each style

`runtime.json` holds settings that the adapter applies with no option:

| Key of `defaults` | Effect |
| --- | --- |
| `style_length_scale` | The pace of a style. A call's `length_scale` changes it in proportion: twice the default `length_scale` gives twice the frames of the style. |
| `style_gain_db` | The level of a style, in dB. phoonnx applies it after it levels the sentence, so a whisper stays quieter than the other styles when `AudioPost.normalize` is on. A level above 0 dB clips the peaks of a sentence when `AudioPost.normalize` is on. |
| `unvoiced_styles` | The styles with no pitch and no voicing, such as `whisper`. |
| `voicing_fix` | The phonemes give the voicing: a voiceless consonant gets no pitch, and a vowel or a sonorant is voiced. |
| `pitch_ceiling` | A soft upper limit of the pitch of a style, in the standard units of the voice. |
| `stress_max_frames` | The most frames of a stress mark. The next voiced symbol takes the other frames. |

## Mark a stressed word

Put asterisks around a word, or around several words, in the text: `You *want* the shark?`. Each marked word is stressed.
When a text has marks, only the marked words are stressed. A text with no marks lets the prominence model pick.

The marks reach the model as the word of each token. phoonnx reads the unmarked text once to make the ids. It finds the word of each phoneme by aligning that reading with the phonemes of each word alone, so a merged word such as `ɪnðə` ("in the") still gives its phonemes back to its two words. A mark follows its word only while the text normaliser keeps that word in place. When the normaliser moves a word, for example in an amount with a currency sign, the mark can be lost or land on another word. Put the mark on a word that the normaliser leaves alone, or write the amount in words.

SSML `<emphasis>` does not reach the x-vits model. `parse_ssml` turns an emphasised span into a separate piece with its own rate and volume, and phoonnx synthesizes each piece in a separate engine call.

## How the graphs fit

| Graph | Role |
| --- | --- |
| `encoder.onnx` | The voice's own graph. Ids to text states. |
| `predictor.onnx` | One step of an optimal-transport flow-matching model. It gives the duration, pitch, voicing and energy of each token, for a style. A voice with 5 targets (`n_targets` in `runtime.json`) adds the vocal effort. |
| `durations.onnx` | The stochastic duration predictor. A per-style vector from `dp_cond.npz` and the style embedding from `speakers.npz` are added to its input. |
| `acoustic.onnx` | The prior, the length regulation, the flow and the HiFi-GAN generator. It reads the prosody and the style embedding. |
| `prominence.onnx` | The words a speaker would stress. |

The adapter samples the prosody with a cosine time schedule and a midpoint step. For a style, it moves the velocity away from the unconditioned velocity by the guidance weight of each target. It then adds the emphasis offsets to the pitch, the energy and the effort, and the duration multipliers to the durations. The durations are `ceil(exp(logw) * length_scale)` frames.
The random draws come in a fixed order: prosody noise, duration noise, latent noise.

A Piper config of an x-vits voice keeps each symbol of its `phoneme_id_map` as one id. A Piper voice reads a precomposed symbol such as `ç` as its parts, and an x-vits voice does not.

## Same audio as the x-vits runtime

With one seed and the same options, the adapter gives the samples of the x-vits 0.4 runtime (commit `ae1afdf`) for the three voices, with `AudioPost.normalize` off. These differences remain:

- The option that x-vits names `temperature` is `prosody_temperature` here.
- x-vits lets a call's `length_scale` replace the pace of a style. phoonnx scales the pace of the style.
- phoonnx reads the text with its own front end. It writes numbers and other written forms as words before the phonemizer, so a text with digits can get other IDs. It speaks a text of several sentences as one utterance for each sentence.
- An `emphasis` value that is not a mode raises `ValueError`.
- phoonnx clips the audio to the range of -1 to 1.

The Dutch voice was trained with orthography2ipa 10.3. A later orthography2ipa can put the stress of a word that is not in the voice's readings file on another syllable. Of 60 test sentences, 58 give the ids of the training front end with orthography2ipa 12.1. Words that differ are `vannacht`, `alstublieft` and `hallo`.

## Index entry

An index entry names the encoder as the model and the other files as `aux_model_urls`:

```json
{
  "voice_id": "fdemelo/x-vits",
  "engine": "xvits",
  "model_url": "https://huggingface.co/fdemelo/x-vits/resolve/<commit>/encoder.onnx",
  "config_url": "https://huggingface.co/fdemelo/x-vits/resolve/<commit>/config.json",
  "phoneme_type": "espeak",
  "alphabet": "ipa",
  "lang": "en-US",
  "phonemizer_lang": "en",
  "aux_model_urls": {
    "durations_path": "https://huggingface.co/fdemelo/x-vits/resolve/<commit>/durations.onnx",
    "acoustic_path": "https://huggingface.co/fdemelo/x-vits/resolve/<commit>/acoustic.onnx",
    "predictor_path": "https://huggingface.co/fdemelo/x-vits/resolve/<commit>/predictor.onnx",
    "prominence_path": "https://huggingface.co/fdemelo/x-vits/resolve/<commit>/prominence.onnx",
    "dp_cond_path": "https://huggingface.co/fdemelo/x-vits/resolve/<commit>/dp_cond.npz",
    "speakers_path": "https://huggingface.co/fdemelo/x-vits/resolve/<commit>/speakers.npz",
    "emphasis_template_path": "https://huggingface.co/fdemelo/x-vits/resolve/<commit>/emphasis_template.json",
    "runtime_path": "https://huggingface.co/fdemelo/x-vits/resolve/<commit>/runtime.json"
  }
}
```

`phonemizer_lang` gives the espeak voice `en`. The adapter is found from the `engine` of the entry, or from the encoder's inputs (`ids`, `lengths`) and outputs (`x`, `x_mask`). An entry for a voice with a word readings file adds `dictionary_url`.

## Train a voice

Install the `train` extra. One command trains a voice from recordings, stage by stage:

```bash
python -m phoonnx_train.xvits.recipe \
    --dataset my_recordings \
    --base-ckpt base/voice.ckpt --base-config base/config.json \
    --out runs/my_voice --style-regex '^([a-z]+)_' --emotion-speakers --export
```

- `--dataset` is a folder with `metadata.csv` (`id|text` lines) and `wavs/<id>.wav`.
- `--base-ckpt` is a VITS checkpoint of phoonnx or of Piper, and `--base-config` is its `config.json`. The new voice reads text as the base voice does: same phonemizer, same symbols.
- `--style-regex` gets the style of a recording from its id. With `'^([a-z]+)_'`, the recording `happy_012` has the style `happy`. Without the option the voice has one style.
- `--emotion-speakers` also gives each style a speaker embedding, for styles that change the timbre, such as a whisper.
- `--marked` names a file of `id|text` lines in which `*word*` marks the stressed words of a recording. Without it, the recipe finds the stressed words from the pitch, the length and the energy of each word.
- `--style-gain "whisper=-8,sleepy=-4"` sets the level of a style, in dB.

The run folder has one folder for each stage. A stage that has a `done.json` does not run again, so the same command continues a run that stopped. `--redo <stage>` runs a stage again and `--until <stage>` stops after one.

| Stage | Folder | What it does |
|---|---|---|
| `data` | `00_data` | Splits the recordings into a training set and a held-out set, and preprocesses both with `phoonnx_train.preprocess`. |
| `finetune` | `01_finetune` | Fine-tunes the base checkpoint on the recordings, with the `vits` engine. `--skip-finetune` leaves it out when the base checkpoint is the voice already. |
| `prosody` | `02_prosody` | Measures pitch, voicing, energy and vocal effort for each token of each recording. |
| `voice` | `03_voice` | Trains the voice with these values as an input of its prior, with the `xvits` engine. |
| `predictor` | `04_predictor` | Trains the flow-matching model that predicts the prosody of a sentence in a style. |
| `durations` | `05_durations` | Trains the style input of the duration predictor. |
| `prominence` | `06_prominence` | Trains the model that finds the stressed words of a sentence with no marks. |
| `template` | `07_template` | Fits the pitch, length and energy shape of a stressed word. |
| `bundle` | `08_bundle` | Writes `xvits.json`, which names each model and holds the settings of the voice. |
| `eval` | `09_eval` | Speaks the held-out sentences with the fine-tuned voice and with the x-vits voice, and writes `report.md`. |
| `export` | `10_export` | Writes the voice folder to `10_export/onnx` and compares it with PyTorch. It runs with `--export`. |

The defaults are 400 epochs for `finetune`, 200 epochs for `voice`, and 10000, 3000 and 4000 steps for `predictor`, `durations` and `prominence`. `--quick` runs each stage for a few steps, as a test of the data and the setup. `--cpu` trains with no GPU.

The report compares the two voices with the recordings: the correlation of the pitch contour (`f0_corr`), the pitch error in semitones (`f0_rmse_st`), the ratio of the pitch ranges (`f0_std_ratio`), the correlation of the token lengths (`dur_corr`) and the ratio of the speaking rates (`rate_ratio`). With the `train-eval` extra it also has a UTMOS score and a word error rate. `--no-mos` leaves those two out.

### Export

The `export` stage, or this command, writes the voice folder from the bundle:

```bash
python -m phoonnx_train.xvits.export runs/my_voice/08_bundle/xvits.json --out my_voice_onnx --verify
```

The folder holds the five graphs, `dp_cond.npz`, `speakers.npz`, `emphasis_template.json`, `runtime.json` and `config.json`: the files of the [index entry](#index-entry) of a published voice. The `config.json` names the engine and each file, so the folder loads with no other argument:

```python
from phoonnx.voice import TTSVoice

voice = TTSVoice.load("my_voice_onnx/encoder.onnx", "my_voice_onnx/config.json")
```

`--verify` speaks three sentences on the ONNX graphs and on the PyTorch models with the same seed, and fails when the audio differs.

`python -m phoonnx_train.export_onnx --engine xvits` writes the same folder when it gets `--bundle xvits.json`. A voice of the `xvits` training engine has no export without its bundle, because the VITS checkpoint is one model of five.

## Licence

The adapter code and the training code in `phoonnx_train/xvits` are a port of x-vits by Flavio De Melo (MIT, <https://github.com/femelo/x-vits>).
Each voice has the licence of its model card. `fdemelo/x-vits` (speaker ex02 of the Expresso dataset) and `fdemelo/x-vits-clone496-emotional` are CC BY-NC 4.0, so you may not use them commercially. `fdemelo/x-vits-thorsten-emotional` is CC0 1.0.

---

[← FastPitch](fastpitch.md) · [Home](../../index.md) · [ZipVoice →](zipvoice.md)
