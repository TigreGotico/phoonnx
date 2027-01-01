#!/usr/bin/env python3
"""Run the phoonnx-qa gate on the default voice of each leader language.

For each language the plugin picks its default voice from ``lang`` alone. The voice
speaks the fixed sentences through three load paths: manual (``TTSVoice.load`` on the
downloaded files), index (``TTSModelInfo.load``) and plugin (``PhoonnxTTSPlugin.get_tts``).
For a voice whose index entry has auxiliary files, the manual path adds the engine
parameters of that entry to the ones in the config, and the entry wins for a key in both.
The onnx-asr model that the ovos-stt-plugin-onnx-asr registry names for the language
transcribes each WAV. The same model transcribes two reference clips of real speech
first; that WER is the ASR floor. A language with ``docs/data/asr_floor_<lang>.json``
takes its floor from the corpus WER of the set that file names. A floor above 0.25 makes every path
ASR-UNVERIFIED, with no WER, because then the WER of the voice tells nothing.

WER: text2spoken reads the digits of the reference, then both sides are lower-cased,
stripped of punctuation (``voice_sweep.normalise``; the nonspacing marks of the Arabic script go for every language, other marks stay).

A run is seeded (``--seed``, default 0) and each record holds the ``seed``. Two runs on one
machine give the same audio and WER when the seed, the package versions, the voice files, the
ASR model files and the onnxruntime settings are the same and ``PHOONNX_ORT_CACHE_DIR`` is not
set: onnxruntime adds the node index to the seed, and a cached graph has other indices.
Each scored path keeps the ``transcript`` of its sentences.

    scripts/voice_qa.py [--lang pt-PT ...] [--seed 0] [--out docs/data/voice_qa.json]

Each run replaces the records of the languages it ran and keeps the others.
CI does not run this script: it downloads voices and ASR models.
"""
import argparse
import dataclasses
import hashlib
import io
import json
import sys
import tempfile
import wave
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from voice_sweep import normalise, wer  # noqa: E402
from build_voice_table import LOW_RESOURCE, LOW_RESOURCE_PASS_WER, MAX_FLOOR, PASS_WER  # noqa: E402

LANGS = ["pt-PT", "pt-BR", "es-CO", "fr-FR", "it-IT", "de-DE", "nl-NL", "da-DK",
         "kab", "hi-IN", "bn-IN", "mwr"]
SENTENCES = {
    "pt-PT": ["O comboio parte às 8 horas, não te atrases!", "Comprei 3 livros na feira."],
    "pt-BR": ["O ônibus chega em 5 minutos, fique tranquilo.", "Tenho 2 irmãos e uma irmã."],
    "es-CO": ["El bus sale a las 7, ¿vienes conmigo?", "Compré 4 mangos en la plaza."],
    "fr-FR": ["Le train part à 9 heures, ne sois pas en retard !", "J'ai acheté 3 baguettes ce matin."],
    "it-IT": ["Il treno parte alle 6, non fare tardi!", "Ho comprato 2 chili di mele."],
    "de-DE": ["Der Zug fährt um 8 Uhr ab, sei pünktlich!", "Ich habe 3 Bücher gekauft."],
    "nl-NL": ["De trein vertrekt om 7 uur, kom niet te laat!", "Ik heb 4 appels gekocht."],
    "da-DK": ["Toget kører klokken 8, kom ikke for sent!", "Jeg har købt 3 bøger."],
    "kab": ["Azul, ɣriɣ 2 n yedlisen ass-a.", "Ad d-uɣaleɣ ɣef 5, ur ttɛeṭṭil ara!"],
    "hi-IN": ["मेरे पास 3 किताबें हैं।", "ट्रेन 5 बजे आएगी, देर मत करना!"],
    "bn-IN": ["আমার 2 ভাই আছে।", "ট্রেন 5 টায় আসবে, দেরি কোরো না!"],
    "mwr": [],
}
#: FLEURS test config per language, or an LJSpeech-style dataset (metadata.csv of path|text).
REFERENCE = {"pt-BR": "pt_br", "es-CO": "es_419", "fr-FR": "fr_fr",
             "it-IT": "it_it", "de-DE": "de_de", "nl-NL": "nl_nl", "da-DK": "da_dk",
             "hi-IN": "hi_in", "bn-IN": "bn_in", "kab": "boffire/kabyle-ljspeech-22khz"}
NOTES = {"kab": "sentences not checked by a native speaker",
         "mwr": "no sentence set and no ASR model: nothing was spoken; the voice language is mtr (Mewari)"}
PATHS = ("manual", "index", "plugin")


def threshold(lang: str) -> float:
    return LOW_RESOURCE_PASS_WER if lang in LOW_RESOURCE else PASS_WER


def seed_synthesis(seed: int) -> None:
    """Give every voice of this process the noise of `seed`, on every load path.

    onnxruntime reads its seed when a session is built, so call this before a voice loads.
    The engines that draw noise in numpy read `seed` from the extra parameters of the call.
    The plugin builds its own SynthesisConfig and has no seed option, so the seed joins the
    call in ``TTSVoice.synthesize``, which all three paths reach.
    """
    import onnxruntime
    from phoonnx.config import SynthesisConfig
    from phoonnx.voice import TTSVoice
    onnxruntime.set_seed(seed)
    synthesize = TTSVoice.synthesize

    def seeded(self, text, syn_config=None, *args, **kwargs):
        syn_config = syn_config or SynthesisConfig()
        syn_config = dataclasses.replace(syn_config, extra={"seed": seed, **syn_config.extra})
        return synthesize(self, text, syn_config, *args, **kwargs)

    TTSVoice.synthesize = seeded


def reference_clips(lang: str, n: int = 2) -> list:
    """(audio, rate, text) of n clips of real speech in the language."""
    source = REFERENCE[lang]
    if "/" in source:
        from huggingface_hub import hf_hub_download
        meta = hf_hub_download(source, "metadata.csv", repo_type="dataset")
        rows = [line.split("|") for line in Path(meta).read_text(encoding="utf-8").splitlines()[:n]]
        return [(*sf.read(hf_hub_download(source, name, repo_type="dataset"), dtype="float32"), text)
                for name, text in rows]
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    path = f"datasets/google/fleurs/parquet-data/{source}/test-00000-of-00001.parquet"
    batch = next(pq.ParquetFile(HfFileSystem().open(path)).iter_batches(
        batch_size=n, columns=["raw_transcription", "audio"]))
    return [(*sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32"), row["raw_transcription"])
            for row in batch.to_pylist()[:n]]


class Asr:
    """The registry model of the language, loaded in fp32."""

    def __init__(self, lang: str, scratch: Path):
        from ovos_stt_plugin_onnxasr import OnnxASR
        from ovos_stt_plugin_onnxasr.defaults import resolve_model
        self.lang = lang
        self.model = resolve_model(lang, {})
        self.stt = None
        if self.model:
            import onnx_asr.utils
            try:
                self.stt = OnnxASR(config={"lang": lang, "model": self.model})
            except onnx_asr.utils.ModelFileNotFoundError:
                # The plugin data folder holds other files of the model (an int8 copy):
                # download the fp32 files to the scratch folder.
                self.stt = OnnxASR(config={"lang": lang, "model": self.model,
                                           "model_dir": str(scratch / "asr")})

    def transcribe(self, audio, rate: int) -> str:
        from ovos_plugin_manager.utils.audio import AudioData
        from scipy.signal import resample_poly
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if rate != 16000:
            from math import gcd
            g = gcd(rate, 16000)
            audio = resample_poly(audio, 16000 // g, rate // g)
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        return self.stt.execute(AudioData(pcm, 16000, 2), language=self.lang)


def score(asr: Asr, lang: str, audio, rate: int, text: str) -> tuple:
    """(WER, transcript) of one clip."""
    heard = asr.transcribe(audio, rate)
    return round(wer(normalise(text, lang), normalise(heard, lang)), 3), heard




def classify(wers: list, lang: str, floor) -> str:
    if floor is None or floor > MAX_FLOOR:
        return "ASR-UNVERIFIED"
    return "PASS" if sum(wers) / len(wers) <= threshold(lang) else "FAIL"


def run_path(name: str, info, lang: str, sentences: list, asr: Asr, floor, scratch: Path) -> dict:
    from phoonnx.opm import PhoonnxTTSPlugin
    from phoonnx.voice import TTSVoice
    wavs = []
    try:
        if name == "plugin":
            plugin = PhoonnxTTSPlugin({"lang": lang})
            for i, text in enumerate(sentences):
                wav = scratch / f"{lang}-{name}-{i}.wav"
                plugin.get_tts(text, str(wav), lang=lang)
                wavs.append(wav)
        else:
            if name == "index":
                voice = info.load()
            else:
                voice = TTSVoice.load(
                    model_path=info.download_model(),
                    config_path=info.hub_path(info.config_url),
                    vocab_path=info.hub_path(info.vocab_url),
                    tokenizer_config_path=info.hub_path(info.tokenizer_config_url),
                    # merged over the engine_params of the config
                    engine_params=info.engine_params() if info.aux_model_urls else None)
            for i, text in enumerate(sentences):
                wav = scratch / f"{lang}-{name}-{i}.wav"
                with wave.open(str(wav), "wb") as out:
                    voice.synthesize_wav(text, out)
                wavs.append(wav)
    except (ImportError, ModuleNotFoundError) as error:
        return {"class": "ENV-MISSING", "error": f"{type(error).__name__}: {error}"[:200]}
    except Exception as error:
        return {"class": "FAIL", "error": f"{type(error).__name__}: {error}"[:200]}
    sha = [hashlib.sha256(wav.read_bytes()).hexdigest()[:16] for wav in wavs]
    if floor is None or floor > MAX_FLOOR:
        return {"class": "ASR-UNVERIFIED", "audio_sha256": sha}
    scored = [score(asr, lang, *sf.read(str(wav), dtype="float32"), text)
              for wav, text in zip(wavs, sentences)]
    wers = [value for value, _ in scored]
    mean = round(sum(wers) / len(wers), 3)
    return {"wer": wers, "mean": mean, "class": classify(wers, lang, floor), "audio_sha256": sha,
            "transcript": [heard for _, heard in scored]}


def hub_id(model: str) -> str:
    """The id the Hub gives a model repo. A moved repo answers under its old name with its new id."""
    from huggingface_hub import HfApi
    return HfApi().model_info(model).id


def measured_floor(lang: str, model: str, data: Path = ROOT / "docs/data"):
    """(floor, set name) from ``asr_floor_<lang>.json``, or None without that file.

    Raises ValueError when the file measured another ASR model.
    """
    measured = data / f"asr_floor_{lang}.json"
    if not measured.exists():
        return None
    fact = json.loads(measured.read_text(encoding="utf-8"))
    if fact["model"] != model and hub_id(fact["model"]) != hub_id(model):
        raise ValueError(f"{measured.name} measured {fact['model']}, but the ASR model is {model}")
    return round(fact["corpus_wer"], 3), f"{fact['dataset']}@{fact['revision'][:7]}, {fact['selection']}"


def qa(lang: str, scratch: Path, seed: int) -> dict:
    from phoonnx.opm import PhoonnxTTSPlugin
    record = {"lang": lang, "sentences": SENTENCES[lang], "note": NOTES.get(lang),
              "phoonnx": version("phoonnx"), "text2spoken": version("text2spoken"), "seed": seed}
    try:
        info = PhoonnxTTSPlugin({"lang": lang}).get_default_voice(lang)
    except ValueError:
        return {**record, "voice_id": None, "class": "NO-VOICE"}
    cfg = info.config
    record.update(voice_id=info.voice_id, engine=info.engine.value, lang_code=cfg.lang_code,
                  phoneme_type=cfg.phoneme_type and cfg.phoneme_type.value,
                  alphabet=cfg.alphabet and cfg.alphabet.value)
    print(f"{lang}: {info.voice_id} {record['engine']} {cfg.lang_code} "
          f"{record['phoneme_type']} {record['alphabet']}", flush=True)
    asr = Asr(lang, scratch)
    record["asr_model"] = asr.model
    floor = None
    measured = measured_floor(lang, asr.model) if asr.model else None
    if measured:
        floor, record["asr_floor_set"] = measured
    elif asr.model and lang in REFERENCE:
        clips = reference_clips(lang)
        floor = round(sum(score(asr, lang, *clip)[0] for clip in clips) / len(clips), 3)
    record["asr_floor"] = floor
    for name in PATHS:
        result = run_path(name, info, lang, SENTENCES[lang], asr, floor, scratch)
        record[name] = result
        print(f"  {name}: {result}", flush=True)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("--seed", type=int, default=0, help="seed of the noise that the voices draw")
    parser.add_argument("--out", default=str(ROOT / "docs/data/voice_qa.json"))
    args = parser.parse_args()
    if not 0 <= args.seed < 2 ** 32:  # numpy refuses other values
        parser.error("--seed must be from 0 to 4294967295")
    out = Path(args.out)
    records = {r["lang"]: r for r in json.loads(out.read_text(encoding="utf-8"))} if out.exists() else {}
    print(f"languages in: {len(args.lang)}", flush=True)
    done = 0
    seed_synthesis(args.seed)
    with tempfile.TemporaryDirectory() as scratch:
        for lang in args.lang:
            records[lang] = qa(lang, Path(scratch), args.seed)
            done += 1
    ordered = [records[lang] for lang in LANGS if lang in records]
    out.write_text(json.dumps(ordered, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"records out: {done} (file holds {len(ordered)})", flush=True)
    return 0 if done == len(args.lang) else 1


if __name__ == "__main__":
    sys.exit(main())
