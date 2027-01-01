#!/usr/bin/env python3
"""Load and synthesise every voice in the phoonnx index, and compare two such runs.

`run` takes each index entry through one load path (--path: index, the default, with
TTSModelInfo.load; manual, with TTSVoice.load on the files; or plugin, with
PhoonnxTTSPlugin.get_tts; see `open_voice`), synthesises a few sentences in the voice's
language, and writes one JSON
line per voice: load and synthesis status, duration, peak, RMS, DC offset, clipped
fraction, spectral flatness, real-time factor, and, where a verified ASR model exists
for the language, the transcript with its WER and CER. A failure or a timeout is a
result, recorded like any other.

Each sentence's audio is checked for samples that are not finite, silence, a duration
too short or too long for the text, a DC offset, hard clipping and white noise (see
`measure`). Each record also holds the versions of the packages in PACKAGES and, where
the ASR model ran, its repo, the commit of the files that the session loaded, and the
precision that ran.
A voice whose every sentence passes is "ok"; one where some sentences pass and others
do not is "partial"; one where none passes gets the name of its fault. A voice that is
"ok" and whose WER (CER for scripts without spaces) is above --max-wer (--max-cer)
becomes "unintelligible". Coloured noise, speech under noise and fluent audio in the
wrong words pass the audio checks; only the ASR score catches them, so a language
without a verified ASR model is checked for audio faults only. `run` exits 1 when any
voice fails, and 2 when an option is wrong.

Voices that share model files form a group. A group runs in one worker process, so
its files download once, and with --evict the repos that the run downloaded leave the
cache when the group ends. Repos that were in the cache before the run stay.
A worker that crashes or stops answering is replaced; the voice it was on, or the
next voice when it had not started one, is recorded as "crash" or "timeout", and the
rest of the group continues in a new worker. So every relaunch uses up one voice.

`floor` checks each ASR model on real speech (the FLEURS test split) and writes the
languages whose WER is low enough for a voice's WER to mean something. `run` reads
that file with --asr-floor; a language that is not in it gets no WER. --asr-floor also
takes a measurement file of docs/data, asr_floor_<lang>.json (see `read_floor`).

`diff` compares two runs: it prints the package versions that differ, then lists the
regressions: a voice whose status is worse in
the second run (ok, then partial, then any failure), a voice that is missing from the
second run, a WER that is missing from the second run, and a WER that rose by more
than --wer-margin. A voice that the second run did not test (no_sentences,
needs_reference) is listed but is not a regression.

    voice_sweep.py floor --out floor.json [--clips 15] [--max-wer 0.30]
    voice_sweep.py run --sentences sentences.tsv --out run.jsonl [--asr-floor floor.json ...]
                       [--path index|manual|plugin] [--default-voices LANG ...]
                       [--jobs 3 --cpus 0-11] [--timeout 600] [--evict] [--engine NAME ...]
                       [--max-wer 0.5 --max-cer 0.35]
    voice_sweep.py merge A.jsonl B.jsonl --out all.jsonl [--asr-floor floor.json ...]
    voice_sweep.py diff A.jsonl B.jsonl [--wer-margin 0.15]

The sentence file is the voice snapshot's TSV (lang, id, category, text, source). Each
voice gets the rows of its language whose id is in --sentence-ids. A sentence written
for a script and not for the language (source "script:...") is synthesised but gets no
WER. The FLEURS sentences that `floor` stores are added for languages it verified.
Every count line states N in and N out, and the command fails when they differ.
"""
import argparse
import csv
import io
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import unicodedata
import warnings
from collections import Counter, defaultdict
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

#: A file with one of these endings holds a graph or its weights.
GRAPH_FILE = re.compile(r"(\.onnx|\.ort)([._]data(_\d+)?)?$|\.data$|\.bin$|\.safetensors$")
HF_URL = re.compile(r"https?://huggingface\.co/(?P<repo>[^/]+/[^/]+)/(?:resolve|raw)/(?P<rev>[^/]+)/(?P<path>.+)")

#: onnx-asr model per primary language subtag, tried in order by `floor`.
ASR_CANDIDATES = {
    **{lang: ["nemo-parakeet-tdt-0.6b-v3"] for lang in
       "bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split()},
    "ru": ["gigaam-v2-rnnt"],
    "pt": ["OpenVoiceOS-Model-Exports/yuriyvnv-parakeet-tdt-0.6b-pt-onnx", "nemo-parakeet-tdt-0.6b-v3"],
    "pl": ["OpenVoiceOS-Model-Exports/yuriyvnv-parakeet-tdt-0.6b-pl-onnx", "nemo-parakeet-tdt-0.6b-v3"],
    "nl": ["OpenVoiceOS-Model-Exports/yuriyvnv-parakeet-tdt-0.6b-nl-onnx", "nemo-parakeet-tdt-0.6b-v3"],
    "et": ["OpenVoiceOS-Model-Exports/yuriyvnv-parakeet-tdt-0.6b-et-onnx", "nemo-parakeet-tdt-0.6b-v3"],
    "sl": ["OpenVoiceOS-Model-Exports/yuriyvnv-parakeet-tdt-0.6b-sl-onnx", "nemo-parakeet-tdt-0.6b-v3"],
    "ca": ["OpenVoiceOS-Model-Exports/nvidia-ca-conformer-transducer-large-onnx"],
    "gl": ["OpenVoiceOS-Model-Exports/proxectonos-gl-conformer-ctc-large-onnx"],
    "fa": ["OpenVoiceOS-Model-Exports/nvidia-fa-fastconformer-hybrid-large-onnx"],
    "ja": ["OpenVoiceOS-Model-Exports/nvidia-parakeet-tdt_ctc-0.6b-ja-onnx"],
    "vi": ["OpenVoiceOS-Model-Exports/nvidia-parakeet-ctc-0.6b-vietnamese-onnx"],
    "be": ["OpenVoiceOS-Model-Exports/nvidia-be-conformer-transducer-large-onnx"],
    "uz": ["OpenVoiceOS-Model-Exports/asr-uz-fastconformer-large-onnx"],
    "fil": ["OpenVoiceOS-Model-Exports/stt-tl-fastconformer-hybrid-large-onnx"],
}
#: Whisper large-v3-turbo is the fallback for every FLEURS language without a model above.
WHISPER = "onnx-community/whisper-large-v3-turbo"
QUANTIZATION = "int8"
#: The precision a record names when an export has no int8 graphs and the full ones ran.
FULL_PRECISION = "full"
#: The packages whose versions every voice record holds.
PACKAGES = ("phoonnx", "onnx-asr", "onnxruntime", "text2spoken", "scriptconv")
#: The `floor` rule: an ASR model judges a language when its WER on human speech is at
#: most FLOOR_MAX_WER, or its CER at most FLOOR_MAX_CER for scripts without spaces.
FLOOR_MAX_WER = 0.30
FLOOR_MAX_CER = 0.20
#: Whisper's own codes where they differ from the ISO 639-1 code.
WHISPER_CODES = {"nb": "no", "fil": "tl", "jv": "jw"}
#: Scripts without spaces between words: WER is not defined there, so CER decides.
UNSEGMENTED = {"zh", "yue", "ja", "th", "lo", "my", "km", "bo"}
#: Members of a macrolanguage that an ASR model for the macrolanguage serves.
MACRO = {
    **{code: "ar" for code in "arb arq ary arz aeb apc apd ars avl shu acm ajp afb ayl acq abv "
                               "adf aec auz ayh ayn ayp pga ssh".split()},
    "cmn": "zh", "pes": "fa", "prs": "fa", "zsm": "ms", "swh": "sw", "ekk": "et", "lvs": "lv",
    "uzn": "uz", "khk": "mn", "npi": "ne", "ory": "or", "azj": "az", "als": "sq", "nob": "nb",
    "plt": "mg", "gaz": "om", "ydd": "yi", "tl": "fil", "fil": "fil", "no": "nb",
}
#: The blocks Arabic, Arabic Extended-B, Arabic Extended-A and Arabic Extended-C. The token
#: table of the Persian ASR model holds none of their nonspacing marks.
ARABIC_SCRIPT = re.compile("[\u0600-\u06ff\u0870-\u08ff\U00010ec0-\U00010eff]")
BLOCK = re.compile(r"\[\[.*?\]\]")
ARABIC_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ـ": None})
SILENCE_RMS = 1e-3
# The bounds below come from six cached voices of five engines (piper, VITS, MMS,
# glow-tts, matcha) that each spoke one to three sentences in English, Basque, Catalan
# or Occitan. Each bound sits far from what those voices measured.
#: Seconds of audio per letter or digit of the text, below which a sentence is too short
#: to hold the text. The voices measured 0.061 to 0.146 s per character.
MIN_SECONDS_PER_CHAR = 0.02
#: Seconds of audio per letter or digit of the text, above which a sentence is too long:
#: a voice that loops or does not stop. The default of --max-seconds-per-char.
MAX_SECONDS_PER_CHAR = 1.0
#: Mean sample value above which the audio carries a DC offset. The voices measured at
#: most 0.002 in absolute value.
DC_LIMIT = 0.1
#: A sample at or above this absolute value is at full scale. phoonnx peak-normalises
#: each sentence, so a few samples per sentence reach it in healthy audio.
FULL_SCALE = 0.99
#: Fraction of samples at full scale above which the audio is hard-clipped. The voices
#: measured at most 0.00004.
CLIP_FRACTION = 0.01
#: Median spectral flatness of the loud frames above which the audio is noise. The voices
#: measured at most 0.009 on ordinary text and 0.164 on a line dense in fricatives;
#: white noise measures 0.56. Coloured noise and speech under
#: noise stay below the bound: only the ASR score catches those.
NOISE_FLATNESS = 0.3
#: Sentence faults, most severe first. A voice with no passing sentence gets the first
#: fault that any of its sentences has.
PROBLEMS = ("nonfinite", "silent", "too_short", "too_long", "dc_offset", "clipped", "noise")
#: Statuses that mean the run did not test the voice, as opposed to a voice that failed.
UNTESTED = {"no_sentences", "needs_reference"}


# ---------------------------------------------------------------- language and text

def asr_lang(tag: str) -> str:
    """The language an ASR model must serve to judge a voice tagged `tag`."""
    import langcodes
    primary = tag.split("-")[0].lower()
    if primary in MACRO:
        return MACRO[primary]
    try:
        primary = langcodes.standardize_tag(primary).split("-")[0]
    except ValueError:
        pass
    return MACRO.get(primary, primary)


def spoken(text: str, lang: str) -> str:
    import text2spoken
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return text2spoken.normalize(text, lang)
        except Exception:
            return text


def normalise(text: str, lang: str) -> str:
    """text2spoken's reading, NFC, lower case, no punctuation.

    Letters and combining marks stay (a virama or a stress mark is part of the word),
    except the nonspacing marks of the Arabic script, which go for every language.
    Arabic also folds letter variants.
    """
    text = unicodedata.normalize("NFC", spoken(BLOCK.sub(" ", text), lang)).lower()
    text = "".join(c for c in text if not (unicodedata.category(c) == "Mn" and ARABIC_SCRIPT.match(c)))
    text = "".join(" " if unicodedata.category(c)[0] in "PSZC" else c for c in text)
    if asr_lang(lang) == "ar":
        text = text.translate(ARABIC_LETTERS)
    return " ".join(text.split())


def edits(a: list, b: list) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def wer(ref: str, hyp: str) -> float:
    words = ref.split()
    return edits(words, hyp.split()) / max(len(words), 1)


def cer(ref: str, hyp: str) -> float:
    chars = ref.replace(" ", "")
    return edits(list(chars), list(hyp.replace(" ", ""))) / max(len(chars), 1)


def package_versions() -> dict:
    """The installed version of each package in PACKAGES, None for one that is absent."""
    found = {}
    for name in PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def snapshot_of(path: str) -> dict:
    """The repo and commit of a path in the Hugging Face cache, empty for another path."""
    match = re.search(r"/models--([^/]+)/snapshots/([0-9a-f]+)", str(path))
    return {"repo": match[1].replace("--", "/", 1), "commit": match[2]} if match else {}


@contextmanager
def snapshot_paths():
    """The paths that huggingface_hub.snapshot_download returns while the block runs.

    onnx-asr imports snapshot_download from huggingface_hub when it loads a model, so the
    paths are the snapshots of the files that the session loaded.
    """
    import huggingface_hub
    original, seen = huggingface_hub.snapshot_download, []

    def record(*args, **kwargs):
        path = original(*args, **kwargs)
        seen.append(str(path))
        return path

    huggingface_hub.snapshot_download = record
    try:
        yield seen
    finally:
        huggingface_hub.snapshot_download = original


class Recognisers:
    """onnx-asr models, loaded once each, with a fixed thread count.

    `loaded` holds, per model name, the repo and commit of the snapshot that the session
    loaded and the precision that ran.
    """

    def __init__(self, threads: int):
        self.threads = threads
        self.models: dict = {}
        self.loaded: dict = {}

    def get(self, name: str):
        if name not in self.models:
            import onnx_asr
            import onnx_asr.utils
            import onnxruntime
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            precision = QUANTIZATION
            with snapshot_paths() as paths:
                if name == WHISPER:
                    from huggingface_hub import snapshot_download
                    path = snapshot_download(name, allow_patterns=[
                        "*.json", "*.txt", f"onnx/encoder_model_{QUANTIZATION}.onnx",
                        f"onnx/decoder_model_merged_{QUANTIZATION}.onnx"])
                    self.models[name] = onnx_asr.load_model("whisper", path, quantization=QUANTIZATION,
                                                            sess_options=options)
                else:
                    try:
                        self.models[name] = onnx_asr.load_model(name, quantization=QUANTIZATION,
                                                                sess_options=options)
                    except onnx_asr.utils.ModelFileNotFoundError:
                        # Some exports ship only the full-precision graphs.
                        precision = FULL_PRECISION
                        paths.clear()
                        self.models[name] = onnx_asr.load_model(name, sess_options=options)
            # The last snapshot is the one of the graphs; the first ones can hold the config only.
            self.loaded[name] = {**(snapshot_of(paths[-1]) if paths else {}), "precision": precision}
        return self.models[name]

    def provenance(self, name: str) -> dict:
        """Model id, repo, commit and precision of a loaded model, the model id only otherwise."""
        return {"model": name, **self.loaded.get(name, {})}

    def transcribe(self, name: str, lang: str, audio, rate: int) -> str:
        import numpy as np
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if rate not in (8000, 16000, 22050, 24000, 32000, 44100, 48000):
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(rate, 16000)
            audio, rate = resample_poly(audio, 16000 // g, rate // g).astype(np.float32), 16000
        options = {"language": WHISPER_CODES.get(lang, lang)} if name == WHISPER else {}
        return self.get(name).recognize(audio, sample_rate=rate, **options)


def score(lang: str, reference: str, transcript: str) -> dict:
    ref, hyp = normalise(reference, lang), normalise(transcript, lang)
    return {"reference": ref, "transcript": transcript, "transcript_normalised": hyp,
            "wer": wer(ref, hyp), "cer": cer(ref, hyp)}


def pooled(scored: list) -> tuple[float, float]:
    """WER and CER of all sentences together: wrong units over reference units."""
    words = sum(len(s["reference"].split()) for s in scored)
    chars = sum(len(s["reference"].replace(" ", "")) for s in scored)
    return (sum(s["wer"] * len(s["reference"].split()) for s in scored) / max(words, 1),
            sum(s["cer"] * len(s["reference"].replace(" ", "")) for s in scored) / max(chars, 1))


# ---------------------------------------------------------------- floor

def fleurs_codes() -> dict:
    """FLEURS locale per ASR language, from the dataset's own file list."""
    from huggingface_hub import HfApi
    codes = {}
    for name in HfApi().list_repo_files("google/fleurs", repo_type="dataset"):
        match = re.match(r"parquet-data/([a-z0-9_]+)/test-", name)
        if match and match.group(1) != "all":
            code = match.group(1)
            lang = asr_lang(code.split("_")[0])
            codes.setdefault(lang, code)
    return codes


def floor(args) -> int:
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    asr = Recognisers(args.threads)
    codes = fleurs_codes()
    wanted = args.lang or sorted(codes)
    result = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
    print(f"languages in: {len(wanted)}", flush=True)
    for lang in wanted:
        if lang in result or lang not in codes:
            result.setdefault(lang, {"verified": False, "reason": "no FLEURS test split"})
            continue
        # The split goes to a temporary folder and not to the shared cache, so removing
        # it afterwards cannot touch a file that another program cached.
        with tempfile.TemporaryDirectory() as folder:
            try:
                path = hf_hub_download("google/fleurs", f"parquet-data/{codes[lang]}/test-00000-of-00001.parquet",
                                       repo_type="dataset", local_dir=folder)
            except Exception as error:
                result[lang] = {"fleurs": codes[lang], "verified": False, "reason": describe(error)}
                continue
            rows = pq.ParquetFile(path).read_row_group(0).slice(0, args.clips + 3).to_pylist()
        tried = []
        for model in ASR_CANDIDATES.get(lang, []) + [WHISPER]:
            started, scored = time.time(), []
            try:
                for row in rows[:args.clips]:
                    audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                    scored.append(score(lang, row["transcription"] or row["raw_transcription"],
                                        asr.transcribe(model, lang, audio, rate)))
            except Exception as error:
                tried.append({"model": model, "error": f"{type(error).__name__}: {error}"[:300]})
                continue
            pooled_wer, pooled_cer = pooled(scored)
            tried.append({**asr.provenance(model), "clips": len(scored), "wer": pooled_wer, "cer": pooled_cer,
                          "seconds": round(time.time() - started, 1)})
            metric = "cer" if lang in UNSEGMENTED else "wer"
            if tried[-1][metric] <= (args.max_cer if metric == "cer" else args.max_wer):
                break
        usable = [t for t in tried if "error" not in t]
        metric = "cer" if lang in UNSEGMENTED else "wer"
        best = min(usable, key=lambda t: t[metric]) if usable else None
        limit = args.max_cer if metric == "cer" else args.max_wer
        result[lang] = {"fleurs": codes[lang], "tried": tried, "metric": metric, "limit": limit,
                        "model": best and best["model"], "repo": best and best.get("repo"),
                        "commit": best and best.get("commit"), "precision": best and best.get("precision"),
                        "wer": best and best["wer"], "cer": best and best["cer"],
                        "versions": package_versions(),
                        "verified": bool(best and best[metric] <= limit),
                        # Two clips after the scored ones: real sentences for the voice sweep.
                        "sentences": [r["raw_transcription"] for r in rows[args.clips:args.clips + 2]]}
        if args.reference_dir and len(rows) > args.clips + 2:
            # The clip after those: a speaker reference for voices that clone one.
            os.makedirs(args.reference_dir, exist_ok=True)
            row = rows[args.clips + 2]
            audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            sf.write(Path(args.reference_dir) / f"{lang}.wav", audio, rate)
            (Path(args.reference_dir) / f"{lang}.txt").write_text(row["raw_transcription"], encoding="utf-8")
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
        print(lang, result[lang]["model"], round(best[metric], 3) if best else None,
              "verified" if result[lang]["verified"] else "not verified", flush=True)
    print(f"languages in: {len(wanted)}  languages out: {sum(l in result for l in wanted)}  "
          f"verified: {sum(result[l]['verified'] for l in wanted if l in result)}")
    return 0 if all(l in result for l in wanted) else 1


def read_floor(path: str) -> dict:
    """The verified ASR model per language, from a file of either form.

    `floor` writes one entry per ASR language. A measurement file of docs/data,
    asr_floor_<lang>.json, holds one corpus WER of one model for the language in its
    name; it gets the entry that `floor` would write, with the same WER rule.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "corpus_wer" not in data:
        return data
    match = re.fullmatch(r"asr_floor_(.+)\.json", Path(path).name)
    if not match:
        raise ValueError(f"{path}: a single-language floor file must be named asr_floor_<lang>.json")
    return {asr_lang(match[1]): {
        "set": ", ".join(filter(None, [f"{data['dataset']}@{data['revision']}", data.get("selection")])),
        "clips": data["clips"], "model": data["model"],
        "metric": "wer", "limit": FLOOR_MAX_WER, "wer": data["corpus_wer"], "cer": None,
        "verified": data["corpus_wer"] <= FLOOR_MAX_WER, "sentences": []}}


def floor_set(entry: dict) -> str | None:
    """The name of the speech that the floor of `entry` was measured on."""
    return entry.get("set") or (entry.get("fleurs") and f"google/fleurs {entry['fleurs']}")


def read_floors(paths: list | None) -> dict:
    """The entries of several floor files in one table. Two files may not give one language."""
    table = {}
    for path in paths or []:
        for lang, entry in read_floor(path).items():
            if lang in table:
                raise ValueError(f"{path}: another --asr-floor file already gives the language {lang}")
            table[lang] = entry
    return table


def default_voices(langs: list) -> dict:
    """The voice that PhoonnxTTSPlugin.get_default_voice gives for each language, as
    {voice id: language}. Raises ValueError for a language with no voice, and when two
    languages get one voice, because a run holds one record per voice."""
    from phoonnx.opm import PhoonnxTTSPlugin
    chosen = {}
    for lang in langs:
        voice_id = PhoonnxTTSPlugin({"lang": lang}).get_default_voice(lang).voice_id
        if voice_id in chosen:
            raise ValueError(f"{chosen[voice_id]} and {lang} get the same default voice {voice_id}")
        chosen[voice_id] = lang
    return chosen


# ---------------------------------------------------------------- index and groups

def read_index() -> dict:
    from phoonnx.model_manager import TTSModelManager
    voices = {}
    for path in TTSModelManager.voice_index_files():
        for voice_id, entry in json.loads(path.read_text(encoding="utf-8")).items():
            voices[voice_id] = (path.name, entry)
    return voices


def urls(entry: dict) -> list[str]:
    found = [v for k, v in entry.items() if k.endswith("_url") and isinstance(v, str)]
    found += [v for v in (entry.get("aux_model_urls") or {}).values() if isinstance(v, str)]
    return found


def model_key(entry: dict) -> tuple:
    """The graph and weight files a voice loads. Voices with one key share a download."""
    return tuple(sorted(u for u in urls(entry) if GRAPH_FILE.search(u.split("?")[0]))) or (entry["model_url"],)


def read_sentences(path: str, ids: list[str]) -> dict:
    rows = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t", quoting=csv.QUOTE_NONE):
            if row["id"] in ids:
                rows[row["lang"]].append({"id": row["id"], "text": row["text"],
                                          "native": not row["source"].startswith("script:")})
    return rows


def repos(entry: dict) -> set[str]:
    """The Hugging Face repos a voice downloads from."""
    return {match["repo"] for u in urls(entry) if (match := HF_URL.match(u.split("?")[0]))}


def cached_repos(cache: str) -> set[str]:
    """The model repos that have a folder in the cache."""
    return {name[len("models--"):].replace("--", "/", 1)
            for name in os.listdir(cache) if name.startswith("models--")}


def evict(names: set[str], cache: str) -> None:
    """Delete these model repos from the cache, the shared blob store included.

    huggingface_hub's own deletion runs on a view of the cache that holds one repo at a
    time. Its delete_revisions looks a commit hash up in whichever cached repo holds it
    first, and a moved repo shares its commit hashes with its old id, so the view keeps
    it from picking the other id. Its execute() also clears the files that only this
    repo used from the cache-wide blob store, which removing the repo folder does not.
    """
    import dataclasses
    from huggingface_hub import scan_cache_dir
    info = scan_cache_dir(cache)
    for repo in info.repos:
        if repo.repo_type == "model" and repo.repo_id in names:
            view = dataclasses.replace(info, repos=frozenset([repo]))
            view.delete_revisions(*(rev.commit_hash for rev in repo.revisions)).execute()


def cache_bytes(path: str) -> int:
    """Bytes held by the files under `path`, symlinks not counted."""
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            full = os.path.join(root, name)
            if not os.path.islink(full):
                total += os.path.getsize(full)
    return total


def free_bytes(path: str) -> int:
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize


# ---------------------------------------------------------------- worker

class VoiceTimeout(BaseException):
    """Raised by the alarm. A BaseException, so a voice's own error handling cannot swallow it."""


def on_alarm(*_):
    raise VoiceTimeout("no result in the time limit")


def cap_threads(threads: int) -> None:
    """Give every onnxruntime session `threads` intra-op threads.

    phoonnx builds sessions with default options, and onnxruntime then starts one
    pinned thread per core, which overrides taskset. The cap changes how many threads
    run, not what the graph computes.
    """
    import onnxruntime

    class CappedSession(onnxruntime.InferenceSession):
        def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
            sess_options = sess_options or onnxruntime.SessionOptions()
            sess_options.intra_op_num_threads = threads
            sess_options.inter_op_num_threads = 1
            super().__init__(path_or_bytes, sess_options, *args, **kwargs)

    onnxruntime.InferenceSession = CappedSession


def describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {' '.join(str(error).split())}"[:400]


def reference_clip(directory: str | None, lang: str):
    """A speech clip and its text for voices that clone a speaker, if one is given."""
    if not directory:
        return None
    for name in (asr_lang(lang), "default"):
        wav = Path(directory) / f"{name}.wav"
        if wav.exists():
            text = wav.with_suffix(".txt")
            return str(wav), text.read_text(encoding="utf-8").strip() if text.exists() else None
    return None


def flatness(audio) -> float:
    """Median spectral flatness of the frames within 20 dB of the loudest frame.

    Flatness is the geometric over the arithmetic mean of the power spectrum: near 0 for
    voiced speech, near 0.56 for white noise. 0 when no frame has any energy.
    """
    import numpy as np
    frame, hop = 1024, 512
    if len(audio) < frame:
        return 0.0
    frames = np.stack([audio[i:i + frame] for i in range(0, len(audio) - frame + 1, hop)]) * np.hanning(frame)
    energy = np.sqrt(np.mean(frames ** 2, axis=1))
    loud = frames[energy > 0.1 * energy.max()]
    if not len(loud):
        return 0.0
    power = np.abs(np.fft.rfft(loud, axis=1)) ** 2 + 1e-12
    return float(np.median(np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1)))


def measure(audio, rate: int, text: str, max_seconds_per_char: float = MAX_SECONDS_PER_CHAR) -> dict:
    """Level and faults of one sentence's audio, the faults listed in `problems`.

    nonfinite: a NaN or infinite sample. silent: RMS below SILENCE_RMS. too_short: less
    than MIN_SECONDS_PER_CHAR seconds per letter or digit of `text`. too_long: more than
    `max_seconds_per_char` seconds per letter or digit of `text`. dc_offset: a mean
    above DC_LIMIT. clipped: more than CLIP_FRACTION of the samples at full scale.
    noise: a spectral flatness above NOISE_FLATNESS, which white noise has.
    """
    import numpy as np
    finite = np.isfinite(audio)
    clean = np.where(finite, audio, 0.0)
    duration = len(audio) / rate if rate else 0.0
    rms = float(np.sqrt(np.mean(clean ** 2))) if audio.size else 0.0
    dc = float(np.mean(clean)) if audio.size else 0.0
    clipped = float(np.mean(np.abs(clean) >= FULL_SCALE)) if audio.size else 0.0
    flat = flatness(clean)
    chars = sum(c.isalnum() for c in text)
    checks = {"nonfinite": not finite.all(),
              "silent": rms < SILENCE_RMS,
              "too_short": duration < chars * MIN_SECONDS_PER_CHAR,
              # A text with no letter or digit gives no length to measure the audio by.
              "too_long": bool(chars) and duration > chars * max_seconds_per_char,
              "dc_offset": abs(dc) > DC_LIMIT,
              "clipped": clipped > CLIP_FRACTION,
              "noise": flat > NOISE_FLATNESS}
    return {"duration": round(duration, 3), "peak": round(float(np.abs(clean).max()) if audio.size else 0.0, 5),
            "rms": round(rms, 6), "dc": round(dc, 5), "clipped": round(clipped, 5), "flatness": round(flat, 4),
            "problems": [name for name in PROBLEMS if checks[name]]}


def voice_status(sentences: list) -> tuple[str, str | None]:
    """The status of a voice that loaded, and its error, from its sentence results."""
    if not sentences:
        return "no_sentences", None
    bad = [s for s in sentences if "error" in s or s["problems"]]
    if not bad:
        return "ok", None
    error = "; ".join(f"{s['id']}: {s.get('error') or ', '.join(s['problems'])}" for s in bad)
    if len(bad) < len(sentences):
        return "partial", error
    found = {p for s in bad for p in s.get("problems", [])}
    return next((p for p in PROBLEMS if p in found), "synth_failed"), error


def open_voice(record: dict, entry: dict, path: str, seed: int = 0):
    """Load the voice through `path` and give it with a function that speaks one sentence.

    index: TTSModelInfo.load. manual: TTSVoice.load on the downloaded files, with the
    engine parameters of the index entry when it has auxiliary files; a config whose
    language is `und` (one config that many languages share) gets the index language,
    and the record holds it as `lang_code_given`. plugin: PhoonnxTTSPlugin.get_tts, with
    `voice=` unless the record holds a `requested_lang`: then the plugin chooses the
    voice from the language alone, as a user's device does, and the record holds that
    choice as `plugin_voice`. The speak function takes the text and a SynthesisConfig
    and returns (audio, sample rate). The plugin builds its own SynthesisConfig and has no
    seed option, so on the plugin path `seed` joins the extra parameters of each call
    that the plugin makes, and the speak function passes only the reference of its
    config to the plugin.
    """
    import numpy as np
    from phoonnx.model_manager import TTSModelInfo

    def speak_with(voice):
        def speak(text, syn):
            chunks = list(voice.synthesize(text, syn))
            audio = (np.concatenate([c.audio_float_array.reshape(-1) for c in chunks])
                     if chunks else np.zeros(0, dtype=np.float32))
            return audio, chunks[0].sample_rate if chunks else voice.config.sample_rate
        return speak

    if path == "index":
        voice = TTSModelInfo(**entry).load()
        return voice, speak_with(voice)
    if path == "manual":
        from phoonnx.voice import TTSVoice
        info = TTSModelInfo(**entry)

        def load(lang_code=None):
            return TTSVoice.load(model_path=info.download_model(), config_path=info.hub_path(info.config_url),
                                 vocab_path=info.hub_path(info.vocab_url),
                                 tokenizer_config_path=info.hub_path(info.tokenizer_config_url),
                                 # merged over the engine_params of the config
                                 engine_params=info.engine_params() if info.aux_model_urls else None,
                                 lang_code=lang_code)
        voice = load()
        if voice.config.lang_code == "und":
            record["lang_code_given"] = entry["lang"]
            voice = load(entry["lang"])
        return voice, speak_with(voice)
    import soundfile as sf
    from phoonnx.opm import PhoonnxTTSPlugin
    lang = record.get("requested_lang") or entry["lang"]
    plugin = PhoonnxTTSPlugin({"lang": lang})
    named = None if record.get("requested_lang") else record["voice"]
    record["plugin_voice"] = named or plugin.get_default_voice(lang).voice_id
    if record["plugin_voice"] != record["voice"]:
        raise ValueError(f"the plugin chose {record['plugin_voice']} for {lang}")
    voice = plugin.get_model(record["plugin_voice"])
    plugin_synthesize = voice.synthesize

    def seeded(text, syn_config=None, *args, **kwargs):
        import dataclasses
        from phoonnx.config import SynthesisConfig
        syn_config = syn_config or SynthesisConfig()
        syn_config = dataclasses.replace(syn_config, extra={"seed": seed, **syn_config.extra})
        return plugin_synthesize(text, syn_config, *args, **kwargs)

    # The plugin speaks with this voice object (its cache gives it back), and
    # synthesize_wav calls synthesize on it.
    voice.synthesize = seeded

    def speak(text, syn):
        reference = syn.reference
        with tempfile.TemporaryDirectory() as folder:
            wav = os.path.join(folder, "plugin.wav")
            plugin.get_tts(text, wav, lang=lang, voice=named,
                           speaker_reference=reference and reference.audio,
                           speaker_reference_text=reference and reference.text)
            audio, rate = sf.read(wav, dtype="float32")
        return audio, rate
    return voice, speak


def synthesise_voice(record: dict, entry: dict, sentences: list, args) -> None:
    """Fill `record` as the voice loads and speaks, so a timeout keeps what was done."""
    import dataclasses
    import hashlib
    import numpy as np
    import soundfile as sf
    from phoonnx.config import SpeakerReference, SynthesisConfig

    record.update(path=args.path, phoneme_type=entry["phoneme_type"],
                  requires_reference=bool(entry.get("requires_reference")), sentences=[])
    voice_id = record["voice"]
    started = time.time()
    try:
        voice, speak = open_voice(record, entry, args.path, args.seed)
    except (Exception, SystemExit) as error:
        record.update(status="load_failed", error=describe(error), load_seconds=round(time.time() - started, 2))
        return
    record["load_seconds"] = round(time.time() - started, 2)
    config = voice.config
    record["resolved"] = {"adapter": type(voice.adapter).__name__, "lang_code": config.lang_code,
                          "phoneme_type": config.phoneme_type.value,
                          "alphabet": config.alphabet.value,
                          "sample_rate": config.sample_rate}
    try:
        record["resolved"]["phonemizer"] = dataclasses.asdict(voice.frontend.identity())
    except Exception as error:
        record["resolved"]["phonemizer"] = {"error": describe(error)}
    model = HF_URL.match(entry["model_url"].split("?")[0])
    if model:
        from huggingface_hub import try_to_load_from_cache
        from phoonnx.downloads import fetch_source
        repo_id, revision, filename = fetch_source(model["repo"], model["rev"], model["path"])
        path = try_to_load_from_cache(repo_id, filename, revision=revision)
        if isinstance(path, str) and "/snapshots/" in path:
            record["snapshot"] = path.split("/snapshots/")[1].split("/")[0]
    # Engines that draw noise in numpy read `seed` from the call's extra parameters; the
    # others ignore it, and their noise comes from onnxruntime, which the worker seeded.
    syn = SynthesisConfig(extra={"seed": args.seed})
    if entry.get("requires_reference"):
        clip = reference_clip(args.reference_dir, entry["lang"])
        if clip is None:
            record.update(status="needs_reference", error="requires_reference and no --reference-dir clip")
            return
        syn = SynthesisConfig(reference=SpeakerReference(audio=clip[0], text=clip[1]), extra={"seed": args.seed})
    for number, sentence in enumerate(sentences):
        result = {"id": sentence["id"], "text": sentence["text"], "native": sentence["native"]}
        random.seed(number)
        np.random.seed(number)
        began = time.time()
        try:
            audio, rate = speak(sentence["text"], syn)
            seconds = time.time() - began
            result.update(measure(audio, rate, sentence["text"], args.max_seconds_per_char))
            result.update(rtf=round(seconds / result["duration"], 4) if result["duration"] else None,
                          sample_rate=rate,
                          sha256=hashlib.sha256(np.ascontiguousarray(audio, dtype=np.float32).tobytes()).hexdigest())
            if args.audio_dir and audio.size:
                wav = Path(args.audio_dir) / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', voice_id)}__{sentence['id']}.wav"
                sf.write(wav, np.where(np.isfinite(audio), audio, 0.0), rate, subtype="PCM_16")
                result["wav"] = str(wav)
        except (Exception, SystemExit) as error:
            result["error"] = describe(error)
        record["sentences"].append(result)
    status, error = voice_status(record["sentences"])
    record["status"] = status
    if error:
        record["error"] = error
    spoken_rows = [s for s in record["sentences"] if "error" not in s]
    if spoken_rows:
        record.update(duration=round(sum(s["duration"] for s in spoken_rows), 3),
                      peak=max(s["peak"] for s in spoken_rows),
                      rms=round(sum(s["rms"] for s in spoken_rows) / len(spoken_rows), 6),
                      rtf=round(sum(s["rtf"] or 0 for s in spoken_rows) / len(spoken_rows), 4))


def worker(args) -> int:
    """Synthesise the voices named on stdin, printing one JSON event per line."""
    # The seed must be set before the first InferenceSession exists: a session reads it
    # when it is built. cap_threads only patches the class, read_index only reads the
    # index file, and voices load in the loop below.
    import onnxruntime
    onnxruntime.set_seed(args.seed)
    cap_threads(args.threads)
    signal.signal(signal.SIGALRM, on_alarm)
    index = read_index()
    sentences = read_sentences(args.sentences, args.sentence_ids)
    floor_file = read_floors(args.asr_floor)
    versions = package_versions()
    for line in sys.stdin:
        voice_id, _, requested = line.strip().partition("\t")
        if not voice_id:
            continue
        index_file, entry = index[voice_id]
        # A voice that --default-voices chose speaks the sentences of the requested language:
        # the index can tag the voice with the bare language (da) and the sentence file with the
        # locale (da-DK).
        rows = list(sentences.get(requested or entry["lang"], []))
        verified = floor_file.get(asr_lang(entry["lang"]), {})
        if verified.get("verified"):
            rows += [{"id": f"fleurs_{n}", "text": text, "native": True}
                     for n, text in enumerate(verified.get("sentences", []))]
        print(json.dumps({"event": "start", "voice": voice_id}), flush=True)
        record = {"voice": voice_id, "index_file": index_file, "engine": entry.get("engine"), "lang": entry["lang"],
                  **({"requested_lang": requested} if requested else {}), "seed": args.seed, "versions": versions}
        signal.alarm(args.timeout)
        try:
            synthesise_voice(record, entry, rows, args)
        except VoiceTimeout as error:
            spoke = sum("duration" in s for s in record.get("sentences", []))
            record.update(status="timeout", error=f"{error} ({args.timeout} s); {spoke} sentences spoke before it")
        finally:
            signal.alarm(0)
        print(json.dumps({"event": "result", "record": record}, ensure_ascii=False), flush=True)
    return 0


# ---------------------------------------------------------------- run

def cpu_sets(spec: str, jobs: int) -> list[str | None]:
    if not spec:
        return [None] * jobs
    cpus = []
    for part in spec.split(","):
        low, _, high = part.partition("-")
        cpus += list(range(int(low), int(high or low) + 1))
    size = max(1, len(cpus) // jobs)
    return [",".join(map(str, cpus[i * size:(i + 1) * size])) for i in range(jobs)]


def input_errors(args, index: dict) -> list[str]:
    """What is wrong with the options of `run`, checked before any worker starts."""
    errors = []
    for name in ("jobs", "group_size", "timeout", "threads"):
        if getattr(args, name) < 1:
            errors.append(f"--{name.replace('_', '-')} must be at least 1")
    if not args.max_seconds_per_char > MIN_SECONDS_PER_CHAR:
        errors.append(f"--max-seconds-per-char must be above {MIN_SECONDS_PER_CHAR}")
    try:
        if not any(read_sentences(args.sentences, args.sentence_ids).values()):
            errors.append(f"--sentences {args.sentences}: no row has an id in --sentence-ids {args.sentence_ids}")
    except (OSError, ValueError, KeyError, csv.Error) as error:
        errors.append(f"--sentences {args.sentences}: {describe(error)}")
    try:
        read_floors(args.asr_floor)
    except (OSError, ValueError, KeyError, TypeError) as error:
        errors.append(f"--asr-floor: {describe(error)}")
    if args.reference_dir and not Path(args.reference_dir).is_dir():
        errors.append(f"--reference-dir {args.reference_dir}: not a directory")
    if args.voices:
        try:
            unknown = sorted(set(Path(args.voices).read_text().split()) - set(index))
        except OSError as error:
            errors.append(f"--voices {args.voices}: {describe(error)}")
        else:
            errors += [f"--voices {args.voices}: not in the index: {voice_id}" for voice_id in unknown]
    return errors


def run(args) -> int:
    index = read_index()
    errors = input_errors(args, index)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 2
    requested = {}
    if args.default_voices:
        try:
            requested = default_voices(args.default_voices)
        except ValueError as error:
            print(f"--default-voices: {describe(error)}", file=sys.stderr)
            return 2
        missing = sorted(set(requested) - set(index))
        if missing:
            print(f"--default-voices: not in the index: {' '.join(missing)}", file=sys.stderr)
            return 2
    chosen = {v: e for v, e in index.items() if (not args.engine or e[1].get("engine") in args.engine)
              and (not requested or v in requested)}
    if args.voices:
        wanted = set(Path(args.voices).read_text().split())
        chosen = {v: e for v, e in chosen.items() if v in wanted}
    synth_path = Path(args.out + ".synth")
    done = {}
    if synth_path.exists():
        for line in synth_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            done[record["voice"]] = record
    resumed = set(done)
    groups = defaultdict(list)
    for voice_id, (_, entry) in sorted(chosen.items()):
        if voice_id not in done:
            groups[model_key(entry)].append(voice_id)
    # A large group is split so that its voices run in several slots; files stay cached
    # until no pending or running voice names them.
    queue = sorted((g[i:i + args.group_size] for g in groups.values() for i in range(0, len(g), args.group_size)),
                   key=lambda g: (chosen[g[0]][1].get("engine") or "", g[0]))
    print(f"voices in: {len(chosen)}  groups to run: {len(queue)}  already done: {len(done)}", flush=True)
    if args.asr_floor and not args.audio_dir:
        args.audio_dir = args.out + ".audio"
    if args.audio_dir:
        os.makedirs(args.audio_dir, exist_ok=True)

    command = [sys.executable, os.path.abspath(__file__), "worker", "--sentences", args.sentences,
               "--timeout", str(args.timeout), "--threads", str(args.threads), "--seed", str(args.seed),
               "--max-seconds-per-char", str(args.max_seconds_per_char), "--path", args.path,
               "--sentence-ids", *args.sentence_ids]
    for path in args.asr_floor or []:
        command += ["--asr-floor", path]
    for flag in ("reference_dir", "audio_dir"):
        if getattr(args, flag):
            command += [f"--{flag.replace('_', '-')}", getattr(args, flag)]
    slots = cpu_sets(args.cpus, args.jobs)
    running = {}
    sink = open(synth_path, "a", encoding="utf-8")
    from huggingface_hub.constants import HF_HUB_CACHE as cache
    os.makedirs(cache, exist_ok=True)
    cached_before = cached_repos(cache)

    def launch(number, voices):
        slot = slots[number]
        prefix = ["nice", "-n", str(args.nice)] + (["taskset", "-c", slot] if slot else [])
        voice_list = Path(f"{args.out}.slot{number}")
        # A line is the voice id, then a tab and the requested language for --default-voices.
        voice_list.write_text("".join(f"{v}\t{requested.get(v, '')}\n" for v in voices), encoding="utf-8")
        with open(voice_list, encoding="utf-8") as stdin, open(args.out + ".worker.log", "a") as log:
            process = subprocess.Popen(prefix + command, stdin=stdin, stdout=subprocess.PIPE, stderr=log,
                                       env={**os.environ, "OMP_NUM_THREADS": str(args.threads)})
        os.set_blocking(process.stdout.fileno(), False)
        return {"process": process, "voices": list(voices), "current": None, "seen": time.time(), "buffer": b""}

    def evict_finished(group):
        """Evict a finished group's repos that this run downloaded and that no pending or
        running voice downloads from."""
        pending = [v for g in queue for v in g] + [v for job in running.values() for v in job["voices"]]
        in_use = {r for v in pending for r in repos(index[v][1])}
        finished = {r for v in group for r in repos(index[v][1])}
        evict(finished - in_use - cached_before, cache)

    def record(entry):
        sink.write(json.dumps(entry, ensure_ascii=False) + "\n")
        sink.flush()
        done[entry["voice"]] = entry

    def stub(voice_id, status, error):
        index_file, entry = index[voice_id]
        return {"voice": voice_id, "index_file": index_file, "engine": entry.get("engine"), "lang": entry["lang"],
                **({"requested_lang": requested[voice_id]} if voice_id in requested else {}), "path": args.path,
                "status": status, "error": error, "seed": args.seed, "versions": package_versions()}

    while queue or running:
        for slot in range(len(slots)):
            if slot in running or not queue:
                continue
            if args.min_free_gb and free_bytes(cache) < args.min_free_gb * 1e9 or \
                    args.max_cache_gb and running and cache_bytes(cache) > args.max_cache_gb * 1e9:
                print("cache disk too full, waiting for a running group to end", flush=True)
                time.sleep(60)
                break
            group = queue.pop(0)
            running[slot] = launch(slot, group)
            running[slot]["group"] = group
        time.sleep(0.5)
        for slot, job in list(running.items()):
            process = job["process"]
            try:
                job["buffer"] += os.read(process.stdout.fileno(), 1 << 20)
            except BlockingIOError:
                pass
            *lines, job["buffer"] = job["buffer"].split(b"\n")
            for line in lines:
                if not line.startswith(b"{"):
                    continue
                event = json.loads(line.decode("utf-8"))
                job["seen"] = time.time()
                if event["event"] == "start":
                    job["current"] = event["voice"]
                else:
                    record(event["record"])
                    job["voices"].remove(event["record"]["voice"])
                    job["current"] = None
                    print(f"{len(done)}/{len(chosen)} {event['record']['status']:<12} {event['record']['voice']}",
                          flush=True)
            stalled = time.time() - job["seen"] > args.timeout + 120
            if process.poll() is None and not stalled:
                continue
            if stalled:
                process.kill()
            process.wait()
            process.stdout.close()
            remaining = job["voices"]
            # A worker that ends before it starts a voice is blamed on the next one, so
            # every relaunch uses up a voice and a worker that cannot start ends the group.
            failed = job["current"] if job["current"] in remaining else (remaining[0] if remaining else None)
            if failed:
                record(stub(failed, "timeout" if stalled else "crash",
                            f"worker {'stopped answering' if stalled else f'exited {process.returncode}'} "
                            f"{'on' if failed == job['current'] else 'before it started'} this voice"))
                remaining.remove(failed)
            del running[slot]
            if remaining:
                running[slot] = launch(slot, remaining)
                running[slot]["group"] = job["group"]
            elif args.evict:
                evict_finished(job["group"])
    sink.close()
    return score_run(args, index, chosen, done, resumed)


def score_run(args, index, chosen, done, resumed=frozenset()) -> int:
    """Add ASR results to every synthesised sentence of a verified language, then write --out."""
    floor_file = read_floors(args.asr_floor)
    asr = Recognisers(args.threads * max(args.jobs, 1))
    out_done = set()
    if Path(args.out).exists():
        out_done = {json.loads(l)["voice"] for l in Path(args.out).read_text(encoding="utf-8").splitlines()}
    import soundfile as sf
    pending = sorted((v for v in chosen if v not in out_done),
                     key=lambda v: asr_lang(index[v][1]["lang"]))
    held = len(chosen) - len(pending)
    dropped = sum(v in out_done and v not in resumed for v in chosen)
    print(f"voices in --out before this step: {held}, of them synthesised in this run and not written: {dropped}")
    with open(args.out, "a", encoding="utf-8") as sink:
        for voice_id in pending:
            record = done[voice_id]
            lang = asr_lang(record["lang"])
            verified = floor_file.get(lang, {})
            # floor: the score of the ASR model on human speech; set: the speech it was measured on.
            record["asr"] = {"lang": lang, "model": verified.get("model"),
                             "verified": bool(verified.get("verified")),
                             "floor": verified.get(verified.get("metric", "wer")),
                             "set": floor_set(verified)}
            if verified.get("verified"):
                scored = []
                for sentence in record.get("sentences", []):
                    if "wav" not in sentence or not sentence["native"]:
                        continue
                    audio, rate = sf.read(sentence["wav"], dtype="float32")
                    sentence.update(score(lang, sentence["text"],
                                          asr.transcribe(verified["model"], lang, audio, rate)))
                    scored.append(sentence)
                if scored:
                    record["asr"].update(asr.provenance(verified["model"]))
                    record["wer"], record["cer"] = (round(value, 4) for value in pooled(scored))
                    metric = "cer" if lang in UNSEGMENTED else "wer"
                    limit = args.max_cer if metric == "cer" else args.max_wer
                    if record["status"] == "ok" and record[metric] > limit:
                        record.update(status="unintelligible",
                                      error=f"{metric.upper()} {record[metric]} is above {limit}")
            if not args.keep_audio:
                for sentence in record.get("sentences", []):
                    wav = sentence.pop("wav", None)
                    if wav and os.path.exists(wav):
                        os.remove(wav)
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
    results = [json.loads(l) for l in Path(args.out).read_text(encoding="utf-8").splitlines()]
    ids = {r["voice"] for r in results}
    statuses = Counter(r["status"] for r in results if r["voice"] in chosen)
    failing = sum(n for status, n in statuses.items() if status != "ok" and status not in UNTESTED)
    print(f"voices in: {len(chosen)}  results out: {len(ids & set(chosen))}  failing: {failing}  {dict(statuses)}")
    return 0 if ids >= set(chosen) and len(results) == len(ids) and not failing and not dropped else 1


# ---------------------------------------------------------------- merge

def merge(args) -> int:
    """Join the result files of several runs into one file with no `wav` keys.

    With --asr-floor, `asr.set` takes the name that the floor file gives, and a record
    that was scored against another model or floor stops the merge.
    """
    table = read_floors(args.asr_floor)
    records = [json.loads(line) for path in args.runs
               for line in Path(path).read_text(encoding="utf-8").splitlines()]
    voices = Counter(r["voice"] for r in records)
    twice = sorted(v for v, n in voices.items() if n > 1)
    if twice:
        raise ValueError(f"voices in more than one run: {' '.join(twice)}")
    for record in records:
        for sentence in record.get("sentences", []):
            sentence.pop("wav", None)
        entry = table.get(record.get("asr", {}).get("lang"))
        if entry:
            given = (entry.get("model"), entry.get(entry.get("metric", "wer")))
            if given != (record["asr"]["model"], record["asr"]["floor"]):
                raise ValueError(f"{record['voice']}: the floor file gives {given}, the run used another")
            record["asr"]["set"] = floor_set(entry)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                              encoding="utf-8")
    print(f"records in: {len(records)}  records out: {len(records)}  files in: {len(args.runs)}")
    return 0


# ---------------------------------------------------------------- diff

#: How well a voice did: it spoke every sentence, some of them, or none.
RANK = {"ok": 2, "partial": 1}


def version_lines(old: dict, new: dict) -> list[str]:
    """One line per package whose versions differ between the records of two runs.

    A run can hold more than one version of a package when it resumed in another
    environment. A record without `versions` adds none.
    """
    def seen(records):
        found = defaultdict(set)
        for record in records.values():
            for name, value in (record.get("versions") or {}).items():
                found[name].add(str(value))
        return found

    def show(values):
        return ", ".join(sorted(values)) or "not recorded"

    a, b = seen(old), seen(new)
    return [f"version  {name}: {show(a[name])} -> {show(b[name])}"
            for name in sorted(set(a) | set(b)) if a[name] != b[name]]


def diff(args) -> int:
    def load(path):
        return {r["voice"]: r for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())}
    old, new = load(args.a), load(args.b)
    print("\n".join(version_lines(old, new)) or "versions: the same")
    lines, regressions = [], 0
    for voice_id in sorted(set(old) | set(new)):
        a, b = old.get(voice_id), new.get(voice_id)
        if a is None:
            lines.append(f"added  {voice_id}")
            continue
        if b is None:
            regressions += 1
            lines.append(f"REGRESSION missing {voice_id}: {a['status']} in A, no result in B")
            continue
        if b["status"] in UNTESTED:
            lines.append(f"untested  {voice_id}: {a['status']} -> {b['status']}")
            continue
        before, after = RANK.get(a["status"], 0), RANK.get(b["status"], 0)
        if after < before:
            regressions += 1
            lines.append(f"REGRESSION status {voice_id}: {a['status']} -> {b['status']}  {b.get('error', '')}")
            continue
        if after > before:
            lines.append(f"fixed  {voice_id}: {a['status']} -> {b['status']}")
        metric = "cer" if b.get("asr", {}).get("lang") in UNSEGMENTED else "wer"
        if metric in a and metric not in b and b["status"] in RANK:
            regressions += 1
            lines.append(f"REGRESSION {metric} {voice_id}: {a[metric]:.3f} -> no {metric} in B")
        elif metric in a and metric in b and b[metric] - a[metric] > args.wer_margin:
            regressions += 1
            lines.append(f"REGRESSION {metric} {voice_id}: {a[metric]:.3f} -> {b[metric]:.3f}")
    print("\n".join(lines))
    print(f"voices in A: {len(old)}  voices in B: {len(new)}  compared: {len(set(old) & set(new))}  "
          f"regressions: {regressions}")
    return 1 if regressions else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def synth_options(command):
        command.add_argument("--sentences", required=True)
        command.add_argument("--sentence-ids", nargs="+", default=["plain", "digits"])
        command.add_argument("--asr-floor", action="append",
                             help="a floor file; give it once per file, and two files may not give one language")
        command.add_argument("--path", choices=("index", "manual", "plugin"), default="index",
                             help="the load path of every voice (see open_voice)")
        command.add_argument("--reference-dir", help="<lang>.wav and <lang>.txt, or default.wav, for cloning voices")
        command.add_argument("--audio-dir")
        command.add_argument("--timeout", type=int, default=600, help="seconds per voice")
        command.add_argument("--threads", type=int, default=4, help="onnxruntime threads per worker")
        command.add_argument("--seed", type=int, default=0, help="onnxruntime seed of every worker")
        command.add_argument("--max-seconds-per-char", type=float, default=MAX_SECONDS_PER_CHAR,
                             help="seconds of audio per letter or digit above which a sentence is too_long")

    run_args = commands.add_parser("run", help="synthesise every voice and write one JSON line per voice")
    synth_options(run_args)
    run_args.add_argument("--out", required=True)
    run_args.add_argument("--jobs", type=int, default=1)
    run_args.add_argument("--cpus", help="CPU list split between the jobs, e.g. 0-11")
    run_args.add_argument("--nice", type=int, default=19)
    run_args.add_argument("--engine", action="append")
    run_args.add_argument("--voices", help="file with one voice id per line")
    run_args.add_argument("--default-voices", nargs="+", metavar="LANG",
                          help="run the voice that the OVOS plugin gives for each language")
    run_args.add_argument("--evict", action="store_true", help="remove a group's files from the cache after it")
    run_args.add_argument("--min-free-gb", type=float, default=0, help="wait while the cache disk has less free")
    run_args.add_argument("--max-cache-gb", type=float, default=0,
                          help="start no new group while the Hugging Face cache holds more than this")
    run_args.add_argument("--keep-audio", action="store_true")
    run_args.add_argument("--group-size", type=int, default=40, help="most voices one worker runs in a row")
    # An ASR model passes `floor` at a WER of up to 0.30 on human speech, so a voice's
    # limit sits above that. A voice that says the wrong words scores near 1.0.
    run_args.add_argument("--max-wer", type=float, default=0.5,
                          help="mean WER above which an ok voice becomes unintelligible")
    run_args.add_argument("--max-cer", type=float, default=0.35,
                          help="mean CER above which an ok voice becomes unintelligible, "
                               "for scripts without spaces")
    run_args.set_defaults(run=run)

    worker_args = commands.add_parser("worker", help=argparse.SUPPRESS)
    synth_options(worker_args)
    worker_args.set_defaults(run=worker)

    floor_args = commands.add_parser("floor", help="score the ASR models on FLEURS speech")
    floor_args.add_argument("--out", required=True)
    floor_args.add_argument("--lang", action="append", help="ASR language codes; default every FLEURS language")
    floor_args.add_argument("--clips", type=int, default=15)
    floor_args.add_argument("--reference-dir", help="also save one FLEURS clip per language here, for cloning voices")
    floor_args.add_argument("--max-wer", type=float, default=FLOOR_MAX_WER)
    floor_args.add_argument("--max-cer", type=float, default=FLOOR_MAX_CER)
    floor_args.add_argument("--threads", type=int, default=4)
    floor_args.set_defaults(run=floor)

    merge_args = commands.add_parser("merge", help="join the result files of several runs")
    merge_args.add_argument("runs", nargs="+")
    merge_args.add_argument("--out", required=True)
    merge_args.add_argument("--asr-floor", action="append", help="the floor files of the runs")
    merge_args.set_defaults(run=merge)

    diff_args = commands.add_parser("diff", help="list the regressions between two runs")
    diff_args.add_argument("a")
    diff_args.add_argument("b")
    diff_args.add_argument("--wer-margin", type=float, default=0.15)
    diff_args.set_defaults(run=diff)

    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
