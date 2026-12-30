""":func:`standalone_example`, which renders the example of one voice."""
import json
from typing import Any, Dict, Optional

from . import frontend, single_graph
from .common import UnsupportedExample, hub
from .index_templates import INDEX_TEMPLATES, REFUSED_ENGINES


INSTALL = "onnxruntime numpy huggingface_hub"


def standalone_example(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str,
                       text: Optional[str] = None, lang: Optional[str] = None,
                       overrides: Optional[Dict[str, str]] = None) -> str:
    """The Python code block of a card: download the voice, build its ids, run it, write a WAV.

    ``config`` is the parsed voice config. ``files`` names the repo's files and the
    graphs' inputs and outputs:

    - ``model``, ``config``: file names in the repo (``model.onnx``, ``config.json``);
    - ``inputs``, ``outputs``: the model graph's names, as :func:`onnx_io` returns them;
    - ``vocoder``: for a spectrogram model, ``{"repo", "file", "type", "inputs",
      "config"}``, where ``config`` is the parsed ``vocoder.json`` and ``repo`` is
      left out when the vocoder is in the voice's own repo;
    - ``style``: for StyleTTS2, the voice's style file as ``{"repo", "file"}``, where
      ``repo`` is left out when the file is in the voice's own repo;
    - ``decode``: for a VITS split at the prior, the decoder graph's file name;
    - ``dictionary``: for a vosk voice, the pronunciation dictionary that the voice
      index names as ``{"repo", "file"}``, where ``repo`` is left out when the file
      is in the voice's own repo. phoonnx loads it as the phonemizer model when the
      config names no ``phonemizer_model``.

    ``text`` is the card's sample sentence, and ``lang`` the phonemizer language when
    the voice index sets one that differs from the config's ``lang_code``.
    ``overrides`` holds :func:`index_overrides` of the voice index entry: the text
    path of a voice with no config.json. phoonnx reads the config without them to
    tell a Piper config from a phoonnx side-car, so the caller passes them here and
    does not merge them into ``config``.

    For an engine in :data:`INDEX_TEMPLATES` (a model of several graphs, a text
    tokenizer or a generation loop), ``config`` is the voice index entry and
    ``files`` is :func:`index_files` of that entry; ``lang`` and ``overrides`` are
    not used, as the entry names the language and the input.
    """
    engine = config.get("engine") or "piper"
    if engine in REFUSED_ENGINES:
        raise UnsupportedExample(REFUSED_ENGINES[engine])
    if engine in INDEX_TEMPLATES:
        return "```python\n" + INDEX_TEMPLATES[engine](config, files, repo_id=repo_id, text=text) + "\n```"
    voice = {**config, **(overrides or {})}
    lang = frontend.lang(config, lang)
    piper = frontend.is_piper(config)
    diacritize, diacritics_extra = frontend.diacritize(config, lang, piper, frontend.phoneme_type_of(voice))
    model = (f'"{voice["phonemizer_model"]}"' if voice.get("phonemizer_model") else
             hub({"repo": repo_id, **files["dictionary"]}, repo_id) if files.get("dictionary") else None)
    phonemes, extra = frontend.phonemes(voice, lang, frontend.keeps_punctuation(config, piper), model)
    ids, pad = frontend.ids(voice, piper)
    run = single_graph.run(engine, voice, files, pad)
    extras = ",".join(dict.fromkeys(filter(None, (extra, *(diacritics_extra or "").split(",")))))
    install = f'# pip install {INSTALL} "scriptconv[{extras}]"'
    if frontend.phoneme_type_of(voice) == "espeak":
        install += "  # and the espeak-ng program"
    imports = ["import json", "import wave", "",
               "import numpy as np", "import onnxruntime", "from huggingface_hub import hf_hub_download"]
    if diacritize:
        imports.append("from quebra_frases import sentence_tokenize")
    imports.append("from scriptconv.phonemizers import get_phonemizer")
    if diacritize:
        imports.append("from text2tashkeel import Diacritizer")
    lines = [install, *imports, "",
             f'repo = "{repo_id}"',
             f'config = json.load(open(hf_hub_download(repo, "{files.get("config", "config.json")}"), encoding="utf-8"))',
             "", f"text = {_text(text, config)}", *diacritize, phonemes, "", ids, "", run, "", _wav(config)]
    return "```python\n" + "\n".join(lines) + "\n```"


def _text(text: Optional[str], config: Dict[str, Any]) -> str:
    if text:
        return json.dumps(text, ensure_ascii=False)
    return f'"..."  # a sentence in {config.get("lang_code") or "the voice language"}'


def _wav(config: Dict[str, Any]) -> str:
    rate = (config.get("audio") or {}).get("sample_rate") or config.get("sample_rate")
    if not rate:
        raise UnsupportedExample("the config gives no sample rate")
    return "\n".join([
        'with wave.open("output.wav", "wb") as wav:',
        "    wav.setnchannels(1)",
        "    wav.setsampwidth(2)",
        f"    wav.setframerate({rate})  # the voice's sample rate",
        "    wav.writeframes((audio / np.abs(audio).max() * 32767).astype(np.int16).tobytes())"])
