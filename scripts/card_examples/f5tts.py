"""The F5-TTS example."""
import json
from typing import Any, Dict, Optional

from .common import UnsupportedExample, hub, write_wav


_F5_IO = {"preprocess_path": ({"audio", "text_ids", "max_duration"},
                              ["noise", "rope_cos_q", "rope_sin_q", "rope_cos_k", "rope_sin_k", "cat_mel_text",
                               "cat_mel_text_drop", "ref_signal_len"]),
          "decode_path": ({"denoised", "ref_signal_len"}, None)}


def f5tts(config: Dict[str, Any], files: Dict[str, Any], *, repo_id: str, text: Optional[str]) -> str:
    for key in ("model", "config", "preprocess_path", "decode_path"):
        if key not in files:
            raise UnsupportedExample(f"an F5-TTS voice with no {key}")
    for key, (inputs, outputs) in _F5_IO.items():
        if "inputs" in files[key] and (set(files[key]["inputs"]) != inputs
                                       or (outputs and list(files[key]["outputs"]) != outputs)):
            raise UnsupportedExample(f"F5-TTS {key} names {sorted(files[key]['inputs'])}")
    if "inputs" in files["model"] and len(files["model"]["inputs"]) != 8:
        raise UnsupportedExample(f"an F5-TTS transformer with inputs {sorted(files['model']['inputs'])}")
    lang = config.get("lang") or "the voice language"
    sentence = json.dumps(text, ensure_ascii=False) if text else f'"..."  # a sentence in {lang}'
    graphs = ", ".join(f'"{files[k]["file"]}"' for k in ("preprocess_path", "model", "decode_path"))
    pinyin = config.get("phoneme_type") == "f5tts_pinyin"
    if pinyin:
        packages, imports = ' "scriptconv[zh-phonemizers]>=0.0.4a142"', ["from scriptconv.phonemizers import get_phonemizer"]
        to_ids = [
            'phonemizer = get_phonemizer("f5tts_pinyin", "unicode")',
            "",
            "",
            "def to_ids(words):  # a hanzi reads as its pinyin syllable, any other character as itself, one sentence at a time",
            f'    return [id_map.get(t, 0) for chunk in phonemizer.phonemize_lazy(words.lstrip(), "{config.get("lang")}") for t in chunk]',
            "",
            "",
            "reference_ids, text_ids = to_ids(reference_text.rstrip()), to_ids(text)",
            "# the F5-TTS code ends the reference text in \". \" and one more space, or in \"。\"",
            'if reference_text.rstrip().endswith("。"):',
            "    # its pinyin function then puts a space before an ASCII word that starts the text",
            '    start = "".join(itertools.takewhile(lambda t: len(t) == 1 and t.isascii() and not t.isspace(),',
            f'                                        [t for chunk in phonemizer.phonemize_lazy(text.lstrip(), "{config.get("lang")}") for t in chunk]))',
            f'    joined = phonemizer.phonemize_to_list("。" + start, "{config.get("lang")}")',
            f'    end = "".join(joined[1:len(joined) - len(phonemizer.phonemize_to_list(start, "{config.get("lang")}"))])']
    else:
        packages, imports = "", []
        to_ids = [
            'compounds = sorted((s for s in id_map if len(s) > 1), key=len, reverse=True) if config.get("fold_compounds", True) else []',
            "",
            "",
            "def to_ids(words):  # lower case, one id per character, as phoonnx reads this voice",
            '    if not config.get("keep_punctuation"):  # the config does not keep punctuation',
            '        words = "".join(c for c in words if not unicodedata.category(c).startswith("P"))',
            '    chars, ids, i = " ".join(words.lower().split()), [], 0',
            "    while i < len(chars):  # a run of characters the map holds as one symbol (\"er\") is read as that symbol",
            "        n = next((len(s) for s in compounds if chars.startswith(s, i)), 1)",
            "        if chars[i:i + n] in id_map:",
            "            ids.append(id_map[chars[i:i + n]])",
            "        i += n",
            "    return ids",
            "",
            "",
            "reference_ids, text_ids = to_ids(reference_text), to_ids(text)",
            "# the F5-TTS code ends the reference text in \". \" and one more space, or in \"。\"",
            'if reference_text.rstrip().endswith("。"):',
            '    end = ""']
    return "\n".join([
        f"# pip install onnxruntime numpy huggingface_hub{packages}",
        *(["import itertools"] if pinyin else []),
        "import json",
        *([] if pinyin else ["import unicodedata"]),
        "import wave",
        "",
        "import numpy as np",
        "import onnxruntime",
        "from huggingface_hub import hf_hub_download",
        *imports,
        "",
        f'repo = "{repo_id}"',
        f"config = json.load(open({hub(files['config'], repo_id)}, encoding=\"utf-8\"))",
        "preprocess, transformer, decode = (onnxruntime.InferenceSession(hf_hub_download(repo, f)) for f in (",
        f"    {graphs}))",
        "",
        "# F5-TTS speaks in the voice of a reference clip: put a few seconds of mono 16-bit 24 kHz",
        "# speech in reference.wav, and the words it says in reference.txt",
        'reference_text = open("reference.txt", encoding="utf-8").read()',
        'with wave.open("reference.wav") as wav:',
        '    assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000), "use mono 16-bit 24 kHz"',
        "    reference = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)",
        f"text = {sentence}",
        "",
        'id_map = config["phoneme_id_map"]',
        *to_ids,
        'elif reference_text.rstrip().endswith("."):',
        '    end = "  "',
        "else:",
        '    end = ".  "',
        "reference_ids += [id_map.get(c, 0) for c in end]",
        "ids = reference_ids + text_ids",
        'params = config.get("engine_params") or {}',
        'dialect = params.get("dialect")  # Habibi Unified reads a dialect tag around the reference and the text',
        "if dialect:",
        '    tag = "⓪①②③④⑤⑥⑦"["UNK MSA SAU UAE ALG IRQ EGY MAR".split().index(dialect)]',
        '    ids = [id_map[tag], id_map["〈"]] + ids + [id_map["〉"]]',
        "",
        "# the length to generate: the reference's frames, and as many again per character as the reference took",
        "frames = len(reference) // 256 + 1  # 256 samples per frame",
        'speed, nfe = params.get("speed", 1.0), params.get("nfe", 32)  # nfe: flow-matching steps',
        "max_duration = frames + int(frames / len(reference_ids) * len(text_ids) / speed)",
        "audio_in = reference if \"int16\" in preprocess.get_inputs()[0].type else reference / np.float32(32768)",
        "noise, *rope, cat_mel_text, cat_mel_text_drop, ref_signal_len = preprocess.run(None, {",
        '    "audio": audio_in.reshape(1, 1, -1), "text_ids": np.array([ids], dtype=np.int32),',
        '    "max_duration": np.array([max_duration], dtype=np.int64)})',
        "names = [i.name for i in transformer.get_inputs()]  # the step input may be named time_step.1",
        "time_step = np.array([0], dtype=np.int32)",
        "for _ in range(nfe - 1):  # each call is one Euler step and returns the next time step",
        "    noise, time_step = transformer.run(None, dict(zip(names, [noise, *rope, cat_mel_text, cat_mel_text_drop, time_step])))",
        'audio = decode.run(None, {"denoised": noise, "ref_signal_len": ref_signal_len})[0].reshape(-1)',
        "if audio.dtype == np.int16:",
        "    audio = audio / np.float32(32768)",
        "",
        write_wav('config["audio"]["sample_rate"]')])
