"""What tiny real voices give for fixed calls, as JSON, to compare two source trees.

No golden file: run one copy of this file on both trees and compare the records.

    git worktree add --detach .worktrees/<name>-dev origin/dev
    cp tests/differential/voices.py .worktrees/<name>-dev/tests/differential/voices.py
    $RIG .worktrees/<name>-dev python -m tests.differential.voices > $D/dev.json
    $RIG . python -m tests.differential.voices > $D/head.json
    python3 -I tests/differential/voices.py --diff $D/dev.json $D/head.json

``--only <substring>`` keeps the cases whose name holds it. The file imports nothing from ``tests``.
"""
import argparse
import contextlib
import json
import logging
import os
import sys
import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

# Each call into phoonnx: a change of a call edits only these. The records read the result fields.


def load(model, config):
    from phoonnx.voice import TTSVoice
    return TTSVoice.load(model, config)


def speak(voice, text, config=None):
    from phoonnx.config import SynthesisConfig
    return voice.synthesize(text, None if config is None else SynthesisConfig(**config))


def speak_ssml(voice, document, on_mark=None):
    return voice.synthesize_ssml(document, on_mark=on_mark, seed=7)


def stream(voice, text, config=None):
    from phoonnx.config import SynthesisConfig
    return voice.stream(text, None if config is None else SynthesisConfig(**config))


def prepare(voice, text):
    return voice.prepare(text)


def phonemize(voice, text):
    return voice.phonemize(text)


# ---------------------------------------------------------------------------
# The tiny voices
# ---------------------------------------------------------------------------

SAMPLES_PER_ID = 64
SYMBOLS = "_ abcdefghijklmnopqrstuvwxyz.,!?;:'-0123456789"
IPA_SYMBOLS = "ɑɐæɓəɚɔɕɖɗɘɛɜɝɞɟɠɡɢɣɤɥɦɧɨɪɫɬɭɮɯɰɱɲɳɴɵɶɸɹɺɻɽɾʀʁʂʃʄʈʉʊʋʌʍʎʏʐʑʒʔʕˈˌːˑθðŋβχᵻʲʰ̩̃\u0361"
# the symbol table of a Tiny Vanya config: a token id is its index
VANYA_SYMBOLS = """<pad> <bos> <eos> <sp> <unk> , . ? ! ; : " ' ( ) — … p b t d k ɡ f v s z ʃ ʒ x m n r l ɭ j ts tʃ dʒ ɕ
pʲ bʲ tʲ dʲ kʲ ɡʲ fʲ vʲ sʲ nʲ mʲ rʲ ɭʲ xʲ tʃʲ dʒʲ tsʲ ʒʲ ʂ ʐ tɕ ʑ h θ ð ŋ ɹ w u" ɪ^ a ɑ ɐ ə ɛ e i ɪ y ɨ o ɔ ɵ u
ʊ ʌ ja ju æ iː uː eɪ aɪ ɔɪ aʊ oʊ əʊ ɑː ɜː ɚ ɾ ʔ n̩ ᵻ ɔː iə oː ɑːɹ ɔːɹ oːɹ ɪɹ ɛɹ ʊɹ aɪɚ aɪə əl""".split()


def _tensor(name, kind, shape):
    from onnx import TensorProto, helper
    return helper.make_tensor_value_info(name, getattr(TensorProto, kind), shape)


def _save(path, nodes, inputs, outputs, constants):
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    initializers = [numpy_helper.from_array(np.array(value), name) for name, value in constants.items()]
    graph = helper.make_graph(nodes, path.stem, inputs, outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def _frames(speakers=False):
    """Nodes, inputs and constants that give ``frames`` [1, T] float: for each id
    ``id / 100 * scales[1] + scales[0] / 10 + scales[2] / 100``, plus ``sid / 10 + langid / 7``."""
    import numpy as np
    from onnx import TensorProto, helper

    nodes = [helper.make_node("Cast", ["input"], ["ids"], to=TensorProto.FLOAT),
             *(helper.make_node("Gather", ["scales", f"i{i}"], [f"s{i}"]) for i in range(3)),
             helper.make_node("Mul", ["ids", "hundredth"], ["a"]),
             helper.make_node("Mul", ["a", "s1"], ["b"]),
             helper.make_node("Mul", ["s0", "tenth"], ["c"]),
             helper.make_node("Mul", ["s2", "hundredth"], ["d"]),
             helper.make_node("Add", ["b", "c"], ["e"]),
             helper.make_node("Add", ["e", "d"], ["plain" if speakers else "frames"])]
    inputs = [_tensor("input", "INT64", [1, "T"]), _tensor("input_lengths", "INT64", [1]),
              _tensor("scales", "FLOAT", [3])]
    constants = {"i0": np.int64(0), "i1": np.int64(1), "i2": np.int64(2),
                 "hundredth": np.float32(0.01), "tenth": np.float32(0.1)}
    if speakers:
        nodes += [helper.make_node("Cast", ["sid"], ["speaker"], to=TensorProto.FLOAT),
                  helper.make_node("Cast", ["langid"], ["language"], to=TensorProto.FLOAT),
                  helper.make_node("Mul", ["speaker", "tenth"], ["f"]),
                  helper.make_node("Mul", ["language", "seventh"], ["g"]),
                  helper.make_node("Add", ["plain", "f"], ["h"]),
                  helper.make_node("Add", ["h", "g"], ["frames"])]
        inputs += [_tensor("sid", "INT64", [1]), _tensor("langid", "INT64", [1])]
        constants["seventh"] = np.float32(1 / 7)
    return nodes, inputs, constants


def _wave(source):
    """Nodes and constants that repeat each value of *source* [1, T] into ``output`` [1, 1, T * 64]."""
    import numpy as np
    from onnx import helper

    nodes = [helper.make_node("Unsqueeze", [source, "last"], ["column"]),
             helper.make_node("Tile", ["column", "repeats"], ["tiled"]),
             helper.make_node("Reshape", ["tiled", "flat"], ["output"])]
    constants = {"last": np.array([2], np.int64), "flat": np.array([1, 1, -1], np.int64),
                 "repeats": np.array([1, 1, SAMPLES_PER_ID], np.int64)}
    return nodes, constants


def _inference(noise_scale, length_scale, noise_w):
    """The ``inference`` block of a config. No value here is an adapter default, so a feed shows
    which of the two it got; a voice with no block gets the defaults."""
    return {"noise_scale": noise_scale, "length_scale": length_scale, "noise_w": noise_w}


def _native(symbols=SYMBOLS, **extra):
    return {"phoonnx_version": "1.0.0", "engine": "vits", "phoneme_type": "unicode", "alphabet": "unicode",
            "lang_code": "en-US", "audio": {"sample_rate": 22050}, "num_speakers": 1,
            "phoneme_id_map": {symbol: index for index, symbol in enumerate(symbols)}, **extra}


def _write_voice(folder, config, speakers=False):
    model, config_path = folder / "model.onnx", folder / "model.onnx.json"
    nodes, inputs, constants = _frames(speakers)
    wave_nodes, wave_constants = _wave("frames")
    _save(model, nodes + wave_nodes, inputs, [_tensor("output", "FLOAT", [1, 1, "N"])],
          {**constants, **wave_constants})
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return model, config_path


def vits_native(folder):
    return _write_voice(folder, _native(inference=_inference(0.5, 1.1, 0.7)))


def vits_unset(folder):
    """A ``null`` length scale in ``engine_params``, over one in the ``inference`` block."""
    return _write_voice(folder, _native(inference=_inference(0.5, 1.3, 0.7),
                                        engine_params={"length_scale": None}))


def vits_speakers(folder):
    """No ``inference`` block. The own language and the default speaker are not id 0."""
    return _write_voice(folder, _native(num_speakers=3, num_langs=2, speaker_id_map={"a": 0, "b": 1, "c": 2},
                                        default_speaker_id=1, lang_id_map={"pt-PT": 0, "en-US": 1}),
                        speakers=True)


def vits_piper(folder):
    symbols = SYMBOLS + "^$"
    return _write_voice(folder, {
        "phoneme_type": "text", "phoneme_id_map": {symbol: [index] for index, symbol in enumerate(symbols)},
        "audio": {"sample_rate": 22050}, "num_speakers": 1, "espeak": {"voice": "en-us"},
        "inference": _inference(0.4, 1.2, 0.5)})


def vits_streaming(folder):
    """An encoder that gives ``z`` [1, 2, T], one frame per id, and a decoder of 64 samples per frame."""
    import numpy as np
    from onnx import helper

    model, config_path = folder / "model.onnx", folder / "model.onnx.json"
    nodes, inputs, constants = _frames()
    nodes += [helper.make_node("Unsqueeze", ["frames", "second"], ["row"]),
              helper.make_node("Tile", ["row", "two"], ["z"]),
              helper.make_node("Mul", ["row", "zero"], ["nothing"]),
              helper.make_node("Add", ["nothing", "one"], ["y_mask"])]
    constants.update(second=np.array([1], np.int64), two=np.array([1, 2, 1], np.int64),
                     zero=np.float32(0), one=np.float32(1))
    _save(model, nodes, inputs, [_tensor("z", "FLOAT", [1, 2, "T"]), _tensor("y_mask", "FLOAT", [1, 1, "T"])],
          constants)
    wave_nodes, wave_constants = _wave("mean")
    _save(folder / "decoder.onnx",
          [helper.make_node("Mul", ["z", "y_mask"], ["masked"]),
           helper.make_node("ReduceMean", ["masked"], ["mean"], axes=[1], keepdims=0), *wave_nodes],
          [_tensor("z", "FLOAT", [1, 2, "T"]), _tensor("y_mask", "FLOAT", [1, 1, "T"])],
          [_tensor("output", "FLOAT", [1, 1, "N"])], wave_constants)
    chunking = {"context_margin": 4, "first_chunk": 8, "next_chunk": 32, "fallback_frames": 32}
    config_path.write_text(json.dumps(_native(
        engine="vits_streaming", streaming=True, hop_length=SAMPLES_PER_ID,
        engine_params={"decoder_path": "decoder.onnx", "streaming": chunking})), encoding="utf-8")
    return model, config_path


def vits_espeak(folder):
    return _write_voice(folder, _native(SYMBOLS + IPA_SYMBOLS, phoneme_type="espeak", alphabet="ipa",
                                        inference=_inference(0.6, 0.9, 0.6)))


def tinyvoca_vanya(folder):
    """The graph inputs of tiny-voca: each token gives 64 samples of
    ``tokens / 100 * speed + stress / 10 + voice / 7 + pitch_shift + pitch_range / 100 + pitch_offset``.
    The ``tiny_vanya`` phonemizer gives one bounded segment per clause."""
    import numpy as np
    from onnx import TensorProto, helper

    model, config_path = folder / "model.onnx", folder / "model.onnx.json"
    nodes = [*(helper.make_node("Cast", [name], [f"{name}_f"], to=TensorProto.FLOAT)
               for name in ("tokens", "stress", "voice")),
             helper.make_node("Mul", ["tokens_f", "hundredth"], ["a"]),
             helper.make_node("Mul", ["a", "speed"], ["b"]),
             helper.make_node("Mul", ["stress_f", "tenth"], ["c"]),
             helper.make_node("Mul", ["voice_f", "seventh"], ["d"]),
             helper.make_node("Mul", ["pitch_range", "hundredth"], ["e"]),
             helper.make_node("Sum", ["b", "c", "d", "e", "pitch_shift", "pitch_offset"], ["frames"])]
    wave_nodes, constants = _wave("frames")
    constants.update(hundredth=np.float32(0.01), tenth=np.float32(0.1), seventh=np.float32(1 / 7))
    inputs = [_tensor("tokens", "INT64", [1, "N"]), _tensor("stress", "INT64", [1, "N"]),
              _tensor("voice", "INT64", [1]), _tensor("speed", "FLOAT", [1]),
              _tensor("pitch_shift", "FLOAT", [1]), _tensor("pitch_range", "FLOAT", [1]),
              _tensor("pitch_offset", "FLOAT", [1, "N"])]
    _save(model, nodes + wave_nodes, inputs, [_tensor("output", "FLOAT", [1, 1, "S"])], constants)
    config_path.write_text(json.dumps({
        "frontend": "espeak-ru-dizione-v1", "symbols": VANYA_SYMBOLS, "voices": ["a", "b"],
        "sample_rate": 24000, "hop": SAMPLES_PER_ID, "inference": {"length_scale": 1.1}},
        ensure_ascii=False), encoding="utf-8")
    return model, config_path


# A new engine is one builder, ``(folder) -> (model_path, config_path)``, and one row here.
VOICES = {"vits-native": vits_native, "vits-speakers": vits_speakers, "vits-piper": vits_piper,
          "vits-unset": vits_unset, "vits-streaming": vits_streaming, "vits-espeak": vits_espeak,
          "tinyvoca-vanya": tinyvoca_vanya}

# the voices whose phonemizer a machine may lack, and a text that shows whether it runs
PROBES = {"vits-espeak": "hello", "tinyvoca-vanya": "привет"}

# ---------------------------------------------------------------------------
# The cases
# ---------------------------------------------------------------------------

HELLO = "Hello there, world. How are you today?"
LONG = ("The quick brown fox, which had been resting quietly under the old oak tree beside the river "
        "for most of the warm afternoon, suddenly decided that it was time to get up and wander slowly "
        "across the meadow, past the broken fence and the abandoned cart, toward the distant farmhouse "
        "where the smell of fresh bread and roasted vegetables drifted out of the open kitchen window "
        "and into the cool evening air of late summer.")
SSML = {
    "ssml break": '<speak>One.<break time="300ms"/>Two.</speak>',
    "ssml prosody": '<speak><prosody rate="slow" volume="-6dB">slow words</prosody> then fast.</speak>',
    "ssml phoneme": '<speak>say <phoneme alphabet="ipa" ph="həˈloʊ">hello</phoneme> now</speak>',
    "ssml marks": '<speak>one <mark name="a"/>two<break time="200ms"/><mark name="b"/>three</speak>',
    "ssml edges": "<speak><p><s>First one.</s><s>Second one.</s></p><p>Third one.</p></speak>",
    "ssml pitch": '<speak><prosody pitch="+2st" range="x-high">Higher words.</prosody> Then plain.</speak>',
}
TEXTS = {"plain": HELLO, "digits": "It costs 12 euros and 50 cents on 3 May 2021.",
         "lines": "First line here.\n\nSecond line, after a blank one!", "long": LONG,
         "inline block": "say [[ h ə l oʊ ]] now", "spelled": "I use OpenVoiceOS every day.",
         "empty": "", "only marks": "..."}
VOICE_TEXTS = {"tinyvoca-vanya": {"comma": "One thing, then another, and that is all.",
                                  "russian": "Привет, как дела? Сегодня хорошая погода.",
                                  "longer": LONG[:-1] + ", and " + LONG,
                                  "quoted": 'He said "hello there"'}}
# the only table of phonetic spellings that a run reads, whatever the machine has
SPELLINGS = "OpenVoiceOS: Open Voice O S\n"


def calls_of(voice_name):
    """Call name -> ``(voice, on_mark) -> `` the audio chunks, or the utterances of ``prepare``."""
    calls = {name: lambda voice, _, text=text: speak(voice, text)
             for name, text in {**TEXTS, **VOICE_TEXTS.get(voice_name, {})}.items()}
    calls.update({name: lambda voice, on_mark, doc=doc: speak_ssml(
        voice, doc, on_mark if "<mark" in doc else None) for name, doc in SSML.items()})
    calls["slow"] = lambda voice, _: speak(voice, "Hello there, world.",
                                           {"length_scale": 1.5, "noise_scale": 0.3, "noise_w_scale": 0.9})
    calls["unset extra"] = lambda voice, _: speak(voice, "Hello there, world.",
                                                  {"length_scale": 1.5, "extra": {"length_scale": None}})
    calls["stream"] = lambda voice, _: stream(voice, (HELLO + " ") * 2)
    # peak normalisation, on by default, gives one chunk per sentence: with it off the parts show
    calls["stream parts"] = lambda voice, _: stream(voice, (HELLO + " ") * 2, {"audio": {"normalize": False}})
    calls["prepare"] = lambda voice, _: prepare(voice, HELLO)
    if voice_name == "vits-speakers":
        calls["speaker 2"] = lambda voice, _: speak(voice, "Hello there.", {"speaker": 2})
        calls["speaker c"] = lambda voice, _: speak(voice, "Hello there.", {"speaker": "c"})
        calls["other language"] = lambda voice, _: speak(voice, "Hello there.", {"language": "pt-PT"})
    if voice_name == "tinyvoca-vanya":
        calls["speaker b"] = lambda voice, _: speak(voice, "Hello there.", {"speaker": "b"})
    return calls


# ---------------------------------------------------------------------------
# The records
# ---------------------------------------------------------------------------


def _array(value):
    import numpy as np
    array = np.asarray(value)
    flat = array.ravel()
    if array.dtype.kind == "f":
        flat = np.round(flat.astype(np.float64), 5)
    values = flat.tolist()
    if len(values) > 512:
        values = {"sum": round(float(flat.sum()), 5), "first": values[:8], "last": values[-8:]}
    return {"dtype": str(array.dtype), "shape": list(array.shape), "values": values}


def _chunk(chunk):
    import numpy as np
    loud = np.abs(np.asarray(chunk.audio_float_array, dtype=np.float64))
    return [int(loud.size), int(chunk.sample_rate),
            round(float(loud.mean()), 5) if loud.size else 0.0,
            round(float(loud.max()), 5) if loud.size else 0.0]


@contextlib.contextmanager
def _captured(runs, messages):
    """Collect the feed of each ONNX Runtime run, and each Python warning and phoonnx log warning."""
    from onnxruntime.capi.onnxruntime_inference_collection import Session

    run, handle = Session.run, logging.Logger.callHandlers

    def recorded(session, output_names, input_feed, run_options=None):
        runs.append({"inputs": {name: _array(value) for name, value in input_feed.items()}})
        return run(session, output_names, input_feed, run_options)

    def logged(logger, record):
        # the OVOS LOG names its loggers "OVOS - <module>:<function>:<line>"
        if record.levelno >= logging.WARNING and logger.name.split(" - ")[-1].startswith("phoonnx"):
            messages.append(f"{record.levelname}: {record.getMessage()}")
        handle(logger, record)

    with patch.object(Session, "run", recorded), patch.object(logging.Logger, "callHandlers", logged), \
            warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    messages.extend(f"{warning.category.__name__}: {warning.message}" for warning in caught)


def record_of(call, model, config, folder):
    """The record of one call on a voice loaded for it, so no case sees the state of another."""
    runs, messages, chunks, marks, utterances = [], [], [], [], []
    record = {"runs": runs, "chunks": chunks, "marks": marks}
    with _captured(runs, messages):
        try:
            voice = load(model, config)
            for item in call(voice, lambda name, time: marks.append([name, round(time, 5)])):
                if hasattr(item, "ids"):  # an Utterance of ``prepare``
                    utterances.append({"text": item.text, "symbols": list(item.symbols or []),
                                       "ids": [int(i) for i in item.ids]})
                else:
                    chunks.append(_chunk(item))
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}".replace(str(folder), "<tmp>")
    if utterances:
        record["utterances"] = utterances
    record["warnings"] = sorted(message.replace(str(folder), "<tmp>") for message in messages)
    return record


def _unavailable(text, model, config, folder):
    """Why the phonemizer of the voice cannot run on this machine, or None."""
    try:
        phonemize(load(model, config), text)
    except Exception as error:
        return f"{type(error).__name__}: {error}".replace(str(folder), "<tmp>")
    return None


def make_records(only=""):
    """Case name ``<voice> / <call>`` -> record, for each case whose name holds *only*."""
    records = {}
    with tempfile.TemporaryDirectory() as temporary:
        spellings = Path(temporary) / "spellings"
        spellings.mkdir()
        (spellings / "en.txt").write_text(SPELLINGS, encoding="utf-8")
        with patch.dict(os.environ, PHOONNX_ORT_THREADS="1", PHOONNX_PHONETIC_SPELLINGS_DIR=str(spellings)):
            for voice_name, build in VOICES.items():
                calls = {f"{voice_name} / {name}": call for name, call in calls_of(voice_name).items()}
                calls = {name: call for name, call in calls.items() if only in name}
                if not calls:
                    continue
                folder = Path(temporary) / voice_name
                folder.mkdir()
                model, config = build(folder)
                probe = PROBES.get(voice_name)
                reason = probe and _unavailable(probe, model, config, folder)
                for name, call in calls.items():
                    records[name] = {"skipped": reason} if reason else record_of(call, model, config, folder)
    return records


def diff(first, second):
    """Print each case that differs between two record files and the counts. The result is
    the number of different cases, or None when neither file holds a case."""
    a, b = (json.loads(Path(path).read_text(encoding="utf-8")) for path in (first, second))
    if not a and not b:
        print("no cases to compare")
        return None
    different = [name for name in sorted({*a, *b}) if a.get(name) != b.get(name)]
    for name in different:
        print(name)
        old, new = a.get(name), b.get(name)
        if old is None or new is None:
            print(f"  only in {first if new is None else second}")
            continue
        for key in sorted({*old, *new}):
            if old.get(key) != new.get(key):
                for side, record in (("A", old), ("B", new)):
                    print(f"  {key} {side}: {json.dumps(record.get(key), ensure_ascii=False)}")
    names = {*a, *b}
    skipped, failed = (sum(key in a.get(name, {}) or key in b.get(name, {}) for name in names)
                       for key in ("skipped", "error"))
    print(f"compared {len(names)} cases ({skipped} skipped, {failed} with an error)")
    print(f"{len(different)} different records")
    return len(different)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default="", help="keep the cases whose name holds this")
    parser.add_argument("--diff", nargs=2, metavar=("A.json", "B.json"), help="compare two record files")
    args = parser.parse_args()
    if args.diff:
        different = diff(*args.diff)
        return 2 if different is None else int(different > 0)
    # the OVOS LOG handlers write to the sys.stdout of the time they are made
    with contextlib.redirect_stdout(sys.stderr):
        records = make_records(args.only)
    print(json.dumps(records, ensure_ascii=False, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
