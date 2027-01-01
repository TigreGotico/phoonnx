"""Module size, function size and repository layout stay within limits.

The sources are read as text and as ``ast``: no project module is imported.
"""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_MODULE_LINES = 800
MAX_FUNCTION_LINES = 80
# A reason that starts with this marks a function or module that nothing justifies.
OWED = "no reason: a split is owed"

# An entry leaves a list when it is within its limit again.
LONG_MODULES = {
    "phoonnx/voice.py":
        f"{OWED}: one class, TTSVoice, holds the public methods of a voice and their private steps",
    "phoonnx/tokenizer.py": f"{OWED}: the vocabulary and several tokenizer classes are independent",
    "phoonnx/engines/libratts.py": f"{OWED}: sampling, lexicon, language split and adapter are independent",
}

_XVITS = "port of x-vits"
_ZIPFORMER = "port of k2-fsa/ZipVoice"
_STYLETTS2 = "port of yl4579/StyleTTS2"
_NEMO = "port of the NVIDIA NeMo Mixer-TTS model"
_PIPER = "port of Piper (NOTICE)"
_EXPORT = f"{OWED}: the load, the wrap, the trace and the output files are in this one method"

LONG_FUNCTIONS = {
    # phoonnx
    "phoonnx/_bpe.py::_decode_chain": "one if chain over the decoder types of a tokenizer.json",
    "phoonnx/engines/__init__.py::_register_builtins":
        "one import and one registration for each built-in engine, with its detection priority",
    "phoonnx/engines/f5tts.py::F5TTSAdapter.synthesize":
        f"{OWED}: the preprocess feeds, the Euler loop and the decode are separate steps",
    "phoonnx/engines/magpie.py::MagpieAdapter.generate_codes":
        "one autoregressive loop: the KV cache, the attention prior and the end-of-speech gate carry over",
    "phoonnx/engines/omnivoice/duration.py::RuleDurationEstimator.__init__":
        "port of k2-fsa/OmniVoice: two literal tables, script weights and Unicode ranges",
    "phoonnx/engines/xvits.py::XVitsAdapter.synthesize":
        "port of the x-vits runtime: the style and emphasis rules between its four graph calls",
    "phoonnx/formats/registry.py::build_voice_config":
        "the checks of the required fields, then one VoiceConfig keyword for each config field",
    "phoonnx/opm.py::PhoonnxTTSPlugin.get_tts":
        f"{OWED}: the voice lookup, the SynthesisConfig and the WAV file write are separate steps",
    "phoonnx/tokenizer.py::TTSTokenizer._encode":
        "one pass over the characters: compound, blank and fallback rules share the position state",
    "phoonnx/voice_cache.py::VoiceCache._acquire":
        "one load gate that every success and failure path must release, in one place",
    # phoonnx_train: training engines and audio
    "phoonnx_train/engines/fastpitch.py::ForwardTTSTrainingEngine.export_onnx": _EXPORT,
    "phoonnx_train/engines/fastpitch.py::ForwardTTSTrainingEngine.extra_preprocess":
        f"{OWED}: the F0 extraction and its alignment to the mel frames are separate steps",
    "phoonnx_train/engines/glowtts.py::GlowTTSTrainingEngine.export_onnx": _EXPORT,
    "phoonnx_train/engines/matcha.py::MatchaTrainingEngine.export_onnx": _EXPORT,
    "phoonnx_train/engines/mixer.py::MixerTTSTrainingEngine.export_onnx": _EXPORT,
    "phoonnx_train/engines/optispeech.py::OptiSpeechTrainingEngine.export_onnx": _EXPORT,
    "phoonnx_train/engines/optispeech.py::_build_model_kwargs":
        "one functools.partial for each OptiSpeech submodule, in place of the upstream Hydra tree",
    "phoonnx_train/engines/vits.py::VitsTrainingEngine.export_onnx": _EXPORT,
    "phoonnx_train/engines/vits.py::VitsTrainingEngine.load_checkpoint":
        f"{OWED}: the single-speaker conversion and the normal load are separate paths",
    "phoonnx_train/engines/yourtts.py::YourttsTrainingEngine.export_onnx": _EXPORT,
    "phoonnx_train/engines/zipvoice.py::ZipVoiceTrainingEngine.export_onnx": _EXPORT,
    "phoonnx_train/mosstts/export_onnx.py::export_moss_tts_onnx":
        f"{OWED}: the axis names of five graphs, the exports and the metadata are separate steps",
    "phoonnx_train/norm_audio/__init__.py::cache_norm_audio": f"{_PIPER}: trim, normalize and spectrogram cache",
    # phoonnx_train: vendored and ported models
    "phoonnx_train/matcha/decoder.py::Decoder.__init__":
        "port of Matcha-TTS: builds the down, mid and up blocks of the U-Net",
    "phoonnx_train/mixertts/models/mixer_tts/mixer_tts.py::MixerTTSModel.__init__":
        f"{_NEMO}: builds each predictor, embedding and loss",
    "phoonnx_train/mixertts/models/mixer_tts/mixer_tts.py::MixerTTSModel.forward":
        f"{_NEMO}: the training pass",
    "phoonnx_train/mixertts/models/mixer_tts/mixer_tts.py::MixerTTSModel.infer":
        f"{_NEMO}: the inference pass with its pitch and energy overrides",
    "phoonnx_train/optispeech/model/generator/__init__.py::OptiSpeechGenerator.forward":
        "vendored OptiSpeech: the training pass, from text embedding to losses",
    "phoonnx_train/optispeech/model/generator/__init__.py::OptiSpeechGenerator.synthesise":
        "vendored OptiSpeech: the inference pass, with its timing figures",
    "phoonnx_train/optispeech/model/generator/modules/_conformer/encoder.py::Encoder.__init__":
        "vendored ESPnet Conformer: one branch for each layer type option",
    "phoonnx_train/optispeech/model/generator/modules/_conformer/encoder_layer.py::EncoderLayer.forward":
        "vendored ESPnet Conformer: the residual modules of one layer, each with pre or post norm",
    "phoonnx_train/optispeech/model/generator/modules/_transformer/encoder.py::Encoder.__init__":
        "vendored ESPnet Transformer: one branch for each input and attention layer type",
    "phoonnx_train/optispeech/model/generator/modules/_transformer/initialize.py::initialize":
        "vendored ESPnet: one branch for each initialization scheme",
    "phoonnx_train/optispeech/model/generator/modules/layers.py::MultiheadAttention.forward":
        "vendored OptiSpeech: one attention pass for self, cross and cached attention",
    "phoonnx_train/styletts2/Modules/slmadv.py::SLMAdversarialLoss.forward":
        f"{_STYLETTS2}: the adversarial run on predicted durations",
    "phoonnx_train/styletts2/export.py::export_styletts2_onnx":
        f"{OWED}: the model build, the weight load, the two exports and the config are separate steps",
    "phoonnx_train/styletts2/models.py::build_model": f"{_STYLETTS2}: builds each network of the model",
    "phoonnx_train/styletts2/tts_module.py::StyleTTS2Module._training_step_first":
        f"{_STYLETTS2}: the step of train_first.py",
    "phoonnx_train/styletts2/tts_module.py::StyleTTS2Module._training_step_second":
        f"{_STYLETTS2}: the step of train_second.py",
    "phoonnx_train/vits/dataset.py::UtteranceCollate.__call__":
        f"{_PIPER}: one padded tensor for each field of a batch",
    "phoonnx_train/vits/lightning.py::VitsModel.__init__":
        "the signature is the list of hyperparameters that a checkpoint stores",
    "phoonnx_train/vits/lightning.py::VitsModel.training_step_g": f"{_PIPER}: the generator step and its losses",
    "phoonnx_train/vits/models.py::SynthesizerTrn.__init__": "port of VITS (NOTICE): builds each network of the model",
    "phoonnx_train/vits/transforms.py::rational_quadratic_spline":
        "port of bayesiains/nsf: one spline formula, forward and inverse",
    "phoonnx_train/vits/wavfile.py::write": "port of scipy.io.wavfile: writes the RIFF chunks in order",
    "phoonnx_train/zipvoice/model.py::ZipVoice.sample": f"{_ZIPFORMER}: condition, solve and cut off the prompt",
    "phoonnx_train/zipvoice/optim.py::ScaledAdam._get_clipping_scale":
        f"{_ZIPFORMER}: the running median of the gradient norm and the clip factor",
    "phoonnx_train/zipvoice/optim.py::_test_scaled_adam":
        f"{OWED}: a self-test from k2-fsa/ZipVoice that imports a package the repository does not hold",
    "phoonnx_train/zipvoice/optim.py::scaling_step": f"{_ZIPFORMER}: one ScaledAdam update of a parameter batch",
    "phoonnx_train/zipvoice/zipformer.py::RelPositionMultiheadAttentionWeights.forward":
        f"{_ZIPFORMER}: the attention scores with relative positions",
    "phoonnx_train/zipvoice/zipformer.py::TTSZipformer.__init__": f"{_ZIPFORMER}: builds one encoder stack per rate",
    "phoonnx_train/zipvoice/zipformer.py::Zipformer2EncoderLayer.__init__":
        f"{_ZIPFORMER}: builds the submodules of a layer and their schedules",
    "phoonnx_train/zipvoice/zipformer.py::Zipformer2EncoderLayer.forward":
        f"{_ZIPFORMER}: the submodules of a layer in order, each with its skip rule",
    # phoonnx_train: x-vits
    "phoonnx_train/xvits/export.py::export": f"{_XVITS}: traces each graph of a bundle and writes its manifest",
    "phoonnx_train/xvits/synthesize.py::main": f"{_XVITS}: one command that applies each optional prosody model",
    "phoonnx_train/xvits/train_dp_style.py::main": f"{_XVITS}: one training command with its loss and loop",
    "phoonnx_train/xvits/train_predictor.py::main": f"{_XVITS}: one training command with its loss and loop",
    "phoonnx_train/xvits/train_prominence.py::main": f"{_XVITS}: one training command with its loss and loop",
}


def _sources(*packages):
    for package in packages:
        for path in sorted((ROOT / package).rglob("*.py")):
            yield path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")


def _function_lines(node):
    """Lines from the ``def`` line to the last line, without the docstring; decorators do not count."""
    lines = node.end_lineno - node.lineno + 1
    first = node.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        lines -= first.end_lineno - first.lineno + 1
    return lines


def _functions(node, prefix=""):
    """``(name, lines)`` of each function and method; a nested function is part of its parent."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + child.name, _function_lines(child)
        elif isinstance(child, ast.ClassDef):
            yield from _functions(child, f"{prefix}{child.name}.")
        else:
            yield from _functions(child, prefix)


MODULE_SIZES = {path: len(text.splitlines()) for path, text in _sources("phoonnx")}
FUNCTION_SIZES = {}
for _path, _text in _sources("phoonnx", "phoonnx_train"):
    for _name, _lines in _functions(ast.parse(_text)):
        _key = f"{_path}::{_name}"
        # a property and its setter share a name: the longer one counts
        FUNCTION_SIZES[_key] = max(_lines, FUNCTION_SIZES.get(_key, 0))


def _too_long(sizes, limit, allowed):
    return [f"{key}: {lines} lines" for key, lines in sizes.items() if lines > limit and key not in allowed]


def _stale(sizes, limit, allowed):
    return [f"{key}: {sizes.get(key, 'does not exist')}, remove it from the list"
            for key in allowed if sizes.get(key, 0) <= limit]


def test_module_size():
    assert all(LONG_MODULES.values()), "each entry of LONG_MODULES has a reason"
    long = _too_long(MODULE_SIZES, MAX_MODULE_LINES, LONG_MODULES)
    assert not long, (f"over {MAX_MODULE_LINES} lines: split the module, or add it to LONG_MODULES "
                      f"with a reason: {long}")


def test_function_size():
    assert all(LONG_FUNCTIONS.values()), "each entry of LONG_FUNCTIONS has a reason"
    long = _too_long(FUNCTION_SIZES, MAX_FUNCTION_LINES, LONG_FUNCTIONS)
    assert not long, (f"over {MAX_FUNCTION_LINES} lines: split the function, or add it to LONG_FUNCTIONS "
                      f"with a reason: {long}")


def test_long_modules_only_shrinks():
    stale = _stale(MODULE_SIZES, MAX_MODULE_LINES, LONG_MODULES)
    assert not stale, f"LONG_MODULES: {stale}"


def test_long_functions_only_shrinks():
    stale = _stale(FUNCTION_SIZES, MAX_FUNCTION_LINES, LONG_FUNCTIONS)
    assert not stale, f"LONG_FUNCTIONS: {stale}"


def test_removed_folders_stay_removed():
    for folder in ("tools", "phoonnx/thirdparty", "phoonnx_train/vendor"):
        files = [p for p in (ROOT / folder).rglob("*") if p.is_file()]
        # a checkout that held the folder keeps its ignored bytecode
        only_bytecode = files and all(p.suffix == ".pyc" for p in files)
        assert not (ROOT / folder).is_dir() or only_bytecode, f"{folder}/ is not part of the layout (AGENTS.md)"


def test_scripts_readme_names_each_script():
    scripts = ROOT / "scripts"
    present = {p.name for p in scripts.glob("*.py")}
    present |= {f"{p.name}/" for p in scripts.iterdir() if p.is_dir() and p.name != "__pycache__"}
    readme = (scripts / "README.md").read_text(encoding="utf-8")
    named = set(re.findall(r"^\| `([^`]+)` \|", readme, re.MULTILINE))
    assert not present - named, f"add a row to scripts/README.md for: {sorted(present - named)}"
    assert not named - present, f"scripts/README.md names what does not exist: {sorted(named - present)}"
