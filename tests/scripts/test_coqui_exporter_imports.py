"""Each import between the Coqui export scripts finds its module.

The exporters put their own folder and ``coqui_common`` on ``sys.path``, so a
deleted or moved module fails only when a user runs an export. One test reads
every import without running it. Another runs the ``sys.path`` lines of each
entry script in a new interpreter and imports the modules that the script names.
"""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

CONVERSION = Path(__file__).resolve().parent.parent.parent / "scripts" / "conversion"
COMMON = CONVERSION / "coqui_common"
EXPORTERS = ["coqui_fastpitch_export", "coqui_glowtts_export", "coqui_vits_export"]


# Every other module that a script imports is one of its own files.
THIRD_PARTY = {"TTS", "coqpit", "json5", "numpy", "onnx", "scipy", "torch"}

ENTRY_SCRIPTS = ["coqui_fastpitch_export/export_fp.py", "coqui_glowtts_export/export.py",
                 "coqui_vits_export/export_vits.py"]

# Runs the lines of a script that set ``sys.path``, then imports the named modules.
PROBE = """
import importlib, os, sys
__file__ = sys.argv[1]
for line in open(__file__, encoding="utf-8"):
    if "sys.path" in line or line.startswith("here ="):
        exec(line)
for name in sys.argv[2:]:
    importlib.import_module(name)
print(*sys.path, sep="\\n")
"""


def _found(module: str, roots: list) -> bool:
    relative = Path(*module.split("."))
    return any((root / relative).with_suffix(".py").is_file() or (root / relative / "__init__.py").is_file()
               for root in roots)


def _unresolved(folder: Path) -> list:
    """The imports of local modules, in the files of *folder*, that name no file on its path."""
    roots, missing = [folder, COMMON], []
    for path in sorted(folder.rglob("*.py")):
        package = path.parent.relative_to(folder).parts
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = package[:len(package) - node.level + 1]
                modules = [".".join(base + tuple(node.module.split(".")))] if node.module else []
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            missing += [f"{path.relative_to(CONVERSION)}: {module}" for module in modules
                        if module.split(".")[0] not in THIRD_PARTY | sys.stdlib_module_names
                        and not _found(module, roots)]
    return missing


@pytest.mark.parametrize("exporter", EXPORTERS + ["coqui_common"])
def test_each_local_import_names_a_file(exporter):
    assert _unresolved(CONVERSION / exporter) == []


def test_the_shared_folder_holds_no_module_that_an_exporter_also_holds():
    shared = {path.relative_to(COMMON) for path in COMMON.rglob("*.py") if path.name != "__init__.py"}
    doubled = sorted(f"{name}/{path}" for name in EXPORTERS for path in shared if (CONVERSION / name / path).is_file())
    assert doubled == []


def _local_imports(script: Path) -> list:
    """The modules that *script* imports at its top level and that are not installed packages."""
    names = []
    for node in ast.parse(script.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ImportFrom):
            names.append(node.module)
        elif isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
    return [name for name in names if name.split(".")[0] not in THIRD_PARTY | sys.stdlib_module_names]


def _probe(script: Path, modules: list) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", PROBE, str(script), *modules],
                          cwd="/", capture_output=True, text=True, timeout=300)


@pytest.mark.parametrize("script", ENTRY_SCRIPTS)
def test_an_exporter_imports_its_modules_from_any_working_directory(script):
    modules = _local_imports(CONVERSION / script)
    assert len(modules) >= 2
    result = _probe(CONVERSION / script, modules)
    assert result.returncode == 0, result.stderr[-600:]


def test_the_yourtts_exporter_imports_the_shared_modules():
    script = CONVERSION / "yourtts" / "export_vits_dvector.py"
    shared = [name for name in _local_imports(script) if _found(name, [COMMON])]
    assert shared == ["glow_tts.duration_predictor", "helpers"]
    result = _probe(script, shared)
    assert result.returncode == 0, result.stderr[-600:]


def _tmp_path_entries(script: Path) -> list:
    """The strings under ``/tmp`` in the statements of *script* that change ``sys.path``."""
    found = []
    for node in ast.walk(ast.parse(script.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.Call, ast.Assign, ast.AugAssign)):
            target = (node.func if isinstance(node, ast.Call) else
                      node.targets[0] if isinstance(node, ast.Assign) else node.target)
            if any(ast.unparse(part) == "sys.path" for part in ast.walk(target)):
                found += [c.value for c in ast.walk(node) if isinstance(c, ast.Constant)
                          and isinstance(c.value, str) and (c.value == "/tmp" or c.value.startswith("/tmp/"))]
    return found


def test_no_script_puts_a_tmp_folder_on_the_path():
    """Any local user can put a module under ``/tmp``."""
    entries = {str(path.relative_to(CONVERSION)): _tmp_path_entries(path) for path in CONVERSION.rglob("*.py")}
    assert {name: found for name, found in entries.items() if found} == {}


def test_a_fixed_tmp_name_is_only_a_default_output():
    """A script that reads back a file of a fixed ``/tmp`` name reads what another user put there."""
    found = {}
    for path in CONVERSION.rglob("*.py"):
        names = [c.value for c in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                 if isinstance(c, ast.Constant) and isinstance(c.value, str) and c.value.startswith("/tmp/")]
        if names:
            found[str(path.relative_to(CONVERSION))] = names
    assert found == {"styletts2/export_style_encoder.py": ["/tmp/styletts2_se.onnx"],
                     "zipvoice/export_mel.py": ["/tmp/zipvoice_mel.onnx"]}


def test_each_local_import_of_the_yourtts_exporter_names_a_file():
    script = CONVERSION / "yourtts" / "export_vits_dvector.py"
    result = _probe(script, [])
    assert result.returncode == 0, result.stderr[-600:]
    entries = [Path(line).resolve() for line in result.stdout.splitlines() if line]
    roots = [script.parent] + [entry for entry in entries if entry.is_relative_to(CONVERSION)]
    files = {}
    for name in _local_imports(script):
        relative = Path(*name.split(".")).with_suffix(".py")
        files[name] = next((str((root / relative).relative_to(CONVERSION))
                            for root in roots if (root / relative).is_file()), None)
    assert files == {
        "networks": "coqui_vits_export/networks.py",
        "sdp": "coqui_vits_export/sdp.py",
        "glow_tts.duration_predictor": "coqui_common/glow_tts/duration_predictor.py",
        "hifigan_generator": "coqui_vits_export/hifigan_generator.py",
        "helpers": "coqui_common/helpers.py",
    }


def test_the_yourtts_exporter_prints_its_help_from_any_working_directory(tmp_path):
    pytest.importorskip("torch")
    script = CONVERSION / "yourtts" / "export_vits_dvector.py"
    result = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-600:]
    assert "--ckpt" in result.stdout
