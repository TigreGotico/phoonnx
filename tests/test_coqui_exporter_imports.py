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

CONVERSION = Path(__file__).resolve().parent.parent / "scripts" / "conversion"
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
