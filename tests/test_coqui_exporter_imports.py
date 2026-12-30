"""Each import between the Coqui export scripts names a file that exists.

The exporters put their own folder and ``coqui_common`` on ``sys.path``, so a
deleted or moved module fails only when a user runs an export. This test reads
the imports without running them: the scripts need the Coqui ``TTS`` package.
"""
import ast
import sys
from pathlib import Path

import pytest

CONVERSION = Path(__file__).resolve().parent.parent / "scripts" / "conversion"
COMMON = CONVERSION / "coqui_common"
EXPORTERS = ["coqui_fastpitch_export", "coqui_glowtts_export", "coqui_vits_export"]


# Every other module that a script imports is one of its own files.
THIRD_PARTY = {"TTS", "coqpit", "json5", "numpy", "onnx", "scipy", "torch"}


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
