"""The paths of AGENTS.md and docs/architecture.md exist, and the map of AGENTS.md names each module.

The paths are the backticked ones and those of the ``source:`` list of the agent hint.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
PREFIXES = ("phoonnx/", "phoonnx_train/", "scripts/", "tests/", "docs/")


def _paths(text):
    """The backticked repository paths of *text*, fenced blocks left out."""
    text = re.sub(r"^```.*?^```", "", text, flags=re.MULTILINE | re.DOTALL)
    return [span for span in re.findall(r"`([^`\n]+)`", text) if span.startswith(PREFIXES)]


def _exists(path):
    if "*" in path:
        return any(ROOT.glob(path))
    target = ROOT / path
    return target.is_dir() if path.endswith("/") else target.exists()


@pytest.mark.parametrize("page", ["AGENTS.md", "docs/architecture.md"])
def test_each_path_of_the_page_exists(page):
    paths = _paths((ROOT / page).read_text(encoding="utf-8"))
    assert paths
    assert [path for path in paths if not _exists(path)] == []


def test_each_source_of_the_agent_hint_exists():
    text = (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    line = re.search(r"^source: (.+)$", text, flags=re.MULTILINE)[1]
    # "path:Symbol (member, member), path": the members hold commas of their own
    paths = [entry.split(":")[0].strip() for entry in re.sub(r"\([^)]*\)", "", line).split(",")]
    assert [path for path in paths if not _exists(path)] == []


def test_the_map_names_each_module_and_package():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    named = _paths(text.split("\n## Map\n")[1].split("\n## ")[0])
    package = ROOT / "phoonnx"
    modules = [f"phoonnx/{p.name}" for p in package.glob("*.py") if p.name not in ("__init__.py", "version.py")]
    folders = [f"phoonnx/{p.name}/" for p in package.iterdir() if p.is_dir() and p.name != "__pycache__"]
    missing = [module for module in modules if module not in named]
    missing += [folder for folder in folders if not any(path.startswith(folder) for path in named)]
    assert sorted(missing) == []
