"""A voice loads from the cache only under its current repo id.

The cache built here is the layout the hub writes: blobs, ``refs/main`` and a
snapshot of symlinks into the blobs. The offline cases run the loader in a child
process with ``HF_HUB_OFFLINE=1``, as a user without a network would.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

COMMIT = "0" * 40

LOAD = """
import sys
from phoonnx.model_manager import TTSModelInfo
info = TTSModelInfo(voice_id="test/cached", lang="apc", model_url=sys.argv[1])
print(info.download_model().resolve())
"""


def cache_repo(cache: Path, repo_id: str, files: dict) -> Path:
    """Write ``files`` into ``cache`` under ``repo_id`` as the hub does; give the repo folder."""
    root = cache / f"models--{repo_id.replace('/', '--')}"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text(COMMIT)
    (root / "blobs").mkdir()
    for name, data in files.items():
        blob = root / "blobs" / f"{name}-blob"
        blob.write_bytes(data)
        link = root / "snapshots" / COMMIT / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(blob)
    return root


def load_offline(cache: Path, url: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "HF_HUB_CACHE": str(cache), "HF_HUB_OFFLINE": "1"}
    return subprocess.run([sys.executable, "-c", LOAD, url], env=env, capture_output=True, text=True)


def url(repo_id: str, path: str) -> str:
    return f"https://huggingface.co/{repo_id}/resolve/main/{path}"


@pytest.mark.parametrize("repo_id", ["OpenVoiceOS-Model-Exports/shami-apc-shami", "OpenVoiceOS-Model-Exports/vits-en_us-ryan-high-espeak"])
def test_a_repo_cached_under_its_own_id_loads(tmp_path, repo_id):
    root = cache_repo(tmp_path, repo_id, {"model.onnx": b"graph"})
    result = load_offline(tmp_path, url(repo_id, "model.onnx"))
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == (root / "blobs" / "model.onnx-blob").resolve()
    assert sorted(p.name for p in tmp_path.iterdir()) == [root.name]


def test_a_repo_cached_only_under_another_id_does_not_load_offline(tmp_path):
    cache_repo(tmp_path, "OpenVoiceOS/phoonnx_an_dii_unicode", {"model.onnx": b"graph"})
    result = load_offline(tmp_path, url("OtherOrg/phoonnx_an_dii_unicode", "model.onnx"))
    assert result.returncode != 0
    assert "LocalEntryNotFoundError" in result.stderr
