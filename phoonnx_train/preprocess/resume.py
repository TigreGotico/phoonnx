"""--resume: the rows an existing dataset.jsonl holds, and what a run that adds to it must keep."""
import json
import logging
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional

from phoonnx_train.dataset_loaders import Utterance

_LOGGER = logging.getLogger("preprocess")


def _row_key(row: Dict[str, Any]) -> str:
    """Resume identity for an existing dataset.jsonl row: row_id or audio path."""
    return str(row.get("row_id") or row.get("audio_path") or "")


def _utt_key(utt: Utterance) -> str:
    """Resume identity for a freshly loaded utterance: row_id or audio path."""
    return str(utt.row_id or utt.audio_path or "")


def _written_audio_base(rows: List[Dict[str, Any]], jsonl_audio_path: Path, cache_dir: Path) -> Optional[Path]:
    """The local audio base that *rows* were written with under *jsonl_audio_path*, or None.

    A row of an audio file keeps its local path in ``row_id``. A row of embedded
    audio was decoded to ``<cache_dir>/audio`` under the same file name.
    """
    for row in rows:
        written = Path(row.get("audio_path") or "")
        if written == jsonl_audio_path or not written.is_relative_to(jsonl_audio_path):
            continue
        tail = written.relative_to(jsonl_audio_path).parts
        for local in (Path(row.get("row_id") or ""), cache_dir / "audio" / tail[-1]):
            local = local.absolute()
            if local.parts[-len(tail):] == tail:
                return Path(*local.parts[:-len(tail)])
    return None


def _has_rewritten_audio_path(row: Dict[str, Any]) -> bool:
    """Whether *row* was written with --jsonl-audio-path.

    A row of an audio file keeps its local path in ``row_id``. A row of embedded
    audio does not, so it never counts: its decoded file name is the hash of its
    ``row_id`` under either base.
    """
    row_id = row.get("row_id")
    audio_path = Path(row.get("audio_path") or "")
    return (bool(row_id) and audio_path != Path("") and audio_path != Path(row_id)
            and audio_path.name != f"{sha256(row_id.encode('utf-8')).hexdigest()}.wav")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read existing dataset.jsonl rows, tolerating a truncated final line."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                _LOGGER.warning("Ignoring truncated/malformed row while resuming: %.60s", line)
    return rows
