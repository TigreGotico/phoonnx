"""--filter: drop utterances on quality metrics, and the parquet sidecar of the metrics."""
import logging
from pathlib import Path
from typing import Dict

_LOGGER = logging.getLogger("preprocess")


def _read_metrics_sidecar(path: Path) -> Dict[str, Dict[str, float]]:
    """Load a metrics parquet sidecar into {row_id: {column: value}}."""
    import pandas as pd
    frame = pd.read_parquet(path)
    out: Dict[str, Dict[str, float]] = {}
    for record in frame.to_dict(orient="records"):
        row_id = str(record.get("row_id", ""))
        out[row_id] = {k: float(v) for k, v in record.items()
                       if k != "row_id" and v is not None and not pd.isna(v)}
    return out


def _write_metrics_sidecar(path: Path, recorded: Dict[str, Dict[str, float]]) -> None:
    """Write per-row computed metric values to a parquet sidecar (atomic)."""
    import pandas as pd
    rows = [{"row_id": row_id, **values} for row_id, values in recorded.items()]
    tmp = Path(str(path) + ".tmp")
    pd.DataFrame(rows).to_parquet(tmp)
    tmp.rename(path)
