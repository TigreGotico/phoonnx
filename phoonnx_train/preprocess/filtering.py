"""--filter: drop utterances on quality metrics, and the parquet sidecar of the metrics."""
import logging
from pathlib import Path
from typing import Dict, List, Optional

from phoonnx_train.dataset_loaders import PreprocessorConfig, Utterance, ensure_audio_path
from phoonnx_train.preprocess.settings import Settings
from phoonnx_train.quality_filter import (FilterSpec, apply_quality_filters, configure_asr_model,
                                          configure_speaker_model, configure_vad_model, log_filter_summary,
                                          parse_filter_spec)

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


def filter_utterances(settings: Settings, config: PreprocessorConfig,
                      utterances: List[Utterance]) -> List[Utterance]:
    """The utterances that pass every --filter."""
    configure_vad_model(settings.vad_model)
    configure_speaker_model(settings.speaker_model)
    configure_asr_model(settings.asr_model)
    specs: List[FilterSpec] = [parse_filter_spec(f) for f in settings.quality_filters]
    total_before = len(utterances)

    sidecar: Dict[str, Dict[str, float]] = {}
    if settings.metrics_in:
        sidecar = _read_metrics_sidecar(settings.metrics_in)

    value_source = None
    if settings.filter_from_columns:
        def value_source(utt: Utterance, column: str) -> Optional[float]:
            if column in utt.extras and utt.extras[column] is not None:
                try:
                    return float(utt.extras[column])
                except (TypeError, ValueError):
                    return None
            return sidecar.get(utt.row_id or "", {}).get(column)

    recorded: Dict[str, Dict[str, float]] = {}
    metrics_sink = None
    if settings.metrics_out:
        def metrics_sink(row_id: str, column: str, value: float) -> None:
            recorded.setdefault(row_id, {})[column] = value

    utterances, dropped_counts = apply_quality_filters(
        utterances,
        specs,
        audio_path_fn=lambda u: ensure_audio_path(u, config.cache_dir),
        text_fn=lambda u: u.text,
        id_fn=lambda u: u.row_id or str(u.audio_path),
        value_source=value_source,
        metrics_sink=metrics_sink,
    )
    log_filter_summary(total_before, dropped_counts, len(utterances))
    if settings.metrics_out and recorded:
        _write_metrics_sidecar(settings.metrics_out, recorded)
        _LOGGER.info("Wrote metrics sidecar for %d rows to %s", len(recorded), settings.metrics_out)

    return utterances
