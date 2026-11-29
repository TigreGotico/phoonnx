"""PhoneVITS training engine: VITS that reads graphemes, phones, or a mix.

The dataset comes from ``preprocess --phonevits``. Export to ONNX is step 3
of the PhoneVITS plan and is not available yet.
"""
import json
from pathlib import Path
from typing import Any, Dict, List

from phoonnx_train.engines.base import BaseTrainingEngine, TrainingEngineConfig
from phoonnx_train.engines.vits import VitsTrainingEngine

#: config.json fields that preprocess --phonevits writes and the model reads.
CONFIG_FIELDS = ("phoneme_id_map", "grapheme_id_map", "symbol_kinds")
#: dataset.jsonl fields of each row.
ROW_FIELDS = ("text_ids", "phone_ids", "word_spans")


def check_dataset(dataset_config: Dict[str, Any], dataset_files: List[Path]) -> None:
    """Raise ValueError when the config or a dataset file has no PhoneVITS fields."""
    missing = [key for key in CONFIG_FIELDS if key not in dataset_config]
    if dataset_config.get("engine") != "phonevits" or missing:
        raise ValueError(f"the dataset config is not a PhoneVITS config (engine "
                         f"{dataset_config.get('engine')!r}, missing {missing}): "
                         "preprocess the dataset with --phonevits")
    for path in dataset_files:
        with open(path, encoding="utf-8") as f:
            first = next((line for line in f if line.strip()), None)
        row = json.loads(first) if first else {}
        if absent := [key for key in ROW_FIELDS if key not in row]:
            raise ValueError(f"{path} has no {', '.join(absent)} in its first row: "
                             "preprocess the dataset with --phonevits")


class PhoneVitsTrainingEngine(VitsTrainingEngine):
    """Trains :class:`phoonnx_train.phonevits.lightning.PhoneVitsModel`.

    ``config.extra`` holds the PhoneVITS config fields (``phoneme_id_map``,
    ``grapheme_id_map``, ``symbol_kinds``), the ``phone_features`` table and
    the loss and sampler settings.
    """

    # train.py refuses in-training evaluation for an engine without its own synthesis
    eval_synthesize = BaseTrainingEngine.eval_synthesize

    def create_model(self, config: TrainingEngineConfig, dataset_paths: List[Path], **kwargs: Any):
        from phoonnx_train.phonevits.lightning import PhoneVitsModel

        dataset_files = [Path(p) / "dataset.jsonl" if Path(p).is_dir() else Path(p) for p in dataset_paths]
        check_dataset({"engine": "phonevits", **config.extra}, dataset_files)
        return PhoneVitsModel(
            num_symbols=config.num_symbols,
            num_speakers=config.num_speakers,
            sample_rate=config.sample_rate,
            dataset=[str(p) for p in dataset_files],
            **config.extra,
            **kwargs,
        )

    def export_onnx(self, checkpoint_path: Path, config_path: Path, output_dir: Path, **kwargs: Any) -> Path:
        raise NotImplementedError("PhoneVITS export is step 3 of the PhoneVITS plan and is not available yet")

    def load_checkpoint(self, model, checkpoint_path: Path, discard_encoder: bool = False,
                        resume_from_single_speaker_checkpoint: bool = False):
        raise NotImplementedError("a PhoneVITS run resumes only from its own Lightning checkpoint; "
                                  "a weight-only warm start is not available yet")
