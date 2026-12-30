"""
x-vits training engine: a VITS voice with per-token prosody conditioning of its prior.

The dataset is one that ``phoonnx_train.xvits.make_dataset`` wrote. The other stages of an
x-vits voice and its export are in ``phoonnx_train.xvits``.
"""
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, List

from phoonnx.errors import ExportNotSupported
from phoonnx_train.engines.base import TrainingEngineConfig
from phoonnx_train.engines.vits import VitsTrainingEngine, read_config_beside

if TYPE_CHECKING:
    import pytorch_lightning as pl


class XVitsTrainingEngine(VitsTrainingEngine):

    def create_model(
        self,
        config: TrainingEngineConfig,
        dataset_paths: List[Path],
        **kwargs: Any,
    ) -> "pl.LightningModule":
        """A VitsModel with the prosody channels of the dataset config."""
        files = [Path(p) / "dataset.jsonl" if Path(p).is_dir() else Path(p) for p in dataset_paths]
        prosody = read_config_beside(files).get("prosody")
        if not prosody:
            raise ValueError("the xvits engine needs a dataset with prosody features: build it with "
                             "python -m phoonnx_train.xvits.make_dataset")
        extra = {"prosody_frame": True, **config.extra, "prosody_channels": prosody["channels"]}
        return super().create_model(replace(config, extra=extra), dataset_paths, **kwargs)

    def load_checkpoint(
        self,
        model: "pl.LightningModule",
        checkpoint_path: Path,
        discard_encoder: bool = False,
        resume_from_single_speaker_checkpoint: bool = False,
    ) -> "pl.LightningModule":
        """As VITS. A voice that gets style speakers starts from the single-speaker voice: its
        new conditioning layers are zero."""
        return super().load_checkpoint(
            model, checkpoint_path, discard_encoder=discard_encoder,
            resume_from_single_speaker_checkpoint=resume_from_single_speaker_checkpoint,
            zero_init_speaker_cond=resume_from_single_speaker_checkpoint)

    def export_onnx(
        self,
        checkpoint_path: Path,
        config_path: Path,
        output_dir: Path,
        **kwargs: Any,
    ) -> Path:
        """Export the voice of ``bundle=<xvits.json>``: five graphs and their files.

        *checkpoint_path* and *config_path* must be the voice and the config that the bundle
        names, because the other models of the bundle were trained on them.
        """
        bundle = kwargs.get("bundle")
        if not bundle:
            raise ExportNotSupported(
                "an x-vits voice is more than its VITS checkpoint: pass --bundle xvits.json, which "
                "the 'bundle' stage of python -m phoonnx_train.xvits.recipe writes")
        from phoonnx_train.xvits.bundle import Bundle
        from phoonnx_train.xvits.export import export

        b = Bundle.load(bundle)
        for given, named in ((checkpoint_path, b.voice), (config_path, b.config)):
            if Path(given).resolve() != Path(named).resolve():
                raise ExportNotSupported(f"{bundle} was built with {named}, not {given}")
        return export(Path(bundle), Path(output_dir)) / "encoder.onnx"
