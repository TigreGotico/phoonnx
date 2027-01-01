"""
VITS training engine adapter.

Wraps the existing ``phoonnx_train.vits`` module behind the
``BaseTrainingEngine`` interface so the shared CLI tools can drive it.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # heavy imports — only needed for type annotations
    import pytorch_lightning as pl
    import torch

from phoonnx.formats import PIPER_GRAPH_INPUTS, to_piper_config, to_sherpa_tokens
from phoonnx.config import lang_id_for
from phoonnx.errors import ExportNotSupported
from phoonnx_train.engines.base import BaseTrainingEngine, TrainingEngineConfig

_LOG = logging.getLogger(__name__)

# ONNX opset used for export
OPSET_VERSION = 15

# Quality tier → VITS hyper-param overrides
_QUALITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "x-low": {
        "inter_channels": 96,
        "hidden_channels": 96,
        "filter_channels": 384,
        "n_heads": 2,
        "n_layers": 4,
    },
    "medium": {
        "inter_channels": 192,
        "hidden_channels": 192,
        "filter_channels": 768,
        "n_heads": 2,
        "n_layers": 6,
    },
    "high": {
        "inter_channels": 256,
        "hidden_channels": 256,
        "filter_channels": 1024,
        "n_heads": 4,
        "n_layers": 8,
    },
}


class VitsTrainingEngine(BaseTrainingEngine):

    #: The id inputs of the graph after ``scales``, in order.
    ID_INPUTS = ("sid", "langid")
    #: The inputs of the graph before ``scales``. ``input`` and ``input_lengths`` are the
    #: first two arguments of ``infer``; the others are its keyword arguments.
    LEAD_INPUTS = ("input", "input_lengths")

    # ------------------------------------------------------------------
    # Required
    # ------------------------------------------------------------------

    def create_model(
        self,
        config: TrainingEngineConfig,
        dataset_paths: List[Path],
        **kwargs: Any,
    ) -> "pl.LightningModule":
        """Build a VitsModel LightningModule from *config*."""
        from phoonnx_train.vits.lightning import VitsModel

        # The VITS dataset loader expects jsonl *files*; the CLI passes the
        # pre-processed dataset *directory* — map dirs to their dataset.jsonl.
        dataset_files = [
            Path(p) / "dataset.jsonl" if Path(p).is_dir() else Path(p)
            for p in dataset_paths
        ]

        extra = dict(config.extra)
        num_langs = read_config_beside(dataset_files).get("num_langs")
        if isinstance(num_langs, int) and num_langs > 1:
            extra.setdefault("n_langs", num_langs)
        # the language embedding has the size of the conditioning vector
        if extra.get("n_langs", 0) > 1 and not extra.get("gin_channels"):
            extra["gin_channels"] = 512

        return VitsModel(
            num_symbols=config.num_symbols,
            num_speakers=config.num_speakers,
            sample_rate=config.sample_rate,
            dataset=[str(p) for p in dataset_files],
            **extra,
            **kwargs,
        )

    def export_onnx(
        self,
        checkpoint_path: Path,
        config_path: Path,
        output_dir: Path,
        **kwargs: Any,
    ) -> Path:
        """Export a VITS checkpoint to ONNX with optional side-car files."""
        import torch

        # Load config
        with open(config_path, "r", encoding="utf-8") as f:
            model_config: Dict[str, Any] = json.load(f)

        sample_rate = model_config.get("audio", {}).get("sample_rate", 22050)
        phoneme_id_map = model_config.get("phoneme_id_map", {})
        alphabet = model_config.get("alphabet", "")
        phoneme_type = model_config.get("phoneme_type", "")
        phonemizer_model = model_config.get("phonemizer_model", "")

        model = self._load_for_export(checkpoint_path)
        model_g = model.model_g
        num_symbols = model_g.n_vocab
        num_speakers = model_g.n_speakers
        num_langs = model_g.n_langs if model_g.emb_l is not None else 0
        # the id inputs after ``scales``, in the order of the graph
        counts = {"sid": num_speakers, "langid": num_langs}
        id_inputs = [name for name in self.ID_INPUTS if counts[name] > 1]
        if kwargs.get("piper") and "langid" in id_inputs:
            raise ExportNotSupported(
                f"Piper runs a VITS graph with the inputs {', '.join(PIPER_GRAPH_INPUTS + ('sid',))}; "
                f"this graph takes {', '.join(PIPER_GRAPH_INPUTS + tuple(id_inputs))}")

        model_g.eval()
        self._prepare_input(model_g)
        with torch.no_grad():
            model_g.dec.remove_weight_norm()

        # Forward wrapper
        def infer_forward(*args: "torch.Tensor") -> "torch.Tensor":
            lead = dict(zip(self.LEAD_INPUTS, args))
            scales = args[len(lead)]
            given = dict(zip(id_inputs, args[len(lead) + 1:]))
            noise_scale = scales[0]
            length_scale = scales[1]
            noise_scale_w = scales[2]
            audio = model_g.infer(
                lead.pop("input"), lead.pop("input_lengths"),
                **lead,
                noise_scale=noise_scale,
                length_scale=length_scale,
                noise_scale_w=noise_scale_w,
                sid=given.get("sid"),
                lid=given.get("langid"),
            )[0].unsqueeze(1)
            return audio

        model_g.forward = infer_forward

        # Build dummy inputs on the model's own device. A checkpoint trained on a
        # GPU restores there, and inputs built on CPU regardless would meet its
        # weights mid-trace and abort the export on exactly the machines that
        # trained the model.
        device = next(model_g.parameters()).device
        scales = torch.FloatTensor([0.667, 1.0, 0.8]).to(device)

        input_names = [*self.LEAD_INPUTS, "scales"]
        output_names = ["output"]
        dynamic_axes = {
            "input": {0: "batch_size", 1: "phonemes"},
            "input_lengths": {0: "batch_size"},
            "output": {0: "batch_size", 1: "channels", 2: "time"},
        }
        dummy_input = (*self._dummy_lead(model_g, device, dynamic_axes), scales)
        for name in id_inputs:
            input_names.append(name)
            dynamic_axes[name] = {0: "batch_size"}
            dummy_input = (*dummy_input, torch.LongTensor([0]).to(device))

        output_path = output_dir / f"{checkpoint_path.name}.onnx"
        from phoonnx_train.torch_compat import onnx_export_kwargs
        export_kwargs = onnx_export_kwargs()
        torch.onnx.export(
            model=model_g,
            args=dummy_input,
            f=str(output_path),
            verbose=False,
            opset_version=OPSET_VERSION,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            **export_kwargs,
        )

        # Metadata
        try:
            import onnx as _onnx

            onnx_model = _onnx.load(str(output_path))
            del onnx_model.metadata_props[:]
            for key, value in self._metadata({
                "model_type": "vits",
                "n_speakers": num_speakers,
                "n_vocab": num_symbols,
                "sample_rate": sample_rate,
                "alphabet": alphabet,
                "phoneme_type": phoneme_type,
                "phonemizer_model": phonemizer_model,
                "phoneme_id_map": json.dumps(phoneme_id_map),
                "has_espeak": phoneme_type == "espeak",
                **({"n_langs": num_langs} if num_langs else {}),
            }, model_config).items():
                meta = onnx_model.metadata_props.add()
                meta.key = key
                meta.value = str(value)
            _onnx.save(onnx_model, str(output_path))
        except ImportError:
            _LOG.warning("onnx package not installed — skipping metadata")

        export_config = self._export_config(model_config)
        if num_langs:
            export_config = {**export_config, "num_langs": num_langs}
        write_sidecars(export_config, output_dir, checkpoint_path.stem,
                       generate_tokens=kwargs.get("generate_tokens", False),
                       piper=kwargs.get("piper", False))

        _LOG.info("Exported VITS ONNX model to %s", output_path)
        return output_path

    def _load_for_export(self, checkpoint_path: Path) -> "pl.LightningModule":
        from phoonnx_train.torch_compat import allowing_saved_paths
        from phoonnx_train.vits.lightning import VitsModel

        with allowing_saved_paths():
            return VitsModel.load_from_checkpoint(checkpoint_path, dataset=None)

    def _prepare_input(self, model_g: "torch.nn.Module") -> None:
        """Make the text-encoder input exportable. A feature input layer exports as the id table it computes."""
        model_g.enc_p.bake_input()

    def _dummy_lead(self, model_g: "torch.nn.Module", device: "torch.device",
                    dynamic_axes: Dict[str, Dict[int, str]]) -> tuple:
        """Example tensors for the ``LEAD_INPUTS`` of the graph. Adds the axes of inputs beyond the VITS ones."""
        import torch

        sequences = torch.randint(low=0, high=model_g.n_vocab, size=(1, 50), dtype=torch.long, device=device)
        return sequences, torch.LongTensor([sequences.size(1)]).to(device)

    def _metadata(self, metadata: Dict[str, Any], model_config: Dict[str, Any]) -> Dict[str, Any]:
        """The ONNX metadata of the model: *metadata* is the VITS set."""
        return metadata

    def _export_config(self, model_config: Dict[str, Any]) -> Dict[str, Any]:
        """The config written beside the ONNX model."""
        return model_config

    def quality_presets(self) -> Dict[str, Dict[str, Any]]:
        """Return VITS quality tier → hyper-parameter overrides."""
        return _QUALITY_PRESETS

    # ------------------------------------------------------------------
    # Held-out evaluation synthesis
    # ------------------------------------------------------------------

    def eval_synthesize(
        self,
        checkpoint_path: Path,
        config: Dict[str, Any],
        *,
        vocoder_path: Optional[Path] = None,
        device: str = "cpu",
    ) -> Any:
        """Load a VITS checkpoint and return a CPU synthesis callable.

        VITS is an end-to-end model, so ``vocoder_path`` is ignored.
        """
        import numpy as np
        import torch

        from phoonnx_train.torch_compat import trusting_torch_load
        from phoonnx_train.vits.lightning import VitsModel

        with trusting_torch_load():
            model = VitsModel.load_from_checkpoint(
                str(checkpoint_path), dataset=None, map_location=device
            )
        model = model.to(device)
        model.eval()
        with torch.no_grad():
            model.model_g.dec.remove_weight_norm()

        config = config or {}
        inf = config.get("inference", {})
        default_scales = [
            float(inf.get("noise_scale", 0.667)),
            float(inf.get("length_scale", 1.0)),
            float(inf.get("noise_w", 0.8)),
        ]
        has_languages = model.model_g.emb_l is not None
        # the evaluation sentences are in the language of the config
        default_lid = lang_id_for(config.get("lang_id_map"), config.get("lang_code")) or 0

        def synth(ids: List[int], scales: List[float], sid: Optional[int] = None,
                  lid: Optional[int] = None):
            # scales=None/[] means the voice config's inference defaults;
            # when set it is [noise_scale, length_scale, noise_w].
            # lid=None means the language of the voice config.
            scales = scales or default_scales
            text = torch.LongTensor(ids).unsqueeze(0).to(device)
            text_lengths = torch.LongTensor([len(ids)]).to(device)
            scales_t = torch.FloatTensor(scales).to(device)
            sid_t = (
                torch.LongTensor([sid]).to(device) if sid is not None else None
            )
            lid_t = (
                torch.LongTensor([default_lid if lid is None else lid]).to(device)
                if has_languages else None
            )
            with torch.no_grad():
                audio = model(text, text_lengths, scales_t, sid=sid_t, lid=lid_t)
            return (
                audio.detach().cpu().float().squeeze().numpy().astype(np.float32)
            )

        return synth

    # ------------------------------------------------------------------
    # Optional
    # ------------------------------------------------------------------

    def load_checkpoint(
        self,
        model: "pl.LightningModule",
        checkpoint_path: Path,
        discard_encoder: bool = False,
        resume_from_single_speaker_checkpoint: bool = False,
        zero_init_speaker_cond: bool = False,
    ) -> "pl.LightningModule":
        """VITS-specific checkpoint loading with encoder size mismatch handling.

        *zero_init_speaker_cond* starts the new conditioning layers of a
        single-speaker conversion at zero, so training starts from the
        single-speaker voice.
        """
        from phoonnx_train.torch_compat import trusting_torch_load
        from phoonnx_train.vits.lightning import VitsModel

        # ------------------------------------------------------------------
        # Single-speaker → multi-speaker conversion
        # ------------------------------------------------------------------
        if resume_from_single_speaker_checkpoint:
            if model.model_g.n_speakers <= 1:
                raise ValueError(
                    "--resume-from-single-speaker-checkpoint is only for "
                    "multi-speaker models."
                )

            with trusting_torch_load():
                ckpt_single = VitsModel.load_from_checkpoint(
                    checkpoint_path, dataset=None
                )
            if model.model_g.enc_p.input_layer is None and ckpt_single.model_g.enc_p.input_layer is not None:
                ckpt_single.model_g.enc_p.bake_input()
            g_dict = ckpt_single.model_g.state_dict()
            self._drop_input_layer(g_dict, model.model_g.state_dict(), ckpt_single.hparams, model.hparams,
                                   discard_encoder, prefix="enc_p.input_layer.")

            # Strip speaker-conditional layers so they stay randomly init'd
            for key in list(g_dict.keys()):
                if _is_conditioning(key):
                    g_dict.pop(key, None)

            self._tolerant_load(model.model_g, g_dict)
            self._tolerant_load(model.model_d, ckpt_single.model_d.state_dict())
            if zero_init_speaker_cond:
                _zero_conditioning(model.model_g)
            _LOG.info(
                "Converted single-speaker checkpoint to multi-speaker: %s",
                checkpoint_path,
            )
            return model

        # ------------------------------------------------------------------
        # Normal checkpoint loading
        # ------------------------------------------------------------------
        ckpt = self.checkpoint_model(checkpoint_path)
        if model.model_g.enc_p.input_layer is None and ckpt.model_g.enc_p.input_layer is not None:
            _LOG.info("Baking the checkpoint's feature input layer into an id embedding")
            ckpt.model_g.enc_p.bake_input()
        saved_state_dict = ckpt.state_dict()
        model_state = model.state_dict()
        self._drop_input_layer(saved_state_dict, model_state, ckpt.hparams, model.hparams, discard_encoder,
                               prefix="model_g.enc_p.input_layer.")

        enc_key = "model_g.enc_p.emb.weight"
        # a feature input layer has no id embedding: the saved one is not loaded
        if enc_key in saved_state_dict and enc_key in model_state:
            if saved_state_dict[enc_key].shape != model_state[enc_key].shape:
                _LOG.warning(
                    "Encoder embedding size mismatch (%s vs %s) — "
                    "discarding encoder weights",
                    saved_state_dict[enc_key].shape,
                    model_state[enc_key].shape,
                )
                saved_state_dict.pop(enc_key)
            elif discard_encoder:
                _LOG.warning(
                    "Discarding encoder weights as requested (--discard-encoder)."
                )
                saved_state_dict.pop(enc_key)

        new_state = {}
        for k, v in model_state.items():
            new_state[k] = saved_state_dict.get(k, v)
        model.load_state_dict(new_state)
        if _adds_language_embedding(model, saved_state_dict):
            self._keep_output_with_languages(model.model_g, ckpt.model_g)
        _LOG.info("Loaded checkpoint: %s", checkpoint_path)
        return model

    def resumes_training_state(self, model: "pl.LightningModule", checkpoint: Dict[str, Any]) -> bool:
        """False when the optimizer state of the checkpoint counts other parameters than *model*
        has: *model* has a language embedding or a prosody layer that the checkpoint does not
        have, or the checkpoint is of a Piper model with a second discriminator."""
        from phoonnx_train.vits.lightning import PIPER_EXTRA_DISCRIMINATOR

        state_dict = checkpoint["state_dict"]
        return not (_adds_language_embedding(model, state_dict) or _adds_prosody(model, state_dict)
                    or any(key.startswith(PIPER_EXTRA_DISCRIMINATOR) for key in state_dict))

    @staticmethod
    def checkpoint_model(checkpoint_path: Path) -> "pl.LightningModule":
        """The model of a checkpoint. A file that Lightning did not write holds
        ``hyper_parameters`` and ``state_dict``, as a Lightning checkpoint does."""
        from phoonnx_train.torch_compat import read_checkpoint, trusting_torch_load
        from phoonnx_train.vits.lightning import VitsModel

        checkpoint = read_checkpoint(checkpoint_path)
        if "pytorch-lightning_version" in checkpoint:
            with trusting_torch_load():
                return VitsModel.load_from_checkpoint(checkpoint_path, dataset=None)
        model = VitsModel(**{**checkpoint["hyper_parameters"], "dataset": None})
        model.load_state_dict(checkpoint["state_dict"])
        return model

    @staticmethod
    def _keep_output_with_languages(model_g: "torch.nn.Module", checkpoint_g: "torch.nn.Module") -> None:
        """Make *model_g*, with a language embedding, give the output of *checkpoint_g*, without one.

        The language vector reaches the model through the conditioning layers. A
        checkpoint with speakers has trained conditioning layers, so the language
        vectors start at zero. A checkpoint without speakers gave its conditioning
        layers no vector, or it has none: the layers start at zero, and the
        language vectors keep their random values. Never both: then no gradient
        reaches either. A weight-norm layer is zero through its gain, because a
        zero direction gives NaN.
        """
        import torch

        if checkpoint_g.n_speakers > 1 or checkpoint_g.external_speaker_embedding:
            with torch.no_grad():
                model_g.emb_l.weight.zero_()
        else:
            _zero_conditioning(model_g)

    @staticmethod
    def _drop_input_layer(saved_state_dict: Dict[str, Any], model_state: Dict[str, Any],
                          saved_hparams: Any, hparams: Any, discard_encoder: bool, prefix: str) -> None:
        """Leave out the saved feature input layer weights that do not fit this model.

        The projection fits when the feature names are the same. The per-id, per-base
        and per-mark tables fit only when the symbols are the same, because their rows
        follow the symbols. ``--discard-encoder`` leaves out the whole layer.
        """
        saved_features = saved_hparams.get("input_features") or {}
        features = hparams.get("input_features") or {}
        same_names = saved_features.get("feature_names") == features.get("feature_names")
        same_symbols = saved_features.get("symbols") == features.get("symbols")
        for key in [k for k in saved_state_dict if k.startswith(prefix)]:
            fits = (not discard_encoder and key in model_state
                    and saved_state_dict[key].shape == model_state[key].shape
                    and (same_names if key.startswith(prefix + "proj.") else same_symbols))
            if not fits:
                _LOG.warning("Not loading %s: it does not fit this model's feature table", key)
                saved_state_dict.pop(key)

    @staticmethod
    def _tolerant_load(model: "torch.nn.Module", state_dict: Dict[str, Any]) -> None:
        """Load state dict, keeping current values for missing keys."""
        model_state = model.state_dict()
        new_state = {}
        for k, v in model_state.items():
            new_state[k] = state_dict.get(k, v)
        model.load_state_dict(new_state)


def _is_conditioning(key: str) -> bool:
    """Whether a generator state key is of a layer that reads the conditioning vector."""
    return key.startswith(("dec.cond", "dp.cond")) or "enc.cond_layer" in key


def _zero_conditioning(model_g: "torch.nn.Module") -> None:
    """Zero every conditioning layer. A weight-norm layer is zero through its
    gain, because a zero direction gives NaN."""
    import torch

    with torch.no_grad():
        for name, parameter in model_g.named_parameters():
            if _is_conditioning(name) and not name.endswith(("weight_v", "original1")):
                parameter.zero_()


def _adds_prosody(model: "pl.LightningModule", state_dict: Dict[str, Any]) -> bool:
    """Whether *model* has a prosody parameter that *state_dict* has not."""
    return any(key.startswith("model_g.prosody_") and key not in state_dict for key in model.state_dict())


def _adds_language_embedding(model: "pl.LightningModule", state_dict: Dict[str, Any]) -> bool:
    """Whether *model* has a language embedding and *state_dict* has none."""
    return model.model_g.emb_l is not None and "model_g.emb_l.weight" not in state_dict


def read_config_beside(dataset_files: List[Path]) -> Dict[str, Any]:
    """The ``config.json`` beside the first dataset file that has one."""
    for path in dataset_files:
        config_path = path.parent / "config.json"
        if config_path.is_file():
            with open(config_path, "r", encoding="utf-8") as f:
                return json.load(f)
    return {}


# ------------------------------------------------------------------
# Side-car exporters
# ------------------------------------------------------------------

def _write_tokens_txt(phoneme_id_map: Dict[str, Any], path: Path) -> None:
    """Write the sherpa-onnx ``tokens.txt`` of :func:`phoonnx.formats.to_sherpa_tokens`."""
    path.write_text(to_sherpa_tokens(phoneme_id_map), encoding="utf-8")


def _write_piper_json(model_config: Dict[str, Any], path: Path) -> None:
    """Write the Piper-shaped config of :func:`phoonnx.formats.to_piper_config`."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_piper_config(model_config), f, indent=2, ensure_ascii=False)


def write_sidecars(model_config: Dict[str, Any], output_dir: Path, stem: str,
                   generate_tokens: bool = False, piper: bool = False) -> None:
    """Write the configs that sit beside an exported ONNX model.

    ``<stem>.json`` is always written: the training config in phoonnx's own
    format, so the export folder loads on its own. ``--piper`` adds
    ``<stem>.piper.json`` (:func:`phoonnx.formats.to_piper_config`) and
    ``--generate-tokens`` adds sherpa-onnx's ``<stem>.tokens.txt``
    (:func:`phoonnx.formats.to_sherpa_tokens`). ``phoonnx-voices export`` turns the
    folder into a Piper or sherpa-onnx voice, after it checks that the target gives
    the ids of the voice.
    """
    native_path = output_dir / f"{stem}.json"
    with open(native_path, "w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=2, ensure_ascii=False)
    _LOG.info("Wrote phoonnx config: %s", native_path)

    if generate_tokens:
        tokens_path = output_dir / f"{stem}.tokens.txt"
        _write_tokens_txt(model_config.get("phoneme_id_map", {}), tokens_path)
        _LOG.info("Generated tokens.txt: %s", tokens_path)

    if piper:
        piper_path = output_dir / f"{stem}.piper.json"
        _write_piper_json(model_config, piper_path)
        _LOG.info("Generated piper JSON: %s", piper_path)
