from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class TrainSettings:
    """The values of the options of ``python -m phoonnx_train.train``."""

    dataset_dir: str
    engine: str
    checkpoint_epochs: int
    keep_checkpoints: int
    quality: str
    resume_from_checkpoint: Optional[str]
    load_weights_only: bool
    resume_from_single_speaker_checkpoint: Optional[str]
    seed: int
    max_epochs: int
    devices: str
    accelerator: str
    default_root_dir: Optional[str]
    precision: str
    batch_size: int
    validation_split: float
    num_workers: int
    log_audio_samples: bool
    discard_encoder: bool
    input_layer: str
    input_features: Optional[str]
    residual_dropout: float
    feature_dropout: float
    c_ctc: float
    c_cons: float
    cons_warmup_steps: int
    cons_every_n: int
    freeze_backbone: bool
    duration_start_step: int
    consistency_teacher: Optional[str]
    init_phone_emb_from_checkpoint: bool
    checkpoint_config: Optional[str]
    modality_probs: str
    mix_word_ratio: str
    eval_sentences: Optional[str]
    eval_every: int
    early_stop_patience: int
    eval_speaker_ref_dir: Optional[str]
    min_spk_sim: Optional[float]
    eval_speaker_id: Optional[int]
    eval_seed: int
    use_compile: bool
    compile_mode: str
