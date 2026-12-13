"""``PhoneVitsModel``: VITS with a feature input layer, an IPA CTC head and a consistency loss."""
import logging
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn
from torch import autocast
from torch.nn import functional as F

from phoonnx_train.phonevits.input_layer import PhoneInput, SegmentFeatures
from phoonnx_train.phonevits.sampler import IPA, ModalitySampler, PhoneVitsBatch, PhoneVitsCollate
from phoonnx_train.vits.lightning import VitsModel
from phoonnx_train.phonevits.units import PHONE
from phoonnx_train.vits.losses import kl_loss
from phoonnx_train.vits.models import maximum_path_attn

_LOGGER = logging.getLogger("phonevits.lightning")

#: Hyperparameters that fix the meaning of each input id; a checkpoint with other values does not resume.
SYMBOL_HPARAMS = ("num_symbols", "grapheme_id_map", "ctc_segments", "feature_names")


class PhoneVitsModel(VitsModel):
    """VITS that trains on grapheme, phone and mixed input sequences.

    Two training-only losses teach the text path the phonetics:

    * The IPA head, a linear layer over the text-encoder hidden states,
      repeated x2 in time, with a CTC loss against the segments of the phone
      positions, as indices of ``ctc_segments``; the blank is ``len(ctc_segments)``.
      Weight ``c_ctc``; it applies to text and mixed rows.
    * The consistency loss: the encoder also reads the phone sequence, with no
      gradient. Both priors are aligned to the same ``z_p`` with MAS and
      compared frame by frame with an L2 loss. Weight ``c_cons``, ramped up
      linearly over ``cons_warmup_steps`` and computed every ``cons_every_n``
      steps; it applies to text and mixed rows.

    Neither loss is in the inference graph: ``model_g`` does not hold the IPA head.

    ``freeze_backbone`` adapts a trained VITS checkpoint to a new input side. The
    decoder, the flow, the posterior encoder and the speaker and language
    embeddings stay fixed, in eval mode. The text encoder, the duration predictor
    and the IPA head train on the KL, duration, CTC and consistency losses, with no
    decoder pass and no discriminator. ``consistency_teacher`` is a frozen text
    encoder that replaces the model's own IPA pass as the consistency target
    (see :func:`phoonnx_train.phonevits.warmstart.attach_teacher`). The teacher reads
    the row in its own tokenization, ``teacher_ids``.

    With ``encoder_lang`` and ``n_langs`` above 1 the text encoder adds a language
    vector, which starts at zero, to every input token. The engine turns it on for
    a new model; a checkpoint without the setting has no such vector.
    """

    def __init__(
        self,
        num_symbols: int,
        num_speakers: int,
        grapheme_id_map: Mapping[str, int],
        feature_names: Sequence[str],
        ctc_segments: Sequence[str],
        segment_features: Sequence[Sequence[float]],
        residual_dropout: float = 0.1,
        feature_dropout: float = 0.0,
        c_ctc: float = 0.1,
        c_cons: float = 0.1,
        cons_warmup_steps: int = 0,
        cons_every_n: int = 1,
        modality_probs: Sequence[float] = (0.4, 0.3, 0.3),
        mix_word_ratio: Tuple[float, float] = (0.3, 0.5),
        freeze_backbone: bool = False,
        duration_start_step: int = 0,
        consistency_teacher: Optional[str] = None,
        checkpoint_config: Optional[str] = None,
        init_phone_emb_from_checkpoint: bool = False,
        **kwargs,
    ):
        if kwargs.get("input_layer", "ids") != "ids" or kwargs.get("input_features") is not None:
            raise ValueError("PhoneVITS builds its own input layer from the segment features; "
                             "do not pass input_layer or input_features")
        if len(segment_features) != len(ctc_segments) or any(len(v) != len(feature_names) for v in segment_features):
            raise ValueError("segment_features needs one vector of len(feature_names) values for each ctc_segments entry")
        if cons_every_n < 1:
            raise ValueError(f"cons_every_n must be 1 or more; got {cons_every_n}")
        if duration_start_step < 0 or (duration_start_step and not freeze_backbone):
            raise ValueError("duration_start_step is 0 or more, and needs freeze_backbone")
        super().__init__(num_symbols, num_speakers, **kwargs)
        # checks the values before a dataset loader would fail on them
        ModalitySampler(modality_probs, mix_word_ratio)

        enc_p = self.model_g.enc_p
        del enc_p.emb
        enc_p.input_layer = PhoneInput(num_symbols, len(ctc_segments), len(feature_names),
                                       self.hparams.hidden_channels, residual_dropout, feature_dropout)
        self.segment_features = SegmentFeatures(segment_features)
        self.num_segments = len(ctc_segments)
        # one class per inventory segment, and the CTC blank after them
        self.ipa_head = nn.Linear(self.hparams.hidden_channels, self.num_segments + 1)
        self.ctc = nn.CTCLoss(blank=self.num_segments, zero_infinity=True)
        self._enc_hidden: Optional[torch.Tensor] = None
        enc_p.register_forward_hook(self._keep_enc_hidden)
        # a plain attribute: the teacher is not a parameter of the model and not in its checkpoints
        self._teacher: Optional[Tuple[nn.Module]] = None
        if freeze_backbone:
            for module in self._frozen_modules():
                module.requires_grad_(False)
                module.eval()

    def _frozen_modules(self):
        """The parts that ``freeze_backbone`` keeps fixed."""
        names = ("dec", "flow", "enc_q", "emb_g", "emb_l", "speaker_embedding_proj")
        return [m for name in names if (m := self.model_g._modules.get(name)) is not None]

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.hparams.freeze_backbone:
            for module in self._frozen_modules():
                module.eval()
        return self

    def set_consistency_teacher(self, enc_p: nn.Module) -> None:
        """Use *enc_p* as the consistency target; it reads the ``teacher_ids`` of the batch."""
        self._teacher = (enc_p,)

    def _encoder_inputs(self, batch: PhoneVitsBatch) -> Dict[str, torch.Tensor]:
        return {"features": self.segment_features(batch.input_segments), "segment_index": batch.input_segments}

    def _keep_enc_hidden(self, module, inputs, outputs) -> None:
        self._enc_hidden = outputs[0]

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        saved = checkpoint.get("hyper_parameters", {})
        changed = [key for key in SYMBOL_HPARAMS if saved.get(key) != self.hparams.get(key)]
        if changed:
            raise ValueError(f"the checkpoint was trained with other {', '.join(changed)}; a PhoneVITS "
                             "checkpoint resumes only on a dataset preprocessed with the same symbols")
        super().on_load_checkpoint(checkpoint)

    def _make_collate(self) -> PhoneVitsCollate:
        base = super()._make_collate()
        return PhoneVitsCollate(
            ModalitySampler(self.hparams.modality_probs, self.hparams.mix_word_ratio),
            is_multispeaker=base.is_multispeaker, segment_size=base.segment_size,
            has_d_vector=base.has_d_vector, has_language_id=base.has_language_id,
        )

    def configure_optimizers(self):
        optimizers, schedulers = super().configure_optimizers()
        optimizers[0].add_param_group({"params": self.ipa_head.parameters()})
        if self.hparams.freeze_backbone:
            # no discriminator, and only the parameters that train
            group = optimizers[0].param_groups[0]
            group["params"] = [p for p in group["params"] if p.requires_grad]
            return optimizers[:1], schedulers[:1]
        return optimizers, schedulers

    def training_step(self, batch: PhoneVitsBatch, batch_idx: int):
        if not self.hparams.freeze_backbone:
            return super().training_step(batch, batch_idx)
        optimizer = self.optimizers()
        loss = self.adapt_loss(batch)
        optimizer.zero_grad()
        self.manual_backward(loss)
        optimizer.step()

    def validation_step(self, batch: PhoneVitsBatch, batch_idx: int):
        if not self.hparams.freeze_backbone:
            return super().validation_step(batch, batch_idx)
        val_loss = self.adapt_loss(batch)
        self.log("val_loss", val_loss)
        return val_loss

    def on_train_epoch_end(self):
        if not self.hparams.freeze_backbone:
            return super().on_train_epoch_end()
        schedulers = self.lr_schedulers()
        for scheduler in schedulers if isinstance(schedulers, list) else [schedulers]:
            scheduler.step()

    def adapt_loss(self, batch: PhoneVitsBatch) -> torch.Tensor:
        """The generator loss of a frozen backbone: KL, duration, CTC and consistency.

        The posterior encoder and the flow give the target latent with no gradient;
        the decoder does not run.
        """
        outputs = self.model_g(
            batch.phoneme_ids, batch.phoneme_lengths, batch.spectrograms, batch.spectrogram_lengths,
            sid=batch.speaker_ids, speaker_embedding=batch.d_vectors, lid=batch.language_ids,
            prior_only=True, **self._encoder_inputs(batch))
        _, l_length, _, _, _, y_mask, (_, z_p, m_p, logs_p, _, logs_q) = outputs
        with autocast(self.device.type, enabled=False):
            loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, y_mask) * self.hparams.c_kl
            loss_dur = torch.sum(l_length.float())
            loss = loss_kl
            if self.global_step >= self.hparams.duration_start_step:
                loss = loss + loss_dur
            loss_extra = self._extra_generator_loss(batch, outputs)
            if loss_extra is not None:
                loss = loss + loss_extra
        self.log("loss_kl", loss_kl)
        self.log("loss_dur", loss_dur)
        self.log("loss_gen_all", loss)
        return loss

    def ctc_loss(self, hidden: torch.Tensor, hidden_lengths: torch.Tensor, phone_ids: torch.Tensor,
                 phone_lengths: torch.Tensor, phone_segments: torch.Tensor) -> torch.Tensor:
        """The CTC loss of the IPA head on encoder states ``[b, h, t]`` against the segments of the phone positions."""
        logits = self.ipa_head(hidden.transpose(1, 2)).repeat_interleave(2, dim=1)
        log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        targets = [segments[:n][ids[:n] == PHONE] for ids, segments, n in zip(phone_ids, phone_segments, phone_lengths)]
        target_lengths = torch.tensor([t.numel() for t in targets], device=phone_ids.device)
        padded = nn.utils.rnn.pad_sequence(targets, batch_first=True)
        return self.ctc(log_probs, padded, hidden_lengths * 2, target_lengths)

    def consistency_loss(self, ipa_ids: torch.Tensor, ipa_lengths: torch.Tensor, ipa_segments: torch.Tensor,
                         z_p: torch.Tensor, m_p: torch.Tensor, logs_p: torch.Tensor, y_mask: torch.Tensor,
                         lid: Optional[torch.Tensor] = None, teacher_ids: Optional[torch.Tensor] = None,
                         teacher_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The L2 distance per frame between the text-path prior and the IPA-path prior.

        ``m_p`` and ``logs_p`` are the text-path prior, already expanded to the
        frames of ``z_p``. The IPA path runs with no gradient, so it is the teacher:
        the model's own text encoder on the segment sequence, or the frozen one of
        :meth:`set_consistency_teacher` on ``teacher_ids``.
        """
        with torch.no_grad():
            if self._teacher is None:
                _, m_i, logs_i, x_mask_i = self.model_g.enc_p(
                    ipa_ids, ipa_lengths, lid, self.segment_features(ipa_segments), ipa_segments)
            else:
                _, m_i, logs_i, x_mask_i = self._teacher[0].to(teacher_ids.device)(teacher_ids, teacher_lengths, lid)
            attn = maximum_path_attn(z_p, m_i, logs_i, x_mask_i, y_mask).squeeze(1)
            m_i = torch.matmul(attn, m_i.transpose(1, 2)).transpose(1, 2)
            logs_i = torch.matmul(attn, logs_i.transpose(1, 2)).transpose(1, 2)
        diff = ((m_p - m_i) ** 2 + (logs_p - logs_i) ** 2) * y_mask
        return diff.sum() / (y_mask.sum() * m_p.size(1))

    def consistency_weight(self) -> float:
        if self.global_step % self.hparams.cons_every_n:
            return 0.0
        warmup = self.hparams.cons_warmup_steps
        ramp = min(1.0, (self.global_step + 1) / warmup) if warmup > 0 else 1.0
        return self.hparams.c_cons * ramp

    def _extra_generator_loss(self, batch: PhoneVitsBatch, outputs: tuple) -> Optional[torch.Tensor]:
        hidden = self._enc_hidden
        _, _, _, _, _, y_mask, (_, z_p, m_p, logs_p, _, _) = outputs
        rows = batch.modes.to(hidden.device) != IPA
        if not rows.any():
            return None
        loss_ctc = self.ctc_loss(hidden[rows], batch.phoneme_lengths[rows],
                                 batch.phone_ids[rows], batch.phone_lengths[rows], batch.phone_segments[rows])
        self.log("loss_ctc", loss_ctc)
        loss = self.hparams.c_ctc * loss_ctc
        weight = self.consistency_weight()
        if weight > 0:
            if self._teacher is not None and batch.teacher_ids is None:
                raise ValueError("--consistency-teacher needs the teacher_ids of each row: give the dataset "
                                 "a phoneme_ids column, or preprocess with --teacher-config")
            teacher = self._teacher is not None
            loss_cons = self.consistency_loss(
                batch.phone_ids[rows], batch.phone_lengths[rows], batch.phone_segments[rows],
                z_p[rows], m_p[rows], logs_p[rows], y_mask[rows],
                None if batch.language_ids is None else batch.language_ids[rows],
                batch.teacher_ids[rows] if teacher else None, batch.teacher_lengths[rows] if teacher else None)
            self.log("loss_cons", loss_cons)
            loss = loss + weight * loss_cons
        return loss
