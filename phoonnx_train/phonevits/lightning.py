"""``PhoneVitsModel``: VITS with a mixed input layer, an IPA CTC head and a consistency loss."""
import logging
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from phoonnx.tokenizer import DEFAULT_BOS_TOKEN, DEFAULT_EOS_TOKEN, DEFAULT_PAD_TOKEN
from phoonnx_train.phonevits.input_layer import MixedInput
from phoonnx_train.phonevits.sampler import IPA, ModalitySampler, PhoneVitsBatch, PhoneVitsCollate
from phoonnx_train.vits.lightning import VitsModel
from phoonnx_train.vits.models import maximum_path_attn

_LOGGER = logging.getLogger("phonevits.lightning")

#: Hyperparameters that fix the meaning of each input id; a checkpoint with other values does not resume.
SYMBOL_HPARAMS = ("num_symbols", "symbol_kinds", "grapheme_id_map", "phoneme_id_map", "phone_features")


class PhoneVitsModel(VitsModel):
    """VITS that trains on grapheme, phone and mixed input sequences.

    Two training-only losses teach the text path the phonetics:

    * The IPA head, a linear layer over the text-encoder hidden states,
      repeated x2 in time, with a CTC loss against the phone ids (pad, BOS and
      EOS removed). Weight ``c_ctc``; it applies to text and mixed rows.
    * The consistency loss: the encoder also reads the phone sequence, with no
      gradient. Both priors are aligned to the same ``z_p`` with MAS and
      compared frame by frame with an L2 loss. Weight ``c_cons``, ramped up
      linearly over ``cons_warmup_steps`` and computed every ``cons_every_n``
      steps; it applies to text and mixed rows.

    Neither loss is in the inference graph: ``model_g`` does not hold the IPA head.
    """

    def __init__(
        self,
        num_symbols: int,
        num_speakers: int,
        symbol_kinds: Mapping[str, str],
        grapheme_id_map: Mapping[str, int],
        phoneme_id_map: Mapping[str, Any],
        phone_features: Dict[str, Any],
        c_ctc: float = 0.1,
        c_cons: float = 0.1,
        cons_warmup_steps: int = 0,
        cons_every_n: int = 1,
        modality_probs: Sequence[float] = (0.4, 0.3, 0.3),
        mix_word_ratio: Tuple[float, float] = (0.3, 0.5),
        **kwargs,
    ):
        if kwargs.get("input_layer", "ids") != "ids" or kwargs.get("input_features") is not None:
            raise ValueError("PhoneVITS builds its own input layer from phone_features; "
                             "do not pass input_layer or input_features")
        if cons_every_n < 1:
            raise ValueError(f"cons_every_n must be 1 or more; got {cons_every_n}")
        super().__init__(num_symbols, num_speakers, **kwargs)
        # checks the values before a dataset loader would fail on them
        ModalitySampler(modality_probs, mix_word_ratio)

        enc_p = self.model_g.enc_p
        del enc_p.emb
        enc_p.input_layer = MixedInput(symbol_kinds, phone_features, self.hparams.hidden_channels)
        phone_ids = [int(i) for i, kind in symbol_kinds.items() if kind == "phone"]
        self.num_phones = max(phone_ids) + 1
        # one class per phone id, and the CTC blank after them
        self.ipa_head = nn.Linear(self.hparams.hidden_channels, self.num_phones + 1)
        self.ctc = nn.CTCLoss(blank=self.num_phones, zero_infinity=True)
        self.register_buffer("ctc_dropped_ids", torch.tensor(
            [phoneme_id_map[t][0] if isinstance(phoneme_id_map[t], list) else phoneme_id_map[t]
             for t in (DEFAULT_PAD_TOKEN, DEFAULT_BOS_TOKEN, DEFAULT_EOS_TOKEN)]), persistent=False)
        self._enc_hidden: Optional[torch.Tensor] = None
        enc_p.register_forward_hook(self._keep_enc_hidden)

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
        return optimizers, schedulers

    def ctc_loss(self, hidden: torch.Tensor, hidden_lengths: torch.Tensor,
                 phone_ids: torch.Tensor, phone_lengths: torch.Tensor) -> torch.Tensor:
        """The CTC loss of the IPA head on encoder states ``[b, h, t]`` against padded phone ids."""
        logits = self.ipa_head(hidden.transpose(1, 2)).repeat_interleave(2, dim=1)
        log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        targets = [row[:n][~torch.isin(row[:n], self.ctc_dropped_ids)]
                   for row, n in zip(phone_ids, phone_lengths)]
        target_lengths = torch.tensor([t.numel() for t in targets], device=phone_ids.device)
        padded = nn.utils.rnn.pad_sequence(targets, batch_first=True)
        return self.ctc(log_probs, padded, hidden_lengths * 2, target_lengths)

    def consistency_loss(self, ipa_ids: torch.Tensor, ipa_lengths: torch.Tensor, z_p: torch.Tensor,
                         m_p: torch.Tensor, logs_p: torch.Tensor, y_mask: torch.Tensor) -> torch.Tensor:
        """The L2 distance per frame between the text-path prior and the IPA-path prior.

        ``m_p`` and ``logs_p`` are the text-path prior, already expanded to the
        frames of ``z_p``. The IPA path runs with no gradient, so it is the teacher.
        """
        with torch.no_grad():
            _, m_i, logs_i, x_mask_i = self.model_g.enc_p(ipa_ids, ipa_lengths)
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
                                 batch.phone_ids[rows], batch.phone_lengths[rows])
        self.log("loss_ctc", loss_ctc)
        loss = self.hparams.c_ctc * loss_ctc
        weight = self.consistency_weight()
        if weight > 0:
            loss_cons = self.consistency_loss(batch.phone_ids[rows], batch.phone_lengths[rows],
                                              z_p[rows], m_p[rows], logs_p[rows], y_mask[rows])
            self.log("loss_cons", loss_cons)
            loss = loss + weight * loss_cons
        return loss
