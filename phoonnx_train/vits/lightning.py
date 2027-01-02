import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pytorch_lightning as pl
import torch
from torch import autocast
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, random_split

from .commons import slice_segments
from .dataset import Batch, PhoonnxDataset, UtteranceCollate
from .losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from .mel_processing import mel_spectrogram_torch, spec_to_mel_torch
from .models import MultiPeriodDiscriminator, SynthesizerTrn

_LOGGER = logging.getLogger("vits.lightning")

#: The tensors of the second discriminator that a Piper model can train with. This model has none.
PIPER_EXTRA_DISCRIMINATOR = "model_mrd."


class VitsModel(pl.LightningModule):
    def __init__(
        self,
        num_symbols: int,
        num_speakers: int,
        # audio
        resblock="2",
        resblock_kernel_sizes=(3, 5, 7),
        resblock_dilation_sizes=(
            (1, 2),
            (2, 6),
            (3, 12),
        ),
        upsample_rates=(8, 8, 4),
        upsample_initial_channel=256,
        upsample_kernel_sizes=(16, 16, 8),
        # mel
        filter_length: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        mel_channels: int = 80,
        sample_rate: int = 22050,
        # speaker-consistency loss (YourTTS): cosine similarity between the
        # H/ASP speaker-encoder embeddings of the real and generated
        # segments, weighted by c_scl. Enabled by pointing
        # speaker_encoder_checkpoint at the released model_se.pth.tar.
        speaker_encoder_checkpoint: Optional[str] = None,
        c_scl: float = 9.0,
        sample_bytes: int = 2,
        channels: int = 1,
        mel_fmin: float = 0.0,
        mel_fmax: Optional[float] = None,
        # model
        inter_channels: int = 192,
        hidden_channels: int = 192,
        filter_channels: int = 768,
        n_heads: int = 2,
        n_layers: int = 6,
        kernel_size: int = 3,
        p_dropout: float = 0.1,
        n_layers_q: int = 3,
        use_spectral_norm: bool = False,
        gin_channels: int = 0,
        use_sdp: bool = True,
        segment_size: int = 8192,
        # YourTTS: external speaker-embedding (d-vector) conditioning instead
        # of a learned per-speaker embedding table, plus an optional additive
        # language embedding for multilingual training. Both default off, so
        # plain/multi-speaker VITS is unaffected.
        external_speaker_embedding: bool = False,
        speaker_embedding_dim: int = 512,
        n_langs: int = 0,
        # text-encoder input: "ids", or a features.json table read by
        # phoonnx_train.vits.input_features with "residual" or "composition"
        input_layer: str = "ids",
        input_features: Optional[Dict[str, Any]] = None,
        # a language embedding in the text encoder, added to every input token
        encoder_lang: bool = False,
        # per-token prosody conditioning of the prior (0 channels = off);
        # prosody_dropout is the share of utterances trained without it
        prosody_channels: int = 0,
        prosody_dropout: float = 0.1,
        prosody_frame: bool = False,
        # training
        dataset: Optional[List[Union[str, Path]]] = None,
        learning_rate: float = 2e-4,
        betas: Tuple[float, float] = (0.8, 0.99),
        eps: float = 1e-9,
        batch_size: int = 1,
        lr_decay: float = 0.999875,
        init_lr_ratio: float = 1.0,
        warmup_epochs: int = 0,
        c_mel: int = 45,
        c_kl: float = 1.0,
        grad_clip: Optional[float] = None,
        num_workers: int = 1,
        seed: int = 1234,
        num_test_examples: int = 5,
        validation_split: float = 0.1,
        max_phoneme_ids: Optional[int] = None,
        log_audio_samples: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        # GAN training with two optimizers requires manual optimization
        # under pytorch-lightning >= 2.0
        self.automatic_optimization = False
        # The H/ASP encoder loads on the first speaker-consistency loss.
        self._speaker_encoder = None

        if (self.hparams.num_speakers > 1 or self.hparams.external_speaker_embedding) and (
            self.hparams.gin_channels <= 0
        ):
            # Default gin_channels for multi-speaker / d-vector conditioned model
            self.hparams.gin_channels = 512

        # Set up models
        self.model_g = SynthesizerTrn(
            n_vocab=self.hparams.num_symbols,
            spec_channels=self.hparams.filter_length // 2 + 1,
            segment_size=self.hparams.segment_size // self.hparams.hop_length,
            inter_channels=self.hparams.inter_channels,
            hidden_channels=self.hparams.hidden_channels,
            filter_channels=self.hparams.filter_channels,
            n_heads=self.hparams.n_heads,
            n_layers=self.hparams.n_layers,
            kernel_size=self.hparams.kernel_size,
            p_dropout=self.hparams.p_dropout,
            resblock=self.hparams.resblock,
            resblock_kernel_sizes=self.hparams.resblock_kernel_sizes,
            resblock_dilation_sizes=self.hparams.resblock_dilation_sizes,
            upsample_rates=self.hparams.upsample_rates,
            upsample_initial_channel=self.hparams.upsample_initial_channel,
            upsample_kernel_sizes=self.hparams.upsample_kernel_sizes,
            n_speakers=self.hparams.num_speakers,
            gin_channels=self.hparams.gin_channels,
            use_sdp=self.hparams.use_sdp,
            external_speaker_embedding=self.hparams.external_speaker_embedding,
            speaker_embedding_dim=self.hparams.speaker_embedding_dim,
            n_langs=self.hparams.n_langs,
            input_layer=self.hparams.input_layer,
            input_features=self.hparams.input_features,
            encoder_lang=self.hparams.encoder_lang,
            prosody_channels=self.hparams.prosody_channels,
            prosody_frame=self.hparams.prosody_frame,
        )
        self.model_d = MultiPeriodDiscriminator(
            use_spectral_norm=self.hparams.use_spectral_norm
        )

        # Dataset splits
        self._train_dataset: Optional[Dataset] = None
        self._val_dataset: Optional[Dataset] = None
        self._test_dataset: Optional[Dataset] = None
        self._load_datasets(validation_split, num_test_examples, max_phoneme_ids)

        # State kept between training optimizers
        self._y = None
        self._y_hat = None

    # Submodules to reconcile against torch.compile's "._orig_mod." wrapping.
    _COMPILE_WRAPPED_SUBMODULES = ("model_g", "model_d")

    def _adapt_key_to_model(self, key: str) -> str:
        """Rewrite a *clean* (uncompiled) state-dict key so it matches what the
        CURRENT model expects. When ``self.model_g`` / ``self.model_d`` are
        torch.compile ``OptimizedModule`` wrappers (exposing ``_orig_mod``),
        their real parameters live under ``<name>._orig_mod.*``, so a bare
        ``<name>.*`` key must gain that prefix; otherwise it is left as-is."""
        for name in self._COMPILE_WRAPPED_SUBMODULES:
            prefix = name + "."
            if key.startswith(prefix) and hasattr(getattr(self, name), "_orig_mod"):
                return prefix + "_orig_mod." + key[len(prefix):]
        return key

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        # Carry the random state, so a resumed run continues the shuffle
        # sequence instead of restarting it. The train DataLoader takes
        # shuffle=True with no generator, so its sampler draws a seed from the
        # global RNG on every epoch; train.py seeds that RNG at process start.
        # Without this, the first epoch after any resume replays epoch 0's batch
        # order, and a run preempted each epoch trains on one ordering forever.
        checkpoint["rng_state"] = {
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

        # Always persist CLEAN (uncompiled) keys: strip torch.compile's
        # "._orig_mod." wrapping so a checkpoint written during a --compile run
        # loads into an uncompiled consumer unchanged (old-consumer compat).
        state_dict = checkpoint.get("state_dict")
        if state_dict:
            checkpoint["state_dict"] = {
                k.replace("._orig_mod.", "."): v for k, v in state_dict.items()
            }

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, *args, **kwargs) -> "VitsModel":
        """Lightning's loader. ``_instantiator`` is left out: Lightning's CLI, which trained
        many Piper models, saves that key, and Lightning refuses the function it names."""
        return super().load_from_checkpoint(checkpoint_path, *args, **{"_instantiator": None, **kwargs})

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        # The feature table is not a weight, so a resume would read a changed one without a word.
        saved = checkpoint.get("hyper_parameters", {})
        if (saved.get("input_layer", "ids"), saved.get("input_features")) != (
                self.hparams.input_layer, self.hparams.input_features):
            raise ValueError(
                "the checkpoint was trained with another text-encoder input layer or feature table; "
                "resume with the same --input-layer and --input-features, or warm-start from it with "
                "--discard-encoder, which keeps every weight but the text-encoder input")
        # Restore the random state first, so the shuffle sequence continues from
        # where the run left off. A checkpoint written before this was recorded
        # carries no rng_state and resumes as it always did.
        rng_state = checkpoint.get("rng_state")
        if rng_state:
            torch.set_rng_state(rng_state["cpu"].cpu())
            cuda_state = rng_state.get("cuda") or []
            if cuda_state and torch.cuda.is_available():
                if len(cuda_state) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all(cuda_state)
                else:
                    _LOGGER.warning(
                        "checkpoint carries %d cuda rng state(s) for %d device(s); "
                        "leaving device rng untouched",
                        len(cuda_state), torch.cuda.device_count())

        # Reconcile a checkpoint's keys with the CURRENT model in either
        # direction. First normalize to clean keys (strip any "._orig_mod."),
        # then re-insert the prefix only for submodules that are actually
        # compiled right now. This covers the full save×load matrix:
        # compiled/uncompiled checkpoints loading into compiled/uncompiled
        # models — including the reverse case (clean checkpoint -> compiled
        # model), whose strict restore would otherwise crash on resume.
        state_dict = checkpoint.get("state_dict")
        if not state_dict:
            return
        clean = {
            k.replace("._orig_mod.", "."): v for k, v in state_dict.items()
            if not k.startswith(PIPER_EXTRA_DISCRIMINATOR)
        }
        checkpoint["state_dict"] = {
            self._adapt_key_to_model(k): v for k, v in clean.items()
        }

    def _load_datasets(
        self,
        validation_split: float,
        num_test_examples: int,
        max_phoneme_ids: Optional[int] = None,
    ):
        """
        Load dataset from configuration, construct a PhoonnxDataset, and split it into training, testing, and validation subsets stored on the instance.
        
        Parameters:
            validation_split (float): Fraction of the full dataset to reserve for validation (between 0 and 1).
            num_test_examples (int): Exact number of examples to reserve for the test set.
            max_phoneme_ids (Optional[int]): If provided, limit the dataset to examples with phoneme IDs up to this value.
        
        Behavior:
            If the instance hyperparameters do not specify a dataset, the method logs a debug message and returns without modifying dataset attributes.
            Otherwise, it creates a PhoonnxDataset from the configured dataset path, computes sizes for train/test/validation using `validation_split` and `num_test_examples`, and assigns the resulting subsets to `self._train_dataset`, `self._test_dataset`, and `self._val_dataset`.
        """
        if self.hparams.dataset is None:
            _LOGGER.debug("No dataset to load")
            return

        full_dataset = PhoonnxDataset(
            self.hparams.dataset, max_phoneme_ids=max_phoneme_ids
        )
        n_langs = self.hparams.n_langs
        if n_langs > 1:
            unknown = sum(utt.language_id is None or not 0 <= utt.language_id < n_langs
                          for utt in full_dataset.utterances)
            if unknown:
                raise ValueError(
                    f"The model has {n_langs} languages, and {unknown} of {len(full_dataset)} "
                    f"utterances have no language_id from 0 to {n_langs - 1}. "
                    "Preprocess each language with --lang-id-map.")
        valid_set_size = int(len(full_dataset) * validation_split)
        train_set_size = len(full_dataset) - valid_set_size - num_test_examples

        # torch.utils.data.random_split only checks that the split sizes SUM
        # to the dataset length -- it happily accepts a negative train size
        # (e.g. num_test_examples exceeding the dataset) and silently hands
        # every example to a different split instead of raising, which would
        # start training on an empty train_dataloader with no warning.
        if train_set_size < 0:
            raise ValueError(
                f"num_test_examples ({num_test_examples}) + validation split "
                f"({valid_set_size} of {len(full_dataset)}) exceed the "
                f"dataset size ({len(full_dataset)}); reduce --num-test-examples "
                "or --validation-split, or grow the dataset."
            )

        if valid_set_size == 0 and validation_split > 0:
            _LOGGER.warning(
                "validation_split=%s on a dataset of %d examples rounds down to "
                "0 validation examples; val_loss / early-stopping will have no "
                "signal. Grow the dataset or raise --validation-split.",
                validation_split, len(full_dataset),
            )

        # Use an explicit generator (seeded from hparams.seed) rather than the
        # global RNG, so the split is reproducible regardless of how much
        # random state prior setup (e.g. model init) already consumed.
        split_generator = torch.Generator().manual_seed(self.hparams.seed)
        self._train_dataset, self._test_dataset, self._val_dataset = random_split(
            full_dataset,
            [train_set_size, num_test_examples, valid_set_size],
            generator=split_generator,
        )

    def forward(self, text, text_lengths, scales, sid=None, speaker_embedding=None, lid=None,
                prosody=None, durations=None, dp_cond=None):
        noise_scale = scales[0]
        length_scale = scales[1]
        noise_scale_w = scales[2]
        audio, *_ = self.model_g.infer(
            text,
            text_lengths,
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_scale_w=noise_scale_w,
            sid=sid,
            speaker_embedding=speaker_embedding,
            lid=lid,
            prosody=prosody,
            durations=durations,
            dp_cond=dp_cond,
        )

        return audio

    def _make_collate(self) -> UtteranceCollate:
        return UtteranceCollate(
            is_multispeaker=(self.hparams.num_speakers > 1) and not self.hparams.external_speaker_embedding,
            segment_size=self.hparams.segment_size,
            has_d_vector=self.hparams.external_speaker_embedding,
            has_language_id=self.hparams.n_langs > 1,
        )

    def train_dataloader(self):
        return DataLoader(
            self._train_dataset,
            collate_fn=self._make_collate(),
            num_workers=self.hparams.num_workers,
            batch_size=self.hparams.batch_size,
            shuffle=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self._val_dataset,
            collate_fn=self._make_collate(),
            num_workers=self.hparams.num_workers,
            batch_size=self.hparams.batch_size,
        )

    def test_dataloader(self):
        return DataLoader(
            self._test_dataset,
            collate_fn=self._make_collate(),
            num_workers=self.hparams.num_workers,
            batch_size=self.hparams.batch_size,
        )

    def training_step(self, batch: Batch, batch_idx: int):
        # Manual optimization (pytorch-lightning >= 2.0): run the generator
        # and discriminator steps in the same order the old
        # ``optimizer_idx`` branches did.
        opt_g, opt_d = self.optimizers()

        # Generator
        loss_g = self.training_step_g(batch)
        opt_g.zero_grad()
        self.manual_backward(loss_g)
        opt_g.step()

        # Discriminator (uses y / y_hat saved by training_step_g)
        loss_d = self.training_step_d(batch)
        opt_d.zero_grad()
        self.manual_backward(loss_d)
        opt_d.step()

    def on_train_epoch_end(self):
        # With manual optimization Lightning does not step the schedulers,
        # so step both ExponentialLR schedulers here, once per epoch.
        for scheduler in self.lr_schedulers():
            scheduler.step()

    def training_step_g(self, batch: Batch):
        x, x_lengths, y, _, spec, spec_lengths, speaker_ids = (
            batch.phoneme_ids,
            batch.phoneme_lengths,
            batch.audios,
            batch.audio_lengths,
            batch.spectrograms,
            batch.spectrogram_lengths,
            batch.speaker_ids if batch.speaker_ids is not None else None,
        )
        outputs = self.model_g(
            x, x_lengths, spec, spec_lengths, sid=speaker_ids,
            speaker_embedding=batch.d_vectors, lid=batch.language_ids,
            prosody=self._prosody_input(batch),
            **self._encoder_inputs(batch),
        )
        (
            y_hat,
            l_length,
            _attn,
            ids_slice,
            _x_mask,
            z_mask,
            (_z, z_p, m_p, logs_p, _m_q, logs_q),
        ) = outputs
        self._y_hat = y_hat

        mel = spec_to_mel_torch(
            spec,
            self.hparams.filter_length,
            self.hparams.mel_channels,
            self.hparams.sample_rate,
            self.hparams.mel_fmin,
            self.hparams.mel_fmax,
        )
        y_mel = slice_segments(
            mel,
            ids_slice,
            self.hparams.segment_size // self.hparams.hop_length,
        )
        y_hat_mel = mel_spectrogram_torch(
            y_hat.squeeze(1),
            self.hparams.filter_length,
            self.hparams.mel_channels,
            self.hparams.sample_rate,
            self.hparams.hop_length,
            self.hparams.win_length,
            self.hparams.mel_fmin,
            self.hparams.mel_fmax,
        )
        y = slice_segments(
            y,
            ids_slice * self.hparams.hop_length,
            self.hparams.segment_size,
        )  # slice

        # Save for training_step_d
        self._y = y

        _y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = self.model_d(y, y_hat)

        with autocast(self.device.type, enabled=False):
            # Generator loss
            loss_dur = torch.sum(l_length.float())
            loss_mel = F.l1_loss(y_mel, y_hat_mel) * self.hparams.c_mel
            loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * self.hparams.c_kl

            loss_fm = feature_loss(fmap_r, fmap_g)
            loss_gen, _losses_gen = generator_loss(y_d_hat_g)
            loss_gen_all = loss_gen + loss_fm + loss_mel + loss_dur + loss_kl
            loss_extra = self._extra_generator_loss(batch, outputs)
            if loss_extra is not None:
                loss_gen_all = loss_gen_all + loss_extra

            loss_scl = self._speaker_consistency_loss(y, y_hat)
            if loss_scl is not None:
                loss_gen_all = loss_gen_all + self.hparams.c_scl * loss_scl
                self.log("loss_scl", loss_scl)

            self.log("loss_gen_all", loss_gen_all)

            return loss_gen_all

    def _prosody_input(self, batch: Batch) -> Optional[torch.Tensor]:
        """The batch prosody, zeroed for some utterances in training, so the model
        also learns to speak without it."""
        if self.hparams.prosody_channels <= 0 or batch.prosody is None:
            return None
        prosody = batch.prosody
        if self.training and self.hparams.prosody_dropout > 0:
            keep = torch.rand(prosody.size(0), 1, 1, device=prosody.device)
            prosody = prosody * (keep >= self.hparams.prosody_dropout).to(prosody.dtype)
        return prosody

    def _encoder_inputs(self, batch: Batch) -> Dict[str, torch.Tensor]:
        """Keyword arguments of ``model_g`` that the text-encoder input of the batch needs besides its ids."""
        return {}

    def _extra_generator_loss(self, batch: Batch, outputs: tuple) -> Optional[torch.Tensor]:
        """A weighted loss that a subclass adds to the generator loss; *outputs* is the ``model_g`` result."""
        return None

    def _speaker_consistency_loss(self, y: torch.Tensor,
                                  y_hat: torch.Tensor) -> Optional[torch.Tensor]:
        """Cosine-similarity speaker-consistency loss between the frozen
        H/ASP embeddings of the real and generated audio segments."""
        if not self.hparams.speaker_encoder_checkpoint:
            return None
        if self._speaker_encoder is None:
            from phoonnx_train.vits.speaker_encoder import \
                load_hasp_speaker_encoder
            self._speaker_encoder = load_hasp_speaker_encoder(
                self.hparams.speaker_encoder_checkpoint).to(self.device)
        import torchaudio

        enc_sr = self._speaker_encoder.audio_config["sample_rate"]
        wav_real = y.squeeze(1)
        wav_fake = y_hat.squeeze(1)
        if self.hparams.sample_rate != enc_sr:
            wav_real = torchaudio.functional.resample(
                wav_real, self.hparams.sample_rate, enc_sr)
            wav_fake = torchaudio.functional.resample(
                wav_fake, self.hparams.sample_rate, enc_sr)
        # the encoder is frozen; gradients flow only through the generated
        # waveform (real-segment embedding is the target)
        with torch.no_grad():
            emb_real = self._speaker_encoder(wav_real)
        emb_fake = self._speaker_encoder(wav_fake)
        return -torch.nn.functional.cosine_similarity(emb_real,
                                                      emb_fake).mean()

    def training_step_d(self, batch: Batch):
        # From training_step_g
        y = self._y
        y_hat = self._y_hat
        y_d_hat_r, y_d_hat_g, _, _ = self.model_d(y, y_hat.detach())

        with autocast(self.device.type, enabled=False):
            # Discriminator
            loss_disc, _losses_disc_r, _losses_disc_g = discriminator_loss(
                y_d_hat_r, y_d_hat_g
            )
            loss_disc_all = loss_disc

            self.log("loss_disc_all", loss_disc_all)

            return loss_disc_all

    def validation_step(self, batch: Batch, batch_idx: int):
        val_loss = self.training_step_g(batch) + self.training_step_d(batch)
        self.log("val_loss", val_loss)

        # Synthesize the held-out test utterances and log them as audio, once
        # per epoch (batch_idx == 0). Opt-in via ``log_audio_samples`` and
        # skipped unless the active logger's experiment supports ``add_audio``:
        # TensorBoardLogger does, CSVLogger (a common choice) does not, and
        # calling it there would raise. When disabled this whole loop — full
        # generator inference whose result would otherwise be discarded — is
        # skipped.
        if (
            self.hparams.log_audio_samples
            and batch_idx == 0
            and hasattr(self.logger.experiment, "add_audio")
        ):
            for utt_idx, test_utt in enumerate(self._test_dataset):
                text = test_utt.phoneme_ids.unsqueeze(0).to(self.device)
                text_lengths = torch.LongTensor([len(test_utt.phoneme_ids)]).to(self.device)
                scales = [0.667, 1.0, 0.8]
                sid = (
                    test_utt.speaker_id.to(self.device)
                    if test_utt.speaker_id is not None
                    else None
                )
                speaker_embedding = (
                    test_utt.d_vector.unsqueeze(0).to(self.device)
                    if test_utt.d_vector is not None
                    else None
                )
                lid = (
                    test_utt.language_id.to(self.device)
                    if test_utt.language_id is not None
                    else None
                )
                test_audio = self(
                    text, text_lengths, scales, sid=sid,
                    speaker_embedding=speaker_embedding, lid=lid,
                ).detach()

                # Scale to make louder in [-1, 1]
                test_audio = test_audio * (1.0 / max(0.01, abs(test_audio.max())))

                tag = test_utt.text or str(utt_idx)
                self.logger.experiment.add_audio(
                    tag, test_audio, sample_rate=self.hparams.sample_rate
                )

        return val_loss

    def configure_optimizers(self):
        optimizers = [
            torch.optim.AdamW(
                self.model_g.parameters(),
                lr=self.hparams.learning_rate,
                betas=self.hparams.betas,
                eps=self.hparams.eps,
            ),
            torch.optim.AdamW(
                self.model_d.parameters(),
                lr=self.hparams.learning_rate,
                betas=self.hparams.betas,
                eps=self.hparams.eps,
            ),
        ]
        schedulers = [
            torch.optim.lr_scheduler.ExponentialLR(
                optimizers[0], gamma=self.hparams.lr_decay
            ),
            torch.optim.lr_scheduler.ExponentialLR(
                optimizers[1], gamma=self.hparams.lr_decay
            ),
        ]

        return optimizers, schedulers

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = parent_parser.add_argument_group("VitsModel")
        parser.add_argument("--batch-size", type=int, required=True)
        parser.add_argument("--validation-split", type=float, default=0.1)
        parser.add_argument("--num-test-examples", type=int, default=5)
        parser.add_argument(
            "--log-audio-samples",
            action="store_true",
            help="Log synthesized validation audio samples to the logger each "
                 "epoch (requires a TensorBoard logger)",
        )
        parser.add_argument(
            "--max-phoneme-ids",
            type=int,
            help="Exclude utterances with phoneme id lists longer than this",
        )
        #
        parser.add_argument("--hidden-channels", type=int, default=192)
        parser.add_argument("--inter-channels", type=int, default=192)
        parser.add_argument("--filter-channels", type=int, default=768)
        parser.add_argument("--n-layers", type=int, default=6)
        parser.add_argument("--n-heads", type=int, default=2)
        #
        return parent_parser