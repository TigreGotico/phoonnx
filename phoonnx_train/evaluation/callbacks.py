"""Lightning callbacks bridging the evaluation package into training.

* :class:`StopFileCallback` — watches a ``stop.flag`` file at each epoch end and
  stops the trainer when it appears. This is the **sidecar -> trainer bridge**:
  an out-of-process scoreboard writes the flag, the trainer honours it. It is a
  no-op while no flag exists, so it is always safe to add.

* :class:`EvalScoreboardCallback` — runs the same :class:`CheckpointScorer`
  in-process every N epochs (after ModelCheckpoint has saved), updates the shared
  tracker/selection files and stops the trainer once patience is exhausted.
  Scoring failures never crash training: they are logged and swallowed.
"""
import logging
from pathlib import Path
from typing import Optional, Set

try:  # pytorch_lightning is a heavy optional dep at import time
    from pytorch_lightning.callbacks import Callback
except Exception:  # pragma: no cover - exercised indirectly
    Callback = object

from phoonnx_train.eval_utils import find_checkpoints, size_stable
from phoonnx_train.evaluation.scorer import write_epoch_perutt
from phoonnx_train.evaluation.selection import SelectionPolicy
from phoonnx_train.evaluation.tracker import MetricsTracker

_LOGGER = logging.getLogger(__name__)


class StopFileCallback(Callback):
    """Stop training when ``flag_path`` appears (external early-stop signal)."""

    def __init__(self, flag_path: Path):
        super().__init__()
        self.flag_path = Path(flag_path)

    def _check(self, trainer) -> None:
        if self.flag_path.exists():
            try:
                reason = self.flag_path.read_text(encoding="utf-8").strip()
            except OSError:
                reason = "(unreadable stop.flag)"
            _LOGGER.warning("stop flag %s present: %s; stopping training",
                            self.flag_path, reason)
            trainer.should_stop = True

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        self._check(trainer)

    def on_validation_end(self, trainer, pl_module) -> None:
        self._check(trainer)


class EvalScoreboardCallback(Callback):
    """In-process scoreboard + patience-based early stopping.

    Args:
        scorer: a configured :class:`CheckpointScorer`.
        tracker: shared :class:`MetricsTracker` (same output_dir as any sidecar).
        selection: :class:`SelectionPolicy`.
        output_dir: scoreboard dir (metrics.csv, best.ckpt, samples/, stop.flag).
        every_n_epochs: score every N epochs (>=1).
        patience: stop after this many scored epochs without improvement
            (``None``/0 disables stopping; scoring still runs).
        checkpoint_dir: where to look for ``epoch=*.ckpt`` (defaults to the
            trainer's checkpoint dir / default_root_dir).
        ignore_earlier: do not score a checkpoint that exists when the training
            starts. Scoring runs the code in a checkpoint, so set this when the
            checkpoint dir can hold files of another person.
    """

    def __init__(self, scorer, tracker: MetricsTracker, selection: SelectionPolicy,
                 output_dir: Path, every_n_epochs: int = 1,
                 patience: Optional[int] = None, checkpoint_dir: Optional[Path] = None,
                 ignore_earlier: bool = False):
        super().__init__()
        self.scorer = scorer
        self.tracker = tracker
        self.selection = selection
        self.output_dir = Path(output_dir)
        self.every_n_epochs = max(1, int(every_n_epochs))
        self.patience = patience
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.ignore_earlier = ignore_earlier
        self._earlier: Set[Path] = set()

    def on_fit_start(self, trainer, pl_module) -> None:
        ckpt_dir = self._resolve_checkpoint_dir(trainer)
        if self.ignore_earlier and ckpt_dir is not None:
            self._earlier = set(ckpt_dir.rglob("epoch=*.ckpt"))
            if self._earlier:
                _LOGGER.warning("%s holds %d checkpoint(s) from before this training: "
                                "the evaluation does not score them", ckpt_dir, len(self._earlier))

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        try:
            epoch = int(trainer.current_epoch)
            if (epoch + 1) % self.every_n_epochs != 0:
                return
            self._score_pending(trainer)
        except Exception:
            # Scoring must never crash training.
            _LOGGER.exception("EvalScoreboardCallback failed; continuing training")

    def _resolve_checkpoint_dir(self, trainer) -> Optional[Path]:
        if self.checkpoint_dir is not None:
            return self.checkpoint_dir
        from pytorch_lightning.callbacks import ModelCheckpoint

        cb = trainer.checkpoint_callback  # the first Checkpoint, which may be of another class
        if isinstance(cb, ModelCheckpoint) and cb.dirpath:
            return Path(cb.dirpath)
        val = trainer.log_dir or trainer.default_root_dir
        return Path(val) if val else None

    def _score_pending(self, trainer) -> None:
        ckpt_dir = self._resolve_checkpoint_dir(trainer)
        if ckpt_dir is None or not Path(ckpt_dir).exists():
            _LOGGER.warning("no checkpoint dir resolved yet; skipping scoreboard")
            return
        ckpts = find_checkpoints(ckpt_dir, ignore=self._earlier)
        skip = self.tracker.skip_epochs()
        # Score EVERY unscored checkpoint on disk, oldest first — not only the
        # newest. With --checkpoint-epochs > 1 the gate ``(epoch+1) %
        # every_n`` and the epochs actually written to disk diverge, so
        # scoring just the newest would silently drop every checkpoint that
        # never coincided with a gated firing.
        todo = sorted(e for e in ckpts if e not in skip)
        if not todo:
            return

        for epoch in todo:
            ckpt = ckpts[epoch]
            if not size_stable(ckpt):
                # Only the still-being-written newest checkpoint is expected to
                # be unstable; defer it (and thus any later ones) to next firing.
                _LOGGER.warning("checkpoint %s not stable yet; deferring", ckpt)
                break

            work_dir = self.output_dir / "_work" / f"epoch{epoch}"
            try:
                row = self.scorer.score(ckpt, epoch, work_dir=work_dir)
            except Exception:
                _LOGGER.exception("scoring epoch %d failed", epoch)
                self.tracker.record_failure(epoch)
                continue

            best = self.selection.read_best(self.output_dir)
            self.tracker.append(row.to_csv_row())
            # Per-epoch per-utterance file for every scored epoch (overfit
            # diagnosis across epochs, not only the best epoch's samples).
            write_epoch_perutt(self.output_dir, row, self.scorer.metrics)
            if (self.selection.is_improvement(row, best)
                    and self.selection.commit_best(row, self.output_dir, work_dir=work_dir)):
                best = row

            best_epoch = best.epoch if best is not None else None
            if self.tracker.maybe_stop(best_epoch, self.patience):
                _LOGGER.warning(
                    "patience exhausted; stopping training at epoch %d", epoch)
                trainer.should_stop = True
                return
