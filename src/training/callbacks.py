from __future__ import annotations

from typing import Any

from lightning.pytorch.callbacks import Callback
import optuna


def _coerce_metric_value(value: Any) -> float | None:
    if value is None:
        return None
    if hasattr(value, "item"):
        try:
            return float(value.item())
        except Exception:
            return None
    try:
        return float(value)
    except Exception:
        return None


class TeacherForcingRatioLogger(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        if hasattr(pl_module, "use_scheduled_sampling") and pl_module.use_scheduled_sampling:
            if hasattr(pl_module, "teacher_forcing_scheduler"):
                current_epoch = trainer.current_epoch
                ratio = pl_module.teacher_forcing_scheduler.get_ratio(current_epoch)
                pl_module.log("train/teacher_forcing_ratio", ratio, on_step=False, on_epoch=True)


class TeacherForcingScheduler:
    def __init__(
        self,
        initial_ratio,
        min_ratio,
        decay_type,
        decay_rate,
        start_decay_epoch,
        direction: str = "decrease",
        max_ratio: float = 1.0,
        **kwargs,
    ):
        self.initial_ratio = float(initial_ratio)
        self.min_ratio = float(min_ratio)
        self.max_ratio = float(max_ratio)
        self.decay_type = str(decay_type).lower().strip()
        self.decay_rate = float(decay_rate)
        self.start_decay_epoch = int(start_decay_epoch)
        self.direction = str(direction).lower().strip()

        if self.direction not in {"decrease", "increase"}:
            raise ValueError("direction must be 'decrease' or 'increase'.")

    def _clamp_ratio(self, ratio: float) -> float:
        low = min(self.min_ratio, self.max_ratio)
        high = max(self.min_ratio, self.max_ratio)
        return max(low, min(high, float(ratio)))

    def get_ratio(self, current_epoch: int) -> float:
        if current_epoch < self.start_decay_epoch:
            return self._clamp_ratio(self.initial_ratio)
        relative_epoch = current_epoch - self.start_decay_epoch
        if self.decay_type in {"constant", "none"}:
            ratio = self.initial_ratio
        elif self.decay_type == "exponential":
            if self.direction == "decrease":
                ratio = self.initial_ratio * ((1 - self.decay_rate) ** relative_epoch)
            else:
                gap = max(0.0, self.max_ratio - self.initial_ratio)
                ratio = self.max_ratio - gap * ((1 - self.decay_rate) ** relative_epoch)
        elif self.decay_type == "linear":
            delta = self.decay_rate * relative_epoch
            if self.direction == "decrease":
                ratio = self.initial_ratio - delta
            else:
                ratio = self.initial_ratio + delta
        else:
            raise NotImplementedError(f"Decay type '{self.decay_type}' not implemented.")
        return self._clamp_ratio(ratio)


class OptunaFoldPruningCallback(Callback):
    """Pruning callback with fold-aware step offsets for CV-based HPO."""

    def __init__(self, trial: optuna.Trial, monitor: str, step_offset: int = 0) -> None:
        self.trial = trial
        self.monitor = monitor
        self.step_offset = max(0, int(step_offset))
        self._last_reported_step: int | None = None

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if getattr(trainer, "sanity_checking", False):
            return

        metric_value = _coerce_metric_value(getattr(trainer, "callback_metrics", {}).get(self.monitor))
        if metric_value is None:
            return

        step = self.step_offset + int(trainer.current_epoch)
        if self._last_reported_step == step:
            return

        self.trial.report(metric_value, step=step)
        self._last_reported_step = step

        if self.trial.should_prune():
            raise optuna.TrialPruned(
                f"Trial pruned on monitor='{self.monitor}' at global_step={step} "
                f"(fold_offset={self.step_offset})."
            )


class DynamicPM25WeightCallback(Callback):
    def __init__(
        self,
        monitor: str = "val/peak35_mae",
        mode: str = "min",
        patience: int = 2,
        increment: float = 0.1,
        max_weight: float = 2.0,
    ) -> None:
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'.")
        self.monitor = monitor
        self.mode = mode
        self.patience = max(1, int(patience))
        self.increment = float(increment)
        self.max_weight = float(max_weight)
        self.best_value: float | None = None
        self.wait_count = 0

    def _is_multitarget_enabled(self, pl_module) -> bool:
        hparams = getattr(pl_module, "hparams", {})
        if isinstance(hparams, dict):
            return bool(hparams.get("multi_target_mode", False))
        return bool(getattr(hparams, "multi_target_mode", False))

    def _get_initial_weight(self, pl_module) -> float:
        hparams = getattr(pl_module, "hparams", {})
        if isinstance(hparams, dict):
            return float(hparams.get("multi_target_pm25_loss_weight", 1.0))
        return float(getattr(hparams, "multi_target_pm25_loss_weight", 1.0))

    def _is_improvement(self, metric_value: float) -> bool:
        if self.best_value is None:
            return True
        if self.mode == "min":
            return metric_value < self.best_value
        return metric_value > self.best_value

    def on_fit_start(self, trainer, pl_module) -> None:
        if not self._is_multitarget_enabled(pl_module):
            return
        self.best_value = None
        self.wait_count = 0
        pl_module._dynamic_pm25_weight = self._get_initial_weight(pl_module)

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if not self._is_multitarget_enabled(pl_module):
            return

        metric_value = _coerce_metric_value(getattr(trainer, "callback_metrics", {}).get(self.monitor))
        if metric_value is None:
            return

        if self._is_improvement(metric_value):
            self.best_value = metric_value
            self.wait_count = 0
            return

        self.wait_count += 1
        if self.wait_count < self.patience:
            return

        current_weight = float(getattr(pl_module, "_dynamic_pm25_weight", self._get_initial_weight(pl_module)))
        new_weight = min(self.max_weight, current_weight + self.increment)
        pl_module._dynamic_pm25_weight = new_weight
        self.wait_count = 0
        pl_module.log("train/pm25_loss_weight_dynamic", new_weight, on_step=False, on_epoch=True)
