from types import SimpleNamespace

import torch

from src.training.callbacks import DynamicPM25WeightCallback


class _DummyModule:
    def __init__(self, multi_target_mode: bool = True):
        self.hparams = {
            "multi_target_mode": multi_target_mode,
            "multi_target_pm25_loss_weight": 1.0,
        }
        self._dynamic_pm25_weight = None
        self._trainer = object()
        self.logged = {}

    def log(self, name, value, **kwargs):
        self.logged[name] = float(value)


def test_dynamic_pm25_callback_increases_weight_after_patience():
    callback = DynamicPM25WeightCallback(
        monitor="val/peak35_mae",
        mode="min",
        patience=2,
        increment=0.2,
        max_weight=1.6,
    )
    trainer = SimpleNamespace(callback_metrics={})
    module = _DummyModule(multi_target_mode=True)

    callback.on_fit_start(trainer, module)
    assert abs(module._dynamic_pm25_weight - 1.0) < 1e-6

    trainer.callback_metrics = {"val/peak35_mae": torch.tensor(2.0)}
    callback.on_validation_epoch_end(trainer, module)
    assert abs(module._dynamic_pm25_weight - 1.0) < 1e-6

    trainer.callback_metrics = {"val/peak35_mae": torch.tensor(2.1)}
    callback.on_validation_epoch_end(trainer, module)
    assert abs(module._dynamic_pm25_weight - 1.0) < 1e-6

    trainer.callback_metrics = {"val/peak35_mae": torch.tensor(2.2)}
    callback.on_validation_epoch_end(trainer, module)
    assert abs(module._dynamic_pm25_weight - 1.2) < 1e-6
    assert "train/pm25_loss_weight_dynamic" in module.logged


def test_dynamic_pm25_callback_is_noop_for_non_multitarget():
    callback = DynamicPM25WeightCallback()
    trainer = SimpleNamespace(callback_metrics={"val/peak35_mae": torch.tensor(2.0)})
    module = _DummyModule(multi_target_mode=False)

    callback.on_fit_start(trainer, module)
    callback.on_validation_epoch_end(trainer, module)

    assert module._dynamic_pm25_weight is None
