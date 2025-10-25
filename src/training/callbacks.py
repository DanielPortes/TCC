from lightning.pytorch.callbacks import Callback
class TeacherForcingRatioLogger(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        if hasattr(pl_module, "use_scheduled_sampling") and pl_module.use_scheduled_sampling:
            if hasattr(pl_module, "teacher_forcing_scheduler"):
                current_epoch = trainer.current_epoch
                ratio = pl_module.teacher_forcing_scheduler.get_ratio(current_epoch)
                pl_module.log("train/teacher_forcing_ratio", ratio, on_step=False, on_epoch=True)
class TeacherForcingScheduler:
    def __init__(self, initial_ratio, min_ratio, decay_type, decay_rate, start_decay_epoch, **kwargs):
        self.initial_ratio = initial_ratio
        self.min_ratio = min_ratio
        self.decay_type = decay_type
        self.decay_rate = decay_rate
        self.start_decay_epoch = start_decay_epoch
    def get_ratio(self, current_epoch: int) -> float:
        if current_epoch < self.start_decay_epoch:
            return self.initial_ratio
        relative_epoch = current_epoch - self.start_decay_epoch
        if self.decay_type == 'exponential':
            ratio = self.initial_ratio * ((1 - self.decay_rate) ** relative_epoch)
        elif self.decay_type == 'linear':
            ratio = self.initial_ratio - self.decay_rate * relative_epoch
        else:
            raise NotImplementedError(f"Decay type '{self.decay_type}' not implemented.")
        return max(self.min_ratio, ratio)