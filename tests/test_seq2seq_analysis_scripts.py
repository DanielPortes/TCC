from pathlib import Path

import torch

from scripts.legacy.analysis import run_seq2seq_improvement_suite as improvement_suite
from scripts.legacy.analysis import run_seq2seq_open_hypotheses as open_hypotheses


def test_artifact_cache_dir_uses_full_run_name():
    output_dir = Path("/tmp/seq2seq_open_hypotheses")

    base_dir = open_hypotheses._artifact_cache_dir(output_dir, "semi_direct_decoder")
    rerun_dir = open_hypotheses._artifact_cache_dir(output_dir, "semi_direct_decoder_seed7")

    assert base_dir == output_dir / "artifacts" / "semi_direct_decoder"
    assert rerun_dir == output_dir / "artifacts" / "semi_direct_decoder_seed7"
    assert rerun_dir != base_dir


def test_best_checkpoint_epoch_uses_explicit_experiment_name(tmp_path, monkeypatch):
    run_id = "run-123"
    ckpt_exp_a = tmp_path / "runtime" / "training" / "Experiment_A" / run_id / "checkpoints"
    ckpt_exp_b = tmp_path / "runtime" / "training" / "Experiment_B" / run_id / "checkpoints"
    ckpt_exp_a.mkdir(parents=True)
    ckpt_exp_b.mkdir(parents=True)

    torch.save({"epoch": 7}, ckpt_exp_a / "best_model.ckpt")
    torch.save({"epoch": 11}, ckpt_exp_b / "best_model.ckpt")

    monkeypatch.setattr(improvement_suite, "PROJECT_ROOT", tmp_path)

    assert improvement_suite._best_checkpoint_epoch(run_id, experiment_name="Experiment_A") == 7
    assert improvement_suite._best_checkpoint_epoch(run_id, experiment_name="Experiment_B") == 11
