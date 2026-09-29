from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_build_module():
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "legacy"
        / "analysis"
        / "build_thesis_final_metrics.py"
    )
    spec = importlib.util.spec_from_file_location("build_thesis_final_metrics", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_find_run_dir_searches_nested_runtime_mlflow_layout(tmp_path):
    module = _load_build_module()
    runtime_root = tmp_path / "runtime" / "mlflow"
    run_dir = runtime_root / "seq2seq_final_store" / "981748924786578234" / "run-abc123"
    run_dir.mkdir(parents=True)
    (run_dir / "meta.yaml").write_text("artifact_uri: file:///tmp\n", encoding="utf-8")

    found = module._find_run_dir("run-abc123", [runtime_root])

    assert found == run_dir
