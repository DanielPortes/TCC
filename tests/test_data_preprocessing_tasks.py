import pandas as pd

import pipelines.tasks.data_preprocessing_tasks as data_preprocessing_tasks


class _FakeLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


def test_consolidate_rebuilds_stale_existing_file_when_use_cols_change(tmp_path, monkeypatch):
    raw_path = tmp_path / "station_a.csv"
    pd.DataFrame(
        {
            "Data e Hora": pd.date_range("2020-01-01", periods=2, freq="h"),
            "PM2.5": [10.0, 11.0],
            "Temperatura": [20.0, 21.0],
        }
    ).to_csv(raw_path, index=False)

    stale_output = tmp_path / "bruto_consolidado.csv"
    pd.DataFrame(
        {
            "PM2.5_A": [10.0, 11.0],
            "Temperatura_A": [20.0, 21.0],
            "Pressão Atmosférica_A": [900.0, 901.0],
        },
        index=pd.date_range("2020-01-01", periods=2, freq="h"),
    ).to_csv(stale_output)

    monkeypatch.setattr(data_preprocessing_tasks, "get_run_logger", lambda: _FakeLogger())

    output_path = data_preprocessing_tasks.consolidate_and_clean_data_task.fn(
        data_root=str(tmp_path),
        raw_files={"A": raw_path.name},
        use_cols=["Data e Hora", "PM2.5", "Temperatura"],
        output_filename=stale_output.name,
    )

    assert output_path == str(stale_output)
    rebuilt = pd.read_csv(stale_output, index_col=0)
    assert set(rebuilt.columns) == {"PM2.5_A", "Temperatura_A"}
