import numpy as np
import pandas as pd
import pytest

from scripts.thesis import analyze as A


def _write_run(root, case, seed, truth, noise, bias=0.0, rng_seed=0, n_origins=2600, horizon=24, start="2020-11-01 00:30:00"):
    rng = np.random.default_rng(rng_seed)
    origins = pd.date_range(start, periods=n_origins, freq="h")
    rows = []
    for i, origin in enumerate(origins):
        for h in range(1, horizon + 1):
            y = truth[i + h]
            rows.append((i, h, origin + pd.Timedelta(hours=h), "Sapo", y, max(0.0, y + bias + rng.normal(0, noise))))
    df = pd.DataFrame(rows, columns=["sample_idx", "horizon_step", "datetime", "station", "y_true", "y_pred"])
    path = root / case / f"seed_{seed}"
    path.mkdir(parents=True)
    name = "test_predictions_window_level.csv.gz" if case == "ridge" else "test_predictions_window_level.csv"
    df.to_csv(path / name, index=False)


@pytest.fixture()
def fake_runs(tmp_path):
    rng = np.random.default_rng(7)
    n = 2600 + 24
    truth = 10 + 5 * np.sin(np.arange(n) / 9.0) + rng.gamma(2.0, 1.0, n)
    truth = np.minimum(truth, 30.0)
    truth[400:406] = [40, 44, 47, 41, 38, 36]  # evento no teste historico
    truth[2300:2305] = [42, 45, 39, 37, 36]    # evento no holdout (>= 2021-01-01)
    runs = tmp_path / "runs"
    for seed in (42, 7):
        _write_run(runs, "lstm_direct__huber", seed, truth, 1.0, rng_seed=seed)
        _write_run(runs, "lstm_direct__wl1", seed, truth, 1.2, rng_seed=seed + 1)
        _write_run(runs, "seq2seq_attention_new__huber", seed, truth, 1.1, rng_seed=seed + 2)
        _write_run(runs, "seq2seq_attention_new__wl1", seed, truth, 1.15, rng_seed=seed + 3)
    _write_run(runs, "naive_ma_24h", 0, truth, 3.0, rng_seed=99)
    _write_run(runs, "ridge", 0, truth, 1.6, rng_seed=98)
    return runs


PERIODS = A.default_periods("2021-01-01 00:00:00", dev_start="2020-09-01 00:00:00")


def test_pretty_labels():
    assert A.pretty("lstm_direct__huber") == "LSTM direta (Huber)"
    assert "só PM2,5 e tempo" in A.pretty("lstm_direct__huber__pm25_time_only")
    assert A.pretty("lstm_direct__huber__in24") == "LSTM direta (Huber, janela de 24 h)"
    assert A.pretty("naive_ma_24h") == "Média móvel 24 h"


def test_metrics_and_skill(fake_runs):
    store = A.RunStore(fake_runs)
    table = A.add_skill(A.metrics_table(store, ["lstm_direct__huber", "naive_ma_24h"], PERIODS.dev_test))
    good = table.loc[table.case == "lstm_direct__huber"].iloc[0]
    bad = table.loc[table.case == "naive_ma_24h"].iloc[0]
    assert good["mae"] < bad["mae"] and good["n_seeds"] == 2 and "mae_sd" in table
    assert good["skill_vs_naive_ma_24h"] > 0.3
    for col in ("wape", "smape", "mape", "peak25_mae", "peak35_mae", "peak50_mae", "h1_mae", "h24_mae"):
        assert col in table.columns


def test_pairwise_verdicts(fake_runs):
    store = A.RunStore(fake_runs)
    pair = A.pairwise_table(store, ["lstm_direct__huber", "naive_ma_24h", "lstm_direct__wl1"],
                            "seq2seq_attention_new__huber", PERIODS.dev_test, n_boot=200)
    by_case = pair.set_index("case")
    assert by_case.loc["naive_ma_24h", "verdict"] == "pior"
    assert by_case.loc["lstm_direct__huber", "diff"] < 0
    assert set(pair.columns) >= {"diff", "ci_low", "ci_high", "p_bootstrap", "p_dm", "verdict"}


def test_events_dynamics_and_factorial(fake_runs):
    store = A.RunStore(fake_runs)
    cases = ["lstm_direct__huber", "seq2seq_attention_new__huber", "naive_ma_24h"]
    summary, cmp_ = A.event_summary(store, cases, PERIODS.dev_test, 35.0, reference="lstm_direct__huber")
    assert (summary["n_events"] == 1).all()
    assert set(cmp_["case"]) == {"seq2seq_attention_new__huber", "naive_ma_24h"}
    dyn = A.dynamics_summary(store, cases, PERIODS.holdout)
    assert {"level_corr", "diff_corr", "direction_accuracy"} <= set(dyn.columns)
    fact = A.factorial_table(store, PERIODS.dev_test, ["lstm_direct", "seq2seq_attention_new", "lstm_recursive"])
    assert list(fact["arquitetura"]) == ["LSTM direta", "Seq2Seq atenção adaptado"]
    assert (fact["veredito"] == "pior").all() or (fact["delta_mae"] > -0.5).all()


def test_ensemble_reduces_or_keeps_error(fake_runs):
    store = A.RunStore(fake_runs)
    ens = A.ensemble_table(store, ["lstm_direct__huber"], PERIODS.dev_test)
    single = A.metrics_table(store, ["lstm_direct__huber"], PERIODS.dev_test)
    assert ens["mae"].iloc[0] <= single["mae"].iloc[0] + 1e-9


def test_run_all_writes_tables_and_latex(fake_runs, tmp_path):
    out = tmp_path / "tables"
    summary = A.run_all(fake_runs, out, periods=PERIODS, n_boot=100)
    assert summary.exists()
    for name in ("metricas_teste_historico", "metricas_holdout", "pareado_holdout", "eventos_teste_historico",
                 "dinamica_holdout", "fatorial_perda_teste_historico", "protocolo_diferencas"):
        assert (out / f"{name}.csv").exists(), name
    tex = (out / "metricas_teste_historico.tex").read_text(encoding="utf-8")
    assert r"\toprule" in tex and r"\bottomrule" in tex and "," in tex
    text = summary.read_text(encoding="utf-8")
    assert "Métricas de erro no teste histórico" in text and "Métricas de erro no período de confirmação" in text
    assert (out / "erro_por_horizonte_holdout.pdf").exists() and (out / "cauda_holdout.tex").exists()


def test_split_description(tmp_path):
    t = pd.date_range("2019-01-01", "2021-06-30", freq="h")
    df = pd.DataFrame({"Data e Hora": t, "PM2.5": 10.0, "PM2.5__miss": 0.0})
    df.loc[1000:1100, "PM2.5__miss"] = 1.0
    path = tmp_path / "d.parquet"
    df.to_parquet(path)
    table = A.describe_splits(path, "2019-12-31 23:00:00", "2020-06-30 23:00:00", "2021-01-01 00:00:00")
    assert list(table["bloco"]) == ["treino", "validação", "teste histórico", "holdout"]
    assert table.loc[0, "maior_lacuna_h"] == 101 and table.loc[0, "horas_com_entrada_velha_pct"] > 0


def test_latex_escaping():
    df = pd.DataFrame({"model": ["a_b ≥35"], "v": [1.23456]})
    tex = A.to_latex(df, "Legenda_1", "tab:x")
    assert r"a\_b $\geq$35" in tex and "1,235" in tex


def test_protocol_latex_tables_and_export(tmp_path):
    tables = A.protocol_latex_tables()
    assert set(tables) == {"protocolo_igual", "protocolo_casos"}
    assert r"\begin{tabular}" in tables["protocolo_casos"] and "L1 ponderada" in tables["protocolo_casos"]
    assert "Sementes" in tables["protocolo_igual"]
    out, dest = tmp_path / "t", tmp_path / "relatorio"
    out.mkdir()
    (out / "x.tex").write_text("ok", encoding="utf-8")
    copied = A.export_latex(out, dest)
    assert (dest / "x.tex").exists() and (dest / "protocolo_igual.tex").exists() and len(copied) == 3


def test_hpo_table_reads_json(tmp_path):
    import json

    hpo = tmp_path / "hpo"
    hpo.mkdir()
    (hpo / "lstm_direct__huber.json").write_text(json.dumps(
        {"case": "lstm_direct__huber", "n_trials_requested": 24, "best_params": {"lr": 0.007, "num_layers": 3}}))
    table = A.hpo_table(hpo)
    assert table.loc[0, "modelo"] == "LSTM direta (Huber)"
    assert "taxa de aprendizado = 0,007" in table.loc[0, "hiperparametros"] and table.loc[0, "tentativas"] == 24


def test_win_table_reports_best_per_criterion_and_ties():
    metrics = pd.DataFrame({
        "case": ["lstm_direct__huber", "seq2seq_attention_new__huber", "xgboost__absolute"],
        "mae": [2.80, 2.82, 2.90], "rmse": [3.9, 3.8, 4.0], "r2": [0.50, 0.52, 0.48], "wape": [20.0, 20.2, 21.0],
        "h1_mae": [2.7, 2.6, 2.5], "h24_mae": [2.9, 2.95, 3.0], "peak35_mae": [13.0, 11.0, 12.0],
        "std_ratio": [0.74, 0.90, 0.85], "mbe": [0.0, 0.1, -0.05],
    })
    events = pd.DataFrame({"case": metrics["case"], "event_mae": [15.0, 12.0, 13.0]})
    matrix = pd.DataFrame({
        "a": ["lstm_direct__huber", "lstm_direct__huber", "seq2seq_attention_new__huber"],
        "b": ["seq2seq_attention_new__huber", "xgboost__absolute", "xgboost__absolute"],
        "verdict_a_vs_b": ["empate estatístico", "melhor", "melhor"],
    })
    table = A.win_table(metrics, events, list(metrics["case"]), matrix).set_index("criterio")
    assert table.loc["MAE", "melhor"] == "LSTM direta (Huber)"
    assert table.loc["MAE", "empatados"] == "Seq2Seq atenção adaptado (Huber)"
    assert table.loc["MAE pico ≥35", "melhor"] == "Seq2Seq atenção adaptado (Huber)"
    assert table.loc["MAE H1", "melhor"] == "XGBoost (erro abs.)"
    assert table.loc["MAE por evento", "melhor"] == "Seq2Seq atenção adaptado (Huber)"


def test_latex_escape_handles_greek_and_dashes():
    text = A._latex_escape("Δ MAE — 2017–2020 ≥35 R²")
    assert r"$\Delta$" in text and "---" in text and "2017--2020" in text and r"$\geq$35" in text
    assert all(ord(ch) < 128 or ch in "çãàêóíáôéâ" for ch in text)


def test_window_sensitivity_reads_validation_mae_only(tmp_path):
    import json

    runs = tmp_path / "runs"
    for case, seed, val in [("lstm_direct__huber", 42, 2.9), ("lstm_direct__huber", 7, 3.1),
                            ("lstm_direct__huber__in24", 42, 3.2), ("lstm_direct__huber__in96", 42, 3.0),
                            ("xgboost__absolute", 42, 2.8), ("xgboost__absolute__in72", 42, 2.85)]:
        d = runs / case / f"seed_{seed}"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"val_mae": val, "metrics": {"mae": 99.0}}), encoding="utf-8")
    table = A.window_sensitivity_table(runs)
    lstm = table[table.modelo == "LSTM direta"].set_index("janela_h")
    assert lstm.loc[48, "val_mae"] == pytest.approx(3.0) and lstm.loc[48, "sementes"] == 2
    assert lstm.loc[24, "val_mae"] == pytest.approx(3.2) and 72 not in lstm.index
    assert table.val_mae.max() < 10  # o MAE de teste (99) nunca entra


def test_imputation_sensitivity_adds_imputed_pairs_without_touching_official_metrics(fake_runs):
    rng = np.random.default_rng(3)
    store = A.RunStore(fake_runs)
    for case, seed in (("lstm_direct__huber", 42), ("lstm_direct__huber", 7), ("naive_ma_24h", 0)):
        obs = store.frame(case, seed)
        pairs = pd.DataFrame({
            "sample_idx": 0, "horizon_step": 1, "station": "Sapo",
            "datetime": obs["datetime"].iloc[:400].to_numpy(),
            "y_true_filled": 10.0, "y_pred": 10.0 + (8.0 if case.startswith("naive") else 1.0) + rng.normal(0, .1, 400),
        })
        pairs.to_csv(fake_runs / case / f"seed_{seed}" / "test_predictions_imputed_targets.csv.gz", index=False)
    table = A.imputation_sensitivity_table(store, ["lstm_direct__huber", "naive_ma_24h"], PERIODS.dev_test)
    row = table.set_index("case")
    assert (row["n_imputed"] > 0).all()
    official = A.metrics_table(store, ["lstm_direct__huber"], PERIODS.dev_test).iloc[0]["mae"]
    assert row.loc["lstm_direct__huber", "mae_observed"] == pytest.approx(official, rel=1e-3)
    assert row.loc["naive_ma_24h", "mae_imputed_only"] > row.loc["lstm_direct__huber", "mae_imputed_only"]
    assert set(row["rank_all"]) == {1, 2}


def test_paired_factor_tables_use_only_common_seeds(fake_runs):
    """Base com 2 sementes e variante com 1: a comparacao usa so a semente comum (nunca medias de conjuntos diferentes)."""
    store = A.RunStore(fake_runs)
    import shutil

    shutil.rmtree(fake_runs / "lstm_direct__wl1" / "seed_7")
    assert A.common_seeds(store, "lstm_direct__huber", "lstm_direct__wl1") == [42]
    table = A.factorial_table(A.RunStore(fake_runs), PERIODS.dev_test, ["lstm_direct"], n_boot=200)
    assert table.iloc[0]["n_sementes"] == 1
    same = A.metrics_table(A.RunStore(fake_runs), ["lstm_direct__huber"], PERIODS.dev_test)
    single = A._model_seed_metrics(A.RunStore(fake_runs).period_frame("lstm_direct__huber", 42, PERIODS.dev_test), (35.0,))
    assert table.iloc[0]["mae_huber"] == pytest.approx(single["mae"])
    assert abs(table.iloc[0]["mae_wl1"] - table.iloc[0]["mae_huber"] - table.iloc[0]["delta_mae"]) < 0.02
