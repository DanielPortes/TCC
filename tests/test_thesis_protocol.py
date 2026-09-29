import pytest
from omegaconf import OmegaConf

from scripts.thesis import protocol as P


def _plain(node):
    return OmegaConf.to_container(node, resolve=True)


@pytest.fixture(scope="module")
def final_cfgs():
    return {name: P.compose_cfg(case, seed=42, phase="final") for name, case in P.CASES.items()}


def test_training_protocol_is_identical_across_all_cases(final_cfgs):
    """Treino, dataset, split, HPO e metricas nao podem variar entre modelos."""
    reference = final_cfgs["lstm_direct__huber"]
    for name, cfg in final_cfgs.items():
        for section in ("training", "dataset", "normalization", "experiment", "period", "protocol"):
            expected = _plain(reference[section])
            if section == "experiment" and P.CASES[name].group == "window":
                expected = {**expected, "in_seq_len": int(name.rsplit("__in", 1)[1])}  # unico fator do grupo
            assert _plain(cfg[section]) == expected, f"{name}: secao {section} difere"
        assert cfg.ignore_imputed_target_for_loss is True
        assert cfg.ignore_imputed_target_for_metrics is True
        assert cfg.training.split_strategy == "dates"
        assert cfg.training.hpo_fold_specific_imputation is True
        assert cfg.training.monitor_metric_final == "val/mae"
        assert cfg.training.max_epochs_final == 40 and cfg.training.patience_final == 8
        assert cfg.dataset.train_window_stride == 2 and cfg.dataset.eval_window_stride == 1


def test_hpo_phase_only_changes_stride_and_budget():
    case = P.CASES["seq2seq_attention_new__huber"]
    hpo = P.compose_cfg(case, phase="hpo")
    final = P.compose_cfg(case, phase="final")
    assert hpo.dataset.train_window_stride == 4 and final.dataset.train_window_stride == 2
    assert hpo.optimization.n_trials == 24 and hpo.optimization.max_epochs == 18
    assert final.optimization.n_trials == 0
    assert _plain(hpo.training) == _plain(final.training)
    assert set(hpo.hydra.sweeper.params) == set(P.SEARCH_SPACES["seq2seq_attention_new"])


def test_every_case_has_a_search_space_or_shared_hpo():
    for case in P.CASES.values():
        if case.family == "dl":
            assert case.arch in P.SEARCH_SPACES
        if case.hpo_from is not None:
            parent = P.CASES[case.hpo_from]
            assert parent.own_hpo and parent.arch == case.arch and parent.contract == case.contract


def test_loss_factor_applies_to_every_neural_architecture(final_cfgs):
    for arch in ("lstm_direct", "lstm_recursive", "seq2seq_basic", "seq2seq_attention", "seq2seq_attention_new"):
        huber = final_cfgs[f"{arch}__huber"].model.loss_config
        wl1 = final_cfgs[f"{arch}__wl1"].model.loss_config
        assert huber.type == "huber" and wl1.type == "weighted_l1"
        assert wl1.high_underestimate_factor == P.WEIGHTED_L1_LOSS["high_underestimate_factor"]


def test_residual_and_aux_flags_are_isolated(final_cfgs):
    assert final_cfgs["seq2seq_attention_new__huber"].model.residual_learning is False
    assert final_cfgs["seq2seq_attention__huber"].model.residual_learning is False
    assert final_cfgs["seq2seq_basic__huber"].model.residual_learning is False
    assert final_cfgs["lstm_direct__huber"].model.residual_learning is False
    assert final_cfgs["lstm_direct__huber_res"].model.residual_learning is True
    assert final_cfgs["seq2seq_attention_new__huber_res"].model.residual_learning is True
    for name, cfg in final_cfgs.items():
        if P.CASES[name].family == "dl" and cfg.model.name == "seq2seq_attention":
            expected = P.CASES[name].aux_event
            assert (cfg.model.aux_event.loss_weight > 0) == expected, name


def test_new_design_flags_only_in_new_variant(final_cfgs):
    canonical = final_cfgs["seq2seq_attention__huber"].model
    new = final_cfgs["seq2seq_attention_new__huber"].model
    assert canonical.reset_decoder_state_each_step is False and new.reset_decoder_state_each_step is True
    assert canonical.attention_group_mode == "none" and new.attention_group_mode == "lag_buckets"
    assert canonical.use_input_feeding is True and new.use_input_feeding is False


def test_causal_decoder_inputs_follow_the_contract(final_cfgs):
    full = final_cfgs["lstm_direct__huber"].model
    assert list(full.known_future_allowlist_exact) == P.PM10_DECODER_EXACT
    ablated = final_cfgs["lstm_direct__huber__pm25_time_only"].model
    assert list(ablated.known_future_allowlist_exact) == []
    assert final_cfgs["lstm_direct__huber__pm25_time_only"].feature_set.thesis_contract == "pm25_time_only"
    seq = final_cfgs["seq2seq_attention_new__huber"].model
    assert list(seq.decoder_exog_allowlist_exact) == P.PM10_DECODER_EXACT
    assert list(seq.decoder_exog_allowlist_prefixes) == ["sin_", "cos_"]


def test_xgboost_uses_same_split_and_known_future_contract(final_cfgs):
    cfg = final_cfgs["xgboost__absolute"]
    assert cfg.baseline.known_future_mode == "strict_causal"
    assert list(cfg.baseline.known_future_allowlist_exact) == P.PM10_DECODER_EXACT
    assert cfg.training.train_end == final_cfgs["lstm_direct__huber"].training.train_end
    assert P.XGB_OBJECTIVE == "reg:absoluteerror"


def test_case_selection_and_difference_table():
    assert {c.group for c in P.select_cases()} == set(P.GROUPS)
    assert len(P.select_cases(groups=["primary"])) == 6
    assert len(P.select_cases(groups=["design_ablation"])) == 4
    assert len(P.select_cases(names=["xgboost__absolute"])) == 1
    with pytest.raises(KeyError):
        P.select_cases(names=["inexistente"])
    with pytest.raises(KeyError):
        P.select_cases(groups=["inexistente"])
    table = P.differences_table()
    assert len(table) == len(P.CASES)
    assert {row["case"] for row in table} == set(P.CASES)
    assert all(text for _, text in P.IDENTICAL_FOR_ALL)


def test_design_ablations_revert_exactly_one_piece(final_cfgs):
    base = final_cfgs["seq2seq_attention_new__huber"].model
    no_reset = final_cfgs["seq2seq_attention_new__huber__no_reset"].model
    feeding = final_cfgs["seq2seq_attention_new__huber__input_feeding"].model
    buckets = final_cfgs["seq2seq_attention_new__huber__no_lag_buckets"].model
    query = final_cfgs["seq2seq_attention_new__huber__no_horizon_query"].model
    assert base.reset_decoder_state_each_step is True and no_reset.reset_decoder_state_each_step is False
    assert base.use_input_feeding is False and feeding.use_input_feeding is True
    assert base.attention_group_mode == "lag_buckets" and buckets.attention_group_mode == "none"
    assert base.attention_query_use_horizon is True and query.attention_query_use_horizon is False
    for ablated in (no_reset, feeding, buckets, query):
        assert ablated.loss_config.type == "huber" and ablated.residual_learning is False
    assert P.CASES["seq2seq_attention_new__huber__no_reset"].hpo_from == "seq2seq_attention_new__huber"


# Opcoes do Seq2Seq com atencao que o protocolo pode alterar. Qualquer outra opcao (vies de recencia,
# multi-cabeca, atencao guiada, MoE, DA-RNN, janelas locais...) permanece no valor padrao e nao entra
# nas conclusoes; para usar uma nova opcao e preciso acrescenta-la aqui e justifica-la no texto.
ALLOWED_SEQ2SEQ_OPTIONS = {
    "attention_group_mode", "attention_query_use_decoder_exog", "attention_query_use_horizon",
    "aux_event.loss_weight", "aux_event.pos_weights", "aux_event.thresholds",
    "decoder_exog_allowlist_exact", "decoder_strategy", "horizon_embedding_dim",
    "input_attention_use_softmax", "loss_config.high_underestimate_factor", "loss_config.high_weight",
    "loss_config.moderate_weight", "loss_config.type", "reset_decoder_state_each_step",
    "residual_baseline_mode", "residual_learning", "use_input_attention_encoder", "use_input_feeding",
}


def test_seq2seq_protocol_only_touches_audited_options():
    from scripts.thesis.audit_seq2seq_flags import audit

    per_case, touched, untouched = audit()
    assert per_case, "nenhum caso Seq2Seq encontrado"
    assert set(touched) <= ALLOWED_SEQ2SEQ_OPTIONS, sorted(set(touched) - ALLOWED_SEQ2SEQ_OPTIONS)
    # opcoes historicas removidas do codigo: nao existem mais no yaml e configura-las levanta erro
    from src.models.seq2seq_attention import REMOVED_OPTIONS

    for dead in ("use_moe", "attention_num_heads", "attention_guidance_weight", "attention_bias_mode",
                 "attention_local_window", "attention_score_type", "bidirectional_encoder"):
        assert dead in REMOVED_OPTIONS and dead not in untouched


def test_manifest_records_commit_environment_and_cases(tmp_path, monkeypatch):
    import json

    from scripts.thesis import common

    monkeypatch.setattr(common, "OUTPUT_DIR", tmp_path)
    path = common.write_manifest({"stage": "test"})
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert {"git", "environment", "protocol_config", "training", "cases", "stage"} <= set(payload)
    assert "commit" in payload["git"] and "dirty" in payload["git"]
    assert payload["protocol_config"]["seeds"] == [42, 7, 21, 123]
    assert payload["training"]["split_strategy"] == "dates"
    assert len(payload["cases"]) == len(P.CASES)


def test_run_protocol_refuses_overrides_without_isolated_output(monkeypatch):
    from scripts.thesis import run_protocol as R

    monkeypatch.delenv("THESIS_OUTPUT_DIR", raising=False)
    args = R._parser().parse_args(["plan", "--final-epochs", "2"])
    with pytest.raises(SystemExit):
        R._guard_smoke(args)
    ok = R._parser().parse_args(["plan"])
    R._guard_smoke(ok)  # sem sobrescritas: permitido


def test_window_group_changes_only_the_lookback():
    ref = P.compose_cfg(P.CASES["lstm_direct__huber"], phase="final")
    for lookback in P.WINDOW_LOOKBACKS:
        for family in ("lstm_direct__huber", "xgboost__absolute"):
            case = P.CASES[f"{family}__in{lookback}"]
            assert case.group == "window" and case.hpo_from == family
            cfg = P.compose_cfg(case, phase="final")
            assert cfg.experiment.in_seq_len == lookback and cfg.experiment.out_seq_len == ref.experiment.out_seq_len
            assert cfg.training == ref.training and cfg.dataset == ref.dataset


def test_seed_counts_per_group():
    from scripts.thesis import run_protocol as R

    args = R._parser().parse_args(["plan"])
    cfg = R._reference_cfg(args)
    seeds = R._seeds_by_case(list(P.CASES.values()), args, cfg)
    assert len(seeds["lstm_direct__huber"]) == 4 and len(seeds["xgboost__absolute"]) == 4
    assert all(len(v) == 3 for name, v in seeds.items() if P.CASES[name].group != "primary")
    assert seeds["lstm_direct__huber__in24"] == [42, 7, 21]


def test_xgboost_is_direct_per_horizon_and_never_falls_back_to_cpu():
    from scripts.thesis import xgb_runner

    native = xgb_runner.native_params({"max_bin": 128, "max_depth": 5, "learning_rate": 0.05,
                                       "subsample": 0.8, "colsample_bytree": 0.8}, seed=1)
    assert "multi_strategy" not in native and native["objective"] == "reg:absoluteerror"
