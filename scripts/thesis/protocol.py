"""Definicao unica do protocolo experimental do TCC.

Principio: todos os modelos compartilham o MESMO protocolo de treino
(``configs/thesis_protocol.yaml``: split, lote, epocas, paciencia, agenda de LR,
criterio de selecao, passo de janelas, HPO walk-forward com imputacao por dobra).
Cada *caso* abaixo altera somente o que o define (arquitetura, funcao de perda,
aprendizado residual, contrato de atributos) e declara essas diferencas
explicitamente para a tabela "igual x diferente" do Capitulo 4.

Eixos de comparacao
-------------------
* arquitetura: lstm_direct, lstm_recursive, seq2seq_basic, seq2seq_attention
  (canonico) e seq2seq_attention_new (decodificador semidireto com reinicio por
  horizonte, sem input feeding, consulta condicionada ao horizonte e atencao por
  faixas de defasagem);
* funcao de perda (fator): Huber (padrao para todos) vs. L1 ponderada por regime
  (``weighted_l1``), aplicavel a TODOS os modelos neurais;
* aprendizado residual sobre a linha de base sazonal (fator): so em modelos que
  o suportam (lstm_direct e seq2seq_attention_new);
* perda auxiliar de evento (fator do Seq2Seq novo);
* contrato de atributos (ablacao PM10).
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
CONFIG_NAME = "thesis_protocol"
PROTOCOL_VERSION = "v1"  # incrementar ao mudar o protocolo (isola os estudos Optuna)
OUTPUT_DIR = Path(os.environ.get("THESIS_OUTPUT_DIR", "") or PROJECT_ROOT / "runtime" / "reports" / "thesis_protocol")

PM10_DECODER_EXACT = ["PM10_proxy_exante", "PM10_trend_exante"]
CONTRACT_DECODER_EXACT = {
    "clean_pm10_decoder_proxy": PM10_DECODER_EXACT,
    "pm10_history_no_decoder_proxy": [],
    "pm25_time_only": [],
}

# --- perda ponderada por regime (decisao de projeto, fixa e igual em todos os modelos)
WEIGHTED_L1_LOSS = {
    "type": "weighted_l1",
    "moderate_pollution_threshold": 15.0,
    "high_pollution_threshold": 35.0,
    "moderate_weight": 1.05,
    "high_weight": 1.10,
    "high_underestimate_factor": 1.50,
    "huber_delta": 1.0,  # inativo em weighted_l1; mantido para aceitar hiperparametros herdados da HPO Huber
}
HUBER_LOSS = {"type": "huber", "huber_delta": 1.0}
AUX_EVENT_OVERRIDES = [
    "model.aux_event.loss_weight=0.035",
    "model.aux_event.thresholds=[25.0,35.0]",
    "model.aux_event.pos_weights=[2.0,4.0]",
]

RESIDUAL_ON = [
    "model.residual_learning=true",
    "model.residual_baseline_mode=lag_ensemble",
    "model.residual_baseline_lags=[24,48]",
    "model.residual_baseline_use_observed_mask=false",
]
RESIDUAL_ON_LSTM = ["model.residual_learning=true", "model.residual_baseline_lags=[24,48]"]
RESIDUAL_OFF = ["model.residual_learning=false"]

SEQ2SEQ_CANONICAL_STACK = [
    "model.decoder_strategy=semi_direct",
    "model.horizon_embedding_dim=16",
    "model.use_input_attention_encoder=true",
    "model.input_attention_hidden_dim=96",
    "model.input_attention_use_softmax=false",
    "model.attention_group_mode=none",
    "model.attention_query_use_horizon=false",
    "model.attention_query_use_decoder_exog=false",
    "model.aux_event.loss_weight=0.0",
]
SEQ2SEQ_NEW_DESIGN = [
    "model.use_input_feeding=false",
    "model.attention_query_use_horizon=true",
    "model.attention_query_use_decoder_exog=true",
    "model.attention_group_mode=lag_buckets",
    "model.attention_group_window=2",
    "model.reset_decoder_state_each_step=true",
]

# --- espacos de busca da HPO (mesmo orcamento para todas as familias)
_COMMON_OPT = {
    "model.lr": "choice(0.0004,0.0008,0.0012,0.0018,0.0025,0.0035,0.005,0.007)",
    "model.weight_decay": "choice(0,0.000001,0.000005,0.00001,0.00005,0.0001)",
    "model.dropout": "choice(0.05,0.10,0.15,0.20,0.25,0.30)",
    "model.num_layers": "choice(1,2,3)",
}
_HUBER_DELTA = {"model.loss_config.huber_delta": "choice(0.5,1.0,1.5,2.0)"}
SEARCH_SPACES: dict[str, dict[str, str]] = {
    "lstm_direct": {
        **_COMMON_OPT,
        "model.hidden_dim": "choice(64,96,128,192,256,320)",
        "model.pooling": "choice(last,mean,attention)",
        **_HUBER_DELTA,
    },
    "lstm_recursive": {**_COMMON_OPT, "model.hidden_dim": "choice(64,96,128,192,256,320)", **_HUBER_DELTA},
    "seq2seq_basic": {**_COMMON_OPT, "model.hidden_dim": "choice(64,96,128,160,192,256)", **_HUBER_DELTA},
    "seq2seq_attention": {
        **_COMMON_OPT,
        "model.hidden_dim_encoder": "choice(64,96,128,160)",
        "model.hidden_dim_decoder": "choice(64,96,128,160,192)",
        "model.input_attention_hidden_dim": "choice(64,96,128)",
        "model.horizon_embedding_dim": "choice(8,16,24,32)",
        **_HUBER_DELTA,
    },
}
SEARCH_SPACES["seq2seq_attention_new"] = SEARCH_SPACES["seq2seq_attention"]

XGB_SEARCH_SPACE = {
    "n_estimators": [160, 240, 320, 480],
    "learning_rate": (0.015, 0.12, "log"),
    "max_bin": [64, 128, 256],
    "max_depth": (2, 7, "int"),
    "min_child_weight": (0.5, 8.0, "log"),
    "subsample": (0.60, 1.0, "float"),
    "colsample_bytree": (0.60, 1.0, "float"),
    "reg_lambda": (0.25, 8.0, "log"),
    "reg_alpha": (1e-8, 1e-2, "log"),
    "gamma": (1e-8, 0.5, "log"),
    "early_stopping_rounds": [10, 15, 25],
}
WINDOW_LOOKBACKS = (24, 72, 96)  # 48 h e o caso principal; a horizonte fixo de 24 h
XGB_OBJECTIVE = "reg:absoluteerror"  # consistente com o MAE (Gneiting, 2011)


@dataclass(frozen=True)
class Case:
    name: str
    family: str                     # "dl" | "xgboost"
    model: str                      # nome do modelo em configs/model (xgboost usa "seq2seq_attention" so para compor)
    arch: str                       # chave de SEARCH_SPACES
    group: str                      # primary | loss | extras | pm10_ablation
    loss: str = "huber"             # huber | weighted_l1 | absolute (xgboost)
    contract: str = "clean_pm10_decoder_proxy"
    residual: bool = False
    aux_event: bool = False
    hpo_from: str | None = None     # reutiliza os hiperparametros do caso indicado
    overrides: tuple[str, ...] = ()
    description: str = ""

    @property
    def own_hpo(self) -> bool:
        return self.hpo_from is None


def _dedupe(overrides: Iterable[str]) -> list[str]:
    """Mantem a ultima ocorrencia de cada chave (permite ablacoes que revertem um padrao)."""
    latest: dict[str, str] = {}
    for item in overrides:
        latest[item.split("=", 1)[0]] = item
    return list(latest.values())


def _dl(name, arch, group, *, model=None, loss="huber", residual=False, aux=False, hpo_from=None,
        contract="clean_pm10_decoder_proxy", extra: Iterable[str] = (), description="") -> Case:
    overrides: list[str] = []
    model = model or arch.replace("_new", "")
    if arch.startswith("seq2seq_attention"):
        overrides += SEQ2SEQ_CANONICAL_STACK
        if arch.endswith("_new"):
            overrides += SEQ2SEQ_NEW_DESIGN
    elif arch == "seq2seq_basic":
        overrides += ["model.decoder_output_activation=identity"]
    elif arch in {"lstm_direct", "lstm_recursive"}:
        overrides += ["model.use_known_future_inputs=true"]
    if residual:
        overrides += RESIDUAL_ON_LSTM if arch.startswith("lstm") else RESIDUAL_ON
    elif arch != "lstm_recursive":
        overrides += RESIDUAL_OFF
    if aux:
        overrides += AUX_EVENT_OVERRIDES
    overrides += list(extra)
    return Case(name=name, family="dl", model=model, arch=arch, group=group, loss=loss,
                contract=contract, residual=residual, aux_event=aux, hpo_from=hpo_from,
                overrides=tuple(_dedupe(overrides)), description=description)


def build_cases() -> dict[str, Case]:
    cases: list[Case] = []
    archs = ["lstm_direct", "lstm_recursive", "seq2seq_basic", "seq2seq_attention", "seq2seq_attention_new"]
    labels = {
        "lstm_direct": "LSTM direta",
        "lstm_recursive": "LSTM recursiva",
        "seq2seq_basic": "Seq2Seq basico",
        "seq2seq_attention": "Seq2Seq com atencao (canonico)",
        "seq2seq_attention_new": "Seq2Seq com atencao (novo)",
    }
    # 1) Comparacao principal: protocolo identico, perda Huber em todos os neurais
    for arch in archs:
        cases.append(_dl(f"{arch}__huber", arch, "primary", description=f"{labels[arch]}, perda Huber"))
    cases.append(Case(
        name="xgboost__absolute", family="xgboost", model="seq2seq_attention", arch="xgboost",
        group="primary", loss="absolute",
        description="XGBoost multi-saida, objetivo de erro absoluto",
    ))
    # 2) Fator perda: L1 ponderada para TODOS os modelos neurais (mesmos hiperparametros do caso Huber)
    for arch in archs:
        cases.append(_dl(f"{arch}__wl1", arch, "loss", loss="weighted_l1", hpo_from=f"{arch}__huber",
                         description=f"{labels[arch]}, L1 ponderada por regime"))
    # 3) Fatores adicionais isolados
    cases.append(_dl("seq2seq_attention_new__wl1_aux", "seq2seq_attention_new", "extras", loss="weighted_l1",
                     aux=True, hpo_from="seq2seq_attention_new__huber",
                     description="Seq2Seq novo, L1 ponderada + perda auxiliar de evento"))
    cases.append(_dl("lstm_direct__huber_res", "lstm_direct", "extras", residual=True,
                     hpo_from="lstm_direct__huber", description="LSTM direta + aprendizado residual sazonal"))
    cases.append(_dl("seq2seq_attention_new__huber_res", "seq2seq_attention_new", "extras", residual=True,
                     hpo_from="seq2seq_attention_new__huber", description="Seq2Seq novo + aprendizado residual"))
    cases.append(_dl("seq2seq_attention_new__wl1_aux_res", "seq2seq_attention_new", "extras",
                     loss="weighted_l1", aux=True, residual=True,
                     hpo_from="seq2seq_attention_new__huber",
                     description="Receita completa da campanha anterior (L1 ponderada + evento + residual)"))
    # 4) Ablacao de cada elemento do desenho do Seq2Seq novo (uma peca por vez, hiperparametros do caso novo)
    design_ablations = {
        "no_reset": (["model.reset_decoder_state_each_step=false"], "sem reinicio do decodificador por horizonte"),
        "input_feeding": (["model.use_input_feeding=true"], "com input feeding"),
        "no_lag_buckets": (["model.attention_group_mode=none"], "sem atencao por faixas de defasagem"),
        "no_horizon_query": (["model.attention_query_use_horizon=false", "model.attention_query_use_decoder_exog=false"],
                             "consulta da atencao sem horizonte e sem exogenas do decodificador"),
    }
    for key, (extra, text) in design_ablations.items():
        cases.append(_dl(f"seq2seq_attention_new__huber__{key}", "seq2seq_attention_new", "design_ablation",
                         hpo_from="seq2seq_attention_new__huber", extra=extra,
                         description=f"Seq2Seq novo, Huber, {text}"))
    # 5) Ablacao de PM10 com HPO proprio por contrato
    for contract in ("pm10_history_no_decoder_proxy", "pm25_time_only"):
        cases.append(_dl(f"lstm_direct__huber__{contract}", "lstm_direct", "pm10_ablation", contract=contract,
                         description=f"LSTM direta, contrato {contract}"))
        cases.append(Case(
            name=f"xgboost__absolute__{contract}", family="xgboost", model="seq2seq_attention", arch="xgboost",
            group="pm10_ablation", loss="absolute", contract=contract,
            description=f"XGBoost, contrato {contract}",
        ))
    # 6) Verificacao do vies de reaproveitar os hiperparametros do caso Huber: HPO PROPRIA para a L1 ponderada
    #    nas duas arquiteturas que decidem a conclusao (compara-se com a versao que reaproveita).
    for arch in ("lstm_direct", "seq2seq_attention_new"):
        cases.append(_dl(f"{arch}__wl1__ownhpo", arch, "hpo_check", loss="weighted_l1",
                         description=f"{labels[arch]}, L1 ponderada com HPO propria (verifica o vies do reaproveitamento)"))
    # 7) Sensibilidade da janela de entrada (selecao pela VALIDACAO; hiperparametros do caso de 48 h)
    for lookback in WINDOW_LOOKBACKS:
        cases.append(_dl(f"lstm_direct__huber__in{lookback}", "lstm_direct", "window",
                         hpo_from="lstm_direct__huber", extra=[f"experiment.in_seq_len={lookback}"],
                         description=f"LSTM direta, janela de entrada de {lookback} h"))
        cases.append(Case(
            name=f"xgboost__absolute__in{lookback}", family="xgboost", model="seq2seq_attention", arch="xgboost",
            group="window", loss="absolute", hpo_from="xgboost__absolute",
            overrides=(f"experiment.in_seq_len={lookback}",),
            description=f"XGBoost, janela de entrada de {lookback} h",
        ))
    names = [c.name for c in cases]
    if len(names) != len(set(names)):
        raise AssertionError("Nomes de caso duplicados.")
    return {c.name: c for c in cases}


CASES = build_cases()
GROUPS = ("window", "primary", "loss", "extras", "design_ablation", "pm10_ablation", "hpo_check")


def select_cases(groups: Iterable[str] | None = None, names: Iterable[str] | None = None) -> list[Case]:
    if names:
        missing = [n for n in names if n not in CASES]
        if missing:
            raise KeyError(f"Casos desconhecidos: {missing}. Disponiveis: {sorted(CASES)}")
        return [CASES[n] for n in names]
    wanted = set(groups or GROUPS)
    unknown = wanted - set(GROUPS)
    if unknown:
        raise KeyError(f"Grupos desconhecidos: {sorted(unknown)}. Disponiveis: {GROUPS}")
    return [c for c in CASES.values() if c.group in wanted]


def loss_config_for(case: Case) -> dict[str, Any]:
    if case.loss == "weighted_l1":
        return dict(WEIGHTED_L1_LOSS)
    if case.loss == "huber":
        return dict(HUBER_LOSS)
    return {}


def compose_cfg(case: Case, *, seed: int = 42, phase: str = "final",
                experiment_name: str | None = None, extra_overrides: Iterable[str] = ()) -> DictConfig:
    """Compoe a configuracao completa de um caso (fase ``hpo`` ou ``final``)."""
    if phase not in {"hpo", "final"}:
        raise ValueError("phase deve ser 'hpo' ou 'final'.")
    decoder_exact = CONTRACT_DECODER_EXACT[case.contract]
    overrides = [f"model={case.model}", f"seed={int(seed)}"]
    if case.family == "dl":
        overrides += ["baseline.enabled=false", "model.compile_model=false", *case.overrides]
    else:
        overrides += ["baseline.enabled=true", *case.overrides]
    overrides += list(extra_overrides)
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.feature_set.thesis_contract = case.contract
    if os.environ.get("THESIS_DATA_ROOT"):
        cfg.data_source.data_root = os.environ["THESIS_DATA_ROOT"]
    if experiment_name:
        cfg.mlflow.experiment_name = experiment_name
    cfg.run_name_tag = f"{case.name}_seed_{seed}" if phase == "final" else f"{case.name}_hpo"

    if case.family == "dl":
        merged = OmegaConf.merge(OmegaConf.create({"loss_config": cfg.model.get("loss_config") or {}}),
                                 OmegaConf.create({"loss_config": loss_config_for(case)}))
        cfg.model.loss_config = merged.loss_config
        exact = list(decoder_exact)
        if cfg.model.name in {"seq2seq_attention", "seq2seq_basic"}:
            cfg.model.decoder_exog_allowlist_exact = exact
            cfg.model.decoder_exog_allowlist_prefixes = ["sin_", "cos_"]
        else:
            cfg.model.known_future_allowlist_exact = exact
            cfg.model.known_future_allowlist_prefixes = ["sin_", "cos_"]
            cfg.model.known_future_mode = "strict_causal"
            cfg.model.use_known_future_inputs = True
            if cfg.model.name == "lstm_direct" and cfg.model.get("pooling") is None:
                cfg.model.pooling = "last"
    else:
        cfg.baseline.known_future_allowlist_exact = list(decoder_exact)
        cfg.baseline.known_future_allowlist_prefixes = ["sin_", "cos_"]
        cfg.baseline.known_future_mode = "strict_causal"
        cfg.baseline.enabled = True

    if phase == "hpo":
        cfg.dataset.train_window_stride = int(cfg.dataset.hpo_train_window_stride)
        # A versao do protocolo e (fora do oficial) o diretorio de saida entram no nome do estudo Optuna,
        # para que execucoes de teste nunca reaproveitem tentativas de outra execucao.
        suffix = f"thesis_{PROTOCOL_VERSION}_{case.name}"
        if os.environ.get("THESIS_OUTPUT_DIR"):
            suffix += "_" + hashlib.md5(str(OUTPUT_DIR).encode("utf-8")).hexdigest()[:6]
        cfg.optimization.study_name_suffix = suffix
        cfg.hydra = {"sweeper": {"params": dict(SEARCH_SPACES.get(case.arch, {}))}}
    else:
        cfg.optimization.n_trials = 0
        cfg.optimization.max_epochs = 0
    OmegaConf.set_struct(cfg, True)
    return cfg


# ---------------------------------------------------------------------------
# Tabela "igual x diferente" (Capitulo 4)
# ---------------------------------------------------------------------------
IDENTICAL_FOR_ALL = [
    ("Dados e variáveis", "Mesma série da estação Sapo e mesmas variáveis (PM2,5, PM10, indicadores de ausência, calendário e PM10 defasado em 24 h); entrada de 48 h e saída de 24 h"),
    ("Divisão cronológica", "Treino até 21/10/2019 14:30; validação até 27/05/2020 06:30; teste preliminar até 31/12/2020; teste final de 2021 a 2023"),
    ("Imputação", "Interpolação linear dentro do treino; depois do corte, propaga-se o último valor; refeita em cada partição da busca"),
    ("Normalização", "Média e desvio-padrão calculados no treino"),
    ("Alvo na perda e nas métricas", "Somente medições observadas de PM2,5"),
    ("Busca de hiperparâmetros", "24 tentativas avaliadas em 3 partições com janela expansiva; até 18 épocas por tentativa nas redes"),
    ("Passo entre janelas", "4 h na busca; 2 h no treino final; 1 h na avaliação"),
    ("Treino final", "AdamW; 3 épocas de aquecimento e decaimento cosseno; até 40 épocas; parada antecipada com paciência de 8; escolha do ponto de controle pelo MAE de validação"),
    ("Sementes", "42, 7, 21 e 123 na comparação principal; as três primeiras nos demais grupos"),
]


def differences_table() -> list[dict[str, Any]]:
    rows = []
    for case in CASES.values():
        rows.append({
            "case": case.name,
            "group": case.group,
            "family": case.family,
            "architecture": case.arch,
            "loss": case.loss,
            "residual_baseline": case.residual,
            "aux_event_loss": case.aux_event,
            "contract": case.contract,
            "own_hpo": case.own_hpo,
            "hyperparameters_from": case.hpo_from or case.name,
            "note": case.description,
        })
    return rows
