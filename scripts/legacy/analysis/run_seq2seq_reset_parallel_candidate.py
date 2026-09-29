from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.legacy.analysis.run_sapo_final_pre_delivery_suite as final_suite  # noqa: E402


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runtime" / "reports" / "seq2seq_reset_parallel_ablation_20260510"
EXPERIMENT_NAME = "Seq2Seq_Reset_Parallel_Ablation_2026_05_10"
DATASET_PATH = (
    PROJECT_ROOT
    / "runtime"
    / "reports"
    / "seq2seq_reset_decoder_ablation_20260510"
    / "datasets"
    / "clean_pm10_decoder_proxy.parquet"
)
BASE_DATASET_VARIANT = "clean_pm10_decoder_proxy"

BASE_SEQ2SEQ_STACK = [
    *final_suite.SEQ2SEQ_STACK,
    "model.decoder_exog_allowlist_prefixes=[sin_,cos_]",
    "model.decoder_exog_allowlist_exact=[PM10_proxy_exante,PM10_trend_exante]",
    "model.aux_event.loss_weight=0.0",
    "model.reset_decoder_state_each_step=true",
]

PM10_BASE_DECODER_EXACT = ["PM10_proxy_exante", "PM10_trend_exante"]
PM25_DECODER_EXACT = ["PM2.5_proxy_exante", "PM2.5_trend_exante"]
PM25_RICH_DECODER_EXACT = [
    "PM2.5_proxy_exante",
    "PM2.5_slope1_exante",
    "PM2.5_trend_exante",
    "PM2.5_mean3_exante",
]
PM10_RICH_DECODER_EXACT = [
    "PM10_proxy_exante",
    "PM10_slope1_exante",
    "PM10_trend_exante",
    "PM10_mean3_exante",
]

HUBER_HPO_PARAMS: dict[str, Any] = {
    "lr": 0.005,
    "weight_decay": 5e-6,
    "dropout": 0.2,
    "hidden_dim_encoder": 96,
    "hidden_dim_decoder": 96,
    "num_layers": 1,
    "input_attention_hidden_dim": 128,
    "horizon_embedding_dim": 8,
    "loss_huber_delta": 1.0,
}

WEIGHTED_L1_CV_PARAMS: dict[str, Any] = {
    "lr": 0.007,
    "weight_decay": 1e-6,
    "dropout": 0.3,
    "hidden_dim_encoder": 96,
    "hidden_dim_decoder": 96,
    "num_layers": 1,
    "input_attention_hidden_dim": 96,
    "horizon_embedding_dim": 24,
    "loss_moderate_weight": 1.20,
    "loss_high_weight": 1.10,
    "loss_high_underestimate_factor": 1.50,
}

HUBER_NO_FEED_LOW_DROPOUT_PARAMS: dict[str, Any] = {
    **HUBER_HPO_PARAMS,
    "lr": 0.003,
    "dropout": 0.15,
}

WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS: dict[str, Any] = {
    **WEIGHTED_L1_CV_PARAMS,
    "lr": 0.005,
    "dropout": 0.25,
}

WEIGHTED_L1_STRIDE2_H128_PARAMS: dict[str, Any] = {
    **WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
    "hidden_dim_encoder": 128,
    "hidden_dim_decoder": 128,
    "input_attention_hidden_dim": 128,
}

REGIME_MILD_PARAMS: dict[str, Any] = {
    **WEIGHTED_L1_CV_PARAMS,
    "loss_moderate_weight": 1.20,
    "loss_high_weight": 1.35,
    "loss_high_underestimate_factor": 1.70,
    "loss_huber_delta": 1.0,
}

VARIANTS: dict[str, dict[str, Any]] = {
    "reset_huber_bidir": {
        "description": "Reset por horizonte + Huber HPO com encoder bidirecional sobre a janela historica.",
        "params": HUBER_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.bidirectional_encoder=true",
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    "reset_huber_semi_direct": {
        "description": "Reset por horizonte + Huber HPO removendo carryover autoregressivo do alvo previsto.",
        "params": HUBER_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.decoder_strategy=semi_direct",
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    "reset_huber_no_input_feeding": {
        "description": "Reset por horizonte + Huber HPO sem input-feeding do vetor atencional.",
        "params": HUBER_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    "reset_huber_no_feed_query_exog": {
        "description": "Reset + Huber HPO sem input-feeding, mas com consulta de atencao condicionada por horizonte/exogenas.",
        "params": HUBER_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    "reset_huber_no_feed_multihead4": {
        "description": "Reset + Huber HPO sem input-feeding e com atencao aditiva multi-head.",
        "params": HUBER_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_num_heads=4",
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    "reset_huber_no_feed_lr003_dropout15": {
        "description": "Reset + Huber sem input-feeding com lr/dropout mais conservadores.",
        "params": HUBER_NO_FEED_LOW_DROPOUT_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    "reset_huber_seasonal_attention_bias": {
        "description": "Reset + Huber HPO com prior suave de atencao no lag24 alinhado ao horizonte.",
        "params": HUBER_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_bias_mode=seasonal_lag",
            "model.attention_seasonal_strength=1.5",
            "model.attention_seasonal_width=2.0",
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    "reset_huber_recency_seasonal_bias": {
        "description": "Reset + Huber HPO com prior conjunto de recencia e lag24 na atencao.",
        "params": HUBER_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_bias_mode=recency_seasonal_lag",
            "model.attention_recency_strength=0.4",
            "model.attention_seasonal_strength=1.0",
            "model.attention_seasonal_width=2.0",
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    "reset_huber_residual_lag24": {
        "description": "Reset + Huber HPO aprendendo residuo sobre PM2.5(t+h-24).",
        "params": HUBER_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.residual_learning=true",
            "model.residual_baseline_mode=seasonal_lag",
            "model.residual_baseline_lag=24",
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    "reset_huber_residual_lag24_semidirect": {
        "description": "Reset + Huber HPO com residuo lag24 e decoder semi-direct.",
        "params": HUBER_HPO_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.decoder_strategy=semi_direct",
            "model.residual_learning=true",
            "model.residual_baseline_mode=seasonal_lag",
            "model.residual_baseline_lag=24",
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    "reset_weighted_l1_cv_residual_lag24": {
        "description": "Reset + weighted L1 CV com residuo causal sobre PM2.5(t+h-24).",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.residual_learning=true",
            "model.residual_baseline_mode=seasonal_lag",
            "model.residual_baseline_lag=24",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_cv_no_input_feeding": {
        "description": "Reset + weighted L1 CV sem input-feeding, preservando consulta horizonte/exogenas.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_pm25_proxy": {
        "description": "Melhor reset weighted sem input-feeding, com PM2.5(t+h-24) e trend como exogenas causais do decoder.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "dataset_variant": "clean_pm10_pm25_decoder_proxy",
        "decoder_exact": [*PM10_BASE_DECODER_EXACT, *PM25_DECODER_EXACT],
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_pm25_proxy_no_exog_query": {
        "description": "PM2.5 exante no decoder, mas a consulta de atencao usa so estado/horizonte para nao misturar exogenas redundantes.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "dataset_variant": "clean_pm10_pm25_decoder_proxy",
        "decoder_exact": [*PM10_BASE_DECODER_EXACT, *PM25_DECODER_EXACT],
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=false",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_pm25_rich": {
        "description": "Melhor reset weighted sem input-feeding, com proxies, slopes e medias exante de PM2.5/PM10.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "dataset_variant": "clean_pm10_pm25_rich_decoder_proxy",
        "decoder_exact": [*PM10_RICH_DECODER_EXACT, *PM25_RICH_DECODER_EXACT],
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_huber_no_feed_pm25_proxy": {
        "description": "Reset Huber sem input-feeding, com PM2.5(t+h-24) e trend como exogenas causais.",
        "params": HUBER_HPO_PARAMS,
        "dataset_variant": "clean_pm10_pm25_decoder_proxy",
        "decoder_exact": [*PM10_BASE_DECODER_EXACT, *PM25_DECODER_EXACT],
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.loss_config.type=huber",
            "model.loss_config.huber_delta=1.0",
        ],
    },
    "reset_weighted_l1_no_feed_ignore_imputed_norm": {
        "description": "Melhor reset weighted sem input-feeding, recalculando normalizacao sem valores imputados.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "normalization.ignore_imputed_values=true",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_no_exog_query": {
        "description": "Melhor reset weighted sem input-feeding, mas a consulta de atencao usa somente estado e horizonte.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=false",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_sigmoid_attention": {
        "description": "Melhor reset weighted sem input-feeding usando atencao sigmoid normalizada em vez de softmax.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_score_activation=sigmoid",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_gelu_projection": {
        "description": "Melhor reset weighted sem input-feeding com projecao atencional GELU no lugar de tanh.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_projection_activation=gelu",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_exog_gate": {
        "description": "Melhor reset weighted sem input-feeding com gate contextual sobre as exogenas conhecidas do decoder.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.use_decoder_exog_gate=true",
            "model.decoder_exog_gate_hidden_dim=32",
            "model.decoder_exog_gate_use_softmax=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_lag_buckets_attention": {
        "description": "Melhor reset weighted sem input-feeding com atencao eficiente sobre buckets de lags.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_lag_buckets_stride2": {
        "description": "Atencao por buckets de lags combinada com mais janelas de treino via stride 2.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_futureboost02": {
        "description": "Lag buckets + stride 2 com peso suave para janelas cujo maximo futuro se aproxima de pico.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.future_severity_boost=0.2",
            "model.loss_config.future_severity_start=28.0",
            "model.loss_config.future_severity_end=42.0",
            "model.loss_config.future_severity_power=1.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux03": {
        "description": "Lag buckets + stride 2 com cabeca auxiliar leve para detectar janelas com eventos >=25/>=35.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.03",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[1.5,3.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux02": {
        "description": "Lag buckets + stride 2 com cabeca auxiliar de evento intermediaria entre 0.01 e 0.03.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.02",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[1.5,3.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux03_lr005_d025": {
        "description": "Lag buckets + stride 2 + cabeca auxiliar 0.03 com lr/dropout mais conservadores.",
        "params": WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.03",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[1.5,3.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux03_lr005_d025_posw24": {
        "description": "Treino conservador + cabeca auxiliar 0.03 com pesos positivos um pouco maiores para eventos raros.",
        "params": WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.03",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux04_lr005_d025_posw24": {
        "description": "Treino conservador + cabeca auxiliar um pouco mais forte mantendo pesos positivos 2/4.",
        "params": WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.04",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux03_lr005_d025_posw24_futureboost005": {
        "description": "Treino conservador + cabeca auxiliar posw24 com boost minimo de severidade futura.",
        "params": WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.03",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.future_severity_boost=0.05",
            "model.loss_config.future_severity_start=28.0",
            "model.loss_config.future_severity_end=42.0",
            "model.loss_config.future_severity_power=1.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux03_lr005_d025_futureboost01": {
        "description": "Treino conservador + cabeca auxiliar 0.03 com peso muito suave para severidade futura.",
        "params": WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.03",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[1.5,3.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.future_severity_boost=0.1",
            "model.loss_config.future_severity_start=28.0",
            "model.loss_config.future_severity_end=42.0",
            "model.loss_config.future_severity_power=1.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux01": {
        "description": "Lag buckets + stride 2 com cabeca auxiliar de evento mais fraca.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.01",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[1.5,3.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux05": {
        "description": "Lag buckets + stride 2 com cabeca auxiliar de evento um pouco mais forte.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.05",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[1.5,3.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux03_futureboost02": {
        "description": "Combina cabeca auxiliar de evento com peso suave por severidade da janela futura.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.03",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[1.5,3.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.future_severity_boost=0.2",
            "model.loss_config.future_severity_start=28.0",
            "model.loss_config.future_severity_end=42.0",
            "model.loss_config.future_severity_power=1.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_guided005": {
        "description": "Lag buckets + stride 2 com regularizacao suave de atencao para recencia e lags 24/48.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.attention_guidance_weight=0.005",
            "model.attention_guidance_mode=recency_lag_mixture",
            "model.attention_guidance_loss=mse",
            "model.attention_guidance_recency_weight=1.0",
            "model.attention_guidance_lag24_weight=0.5",
            "model.attention_guidance_lag48_weight=0.25",
            "model.attention_guidance_recency_tau=6.0",
            "model.attention_guidance_lag_width=2.0",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_regime_mild_lag_buckets_stride2": {
        "description": "Lag buckets + stride 2 treinado com Huber assimetrica suave por regime de PM2.5.",
        "params": REGIME_MILD_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.loss_config.type=regime_asymmetric_huber",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
            "model.loss_config.future_severity_boost=0.15",
            "model.loss_config.future_severity_start=28.0",
            "model.loss_config.future_severity_end=42.0",
        ],
    },
    "reset_weighted_l1_no_feed_lag_buckets_stride2_lr005_d025": {
        "description": "Lag buckets + stride 2 com lr/dropout mais conservadores para compensar mais passos por epoca.",
        "params": WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_lag_buckets_stride2_h128": {
        "description": "Lag buckets + stride 2 com encoder/decoder 128 e lr/dropout conservadores.",
        "params": WEIGHTED_L1_STRIDE2_H128_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_local_lag24_attention": {
        "description": "Melhor reset weighted sem input-feeding restringindo a atencao a uma janela causal ao redor do lag24 alinhado.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_local_center=lag24",
            "model.attention_local_window=4",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_selection_monitor": {
        "description": "Melhor reset weighted sem input-feeding selecionando checkpoint por score composto de validacao.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "training.monitor_metric_final=val/selection_score",
            "training.monitor_mode_final=min",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_stride2_selection_monitor": {
        "description": "Stride 2 com selecao de checkpoint pelo score composto de validacao.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "dataset.train_window_stride=2",
            "training.monitor_metric_final=val/selection_score",
            "training.monitor_mode_final=min",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_batch1024": {
        "description": "Melhor reset weighted sem input-feeding com batch menor para aumentar passos de otimizacao por epoca.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "training.batch_size_train=1024",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_stride2": {
        "description": "Melhor reset weighted sem input-feeding usando mais janelas de treino com stride 2.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "dataset.train_window_stride=2",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_encoder_deltas": {
        "description": "Melhor reset weighted sem input-feeding com deltas causais de PM2.5/PM10 apenas no encoder.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "dataset_variant": "clean_pm10_encoder_diff_decoder_proxy",
        "decoder_exact": [*PM10_BASE_DECODER_EXACT],
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_semidirect": {
        "description": "Melhor reset weighted sem input-feeding e sem carregar a predicao anterior como entrada do proximo horizonte.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.decoder_strategy=semi_direct",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_no_feed_general_attention": {
        "description": "Melhor reset weighted sem input-feeding usando Luong/general attention em vez de Bahdanau/aditiva.",
        "params": WEIGHTED_L1_CV_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_score_type=general",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux035_lr005_d025_posw24": {
        "description": "Interpolacao entre aux03 e aux04: tenta manter o ganho de MAE do aux03 sem perder tanto nos picos.",
        "params": WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.035",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux04_lr005_d025_posw24_mw110": {
        "description": "Aux04 vencedor com menor peso no regime moderado para reduzir o MAE global sem desligar a pressao em picos.",
        "params": {
            **WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
            "loss_moderate_weight": 1.10,
        },
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.04",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux04_lr005_d025_posw24_hu17": {
        "description": "Aux04 vencedor com penalizacao maior para subestimacao acima de 35 ug/m3.",
        "params": {
            **WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
            "loss_high_underestimate_factor": 1.70,
        },
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.04",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux04_lr0035_d025_posw24": {
        "description": "Aux04 vencedor com LR menor para tentar melhorar calibracao sem alterar a topologia.",
        "params": {
            **WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
            "lr": 0.0035,
        },
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.04",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux035_lr005_d025_posw24_mw110": {
        "description": "Aux035 com menor peso moderado para tentar preservar picos e recuperar MAE em baixa/media concentracao.",
        "params": {
            **WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
            "loss_moderate_weight": 1.10,
        },
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.035",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux035_lr005_d025_posw24_hu17": {
        "description": "Aux035 com pressao adicional contra subestimacao acima de 35 ug/m3.",
        "params": {
            **WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
            "loss_high_underestimate_factor": 1.70,
        },
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.035",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux035_lr005_d025_posw24_mw115": {
        "description": "Aux035 com peso moderado 1.15, entre o novo melhor de pico e o melhor MAE mw110.",
        "params": {
            **WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
            "loss_moderate_weight": 1.15,
        },
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.035",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux035_lr005_d025_posw24_mw105": {
        "description": "Aux035 com peso moderado 1.05 para testar limite de reducao do MAE mantendo pico melhor que o campeao.",
        "params": {
            **WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
            "loss_moderate_weight": 1.05,
        },
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.035",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux035_lr005_d025_posw24_mw100": {
        "description": "Aux035 com peso moderado neutro 1.00, continuando a reducao que melhorou MAE e picos.",
        "params": {
            **WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
            "loss_moderate_weight": 1.00,
        },
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.035",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
    "reset_weighted_l1_lag_buckets_stride2_event_aux035_lr005_d025_posw24_mw095": {
        "description": "Aux035 com peso moderado 0.95 para verificar se a reducao ainda preserva picos.",
        "params": {
            **WEIGHTED_L1_STRIDE2_CONSERVATIVE_PARAMS,
            "loss_moderate_weight": 0.95,
        },
        "overrides": [
            *BASE_SEQ2SEQ_STACK,
            "model.use_input_feeding=false",
            "model.attention_query_use_horizon=true",
            "model.attention_query_use_decoder_exog=true",
            "model.attention_group_mode=lag_buckets",
            "model.attention_group_window=2",
            "dataset.train_window_stride=2",
            "model.aux_event.loss_weight=0.035",
            "model.aux_event.thresholds=[25.0,35.0]",
            "model.aux_event.pos_weights=[2.0,4.0]",
            "model.loss_config.type=weighted_l1",
            "model.loss_config.moderate_pollution_threshold=15.0",
            "model.loss_config.high_pollution_threshold=35.0",
        ],
    },
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")


def _tracking_uri(output_dir: Path, name: str, seed: int, explicit: str | None) -> str:
    if explicit:
        return explicit
    db_dir = output_dir / "mlflow_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_dir / f'{name}_seed_{seed}.db'}"


def _add_exante_features(df: pd.DataFrame, source_col: str, prefix: str) -> None:
    group = df.groupby("Estacao", group_keys=False)[source_col]
    shifted = group.shift(24)
    df[f"{prefix}_proxy_exante"] = shifted
    df[f"{prefix}_slope1_exante"] = shifted - group.shift(25)
    df[f"{prefix}_trend_exante"] = shifted - group.shift(27)
    df[f"{prefix}_mean3_exante"] = shifted.groupby(df["Estacao"], group_keys=False).rolling(3).mean().reset_index(level=0, drop=True)


def _dataset_for_variant(output_dir: Path, variant: str) -> tuple[str, dict[str, Any]]:
    if variant == BASE_DATASET_VARIANT:
        return str(DATASET_PATH), final_suite._dataset_summary(str(DATASET_PATH), variant)
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Expected prepared dataset at {DATASET_PATH}. "
            "Run scripts/legacy/analysis/run_seq2seq_reset_decoder_ablation.py once first."
        )

    out_path = output_dir / "datasets" / f"{variant}.parquet"
    if not out_path.exists():
        df = pd.read_parquet(DATASET_PATH).sort_values(["Estacao", "Data e Hora"]).reset_index(drop=True)
        _add_exante_features(df, "PM2.5", "PM2.5")
        if "PM10" in df.columns:
            _add_exante_features(df, "PM10", "PM10")
        for source_col in ["PM2.5", "PM10"]:
            if source_col not in df.columns:
                continue
            group = df.groupby("Estacao", group_keys=False)[source_col]
            safe_prefix = source_col
            df[f"{safe_prefix}_delta1"] = group.diff(1)
            df[f"{safe_prefix}_delta3"] = group.diff(3)
            df[f"{safe_prefix}_delta24"] = group.diff(24)
            df[f"{safe_prefix}_rolling3_mean"] = (
                group.rolling(3).mean().reset_index(level=0, drop=True)
            )
        keep_cols = [
            "Data e Hora",
            "Estacao",
            "PM2.5",
            "PM2.5__miss",
            *[c for c in df.columns if c in {"hour", "day_of_week", "month"} or c.startswith("sin_") or c.startswith("cos_")],
            "PM10",
            "PM10__miss",
        ]
        if variant == "clean_pm10_pm25_decoder_proxy":
            keep_cols.extend([*PM10_BASE_DECODER_EXACT, *PM25_DECODER_EXACT])
        elif variant == "clean_pm10_pm25_rich_decoder_proxy":
            keep_cols.extend([*PM10_RICH_DECODER_EXACT, *PM25_RICH_DECODER_EXACT])
        elif variant == "clean_pm10_encoder_diff_decoder_proxy":
            keep_cols.extend(
                [
                    *PM10_BASE_DECODER_EXACT,
                    "PM2.5_delta1",
                    "PM2.5_delta3",
                    "PM2.5_delta24",
                    "PM2.5_rolling3_mean",
                    "PM10_delta1",
                    "PM10_delta3",
                    "PM10_delta24",
                    "PM10_rolling3_mean",
                ]
            )
        else:
            raise ValueError(f"Unknown dataset_variant={variant!r}")
        keep_cols = [col for col in dict.fromkeys(keep_cols) if col in df.columns]
        out = df[keep_cols].dropna().reset_index(drop=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_path, index=False)
    return str(out_path), final_suite._dataset_summary(str(out_path), variant)


def _run_candidate(args: argparse.Namespace) -> dict[str, Any]:
    if args.name not in VARIANTS:
        raise SystemExit(f"Unknown variant {args.name!r}. Options: {', '.join(sorted(VARIANTS))}")

    os.environ.setdefault("TCC_SKIP_PLOT_PNG_EXPORT", "1")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    final_suite.OUTPUT_DIR = output_dir
    final_suite.EXPERIMENT_NAME = EXPERIMENT_NAME
    final_suite.FINAL_MAX_EPOCHS = int(args.max_epochs)

    spec = VARIANTS[args.name]
    dataset_variant = str(spec.get("dataset_variant", BASE_DATASET_VARIANT))
    dataset_path, dataset_summary = _dataset_for_variant(output_dir, dataset_variant)
    _write_json(output_dir / "dataset_summary.json", dataset_summary)
    _write_json(output_dir / "datasets" / f"{dataset_variant}_summary.json", dataset_summary)

    run_name = f"{args.name}_seed_{args.seed}"
    summary_path = output_dir / args.name / f"seed_{args.seed}_summary.json"
    if summary_path.exists() and not args.force:
        return json.loads(summary_path.read_text(encoding="utf-8"))

    uri = _tracking_uri(output_dir, args.name, int(args.seed), args.tracking_uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=uri)

    row = final_suite._run_dl_fixed(
        client=client,
        name=args.name,
        model_name="seq2seq_attention",
        best_params=dict(spec["params"]),
        dataset_path=dataset_path,
        dataset_summary=dataset_summary,
        seed=int(args.seed),
        final_max_epochs=int(args.max_epochs),
        decoder_exact=list(spec.get("decoder_exact", PM10_BASE_DECODER_EXACT)),
        extra_overrides=list(spec["overrides"]),
    )
    row["description"] = spec["description"]
    row["tracking_uri"] = uri
    row["experiment_name"] = EXPERIMENT_NAME
    row["parallel_candidate"] = True
    _write_json(summary_path, row)
    _write_json(output_dir / f"{run_name}.json", row)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=int(os.environ.get("RESET_PARALLEL_MAX_EPOCHS", "48") or 48))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        print(json.dumps({name: spec["description"] for name, spec in VARIANTS.items()}, indent=2))
        return
    if not args.name:
        raise SystemExit("--name is required unless --list is used")

    row = _run_candidate(args)
    print(
        json.dumps(
            {
                "name": row.get("name"),
                "run_id": row.get("run_id"),
                "mae": row.get("test/overall_mae"),
                "rmse": row.get("test/overall_rmse"),
                "r2": row.get("test/overall_r2"),
                "peak35_mae": row.get("peak35_mae_recomputed"),
                "peak35_mbe": row.get("peak35_mbe_recomputed"),
                "h1": row.get("test/horizon_1_mae"),
                "h24": row.get("test/horizon_24_mae"),
                "pred_p99": row.get("pred_p99"),
            },
            indent=2,
            default=float,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
