# Auditoria das opcoes do Seq2Seq com atencao

Gerado por `python -m scripts.thesis.audit_seq2seq_flags`. Valores comparados com `configs/model/seq2seq_attention.yaml`.

## Opcoes alteradas em pelo menos um caso do protocolo

| opcao | seq2seq_attention__huber | seq2seq_attention_new__huber | seq2seq_attention__wl1 | seq2seq_attention_new__wl1 | seq2seq_attention_new__wl1_aux | seq2seq_attention_new__huber_res | seq2seq_attention_new__wl1_aux_res | seq2seq_attention_new__huber__no_reset | seq2seq_attention_new__huber__input_feeding | seq2seq_attention_new__huber__no_lag_buckets | seq2seq_attention_new__huber__no_horizon_query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `attention_group_mode` | padrao | lag_buckets | padrao | lag_buckets | lag_buckets | lag_buckets | lag_buckets | lag_buckets | lag_buckets | padrao | lag_buckets |
| `attention_query_use_decoder_exog` | padrao | True | padrao | True | True | True | True | True | True | True | padrao |
| `attention_query_use_horizon` | padrao | True | padrao | True | True | True | True | True | True | True | padrao |
| `aux_event.loss_weight` | 0.0 | 0.0 | 0.0 | 0.0 | 0.035 | 0.0 | 0.035 | 0.0 | 0.0 | 0.0 | 0.0 |
| `aux_event.pos_weights` | padrao | padrao | padrao | padrao | (2.0, 4.0) | padrao | (2.0, 4.0) | padrao | padrao | padrao | padrao |
| `aux_event.thresholds` | padrao | padrao | padrao | padrao | (25.0, 35.0) | padrao | (25.0, 35.0) | padrao | padrao | padrao | padrao |
| `decoder_exog_allowlist_exact` | ('PM10_proxy_exante', 'PM10_trend_exante') | ('PM10_proxy_exante', 'PM10_trend_exante') | ('PM10_proxy_exante', 'PM10_trend_exante') | ('PM10_proxy_exante', 'PM10_trend_exante') | ('PM10_proxy_exante', 'PM10_trend_exante') | ('PM10_proxy_exante', 'PM10_trend_exante') | ('PM10_proxy_exante', 'PM10_trend_exante') | ('PM10_proxy_exante', 'PM10_trend_exante') | ('PM10_proxy_exante', 'PM10_trend_exante') | ('PM10_proxy_exante', 'PM10_trend_exante') | ('PM10_proxy_exante', 'PM10_trend_exante') |
| `horizon_embedding_dim` | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 |
| `input_attention_use_softmax` | False | False | False | False | False | False | False | False | False | False | False |
| `loss_config.high_underestimate_factor` | padrao | padrao | 1.5 | 1.5 | 1.5 | padrao | 1.5 | padrao | padrao | padrao | padrao |
| `loss_config.high_weight` | padrao | padrao | 1.1 | 1.1 | 1.1 | padrao | 1.1 | padrao | padrao | padrao | padrao |
| `loss_config.moderate_weight` | padrao | padrao | 1.05 | 1.05 | 1.05 | padrao | 1.05 | padrao | padrao | padrao | padrao |
| `loss_config.type` | huber | huber | weighted_l1 | weighted_l1 | weighted_l1 | huber | weighted_l1 | huber | huber | huber | huber |
| `reset_decoder_state_each_step` | padrao | True | padrao | True | True | True | True | padrao | True | True | True |
| `residual_learning` | padrao | padrao | padrao | padrao | padrao | True | True | padrao | padrao | padrao | padrao |
| `use_input_feeding` | padrao | False | padrao | False | False | False | False | False | padrao | False | False |

## Configuracao efetiva (valor usado em cada caso)

Inclui as opcoes que ficam no valor padrao do yaml, algumas delas ATIVAS (por exemplo `use_wide_connection`).

| opcao | seq2seq_attention__huber | seq2seq_attention_new__huber | seq2seq_attention__wl1 | seq2seq_attention_new__wl1 | seq2seq_attention_new__wl1_aux | seq2seq_attention_new__huber_res | seq2seq_attention_new__wl1_aux_res | seq2seq_attention_new__huber__no_reset | seq2seq_attention_new__huber__input_feeding | seq2seq_attention_new__huber__no_lag_buckets | seq2seq_attention_new__huber__no_horizon_query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `attention_group_mode` | none | lag_buckets | none | lag_buckets | lag_buckets | lag_buckets | lag_buckets | lag_buckets | lag_buckets | none | lag_buckets |
| `attention_group_window` | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| `attention_query_use_decoder_exog` | False | True | False | True | True | True | True | True | True | True | False |
| `attention_query_use_horizon` | False | True | False | True | True | True | True | True | True | True | False |
| `decoder_strategy` | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct |
| `dropout` | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 |
| `hidden_dim_decoder` | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 |
| `hidden_dim_encoder` | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 |
| `horizon_embedding_dim` | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 |
| `input_attention_hidden_dim` | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 96 |
| `input_attention_scale_features` | True | True | True | True | True | True | True | True | True | True | True |
| `input_attention_temperature` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| `input_attention_use_softmax` | False | False | False | False | False | False | False | False | False | False | False |
| `lr` | 0.0008 | 0.0008 | 0.0008 | 0.0008 | 0.0008 | 0.0008 | 0.0008 | 0.0008 | 0.0008 | 0.0008 | 0.0008 |
| `num_layers` | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| `reset_decoder_state_each_step` | False | True | False | True | True | True | True | False | True | True | True |
| `residual_baseline_lags` | (24, 48) | (24, 48) | (24, 48) | (24, 48) | (24, 48) | (24, 48) | (24, 48) | (24, 48) | (24, 48) | (24, 48) | (24, 48) |
| `residual_baseline_mode` | lag_ensemble | lag_ensemble | lag_ensemble | lag_ensemble | lag_ensemble | lag_ensemble | lag_ensemble | lag_ensemble | lag_ensemble | lag_ensemble | lag_ensemble |
| `residual_baseline_use_observed_mask` | False | False | False | False | False | False | False | False | False | False | False |
| `residual_learning` | False | False | False | False | False | True | True | False | False | False | False |
| `use_input_attention_encoder` | True | True | True | True | True | True | True | True | True | True | True |
| `use_input_feeding` | True | False | True | False | False | False | False | False | True | False | False |
| `use_wide_connection` | True | True | True | True | True | True | True | True | True | True | True |
| `weight_decay` | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 |

## Opcoes removidas do codigo (erro se configuradas)

`attention_bias_mode`, `attention_conditioning`, `attention_guidance_mode`, `attention_guidance_weight`, `attention_local_center`, `attention_local_window`, `attention_num_heads`, `attention_projection_activation`, `attention_recency_strength`, `attention_score_activation`, `attention_score_type`, `attention_seasonal_strength`, `attention_temperature`, `bidirectional_encoder`, `decoder_strategy`, `input_attention_mode`, `station_embedding_dim`, `use_decoder_exog_gate`, `use_moe`, `multi_target_aux.enabled`

Codigo antigo na tag Git `legacy-exploratory-campaigns`.
