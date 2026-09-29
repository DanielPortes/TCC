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
| `decoder_strategy` | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct | semi_direct |
| `horizon_embedding_dim` | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 |
| `input_attention_use_softmax` | False | False | False | False | False | False | False | False | False | False | False |
| `loss_config.high_underestimate_factor` | padrao | padrao | 1.5 | 1.5 | 1.5 | padrao | 1.5 | padrao | padrao | padrao | padrao |
| `loss_config.high_weight` | padrao | padrao | 1.1 | 1.1 | 1.1 | padrao | 1.1 | padrao | padrao | padrao | padrao |
| `loss_config.moderate_weight` | padrao | padrao | 1.05 | 1.05 | 1.05 | padrao | 1.05 | padrao | padrao | padrao | padrao |
| `loss_config.type` | huber | huber | weighted_l1 | weighted_l1 | weighted_l1 | huber | weighted_l1 | huber | huber | huber | huber |
| `reset_decoder_state_each_step` | padrao | True | padrao | True | True | True | True | padrao | True | True | True |
| `residual_baseline_mode` | padrao | padrao | padrao | padrao | padrao | lag_ensemble | lag_ensemble | padrao | padrao | padrao | padrao |
| `residual_learning` | padrao | padrao | padrao | padrao | padrao | True | True | padrao | padrao | padrao | padrao |
| `use_input_attention_encoder` | True | True | True | True | True | True | True | True | True | True | True |
| `use_input_feeding` | padrao | False | padrao | False | False | False | False | False | padrao | False | False |

## Opcoes sempre no valor padrao (nao exercitadas alem do padrao)

`attention_bias_mode`, `attention_conditioning`, `attention_group_window`, `attention_guidance_lag24_weight`, `attention_guidance_lag48_weight`, `attention_guidance_lag_width`, `attention_guidance_loss`, `attention_guidance_mode`, `attention_guidance_recency_tau`, `attention_guidance_recency_weight`, `attention_guidance_weight`, `attention_local_center`, `attention_local_window`, `attention_num_heads`, `attention_projection_activation`, `attention_recency_strength`, `attention_score_activation`, `attention_score_type`, `attention_seasonal_lag`, `attention_seasonal_strength`, `attention_seasonal_width`, `attention_temperature`, `aux_event.dropout`, `aux_event.hidden_dim`, `bidirectional_encoder`, `decoder_exog_allowlist_prefixes`, `decoder_exog_gate_hidden_dim`, `decoder_exog_gate_temperature`, `decoder_exog_gate_use_softmax`, `decoder_exog_mode`, `dropout`, `encoder_seq_len`, `full_target_indices`, `hidden_dim_decoder`, `hidden_dim_encoder`, `input_attention_hidden_dim`, `input_attention_mode`, `input_attention_scale_features`, `input_attention_temperature`, `known_future_mode`, `loss_config.future_severity_boost`, `loss_config.future_severity_end`, `loss_config.future_severity_power`, `loss_config.future_severity_start`, `loss_config.gaussian_nll_weight`, `loss_config.high_pollution_threshold`, `loss_config.huber_delta`, `loss_config.moderate_pollution_threshold`, `loss_config.quantile`, `lr`, `multi_target_aux.activation`, `multi_target_aux.dropout`, `multi_target_aux.enabled`, `multi_target_aux.exclude_prefixes`, `multi_target_aux.exclude_suffixes`, `multi_target_aux.head_hidden_dim`, `multi_target_aux.huber_delta`, `multi_target_aux.log_per_target_metrics`, `multi_target_aux.loss_type`, `multi_target_aux.loss_weight`, `multi_target_aux.target_exact`, `multi_target_aux.target_mode`, `multi_target_aux.target_prefixes`, `num_experts`, `num_layers`, `residual_baseline_lag`, `residual_baseline_lags`, `residual_baseline_use_observed_mask`, `return_full_target`, `station_embedding_dim`, `station_embedding_mode`, `use_decoder_exog_gate`, `use_moe`, `use_wide_connection`, `weight_decay`
