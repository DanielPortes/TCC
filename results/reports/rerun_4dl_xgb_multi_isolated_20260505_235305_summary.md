# Rerun 4DL vs XGBoost multi-output (TCC_Rerun_4DL_XGBMulti_Isolated_20260505_235305)

Execucao com dataset/baseline cache desativado e estudos Optuna isolados por campanha.

| Modelo | MAE | RMSE | MAPE (%) | R2 | Timeline MAE | Run ID |
|---|---:|---:|---:|---:|---:|---|
| lstm_recursive | 4.6008 | 7.1246 | 75.38 | 0.2544 | 4.5068 | `258fab4ba1e14a309d1f66faab0ede77` |
| lstm_direct | 4.5779 | 7.0828 | 77.48 | 0.2631 | 4.5128 | `03716372d64d4974ab6b896d45feafb1` |
| seq2seq_basic | 4.9665 | 7.4699 | 84.34 | 0.1803 | 4.8198 | `65087e814cbb42c48955c939f8235746` |
| seq2seq_attention | 4.7087 | 6.9972 | 84.80 | 0.2808 | 4.5832 | `b9adb2fbb6bc4a5dbd1fab7df6f3a24c` |
| xgboost_multi_output_tree | 4.4621 | 6.7070 | 82.96 | 0.3392 | 4.3442 | `4df1e23397684b9daf1d5f976eca6a61` |

Melhor MAE: **xgboost_multi_output_tree** (4.4621).
Melhor RMSE: **xgboost_multi_output_tree** (6.7070).
Melhor MAPE: **lstm_recursive** (75.38%).
Melhor R2: **xgboost_multi_output_tree** (0.3392).

## XGBoost contract
- Parent run: `0d8310483f584f729b953c158f453e38`
- Estrategia: `multi_output_tree`
- Device efetivo: `cpu`
- Input contract version: `3.0`
- Linhas completas treino/validacao: `12657` / `3319`
