# Estudo de Ablacao - TCC PM2.5

Este diretorio guarda o orquestrador e os wrappers do fluxo oficial de ablacao do TCC.

## Regra Principal

A execucao metodologicamente valida do core atual deve passar por `scripts/ablation/run_tcc_ablation.py`.

Motivos:

- o orquestrador injeta o estado vencedor da etapa anterior na etapa seguinte
- o core oficial fica travado na tarefa `48 -> 24` (`seq_len_24h`)
- a escolha da vencedora e feita por `val/selection_score`
- os wrappers por etapa chamam o orquestrador, nao configs isoladas

As etapas do core oficial sao:

1. `step1_delta_impact`
2. `step2_imputation_impact`
3. `step2_physics_impact`
4. `step3_architectures`
5. `step5_champion`

`step0_min_lookback` e `step4_temporal_dynamics` permanecem apenas como material legado/auxiliar, fora do fluxo principal do TCC.

## Como Executar

Fluxo completo:

```bash
bash scripts/ablation/run_all_ablation.sh
# ou
.venv/bin/python scripts/ablation/run_tcc_ablation.py --step all
```

Validacao leve:

```bash
.venv/bin/python scripts/ablation/run_tcc_ablation.py --step all --smoke
```

Passos individuais:

```bash
bash scripts/ablation/run_step1_delta_impact.sh
bash scripts/ablation/run_step2_imputation_impact.sh
bash scripts/ablation/run_step2_physics_impact.sh
bash scripts/ablation/run_step3_architectures.sh
bash scripts/ablation/run_step5_champion.sh
```

## Saidas

- logs shell: `runtime/logs/ablation/`
- resumo consolidado: `runtime/reports/ablation/<run_id>.json`
- checkpoints locais: `runtime/training/<experimento>/<run_id>/checkpoints/`
- tags MLflow: `ablation_run_id`, `ablation_batch_id`, `ablation_step`
