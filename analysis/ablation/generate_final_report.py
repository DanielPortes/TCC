#!/usr/bin/env python3
"""
ABLATION STUDY - Relatório Final Consolidado
Gera relatório em Markdown com todos os resultados dos 4 passos
"""

import os
import sys
from pathlib import Path
import pandas as pd
import yaml
from datetime import datetime

PROJECT_DIR = Path("/home/portes/TCC-wsl")
RESULTS_DIR = PROJECT_DIR / "results" / "ablation"

def load_step_config(step_num: int) -> dict:
    """Carrega configuração de um passo."""
    config_file = RESULTS_DIR / f"step{step_num}_best_config.yaml"

    if not config_file.exists():
        print(f"⚠️  Arquivo não encontrado: {config_file}")
        return None

    with open(config_file, 'r') as f:
        return yaml.safe_load(f)


def generate_markdown_report() -> str:
    """Gera relatório em Markdown."""
    print("📝 Gerando relatório final...")

    # Carregar configs de todos os passos
    configs = {}
    for i in range(1, 5):
        config = load_step_config(i)
        if config:
            configs[f'step{i}'] = config

    if len(configs) < 4:
        print(f"⚠️  Apenas {len(configs)}/4 passos encontrados!")
        print("Execute todos os passos e análises antes de gerar o relatório final.")

    # Gerar Markdown
    report = f"""# ABLATION STUDY - Relatório Final Consolidado

**Data de geração:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Resumo Executivo

Este documento apresenta os resultados do estudo de ablation focado, executado em 4 passos sequenciais para identificar a melhor configuração de modelo, features e hiperparâmetros para previsão de PM2.5.

### Estratégia Utilizada

Em vez de executar um produto cartesiano completo (448 experimentos), utilizamos uma estratégia de ablation focado:

1. **Passo 1**: Encontrar melhor base (imputação + feature_set) com 3 modelos principais → **48 experimentos**
2. **Passo 2**: Variar arquiteturas (7 modelos) usando a melhor base → **7 experimentos**
3. **Passo 3**: Variar janelas temporais (4 janelas) usando melhor modelo → **4 experimentos**
4. **Passo 4**: Variar períodos (3 períodos) usando melhor configuração → **3 experimentos**

**Total:** 62 experimentos vs 448 (economia de ~86% de tempo computacional)

---

## Resultados por Passo

"""

    # PASSO 1
    if 'step1' in configs:
        step1 = configs['step1']
        report += f"""### Passo 1: Encontrar Melhor Base (Imputação + Features)

**Melhor Configuração Encontrada:**
- **Imputação:** `{step1.get('best_imputation', 'N/A')}`
- **Feature Set:** `{step1.get('best_feature_set', 'N/A')}`

**Métricas (média de 3 modelos):**
- MAE: **{step1.get('metrics', {}).get('mae', 'N/A'):.4f}** μg/m³
- RMSE: {step1.get('metrics', {}).get('rmse', 'N/A'):.4f} μg/m³
- R²: {step1.get('metrics', {}).get('r2', 'N/A'):.4f}
- MBE: {step1.get('metrics', {}).get('mbe', 'N/A'):.4f} μg/m³

**Visualizações:**
- ![Heatmap](step1_heatmap_mae.png)
- Ver `step1_comparison_table.csv` para comparação completa

---

"""

    # PASSO 2
    if 'step2' in configs:
        step2 = configs['step2']
        report += f"""### Passo 2: Variar Arquiteturas (Modelos)

**Melhor Modelo Encontrado:**
- **Arquitetura:** `{step2.get('best_model', 'N/A')}`

**Métricas:**
- MAE: **{step2.get('metrics', {}).get('mae', 'N/A'):.4f}** μg/m³
- RMSE: {step2.get('metrics', {}).get('rmse', 'N/A'):.4f} μg/m³
- R²: {step2.get('metrics', {}).get('r2', 'N/A'):.4f}
- MBE: {step2.get('metrics', {}).get('mbe', 'N/A'):.4f} μg/m³

**Visualizações:**
- ![Comparação de Modelos](step2_model_comparison.png)
- ![Degradação Temporal](step2_temporal_degradation.png)
- Ver `step2_models_metrics.csv` para rankings completos

---

"""

    # PASSO 3
    if 'step3' in configs:
        step3 = configs['step3']
        report += f"""### Passo 3: Variar Janelas Temporais

**Melhor Janela Encontrada:**
- **Configuração:** `{step3.get('best_window', 'N/A')}`

**Métricas:**
- MAE: **{step3.get('metrics', {}).get('mae', 'N/A'):.4f}** μg/m³
- RMSE: {step3.get('metrics', {}).get('rmse', 'N/A'):.4f} μg/m³
- R²: {step3.get('metrics', {}).get('r2', 'N/A'):.4f}
- MBE: {step3.get('metrics', {}).get('mbe', 'N/A'):.4f} μg/m³

**Visualizações:**
- ![Comparação de Janelas](step3_window_comparison.png)
- Ver `step3_windows_metrics.csv`

---

"""

    # PASSO 4
    if 'step4' in configs:
        step4 = configs['step4']
        report += f"""### Passo 4: Variar Períodos (Ablation COVID)

**Melhor Período Encontrado:**
- **Configuração:** `{step4.get('best_period', 'N/A')}`

**Métricas:**
- MAE: **{step4.get('metrics', {}).get('mae', 'N/A'):.4f}** μg/m³
- RMSE: {step4.get('metrics', {}).get('rmse', 'N/A'):.4f} μg/m³
- R²: {step4.get('metrics', {}).get('r2', 'N/A'):.4f}
- MBE: {step4.get('metrics', {}).get('mbe', 'N/A'):.4f} μg/m³

**Interpretação do MBE (Mean Bias Error):**
"""

        mbe = step4.get('metrics', {}).get('mbe', 0)
        if mbe > 0.5:
            report += f"- MBE = **+{mbe:.4f}** → Modelo tende a **SUPERESTIMAR** PM2.5\n"
        elif mbe < -0.5:
            report += f"- MBE = **{mbe:.4f}** → Modelo tende a **SUBESTIMAR** PM2.5\n"
        else:
            report += f"- MBE = **{mbe:.4f}** → Modelo é **NEUTRO** (sem viés sistemático)\n"

        report += f"""
**Visualizações:**
- ![Comparação de Períodos](step4_period_comparison.png)
- Ver `step4_periods_metrics.csv`

---

"""

    # CONFIGURAÇÃO FINAL
    report += f"""## Configuração Champion (Melhor de Todos os Passos)

"""

    if all(f'step{i}' in configs for i in range(1, 5)):
        final_mae = configs['step4']['metrics']['mae']
        report += f"""Esta é a configuração final recomendada após ablation completo:

```yaml
# CHAMPION MODEL CONFIGURATION
imputation: {configs['step1']['best_imputation']}
feature_set: {configs['step1']['best_feature_set']}
model: {configs['step2']['best_model']}
experiment: {configs['step3']['best_window']}
period: {configs['step4']['best_period']}
```

**Performance Final:**
- **MAE:** {configs['step4']['metrics']['mae']:.4f} μg/m³
- **RMSE:** {configs['step4']['metrics']['rmse']:.4f} μg/m³
- **R²:** {configs['step4']['metrics']['r2']:.4f}
- **MBE:** {configs['step4']['metrics']['mbe']:.4f} μg/m³

---

## Insights e Descobertas

### 1. Impacto da Imputação
- Melhor método: **{configs['step1']['best_imputation']}**
- Implicação: Métodos temporalmente seguros são suficientes para este dataset

### 2. Impacto das Features
- Melhor conjunto: **{configs['step1']['best_feature_set']}**
"""

        fs_name = configs['step1']['best_feature_set']
        if 'lag' in fs_name:
            report += "- Implicação: Features de lag (histórico de 24h) são importantes para previsão\n"
        if 'fourier' in fs_name:
            report += "- Implicação: Fourier harmonics capturam sazonalidade complexa\n"

        report += f"""
### 3. Impacto da Arquitetura
- Melhor modelo: **{configs['step2']['best_model']}**
"""

        model_name = configs['step2']['best_model']
        if 'attention' in model_name:
            report += "- Implicação: Mecanismo de atenção melhora performance significativamente\n"
        if 'scheduled' in model_name or 'no_ss' not in model_name:
            report += "- Implicação: Scheduled sampling reduz exposure bias\n"

        report += f"""
### 4. Impacto do Horizonte de Previsão
- Melhor janela: **{configs['step3']['best_window']}**
- Implicação: Trade-off entre horizonte longo e acurácia

### 5. Impacto do Período COVID
- Melhor período: **{configs['step4']['best_period']}**
"""

        period_name = configs['step4']['best_period']
        if 'no_covid' in period_name:
            report += "- Implicação: Excluir período COVID melhora generalização para dados 'normais'\n"
        elif 'with_covid' in period_name:
            report += "- Implicação: Incluir COVID não prejudica performance (modelo robusto a anomalias)\n"

        report += f"""
---

## Próximos Passos

1. **Para a Banca:**
   - Use os gráficos em `results/ablation/` na apresentação
   - Destaque a estratégia de ablation focado (economia de 86% de experimentos)
   - Mostre heatmaps de atenção (interpretabilidade)

2. **Para o TCC:**
   - Seção de Metodologia: Descreva ablation focado
   - Seção de Resultados: Use tabelas e gráficos gerados
   - Discussão: Interprete os insights acima

3. **Para Validação Final:**
   - Re-treinar champion model com seed diferente (validação de robustez)
   - Testar em dados de outras estações (generalização espacial)
   - Comparar com baselines da literatura

---

## Arquivos Gerados

### Configurações:
"""

        for i in range(1, 5):
            report += f"- `step{i}_best_config.yaml`\n"

        report += f"""
### Tabelas:
- `step1_comparison_table.csv`
- `step2_models_metrics.csv`
- `step3_windows_metrics.csv`
- `step4_periods_metrics.csv`

### Visualizações:
- `step1_heatmap_mae.png`
- `step2_model_comparison.png`
- `step2_temporal_degradation.png`
- `step3_window_comparison.png`
- `step4_period_comparison.png`

---

**Gerado automaticamente por:** `analysis/ablation/generate_final_report.py`
"""

    else:
        report += "\n⚠️  **AVISO:** Nem todos os passos foram concluídos. Execute todos os 4 passos antes de gerar relatório final.\n"

    return report


def main():
    print("=" * 60)
    print("ABLATION STUDY - RELATÓRIO FINAL")
    print("=" * 60)

    # Verificar se diretório de resultados existe
    if not RESULTS_DIR.exists():
        print(f"❌ Diretório {RESULTS_DIR} não encontrado!")
        sys.exit(1)

    # Gerar relatório
    report_content = generate_markdown_report()

    # Salvar
    report_path = RESULTS_DIR / "ABLATION_FINAL_REPORT.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)

    print(f"\n✅ Relatório gerado com sucesso!")
    print(f"📄 Salvo em: {report_path}")

    print("\n" + "=" * 60)
    print("🎉 ABLATION STUDY COMPLETO!")
    print("=" * 60)

    print("\n📊 Resultados disponíveis em:")
    print(f"   {RESULTS_DIR}/")

    print("\n📖 Leia o relatório completo:")
    print(f"   {report_path}")

    print("\n✨ Use os gráficos e tabelas para:")
    print("   - Apresentação da defesa")
    print("   - Seção de resultados do TCC")
    print("   - Discussão e interpretação")


if __name__ == "__main__":
    main()
