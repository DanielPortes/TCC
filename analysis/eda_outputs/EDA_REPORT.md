# Relatório de Análise Exploratória de Dados (EDA)
**Data:** 2025-11-18 23:38:42.809036

## 1. Visão Geral
Os dados brutos consolidados foram analisados. Os gráficos e tabelas detalhados encontram-se nas pastas `plots/` e `stats/`.

## 2. Dados Ausentes
A análise de lacunas (Gap Analysis) mostra que a continuidade dos dados varia significativamente.
Consulte `stats/analise_lacunas.csv` para ver o tamanho máximo das lacunas. Isso justifica o uso de métodos de imputação robustos como PCHIP ou Linear em vez de simples médias.

## 3. Estacionariedade
Os testes ADF (`stats/teste_estacionariedade_adf.csv`) indicam se as séries possuem raiz unitária. Séries não estacionárias justificam o uso de diferenciação ou normalização robusta (Z-Score móvel ou Station-Stats).

## 4. Sazonalidade (Fourier e Boxplots)
- **Diária:** Picos claros observados nos boxplots horários (tráfego/indústria durante o dia vs noite).
- **Anual:** Variação sazonal confirmada (períodos secos vs chuvosos).
- **FFT:** O espectro de frequência confirma picos de energia em 24h e 8760h (anual).

## 5. Recomendações para Modelagem
1. **Imputação:** Devido às lacunas longas encontradas, evitar exclusão de linhas. Usar PCHIP.
2. **Features:** Incluir `hour`, `dayofyear` e harmônicos de Fourier (sin/cos) é essencial para capturar os ciclos identificados.
3. **Normalização:** A variância muda ao longo do tempo (heterocedasticidade vista nos plots de Rolling Std). Normalização por estação é mandatória.

Gerado automaticamente por `scripts/analysis/comprehensive_eda.py`.
