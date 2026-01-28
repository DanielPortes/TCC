# Relatório de Análise Exploratória de Dados (EDA)
**Data:** 2026-01-26

## 1. Visão Geral
Relatório atualizado para os dados consolidados de Ibirité (2009–2023). Os gráficos e tabelas detalhados continuam nas pastas `plots/` e `stats/`.

**Atualização de precipitação:** veja `stats/precip_summary.csv` para presença e frequência de chuva nas duas estações.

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
1. **Imputação:** Devido às lacunas longas encontradas, evitar exclusão de linhas. Usar PCHIP ou métodos temporais robustos.
2. **Features:** Usar **apenas harmônicos de Fourier (sin/cos)** para capturar ciclos diários/semanas/anuais (sem duplicar com `hour/dayofyear`).
3. **Missingness:** Manter flags `__miss` como features auxiliares para sinalizar imputações.
4. **Física:** Incluir precipitação, vento e temperatura como entradas (washout e dispersão).

Gerado automaticamente por `scripts/analysis/comprehensive_eda.py`.
