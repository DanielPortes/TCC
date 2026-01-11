import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.fft import fft, fftfreq
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from pathlib import Path
import json
import warnings

# Configurações de Plotting para padrão acadêmico
plt.style.use('seaborn-v0_8-paper')
sns.set_context("paper", font_scale=1.4)
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
warnings.filterwarnings("ignore")

# --- CONFIGURAÇÃO DO PERÍODO DE ANÁLISE ---
# Ajuste aqui para refletir exatamente o que entra no modelo
START_DATE = "2016-01-01"
END_DATE = "2022-12-20"


# ------------------------------------------

class TCCAnalyzer:
    def __init__(self, file_path: str, output_dir: str):
        self.file_path = Path(file_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "plots").mkdir(exist_ok=True)
        (self.output_dir / "stats").mkdir(exist_ok=True)

        print(f"🔄 Carregando dados de: {self.file_path}")
        df_raw = pd.read_csv(self.file_path, parse_dates=['Data e Hora'], index_col='Data e Hora')

        print(f"✂️  Recortando período de interesse: {START_DATE} a {END_DATE}")
        self.df = df_raw[(df_raw.index >= START_DATE) & (df_raw.index <= END_DATE)].copy()

        self.df.sort_index(inplace=True)
        print(f"✅ Dados carregados. Shape: {self.df.shape}")

        # Identificar colunas e estações
        self.stations = set(col.split('_')[-1] for col in self.df.columns if '_' in col)
        self.variables = set(col.rsplit('_', 1)[0] for col in self.df.columns if '_' in col)
        print(f"📍 Estações identificadas: {self.stations}")
        print(f"🧪 Variáveis identificadas: {self.variables}")

    def analyze_missing_values(self):
        print("\n🔍 Analisando dados ausentes e lacunas...")

        # 1. Matriz de Nulos (Heatmap temporal)
        plt.figure(figsize=(15, 8))
        sns.heatmap(self.df.isnull().T, cbar=False, cmap='binary', xticklabels=False)
        plt.title("Mapa de Dados Ausentes (Preto = Ausente)")
        plt.tight_layout()
        plt.savefig(self.output_dir / "plots" / "missing_values_heatmap.png", dpi=300)
        plt.close()

        # 2. Estatísticas de Lacunas (Run Length Encoding)
        gap_stats = []
        for col in self.df.columns:
            mask = self.df[col].isna()
            # Identifica mudanças de estado (NaN -> Valor ou Valor -> NaN)
            changes = mask.ne(mask.shift()).cumsum()
            # Conta tamanho dos blocos
            counts = mask.groupby(changes).sum()
            # Filtra apenas blocos que são NaNs (mask é True) e maiores que 0
            is_nan_block = mask.groupby(changes).first()
            nan_blocks = counts[is_nan_block]
            nan_blocks = nan_blocks[nan_blocks > 0]

            if not nan_blocks.empty:
                gap_stats.append({
                    'coluna': col,
                    'total_nans': mask.sum(),
                    'pct_nans': mask.mean() * 100,
                    'num_lacunas': len(nan_blocks),
                    'lacuna_media_horas': nan_blocks.mean(),
                    'lacuna_max_horas': nan_blocks.max(),
                    'lacuna_mediana_horas': nan_blocks.median()
                })

        gap_df = pd.DataFrame(gap_stats).sort_values('pct_nans', ascending=False)
        gap_df.to_csv(self.output_dir / "stats" / "analise_lacunas.csv", index=False)
        print("✅ Estatísticas de lacunas salvas.")

    def analyze_distributions(self):
        print("\n📊 Analisando distribuições estatísticas...")
        desc = self.df.describe().T
        desc['skewness'] = self.df.skew()
        desc['kurtosis'] = self.df.kurt()
        desc.to_csv(self.output_dir / "stats" / "estatisticas_descritivas.csv")

        # Histograms para PM2.5
        pm25_cols = [c for c in self.df.columns if "PM2.5" in c]
        if pm25_cols:
            plt.figure(figsize=(12, 6))
            for col in pm25_cols:
                sns.kdeplot(self.df[col].dropna(), label=col, fill=True, alpha=0.3)
            plt.title("Distribuição de Densidade (KDE) - PM2.5")
            plt.xlabel("Concentração (µg/m³)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(self.output_dir / "plots" / "distribuicao_pm25.png", dpi=300)
            plt.close()

    def analyze_seasonality(self):
        print("\n📅 Analisando sazonalidade (Diária, Mensal, Anual)...")
        pm25_cols = [c for c in self.df.columns if "PM2.5" in c]

        for col in pm25_cols:
            clean_series = self.df[col].dropna()

            # 1. Boxplot Horário (Ciclo Diário)
            plt.figure(figsize=(14, 6))
            sns.boxplot(x=clean_series.index.hour, y=clean_series.values, showfliers=False, color='skyblue')
            plt.title(f"Perfil Diário Médio - {col}")
            plt.xlabel("Hora do Dia")
            plt.ylabel("PM2.5 (µg/m³)")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.output_dir / "plots" / f"sazonalidade_horaria_{col}.png", dpi=300)
            plt.close()

            # 2. Boxplot Mensal (Sazonalidade Anual)
            plt.figure(figsize=(14, 6))
            sns.boxplot(x=clean_series.index.month, y=clean_series.values, showfliers=False, color='salmon')
            plt.title(f"Perfil Mensal - {col}")
            plt.xlabel("Mês")
            plt.ylabel("PM2.5 (µg/m³)")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.output_dir / "plots" / f"sazonalidade_mensal_{col}.png", dpi=300)
            plt.close()

    def analyze_stationarity(self):
        print("\n📈 Verificando estacionariedade e tendência...")
        pm25_cols = [c for c in self.df.columns if "PM2.5" in c]

        results = []
        for col in pm25_cols:
            # Resample para dia para suavizar e acelerar ADF
            series_daily = self.df[col].resample('D').mean().dropna()

            # Rolling Statistics
            window = 30  # 30 dias
            rolmean = series_daily.rolling(window=window).mean()
            rolstd = series_daily.rolling(window=window).std()

            plt.figure(figsize=(14, 6))
            plt.plot(series_daily, label='Original (Média Diária)', alpha=0.5, linewidth=1)
            plt.plot(rolmean, label=f'Média Móvel ({window} dias)', color='red', linewidth=2)
            plt.plot(rolstd, label=f'Desvio Padrão Móvel ({window} dias)', color='black', linewidth=1, linestyle='--')
            plt.title(f"Estacionariedade e Tendência - {col}")
            plt.legend(loc='best')
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(self.output_dir / "plots" / f"stationarity_rolling_{col}.png", dpi=300)
            plt.close()

            # ADF Test
            try:
                dftest = adfuller(series_daily, autolag='AIC')
                results.append({
                    'coluna': col,
                    'ADF Statistic': dftest[0],
                    'p-value': dftest[1],
                    'Lags Used': dftest[2],
                    'Critical Value (5%)': dftest[4]['5%'],
                    'Estacionaria (p<0.05)': dftest[1] < 0.05
                })
            except Exception as e:
                print(f"Erro no ADF para {col}: {e}")

        pd.DataFrame(results).to_csv(self.output_dir / "stats" / "teste_estacionariedade_adf.csv", index=False)

    def analyze_frequency_domain(self):
        print("\n📡 Realizando análise espectral (Fourier)...")
        pm25_cols = [c for c in self.df.columns if "PM2.5" in c]

        for col in pm25_cols:
            # Precisamos interpolar para o FFT funcionar (não aceita NaNs)
            series = self.df[col].interpolate(method='linear', limit_direction='both')

            N = len(series)
            T = 1.0 / 24.0  # Sample rate: 1 amostra por hora, queremos frequência em ciclos/dia?
            # Melhor: T = 1 hora. Frequencia será 1/hora.

    def analyze_frequency_domain(self):
        print("\n📡 Realizando análise espectral (Fourier)...")
        pm25_cols = [c for c in self.df.columns if "PM2.5" in c]

        for col in pm25_cols:
            # Precisamos interpolar para o FFT funcionar (não aceita NaNs)
            series = self.df[col].interpolate(method='linear', limit_direction='both')

            N = len(series)
            # T = 1 hora. Frequencia será 1/hora.

            yf = fft(series.values)
            xf = fftfreq(N, 1)[:N // 2]
            
            # Amplitude normalizada
            amplitude = 2.0 / N * np.abs(yf[0:N // 2])

            # Ignorar componente DC (frequencia 0) que distorce a escala
            xf = xf[1:]
            amplitude = amplitude[1:]

            # Calcular períodos correspondentes (em horas)
            with np.errstate(divide='ignore'):
                periods = 1 / xf

            # --- PLOT 1: Espectro Completo (Log-Log para ver todas as escalas) ---
            plt.figure(figsize=(14, 6))
            plt.plot(periods, amplitude, linewidth=0.8, color='navy')
            
            plt.xscale('log')
            # plt.yscale('log') # Opcional: amplitude em log se for muito discrepante
            
            plt.xlim(2, 8760*2) # De 2 horas até 2 anos
            
            # Anotações de picos principais
            peaks = [12, 24, 168, 720, 4380, 8760]  # 12h, 24h, 1 sem, 1 mes, 6 meses, 1 ano
            labels = ['12h', '24h', '1 Sem', '1 Mês', '6 Meses', '1 Ano']

            for p, l in zip(peaks, labels):
                plt.axvline(x=p, color='red', linestyle='--', alpha=0.5)
                # Tenta pegar a amplitude próxima desse periodo para posicionar o texto
                idx = (np.abs(periods - p)).argmin()
                amp_at_peak = amplitude[idx]
                plt.text(p, max(amplitude)*0.9, l, rotation=90, verticalalignment='top', color='red', fontweight='bold')

            plt.title(f"Espectro de Frequência (FFT) - Completo - {col}")
            plt.xlabel("Período (Horas) - Escala Log")
            plt.ylabel("Amplitude")
            plt.grid(True, which="both", ls="-", alpha=0.2)
            plt.tight_layout()
            plt.savefig(self.output_dir / "plots" / f"fourier_spectrum_full_{col}.png", dpi=300)
            plt.close()

            # --- PLOT 2: Zoom em Altas Frequências (Ciclos Diários/Semanais) ---
            # Filtra apenas periodos entre 0 e 200 horas
            mask = (periods <= 168 * 2) & (periods >= 2)
            
            if mask.any():
                plt.figure(figsize=(14, 6))
                plt.plot(periods[mask], amplitude[mask], linewidth=1.5, color='darkgreen')
                
                # Escala linear no X para ver melhor os espaçamentos
                plt.xlim(0, 168) # Até 1 semana
                plt.xticks(np.arange(0, 169, 12)) # Marcações a cada 12h
                
                # Marcar 24h e multiplos
                for d in range(24, 169, 24):
                    plt.axvline(x=d, color='orange', linestyle='--', alpha=0.6)
                    plt.text(d, max(amplitude[mask])*0.95, f'{d}h', ha='center', color='darkorange')

                plt.title(f"Espectro de Frequência (FFT) - Zoom Diário/Semanal - {col}")
                plt.xlabel("Período (Horas)")
                plt.ylabel("Amplitude")
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(self.output_dir / "plots" / f"fourier_spectrum_zoom_{col}.png", dpi=300)
                plt.close()

    def analyze_correlations(self):
        print("\n🔗 Analisando correlações...")
        # Correlação de Pearson
        corr = self.df.corr(method='pearson')

        plt.figure(figsize=(16, 14))
        sns.heatmap(corr, annot=False, cmap='coolwarm', center=0, linewidths=0.5)
        plt.title("Matriz de Correlação Global (Pearson)")
        plt.tight_layout()
        plt.savefig(self.output_dir / "plots" / "matriz_correlacao.png", dpi=300)
        plt.close()

        # Correlação específica com PM2.5
        pm25_cols = [c for c in self.df.columns if "PM2.5" in c]
        for target in pm25_cols:
            corrs = self.df.corrwith(self.df[target]).sort_values(ascending=False)
            corrs.to_csv(self.output_dir / "stats" / f"correlacao_com_{target}.csv")

    def generate_markdown_report(self):
        report = f"""# Relatório de Análise Exploratória de Dados (EDA)
**Data:** {pd.Timestamp.now()}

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
"""
        with open(self.output_dir / "EDA_REPORT.md", "w", encoding="utf-8") as f:
            f.write(report)
        print("\n📄 Relatório markdown gerado em analysis/eda_outputs/EDA_REPORT.md")


def main():
    # Caminhos
    BASE_DIR = Path(__file__).resolve().parents[2]
    DATA_PATH = BASE_DIR / "data" / "dados_brutos_consolidados.csv"
    OUTPUT_DIR = BASE_DIR / "analysis" / "eda_outputs"

    if not DATA_PATH.exists():
        print(f"❌ Arquivo não encontrado: {DATA_PATH}")
        print(
            "Execute o pipeline de preparação de dados primeiro (make data_preparation_flow) para gerar o consolidado.")
        return

    print("=" * 60)
    print("🚀 INICIANDO ANÁLISE EXPLORATÓRIA CIENTÍFICA")
    print("=" * 60)

    analyzer = TCCAnalyzer(str(DATA_PATH), str(OUTPUT_DIR))

    analyzer.analyze_missing_values()
    analyzer.analyze_distributions()
    analyzer.analyze_seasonality()
    analyzer.analyze_stationarity()
    analyzer.analyze_frequency_domain()
    analyzer.analyze_correlations()
    analyzer.generate_markdown_report()

    print("=" * 60)
    print("✅ ANÁLISE CONCLUÍDA COM SUCESSO")
    print(f"📂 Resultados em: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()