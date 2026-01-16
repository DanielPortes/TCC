import pandas as pd
import os
import glob
import numpy as np

DATA_DIR = "data/new_data/organized"
OUTPUT_REPORT = "EDA_NEW_DATA.md"
STATIONS = ["Cascata", "Piratininga", "Puc_Barreiro"]

def analyze_gaps(series, threshold_hours=24):
    """Identifica lacunas consecutivas maiores que threshold_hours."""
    is_na = series.isna()
    gap_ids = is_na.ne(is_na.shift()).cumsum()
    gaps = is_na.groupby(gap_ids).agg(['sum', 'first', lambda x: x.index[0]])
    gaps.columns = ['size', 'is_na', 'start_idx']
    
    # Filtrar apenas grupos que são NA e tamanho > threshold
    large_gaps = gaps[(gaps['is_na'] == True) & (gaps['size'] >= threshold_hours)].copy()
    
    results = []
    for _, row in large_gaps.iterrows():
        start = row['start_idx']
        duration = row['size']
        end = start + pd.Timedelta(hours=duration)
        results.append({
            "Start": start,
            "End": end,
            "Duration (Days)": duration / 24.0,
            "Hours": duration
        })
    
    return pd.DataFrame(results)

def main():
    report_lines = ["# EDA: Análise dos Novos Dados (2009-2023)\n"]
    
    for station in STATIONS:
        report_lines.append(f"## Estação: {station}\n")
        station_dir = os.path.join(DATA_DIR, station)
        files = sorted(glob.glob(os.path.join(station_dir, "*.csv")))
        
        if not files:
            report_lines.append(f"Nenhum arquivo encontrado em {station_dir}\n")
            continue
            
        dfs = []
        for f in files:
            # Parse dates explicitly during read
            df = pd.read_csv(f)
            dfs.append(df)
            
        full_df = pd.concat(dfs, ignore_index=True)
        # Handle mixed formats (YYYY-MM-DD vs YYYY-MM-DD HH:MM:SS)
        full_df['Data e Hora'] = pd.to_datetime(full_df['Data e Hora'], format='mixed', errors='coerce')
        full_df = full_df.dropna(subset=['Data e Hora']) # Drop unparseable dates
        full_df = full_df.sort_values('Data e Hora').set_index('Data e Hora')
        
        # Remover duplicatas de índice
        full_df = full_df[~full_df.index.duplicated(keep='first')]
        
        # Resample para hora cheia para alinhar (ex: 00:30 -> 00:00 ou 01:00)
        # Usar mean para agregar se houver múltiplos, ou apenas mover o timestamp
        full_df = full_df.resample('h').mean()
        
        # Reindexar para garantir horário completo (identificar buracos de timestamp)
        full_range = pd.date_range(start=full_df.index.min(), end=full_df.index.max(), freq='h')
        full_df = full_df.reindex(full_range)
        
        # 1. Análise Geral de PM2.5
        pm25 = full_df['PM2.5']
        total_hours = len(full_df)
        missing_hours = pm25.isna().sum()
        missing_pct = (missing_hours / total_hours) * 100
        
        report_lines.append(f"- **Período Total:** {full_df.index.min()} a {full_df.index.max()}")
        report_lines.append(f"- **Total Horas:** {total_hours}")
        report_lines.append(f"- **Dados Faltantes (PM2.5):** {missing_hours} horas ({missing_pct:.2f}%)\n")
        
        # 2. Disponibilidade Anual
        report_lines.append("### Disponibilidade por Ano (PM2.5)\n")
        report_lines.append("| Ano | % Disponível | Faltantes (h) |")
        report_lines.append("|-----|--------------|---------------|")
        
        years = full_df.index.year.unique()
        for y in years:
            year_data = pm25[pm25.index.year == y]
            n_miss = year_data.isna().sum()
            pct_avail = 100 - (n_miss / len(year_data) * 100)
            report_lines.append(f"| {y} | {pct_avail:.1f}% | {n_miss} |")
            
        report_lines.append("\n")
        
        # 3. Análise de Grandes Lacunas (> 5 dias)
        report_lines.append("### Grandes Lacunas (> 5 dias sem dados)\n")
        gaps_df = analyze_gaps(pm25, threshold_hours=120)
        
        if not gaps_df.empty:
            gaps_df = gaps_df.sort_values('Duration (Days)', ascending=False)
            report_lines.append("| Início | Fim | Duração (Dias) |")
            report_lines.append("|--------|-----|----------------|")
            for _, row in gaps_df.head(20).iterrows(): # Top 20 gaps
                report_lines.append(f"| {row['Start']} | {row['End']} | {row['Duration (Days)']:.1f} |")
        else:
            report_lines.append("Nenhuma lacuna maior que 5 dias encontrada.\n")
            
        report_lines.append("\n---\n")

    with open(OUTPUT_REPORT, "w") as f:
        f.write("\n".join(report_lines))
    
    print(f"Relatório gerado: {OUTPUT_REPORT}")

if __name__ == "__main__":
    main()
