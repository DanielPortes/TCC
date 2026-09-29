import pandas as pd
import numpy as np
import os

def deep_analyze_all_stations():
    station_files = {
        "Cascata": "data/ibirite/estacoes/cascata_consolidado.csv",
        "Piratininga": "data/ibirite/estacoes/piratininga_consolidado.csv",
    }
    
    critical_cols = ['PM2.5', 'PM10', 'Velocidade do Vento', 'Direcao do Vento', 'Temperatura', 'Umidade Relativa']
    
    # Analyze from 2018 to 2024 to catch relevant TCC data
    full_range = pd.date_range('2018-01-01 00:30:00', '2024-12-31 23:30:00', freq='h')
    
    output_md = "\n\n# 📊 Análise Profissional de Deep Learning e GNN (Todos os Clusters)\n\n"
    output_md += "Esta seção apresenta uma auditoria técnica de cada estação para verificar a viabilidade de modelos avançados.\n\n"

    for st, csv_path in station_files.items():
        if not os.path.exists(csv_path):
            continue
            
        print(f"Analyzing {st}...")
        try:
            available_cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
            cols_to_load = [c for c in available_cols if c in critical_cols or c == 'Data e Hora']
            
            df = pd.read_csv(csv_path, usecols=cols_to_load, parse_dates=['Data e Hora'])
            df = df.sort_values('Data e Hora')
            
            df = df[(df['Data e Hora'] >= '2018-01-01') & (df['Data e Hora'] <= '2024-12-31')]
            if len(df) < 500:
                continue
                
            df.set_index('Data e Hora', inplace=True)
            df_re = df.reindex(full_range)
            
            output_md += f"## 🏭 Estação: {st}\n\n"
            output_md += "### ✅ Disponibilidade de Variáveis Críticas (2018-2024)\n"
            output_md += "| Variável | % Válido | Gaps > 24h |\n| :--- | :--- | :--- |\n"
            
            has_pm25 = False
            for col in critical_cols:
                if col in df.columns:
                    valid_mask = df_re[col].notnull()
                    pct = valid_mask.mean() * 100
                    if col == 'PM2.5' and pct > 5: has_pm25 = True
                    gaps = (~valid_mask).astype(int)
                    groups = gaps.ne(gaps.shift()).cumsum()
                    gap_sizes = gaps.groupby(groups).sum()
                    big_gaps_count = len(gap_sizes[gap_sizes > 24])
                    output_md += f"| {col} | {pct:.1f}% | {big_gaps_count} |\n"
                else:
                    output_md += f"| {col} | ❌ N/A | - |\n"
            
            if has_pm25:
                output_md += "\n### 📈 Viabilidade de Treinamento (70/15/15)\n"
                total_len = len(df_re)
                train_data = df_re.iloc[:int(total_len*0.7)]
                val_data = df_re.iloc[int(total_len*0.7):int(total_len*0.85)]
                test_data = df_re.iloc[int(total_len*0.85):]
                
                output_md += f"- **Treino (% PM2.5):** {train_data['PM2.5'].notnull().mean()*100:.1f}%\n"
                output_md += f"- **Val (% PM2.5):** {val_data['PM2.5'].notnull().mean()*100:.1f}%\n"
                output_md += f"- **Teste (% PM2.5):** {test_data['PM2.5'].notnull().mean()*100:.1f}%\n"
                
                test_gaps = (~test_data['PM2.5'].notnull()).astype(int)
                test_groups = test_gaps.ne(test_gaps.shift()).cumsum()
                max_test_gap = test_gaps.groupby(test_groups).sum().max()
                
                if max_test_gap > 720:
                    output_md += f"- ⚠️ **Alerta:** O conjunto de teste possui um gap de {max_test_gap/24:.1f} dias.\n"
                else:
                    output_md += "- ✨ **Status:** Conjunto de teste sólido.\n"
            else:
                output_md += "\n> ℹ️ **Nota:** Sem PM2.5 suficiente para ser alvo.\n"
            
            output_md += "\n---\n"
            
        except Exception as e:
            print(f"Error analyzing {st}: {e}")

    output_path = "docs/generated/full_deep_analysis.md"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(output_md)

if __name__ == "__main__":
    deep_analyze_all_stations()
