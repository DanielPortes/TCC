import pandas as pd
import numpy as np
import os

def analyze_ipatinga_cluster():
    base_dir = 'data/new_data/organized'
    stations = {
        'Ipatinga_Cariru': 'Ipatinga_Cariru',
        'Ipatinga_Cidade_Nobre': 'Ipatinga_Cidade_Nobre',
        'Ipatinga_Veneza': 'Ipatinga_Veneza',
        'Ipatinga_Bom_Retiro': 'Ipatinga_Bom_Retiro'
    }
    
    critical_cols = ['PM2.5', 'Velocidade do Vento', 'Direcao do Vento']
    full_range = pd.date_range('2018-01-01 00:30:00', '2024-12-31 23:30:00', freq='h')
    
    master_df = pd.DataFrame(index=full_range)
    
    print("Checking Ipatinga Stations...")
    for label, folder in stations.items():
        csv_path = os.path.join(base_dir, folder, f"{folder}_consolidated.csv")
        if not os.path.exists(csv_path):
            print(f"Folder {folder} not found!")
            continue
            
        df = pd.read_csv(csv_path, usecols=['Data e Hora'] + critical_cols, parse_dates=['Data e Hora'])
        df.set_index('Data e Hora', inplace=True)
        df = df.reindex(full_range)
        
        # Check if ALL 3 critical vars are present for this station at this time
        master_df[label] = df[critical_cols].notnull().all(axis=1)
        
        # Individual PM2.5 check for info
        master_df[f"{label}_PM25"] = df['PM2.5'].notnull()

    # Calculate Intersections
    # Scenario 1: Cariru + Cidade_Nobre + Veneza
    master_df['valid_trio_veneza'] = master_df['Ipatinga_Cariru'] & master_df['Ipatinga_Cidade_Nobre'] & master_df['Ipatinga_Veneza']
    # Scenario 2: Cariru + Cidade_Nobre + Bom_Retiro
    master_df['valid_trio_bom_retiro'] = master_df['Ipatinga_Cariru'] & master_df['Ipatinga_Cidade_Nobre'] & master_df['Ipatinga_Bom_Retiro']
    # Scenario 3: All 4
    master_df['valid_all_4'] = master_df['Ipatinga_Cariru'] & master_df['Ipatinga_Cidade_Nobre'] & master_df['Ipatinga_Veneza'] & master_df['Ipatinga_Bom_Retiro']

    print("\n" + "="*60)
    print("IPATINGA CLUSTER SIMULTANEOUS AVAILABILITY (%)")
    print("="*60)
    
    master_df['year'] = master_df.index.year
    summary = master_df.groupby('year').agg({
        'valid_trio_veneza': 'mean',
        'valid_trio_bom_retiro': 'mean',
        'valid_all_4': 'mean'
    }) * 100
    
    print(summary)
    
    # Check for Gaps in the best scenario
    best_col = 'valid_trio_veneza' if summary['valid_trio_veneza'].mean() > summary['valid_trio_bom_retiro'].mean() else 'valid_trio_bom_retiro'
    print(f"\nAnalyzing gaps for best scenario: {best_col}")
    
    gaps_series = (~master_df[best_col]).astype(int)
    groups = gaps_series.ne(gaps_series.shift()).cumsum()
    gap_sizes = gaps_series.groupby(groups).sum()
    max_gap = gap_sizes[gap_sizes > 0].max()
    
    print(f"Longest continuous blackout (2018-2024): {max_gap} hours ({max_gap/24:.1f} days)")

    # 2023-2024 performance (The "Test" years)
    recent = master_df[master_df.index.year >= 2023]
    recent_avail = recent[best_col].mean() * 100
    print(f"Recent Availability (2023-2024): {recent_avail:.2f}%")

if __name__ == "__main__":
    analyze_ipatinga_cluster()
