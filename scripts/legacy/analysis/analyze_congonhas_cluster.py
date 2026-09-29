import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta

def analyze_congonhas_cluster():
    # Define stations and columns
    stations = {
        'Congonhas_Basilica': 'data/new_data/organized/Congonhas_Basilica/Congonhas_Basilica_consolidated.csv',
        'Congonhas_Lobo_Leite': 'data/new_data/organized/Congonhas_Lobo_Leite/Congonhas_Lobo_Leite_consolidated.csv',
        'Congonhas_Casa_De_Pedra': 'data/new_data/organized/Congonhas_Casa_De_Pedra/Congonhas_Casa_De_Pedra_consolidated.csv',
        'Congonhas_Pires': 'data/new_data/organized/Congonhas_Pires/Congonhas_Pires_consolidated.csv'
    }
    
    # Columns critical for GNN
    critical_cols = ['PM2.5', 'PM10', 'Velocidade do Vento', 'Direcao do Vento', 'Temperatura', 'Umidade Relativa']
    
    print("Loading datasets...")
    dfs = {}
    for name, path in stations.items():
        try:
            df = pd.read_csv(path, parse_dates=['Data e Hora'])
            # Normalize column names if needed (remove accents for consistency)
            # Assuming format based on previous reports, usually 'Data', 'PM2.5', etc.
            # We rename 'Data' to 'Data e Hora' to match older conventions if needed, 
            # but let's stick to checking availability first.
            
            # Filter for 2020-2023 focus period first to speed up, then expand if good
            df = df[(df['Data e Hora'] >= '2020-01-01') & (df['Data e Hora'] <= '2023-12-31')].copy()
            df.set_index('Data e Hora', inplace=True)
            dfs[name] = df
            print(f"Loaded {name}: {len(df)} rows (2020-2023)")
        except Exception as e:
            print(f"Error loading {name}: {e}")
            return

    # 1. Create a Master Time Index (Hourly)
    start_date = pd.Timestamp('2020-01-01 00:30:00')
    end_date = pd.Timestamp('2023-12-31 23:30:00')
    master_index = pd.date_range(start=start_date, end=end_date, freq='h')
    
    master_df = pd.DataFrame(index=master_index)
    
    print("\n" + "="*80)
    print(f"DETAILED ANALYSIS: CONGONHAS CLUSTER (2020-2023)")
    print("="*80)
    
    # 2. Check Availability per Column per Station
    stats = []
    
    for name, df in dfs.items():
        print(f"\n--- Station: {name} ---")
        # Reindex to master to identify gaps properly
        df_reindexed = df.reindex(master_index)
        
        station_stats = {'Station': name}
        
        for col in critical_cols:
            if col not in df.columns:
                print(f"  [WARNING] Column '{col}' missing!")
                station_stats[col] = 0.0
                continue
                
            valid_mask = df_reindexed[col].notnull()
            pct = valid_mask.mean() * 100
            station_stats[col] = pct
            
            # Gap Analysis
            # Find contiguous groups of NaNs
            is_gap = valid_mask.astype(int).diff().ne(0).cumsum()
            gaps = df_reindexed[col].isnull().groupby(is_gap).agg(['sum', 'size'])
            # 'sum' is number of True (NaNs) in the group
            # Filter only groups that are actually NaNs (sum == size) and size > 0
            # Wait, easier way:
            
            # Vectorized gap finder
            gaps_series = df_reindexed[col].isnull().astype(int)
            # Group by change in value
            groups = gaps_series.ne(gaps_series.shift()).cumsum()
            # Get sizes of True blocks (gaps)
            gap_sizes = gaps_series.groupby(groups).sum()
            gap_sizes = gap_sizes[gap_sizes > 0] # Only actual gaps
            
            # Big gaps > 24h
            big_gaps = gap_sizes[gap_sizes > 24]
            
            print(f"  {col:<20}: {pct:6.2f}% valid | {len(big_gaps)} gaps > 24h")
            
            # Add to master for intersection check later
            master_df[f"{name}_{col}"] = df_reindexed[col].notnull()

        stats.append(station_stats)

    # 3. Intersection Analysis (The "GNN Sweetspot")
    print("\n" + "="*80)
    print("INTERSECTION ANALYSIS (HYBRID GRAPH SCENARIO)")
    print("="*80)
    
    # Define roles
    targets = ['Congonhas_Basilica', 'Congonhas_Lobo_Leite']
    context = ['Congonhas_Casa_De_Pedra', 'Congonhas_Pires']
    
    # Define requirements per role
    # For Targets: Need PM2.5 AND Physics
    # For Context: Need Physics only (Wind is crucial for edges)
    physics_cols = ['Velocidade do Vento', 'Direcao do Vento']
    target_cols = ['PM2.5'] + physics_cols
    
    # Construct the boolean mask for the HYBRID scenario
    hybrid_mask = pd.Series(True, index=master_df.index)
    
    for station in targets:
        for col in target_cols:
            col_name = f"{station}_{col}"
            if col_name in master_df.columns:
                hybrid_mask &= master_df[col_name]
            else:
                print(f"Warning: Required target col {col_name} missing entirely.")
                hybrid_mask &= False

    for station in context:
        for col in physics_cols:
            col_name = f"{station}_{col}"
            if col_name in master_df.columns:
                hybrid_mask &= master_df[col_name]
            else:
                print(f"Warning: Required context col {col_name} missing entirely.")
                hybrid_mask &= False
                
    master_df['valid_hybrid'] = hybrid_mask
    
    # Yearly Breakdown
    master_df['year'] = master_df.index.year
    yearly_hybrid = master_df.groupby('year')['valid_hybrid'].mean() * 100
    
    print("\nHybrid Graph Availability (2 Targets + 2 Contexts):")
    print(yearly_hybrid)
    
    # 4. Train/Val/Test Split Simulation (Based on Hybrid Validity)
    # Strategy: 70% Train, 15% Val, 15% Test (Sequential)
    total_len = len(master_df)
    train_idx = int(total_len * 0.70)
    val_idx = int(total_len * 0.85)
    
    train_data = master_df.iloc[:train_idx]
    val_data = master_df.iloc[train_idx:val_idx]
    test_data = master_df.iloc[val_idx:]
    
    print("\n" + "="*80)
    print("SPLIT VIABILITY CHECK (HYBRID SCENARIO 70/15/15)")
    print("="*80)
    
    splits = [('TRAIN', train_data), ('VAL', val_data), ('TEST', test_data)]
    
    for label, data in splits:
        valid_pct = data['valid_hybrid'].mean() * 100
        start = data.index[0]
        end = data.index[-1]
        
        print(f"\n{label} SET ({start.date()} to {end.date()}):")
        print(f"  Hybrid Availability: {valid_pct:.2f}%")
        
        # Longest Gap Check
        gaps_series = (~data['valid_hybrid']).astype(int)
        groups = gaps_series.ne(gaps_series.shift()).cumsum()
        gap_sizes = gaps_series.groupby(groups).sum()
        max_gap = gap_sizes[gap_sizes > 0].max() if not gap_sizes[gap_sizes > 0].empty else 0
        
        print(f"  Longest Gap: {max_gap} hours ({max_gap/24:.1f} days)")

if __name__ == "__main__":
    analyze_congonhas_cluster()
