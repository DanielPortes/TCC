import pandas as pd
import numpy as np
from datetime import timedelta

def analyze_gnn_sweetspots():
    file_path = 'data/raw/dataset_experiment_A.csv'
    print(f"Loading {file_path}...")
    
    # Load data with date parsing
    df = pd.read_csv(file_path, parse_dates=['Data e Hora'])
    df = df.sort_values('Data e Hora')
    
    # Define Column Mappings
    stations = ['Cascata', 'Piratininga', 'Puc_Barreiro']
    vars_needed = ['PM2.5', 'PM10', 'Velocidade do Vento', 'Direção do Vento']
    
    col_mapping = {
        'Cascata': {
            'PM2.5': 'PM2.5_Cascata',
            'PM10': 'PM10_Cascata',
            'Velocidade do Vento': 'Velocidade do Vento_Cascata',
            'Direção do Vento': 'Direção do Vento_Cascata' 
        },
        'Piratininga': {
            'PM2.5': 'PM2.5_Piratininga',
            'PM10': 'PM10_Piratininga',
            'Velocidade do Vento': 'Velocidade do Vento_Piratininga',
            'Direção do Vento': 'Direção do Vento_Piratininga'
        },
        'Puc_Barreiro': {
            'PM2.5': 'PM2.5_Puc_Barreiro',
            'PM10': 'PM10_Puc_Barreiro',
            'Velocidade do Vento': 'Velocidade do Vento_Puc_Barreiro',
            'Direção do Vento': 'Direcao do Vento_Puc_Barreiro'
        }
    }

    # 1. Create Boolean Masks for each station (Are they "GNN Ready"?)
    print("Computing availability masks...")
    masks = {}
    for s in stations:
        cols = [col_mapping[s][v] for v in vars_needed]
        # Check if columns exist
        existing_cols = [c for c in cols if c in df.columns]
        if len(existing_cols) < len(cols):
            print(f"Warning: Missing columns for {s}: {set(cols) - set(existing_cols)}")
            masks[s] = pd.Series(False, index=df.index)
        else:
            masks[s] = df[existing_cols].notnull().all(axis=1)

    # 2. Define Intersection Scenarios
    df['valid_3_stations'] = masks['Cascata'] & masks['Piratininga'] & masks['Puc_Barreiro']
    df['valid_2_stations'] = masks['Cascata'] & masks['Piratininga'] # The Baseline

    # 3. Time-Series Analysis (Monthly Granularity)
    # We re-index to ensure we have a continuous timeline
    df.set_index('Data e Hora', inplace=True)
    
    # Resample to Monthly average of validity (0.0 to 1.0)
    monthly = df[['valid_3_stations', 'valid_2_stations']].resample('ME').mean()
    
    print("\n" + "="*60)
    print("MONTHLY ANALYSIS (Seeking the 'Filet Mignon')")
    print("="*60)
    print(f"{'Year-Month':<12} | {'3-Station %':<15} | {'2-Station %':<15} | {'Status'}")
    print("-" * 60)

    good_blocks_3st = []
    current_block = []
    
    for date, row in monthly.iterrows():
        pct_3 = row['valid_3_stations'] * 100
        pct_2 = row['valid_2_stations'] * 100
        
        # Visual indicator
        status = ""
        if pct_3 > 80: status = "⭐⭐⭐ PRIME"
        elif pct_3 > 50: status = "⭐⭐ GOOD"
        elif pct_3 > 20: status = "⭐ WEAK"
        elif pct_2 > 80: status = "❌ (Only 2 St)"
        
        if pct_3 > 10 or pct_2 > 50: # Only print relevant lines to reduce noise
             print(f"{date.strftime('%Y-%m'):<12} | {pct_3:6.1f}%         | {pct_2:6.1f}%         | {status}")

        # Logic to find start/end dates of high quality 3-station data
        # Threshold: > 50% availability in the month to be considered part of a block
        if pct_3 >= 40: 
            current_block.append(date)
        else:
            if current_block:
                start = current_block[0]
                end = current_block[-1] + pd.offsets.MonthEnd(0)
                # Calculate exact hours in this block from original DF
                block_mask = df.loc[start:end, 'valid_3_stations']
                total_h = len(block_mask)
                valid_h = block_mask.sum()
                if valid_h > 1000: # Filter out tiny blips
                    good_blocks_3st.append((start, end, valid_h, total_h))
                current_block = []
    
    # Capture last block
    if current_block:
        start = current_block[0]
        end = current_block[-1] + pd.offsets.MonthEnd(0)
        block_mask = df.loc[start:end, 'valid_3_stations']
        good_blocks_3st.append((start, end, block_mask.sum(), len(block_mask)))

    print("\n" + "="*60)
    print("CONCLUSION: BEST CANDIDATE PERIODS FOR 3-STATION GNN")
    print("="*60)
    
    if not good_blocks_3st:
        print("No continuous periods found with good 3-station overlap (>40% monthly avg).")
    else:
        for start, end, valid, total in good_blocks_3st:
            pct = (valid/total)*100
            print(f"Found Period: {start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}")
            print(f"   -> Valid Hours: {valid} / {total} ({pct:.1f}%)")
            print(f"   -> Duration: {(end-start).days} days")

if __name__ == "__main__":
    analyze_gnn_sweetspots()
