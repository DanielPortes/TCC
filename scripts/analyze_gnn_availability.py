import pandas as pd
import numpy as np

def analyze_availability():
    file_path = 'data/raw/dataset_experiment_A.csv'
    print(f"Loading {file_path}...")
    
    # Read only the first row to get columns, then read full file
    # (Actually just read full file, it shouldn't be too huge for the environment)
    df = pd.read_csv(file_path, parse_dates=['Data e Hora'])
    
    stations = ['Cascata', 'Piratininga', 'Puc_Barreiro']
    vars_needed = ['PM2.5', 'PM10', 'Velocidade do Vento', 'Direção do Vento']
    
    # Mapping for specific column names observed in previous head output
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
            'Direção do Vento': 'Direcao do Vento_Puc_Barreiro' # Note: Direcao vs Direção
        }
    }

    all_cols = []
    for s in stations:
        for v in vars_needed:
            all_cols.append(col_mapping[s][v])
            
    print("Checking columns exist...")
    missing = [c for c in all_cols if c not in df.columns]
    if missing:
        print(f"Missing columns: {missing}")
        return

    # Create a mask for rows where ALL required columns are present
    mask = df[all_cols].notnull().all(axis=1)
    
    total_rows = len(df)
    valid_rows = mask.sum()
    pct = (valid_rows / total_rows) * 100
    
    print("-" * 30)
    print(f"Total rows (timestamps): {total_rows}")
    print(f"Rows with COMPLETE data (all 3 stations, all 4 vars): {valid_rows}")
    print(f"Availability: {pct:.2f}%")
    print("-" * 30)
    
    # Analyze by year
    df['valid'] = mask
    df['year'] = df['Data e Hora'].dt.year
    print("\nAvailability by Year:")
    print(df.groupby('year')['valid'].agg(['count', 'sum', 'mean']).rename(columns={'count': 'Total', 'sum': 'Valid', 'mean': 'Pct'}))

    print("\n" + "="*30)
    print("Detailed Analysis")
    print("="*30)
    
    # 1. Per-station availability
    for s in stations:
        cols = [col_mapping[s][v] for v in vars_needed]
        s_mask = df[cols].notnull().all(axis=1)
        print(f"\nStation: {s}")
        print(f"Valid Rows (All 4 vars): {s_mask.sum()} ({s_mask.mean()*100:.2f}%)")
        
        # Check individual vars
        for v in vars_needed:
            c = col_mapping[s][v]
            valid = df[c].notnull().sum()
            print(f"  - {v}: {valid} ({valid/total_rows*100:.2f}%)")

    # 2. Pairwise overlaps
    import itertools
    print("\nPairwise Overlap (All 4 vars per station):")
    for s1, s2 in itertools.combinations(stations, 2):
        cols1 = [col_mapping[s1][v] for v in vars_needed]
        cols2 = [col_mapping[s2][v] for v in vars_needed]
        
        mask1 = df[cols1].notnull().all(axis=1)
        mask2 = df[cols2].notnull().all(axis=1)
        
        overlap = (mask1 & mask2).sum()
        print(f"{s1} & {s2}: {overlap} rows ({overlap/total_rows*100:.2f}%)")


if __name__ == "__main__":
    analyze_availability()
