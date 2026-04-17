import pandas as pd
import os
import glob

OUTPUT_FILE = "data/raw/dataset_experiment_A.csv"
START_DATE = "2018-01-01"
END_DATE = "2023-12-31"

def load_old_data():
    print("Loading Old Data (2016-2021)...")
    path = "data/raw/dados_brutos_consolidados.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    
    df = pd.read_csv(path, parse_dates=["Data e Hora"])
    df = df.set_index("Data e Hora")
    # Filter for 2018-2021
    df = df[(df.index >= START_DATE) & (df.index <= "2021-12-31 23:00:00")]
    return df

def load_new_data_station(station_name, start_year, end_year):
    print(f"Loading New Data for {station_name} ({start_year}-{end_year})...")
    path = f"data/new_data/organized/{station_name}"
    all_dfs = []
    for year in range(start_year, end_year + 1):
        file_path = os.path.join(path, f"{station_name}_{year}.csv")
        if os.path.exists(file_path):
            print(f"  Reading {file_path}")
            df = pd.read_csv(file_path, parse_dates=["Data e Hora"])
            all_dfs.append(df)
        else:
            print(f"  Warning: {file_path} not found")
            
    if not all_dfs:
        return pd.DataFrame()
        
    full = pd.concat(all_dfs, ignore_index=True)
    full = full.set_index("Data e Hora")
    # Add suffix
    full.columns = [f"{c}_{station_name}" for c in full.columns]
    return full

def main():
    # 1. Old Data (Cascata + Piratininga 2018-2021)
    df_old = load_old_data()
    print(f"Old Data shape: {df_old.shape}")

    # 2. New Data Extension (Cascata + Piratininga 2022-2023)
    df_cascata_new = load_new_data_station("Cascata", 2022, 2023)
    df_pira_new = load_new_data_station("Piratininga", 2022, 2023)
    
    # Merge extensions
    df_extensions = pd.concat([df_cascata_new, df_pira_new], axis=1)
    print(f"Extensions shape: {df_extensions.shape}")
    
    # Combine Old + Extensions
    # Align columns just in case
    # Old data has suffixes _Cascata, _Piratininga. New data also has them.
    df_main = pd.concat([df_old, df_extensions], axis=0).sort_index()
    print(f"Main Data (Old + Ext) shape: {df_main.shape}")
    
    # 3. Puc Barreiro (Full Period 2018-2023)
    df_puc = load_new_data_station("Puc_Barreiro", 2018, 2023)
    print(f"Puc Barreiro shape: {df_puc.shape}")
    
    # 4. Final Merge
    df_final = pd.concat([df_main, df_puc], axis=1).sort_index()
    
    # Filter final period
    df_final = df_final[(df_final.index >= START_DATE) & (df_final.index <= END_DATE)]
    
    # Handle duplicates in index if any (rare but possible with overlap)
    df_final = df_final[~df_final.index.duplicated(keep='first')]
    
    # Reset index to save
    df_final = df_final.reset_index()
    
    print(f"Final Dataset shape: {df_final.shape}")
    df_final.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()