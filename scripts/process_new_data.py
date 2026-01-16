import pandas as pd
import os
import glob

# Mapeamento de colunas (Raw -> Standard)
COLUMN_MAPPING = {
    "PM 2,5": "PM2.5",
    "PM10": "PM10",
    "CO": "Monóxido de Carbono",
    "Tº": "Temperatura",
    "UR": "Umidade Relativa",
    "VV": "Velocidade do Vento",
    "O3": "Ozônio",
    "SO2": "Dióxido de Enxofre",
    "NO2": "Dióxido de Nitrogênio",
    # Others if needed
    "DV": "Direção do Vento",
    "PP": "Precipitação",
    "RS": "Radiação Solar"
}

STATIONS = {
    "Cascata": "Ibirité/Cascata",
    "Piratininga": "Ibirité/Piratininga"
}

BASE_DIR = "data/new_data/dados"
OUTPUT_DIR = "data/raw"

def process_station(station_name, subpath):
    print(f"Processing {station_name}...")
    all_dfs = []
    
    # Find all xlsx files
    search_path = os.path.join(BASE_DIR, subpath, "*.xlsx")
    files = sorted(glob.glob(search_path))
    
    if not files:
        print(f"No files found for {station_name} in {search_path}")
        return

    for f in files:
        print(f"  Reading {os.path.basename(f)}...")
        try:
            # Read with header=1 (row index 1 contains column names)
            df = pd.read_excel(f, header=1)
            
            # Drop row 0 (units)
            df = df.drop(0)
            
            # Rename first column to 'Data e Hora'
            df.columns.values[0] = "Data e Hora"
            
            # Rename other columns
            df = df.rename(columns=COLUMN_MAPPING)
            
            # Convert 'Data e Hora' to datetime
            df["Data e Hora"] = pd.to_datetime(df["Data e Hora"], errors='coerce')
            
            # Drop rows where Date is NaT
            df = df.dropna(subset=["Data e Hora"])
            
            all_dfs.append(df)
        except Exception as e:
            print(f"  Error reading {f}: {e}")

    if all_dfs:
        full_df = pd.concat(all_dfs, ignore_index=True)
        full_df = full_df.sort_values("Data e Hora")
        
        # Select only relevant columns if they exist
        cols_to_keep = ["Data e Hora"] + list(COLUMN_MAPPING.values())
        existing_cols = [c for c in cols_to_keep if c in full_df.columns]
        full_df = full_df[existing_cols]
        
        output_file = os.path.join(OUTPUT_DIR, f"{station_name}_2009_2023.csv")
        full_df.to_csv(output_file, index=False)
        print(f"Saved {output_file} ({len(full_df)} rows)")
        return full_df
    return None

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    dfs = {}
    for name, path in STATIONS.items():
        df = process_station(name, path)
        if df is not None:
            # Add station suffix for consolidation
            df_suffixed = df.set_index("Data e Hora")
            df_suffixed.columns = [f"{c}_{name}" for c in df_suffixed.columns]
            dfs[name] = df_suffixed

    # Create consolidated raw file
    if dfs:
        print("Consolidating...")
        consolidated = pd.concat(dfs.values(), axis=1)
        consolidated = consolidated.sort_index()
        
        # Reset index to make Data e Hora a column
        consolidated = consolidated.reset_index()
        
        output_path = os.path.join(OUTPUT_DIR, "novos_dados_brutos_consolidados.csv")
        consolidated.to_csv(output_path, index=True) # Save with index? No, reset_index makes it a column.
        # Wait, if I reset_index, to_csv index=False avoids outputting the new integer index.
        consolidated.to_csv(output_path, index=False)
        
        print(f"Saved consolidated data to {output_path}")

if __name__ == "__main__":
    main()