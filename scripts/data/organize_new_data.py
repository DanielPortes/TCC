import pandas as pd
import os
import glob
import shutil

# Configurações
BASE_DIR = "data/new_data/dados"
DEST_DIR = "data/new_data/organized"

# Map Station Name -> Relative Path from BASE_DIR
STATIONS = {
    "Cascata": "Ibirité/Cascata",
    "Piratininga": "Ibirité/Piratininga",
    "Puc_Barreiro": "Belo Horizonte/Puc Barreiro"
}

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
    "DV": "Direcao do Vento",
    "PP": "Precipitacao",
    "RS": "Radiacao Solar"
}

def clean_and_convert(file_path, station_name, year):
    try:
        # Ler Excel (cabeçalho na linha 1 - índice 1 no Excel, mas header=1 no pandas pula a 0)
        df = pd.read_excel(file_path, header=1)
        
        # Remover linha de unidades (que vira a linha 0 no dataframe)
        df = df.drop(0)
        
        # Renomear primeira coluna para 'Data e Hora' 
        # (assumindo que a primeira coluna É a data, mesmo se vier como Unnamed ou NaT no header)
        cols = df.columns.tolist()
        cols[0] = "Data e Hora"
        df.columns = cols
        
        # Renomear colunas de interesse
        df = df.rename(columns=COLUMN_MAPPING)
        
        # Filtrar apenas colunas úteis
        cols_to_keep = ["Data e Hora"] + [c for c in COLUMN_MAPPING.values() if c in df.columns]
        df = df[cols_to_keep]
        
        # Converter data e remover inválidos
        df["Data e Hora"] = pd.to_datetime(df["Data e Hora"], errors='coerce')
        df = df.dropna(subset=["Data e Hora"])
        
        # Salvar como CSV organizado
        dest_folder = os.path.join(DEST_DIR, station_name)
        os.makedirs(dest_folder, exist_ok=True)
        dest_file = os.path.join(dest_folder, f"{station_name}_{year}.csv")
        
        df.to_csv(dest_file, index=False)
        print(f"  ✓ Convertido: {os.path.basename(file_path)} -> {dest_file} ({len(df)} registros)")
        return True
    except Exception as e:
        print(f"  ❌ Erro ao converter {file_path}: {e}")
        return False

def main():
    print(f"Iniciando organização dos dados em: {DEST_DIR}")
    
    for station_name, subpath in STATIONS.items():
        print(f"\nProcessando Estação: {station_name}")
        station_path = os.path.join(BASE_DIR, subpath)
        
        # Buscar arquivos .xlsx
        files = sorted(glob.glob(os.path.join(station_path, "*.xlsx")))
        
        if not files:
            print(f"  Aviso: Nenhum arquivo encontrado em {station_path}")
            continue
            
        for file_path in files:
            # Extrair ano do nome do arquivo (ex: estacao-cascata-2009-...)
            filename = os.path.basename(file_path)
            try:
                parts = filename.split('-')
                # Tenta achar o ano (4 dígitos)
                year = next((p for p in parts if p.isdigit() and len(p) == 4), "0000")
                
                # Fallback: alguns arquivos usam _ ao invés de - (ex: estacao_puc_barreiro_2024.xlsx)
                if year == "0000":
                    parts = filename.split('_')
                    year = next((p for p in parts if p.isdigit() and len(p) == 4), "0000")
            except:
                year = "0000"
                
            clean_and_convert(file_path, station_name, year)

if __name__ == "__main__":
    main()
