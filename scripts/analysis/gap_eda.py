import pandas as pd
from pathlib import Path
START_DATE = "2016-01-01"
END_DATE = "2022-12-20"
# Caminho do arquivo
file_path = Path("data/dados_brutos_consolidados.csv")
df = pd.read_csv(file_path, parse_dates=['Data e Hora'], index_col='Data e Hora')
df = df[(df.index >= START_DATE) & (df.index <= END_DATE)].copy()
# Focando em Cascata PM2.5
col = 'PM2.5_Cascata'
mask = df[col].isna()

# RLE para achar os blocos
changes = mask.ne(mask.shift()).cumsum()
counts = mask.groupby(changes).sum()
is_nan = mask.groupby(changes).first()

# Filtrar blocos NaN
nan_blocks = counts[is_nan]

# Achar o maior bloco
max_gap_idx = nan_blocks.idxmax()
gap_size = nan_blocks.max()

# Recuperar as datas
gap_mask = changes == max_gap_idx
gap_dates = df.index[gap_mask]

print(f"🕳️ MAIOR GAP EM {col}:")
print(f"Inicio: {gap_dates.min()}")
print(f"Fim:    {gap_dates.max()}")
print(f"Total:  {gap_size} horas ({gap_size/24:.1f} dias)")