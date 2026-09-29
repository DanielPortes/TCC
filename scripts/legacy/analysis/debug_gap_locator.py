import pandas as pd
from pathlib import Path

# Carregar dados
data_path = "data/dados_brutos_consolidados.csv"
df = pd.read_csv(data_path, parse_dates=['Data e Hora'], index_col='Data e Hora')
df = df.sort_index()

# FILTRO DE PERÍODO (CRUCIAL) - Simulando o config do TCC
df = df[(df.index >= "2016-01-01") & (df.index <= "2021-12-31")]

target_col = "PM2.5_Cascata"
series = df[target_col]

# Criar máscara de nulos
mask = series.isna()

# Identificar mudanças de estado (Valor -> NaN ou NaN -> Valor)
changes = mask.ne(mask.shift()).cumsum()

# Contar tamanho dos blocos
blocks = mask.groupby(changes).agg(['sum', 'count']) # sum=True counts (NaNs), count=Total length

# Filtrar blocos que são NaNs e encontrar o maior
nan_blocks = blocks[blocks['sum'] > 0]
if not nan_blocks.empty:
    max_gap_idx = nan_blocks['sum'].idxmax()
    max_gap_size = nan_blocks.loc[max_gap_idx, 'sum']
    
    # Encontrar as datas desse bloco
    # O group keys são indices arbitrários do cumsum. Precisamos mapear de volta para o DF.
    block_mask = changes == max_gap_idx
    gap_dates = df.index[block_mask]
    
    start_date = gap_dates.min()
    end_date = gap_dates.max()
    
    print(f"🚨 MAIOR LACUNA EM {target_col}:")
    print(f"   Duração: {max_gap_size} horas (~{max_gap_size/24:.1f} dias)")
    print(f"   Início:  {start_date}")
    print(f"   Fim:     {end_date}")
    
    # Verificar dados ao redor (para ver se foi deletado ou se existe como NaN)
    print("\n🔍 Verificação de Continuidade no Index:")
    print(f"   Index antes do gap: {df.index[df.index.get_loc(start_date)-1]}")
    print(f"   Index depois do gap: {df.index[df.index.get_loc(end_date)+1]}")
else:
    print("Nenhuma lacuna encontrada.")
