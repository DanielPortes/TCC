import torch
from torch.utils.data import Dataset, default_collate
import numpy as np
import pandas as pd
import warnings
from typing import Dict, Any, List


class LSTMDataset(Dataset):
    """
    Dataset para modelos LSTM (Direto e Recursivo).

    Cria janelas deslizantes de dados de entrada (X) e saída (y).
    A normalização (z-score) é aplicada por janela, usando a média e o desvio padrão
    da sequência de entrada para normalizar tanto a entrada quanto a saída.
    """

    def __init__(self, df: pd.DataFrame, in_seq_len: int, out_seq_len: int, target_col: str,
                 return_dates: bool = False):
        """
        Inicializa o Dataset.

        Args:
            df (pd.DataFrame): DataFrame contendo os dados já processados.
            in_seq_len (int): Comprimento da sequência de entrada.
            out_seq_len (int): Comprimento da sequência de saída (previsão).
            target_col (str): Nome da coluna alvo.
            return_dates (bool): Se True, retorna as datas da janela de saída.
        """
        super().__init__()
        self.in_seq_len = in_seq_len
        self.out_seq_len = out_seq_len
        self.target_col = target_col
        self.return_dates = return_dates

        self.df = df.dropna().reset_index(drop=True)
        if self.df.empty:
            raise ValueError("Dataset Error: DataFrame vazio após dropna inicial.")

        self.unique_stations = sorted(self.df["Estacao"].unique())
        if not self.unique_stations:
            raise ValueError("Dataset Error: Nenhuma estação encontrada.")

        self.station2idx = {st: i for i, st in enumerate(self.unique_stations)}
        self.num_stations = len(self.unique_stations)

        self.numeric_cols = [c for c in self.df.columns if
                             c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(self.df[c])]
        if not self.numeric_cols:
            raise ValueError("Dataset Error: Nenhuma coluna numérica encontrada.")
        if self.target_col not in self.numeric_cols:
            raise ValueError(f"Dataset Error: Target '{self.target_col}' não encontrado nas colunas numéricas.")

        self.target_idx_in_numeric = self.numeric_cols.index(self.target_col)

        self.series_indices = self._group_indices_by_station()
        self.sample_indices = self._create_window_indices()

        if not self.sample_indices:
            warnings.warn(
                f"Nenhum índice de amostra válido criado (in={in_seq_len}, out={out_seq_len}). O DataFrame pode ser muito pequeno.")

    def _group_indices_by_station(self) -> List[List[int]]:
        """Agrupa os índices do DataFrame por estação para evitar criar janelas que cruzam estações."""
        series_indices = []
        grouped = self.df.groupby("Estacao")
        min_len_needed = self.in_seq_len + self.out_seq_len
        for estacao in self.unique_stations:
            if estacao in grouped.groups:
                indices = grouped.get_group(estacao).index.tolist()
                if len(indices) >= min_len_needed:
                    series_indices.append(indices)
        return series_indices

    def _create_window_indices(self) -> List[int]:
        """Cria uma lista com os índices de início de cada janela válida."""
        windows_start_indices = []
        min_len_needed = self.in_seq_len + self.out_seq_len
        for indices_list in self.series_indices:
            num_possible_windows = len(indices_list) - min_len_needed + 1
            if num_possible_windows > 0:
                for i in range(num_possible_windows):
                    windows_start_indices.append(indices_list[i])
        return windows_start_indices

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if not self.sample_indices or idx >= len(self.sample_indices):
            raise IndexError("Índice fora do alcance.")

        start_idx = self.sample_indices[idx]
        input_end_idx = start_idx + self.in_seq_len
        output_end_idx = input_end_idx + self.out_seq_len

        in_df_window = self.df.iloc[start_idx:input_end_idx]
        out_df_window = self.df.iloc[input_end_idx:output_end_idx]

        # Normalização baseada na janela de entrada
        X_numeric = in_df_window[self.numeric_cols].values.astype(np.float32)
        mean_X = X_numeric.mean(axis=0)
        std_X = X_numeric.std(axis=0) + 1e-6  # Evitar divisão por zero
        X_norm = (X_numeric - mean_X) / std_X

        # One-hot encoding para estação
        station_idx_val = self.station2idx[self.df.iloc[start_idx]["Estacao"]]
        station_onehot = np.zeros((self.in_seq_len, self.num_stations), dtype=np.float32)
        station_onehot[:, station_idx_val] = 1.0

        # Concatena features numéricas normalizadas com one-hot da estação
        X_final = np.concatenate([X_norm, station_onehot], axis=1).astype(np.float32)

        # Prepara a saída (target)
        y_values = out_df_window[self.target_col].values.astype(np.float32)
        mean_target = mean_X[self.target_idx_in_numeric]
        std_target = std_X[self.target_idx_in_numeric]
        Y_norm = (y_values - mean_target) / std_target

        sample = {
            "input": torch.tensor(X_final, dtype=torch.float),
            "target_normalized": torch.tensor(Y_norm, dtype=torch.float),
            "mean_target": torch.tensor(mean_target, dtype=torch.float),
            "std_target": torch.tensor(std_target, dtype=torch.float),
            "estacao": self.df.iloc[start_idx]["Estacao"]
        }

        if self.return_dates:
            sample["dates"] = out_df_window["Data e Hora"].values

        return sample


class Seq2SeqDataset(Dataset):
    """
    Dataset para modelos Seq2Seq (Básico e com Atenção).

    Prepara os dados em três partes:
    1. `encoder_input`: Sequência de entrada com todas as features.
    2. `decoder_input`: Sequência de entrada para o decoder, contendo o valor alvo
       deslocado (shifted) e as features exógenas futuras.
    3. `target_normalized`: A sequência alvo real que o modelo deve prever.

    A normalização é aplicada de forma semelhante ao LSTMDataset.
    """

    def __init__(self, df: pd.DataFrame, in_seq_len: int, out_seq_len: int, target_col: str,
                 return_dates: bool = False):
        super().__init__()
        self.in_seq_len = in_seq_len
        self.out_seq_len = out_seq_len
        self.target_col = target_col
        self.return_dates = return_dates

        self.df = df.dropna().reset_index(drop=True)
        if self.df.empty:
            raise ValueError("Dataset Error: DataFrame vazio após dropna inicial.")

        self.unique_stations = sorted(self.df["Estacao"].unique())
        if not self.unique_stations:
            raise ValueError("Dataset Error: Nenhuma estação encontrada.")

        self.station2idx = {st: i for i, st in enumerate(self.unique_stations)}
        self.num_stations = len(self.unique_stations)

        self.numeric_cols = [c for c in self.df.columns if
                             c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(self.df[c])]
        if not self.numeric_cols:
            raise ValueError("Dataset Error: Nenhuma coluna numérica encontrada.")
        if self.target_col not in self.numeric_cols:
            raise ValueError(f"Dataset Error: Target '{self.target_col}' não encontrado nas colunas numéricas.")

        self.target_idx_in_numeric = self.numeric_cols.index(self.target_col)

        self.series_indices = self._group_indices_by_station()
        self.sample_indices = self._create_window_indices()

        if not self.sample_indices:
            warnings.warn(
                f"Nenhum índice de amostra válido criado (in={in_seq_len}, out={out_seq_len}). O DataFrame pode ser muito pequeno.")

    def _group_indices_by_station(self) -> List[List[int]]:
        """Agrupa os índices do DataFrame por estação."""
        series_indices = []
        grouped = self.df.groupby("Estacao")
        min_len_needed = self.in_seq_len + self.out_seq_len
        for estacao in self.unique_stations:
            if estacao in grouped.groups:
                indices = grouped.get_group(estacao).index.tolist()
                if len(indices) >= min_len_needed:
                    series_indices.append(indices)
        return series_indices

    def _create_window_indices(self) -> List[int]:
        """Cria uma lista com os índices de início de cada janela válida."""
        windows_start_indices = []
        min_len_needed = self.in_seq_len + self.out_seq_len
        for indices_list in self.series_indices:
            num_possible_windows = len(indices_list) - min_len_needed + 1
            if num_possible_windows > 0:
                for i in range(num_possible_windows):
                    windows_start_indices.append(indices_list[i])
        return windows_start_indices

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if not self.sample_indices or idx >= len(self.sample_indices):
            raise IndexError("Índice fora do alcance.")

        start_idx = self.sample_indices[idx]
        encoder_end_idx = start_idx + self.in_seq_len
        decoder_end_idx = encoder_end_idx + self.out_seq_len

        encoder_df = self.df.iloc[start_idx:encoder_end_idx]
        decoder_df = self.df.iloc[encoder_end_idx:decoder_end_idx]

        # 1. Preparar entrada do Encoder
        X_encoder_numeric = encoder_df[self.numeric_cols].values.astype(np.float32)
        mean_X = X_encoder_numeric.mean(axis=0)
        std_X = X_encoder_numeric.std(axis=0) + 1e-6
        X_encoder_norm = (X_encoder_numeric - mean_X) / std_X

        station_idx = self.station2idx[encoder_df["Estacao"].iloc[0]]
        station_onehot_enc = np.zeros((self.in_seq_len, self.num_stations), dtype=np.float32)
        station_onehot_enc[:, station_idx] = 1.0
        encoder_input = np.concatenate([X_encoder_norm, station_onehot_enc], axis=1).astype(np.float32)

        # 2. Preparar o target
        y_values = decoder_df[self.target_col].values.astype(np.float32)
        mean_target = mean_X[self.target_idx_in_numeric]
        std_target = std_X[self.target_idx_in_numeric]
        target_normalized = (y_values - mean_target) / std_target

        # 3. Preparar entrada do Decoder
        # Features exógenas (todas as numéricas exceto o target)
        decoder_covariates_numeric = decoder_df[self.numeric_cols].values.astype(np.float32)
        decoder_covariates_norm = (decoder_covariates_numeric - mean_X) / std_X
        exog_features_norm = np.delete(decoder_covariates_norm, self.target_idx_in_numeric, axis=1)

        # One-hot da estação para o decoder
        station_onehot_dec = np.zeros((self.out_seq_len, self.num_stations), dtype=np.float32)
        station_onehot_dec[:, station_idx] = 1.0

        decoder_exog_input = np.concatenate([exog_features_norm, station_onehot_dec], axis=1)

        # Target deslocado (shifted target)
        shifted_target_norm = np.zeros((self.out_seq_len, 1), dtype=np.float32)
        # O primeiro passo do decoder recebe o último valor conhecido do target
        shifted_target_norm[0, 0] = X_encoder_norm[-1, self.target_idx_in_numeric]
        # Os passos seguintes recebem os valores verdadeiros anteriores (teacher forcing)
        shifted_target_norm[1:, 0] = target_normalized[:-1]

        decoder_input = np.concatenate([shifted_target_norm, decoder_exog_input], axis=1).astype(np.float32)

        sample = {
            "encoder_input": torch.tensor(encoder_input, dtype=torch.float),
            "decoder_input": torch.tensor(decoder_input, dtype=torch.float),
            "target_normalized": torch.tensor(target_normalized, dtype=torch.float),
            "mean_target": torch.tensor(mean_target, dtype=torch.float),
            "std_target": torch.tensor(std_target, dtype=torch.float),
            "estacao": encoder_df["Estacao"].iloc[0]
        }

        if self.return_dates:
            sample["dates"] = decoder_df["Data e Hora"].values

        return sample


def test_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Função 'collate' personalizada para o DataLoader de teste.

    Ela separa as colunas não-tensor (como 'dates' e 'estacao') antes de chamar
    o 'collate' padrão do PyTorch, e depois as adiciona de volta ao batch colado.
    """
    dates_list = [item.pop("dates", np.array([], dtype='datetime64[ns]')) for item in batch]
    estacoes_list = [item.pop("estacao", "desconhecida") for item in batch]

    collated_batch = default_collate(batch)

    collated_batch["dates"] = dates_list
    collated_batch["estacao"] = estacoes_list

    return collated_batch