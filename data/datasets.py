"""
Módulo contendo as classes de Dataset do PyTorch para os modelos de previsão.

Este arquivo define:
- LSTMDataset: Para modelos que usam uma única entrada para prever a saída
  (ex: LSTM Recursivo, LSTM Direto).
- Seq2SeqDataset: Para modelos com arquitetura Encoder-Decoder, que requerem
  entradas separadas para o encoder e o decoder.
- test_collate_fn: Uma função collate customizada para o dataloader de teste,
  que preserva as datas e nomes de estação para avaliação.
"""
import torch
from torch.utils.data import Dataset, default_collate
import numpy as np
import pandas as pd


class LSTMDataset(Dataset):
    """
    Dataset para modelos LSTM (Recursivo e Direto).

    Cria janelas de entrada (X) e saída (Y) a partir de um DataFrame.
    Aplica normalização local (por janela) e one-hot encoding para as estações.
    """

    def __init__(self, df, in_seq_len, out_seq_len, target_col, return_dates=False):
        super().__init__()
        self.in_seq_len = in_seq_len
        self.out_seq_len = out_seq_len
        self.target_col = target_col
        self.return_dates = return_dates

        # Garante que não há NaNs que possam quebrar o janelamento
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

        # Cria listas de índices contíguos para cada estação
        self.series_indices = []
        grouped = self.df.groupby("Estacao")
        min_len_needed = self.in_seq_len + self.out_seq_len
        for estacao in self.unique_stations:
            if estacao in grouped.groups:
                indices = grouped.get_group(estacao).index.tolist()
                if len(indices) >= min_len_needed:
                    self.series_indices.append(indices)

        # Gera os índices de início para cada amostra válida
        self.sample_indices = self._create_window_indices()
        if not self.sample_indices:
            print(f"Dataset Warning: Nenhum índice de amostra válido criado (in={in_seq_len}, out={out_seq_len}).")

    def _create_window_indices(self):
        windows_start_indices = []
        min_len_needed = self.in_seq_len + self.out_seq_len
        for indices_list in self.series_indices:
            num_possible_windows = len(indices_list) - min_len_needed + 1
            if num_possible_windows > 0:
                for i in range(num_possible_windows):
                    windows_start_indices.append(indices_list[i])
        return windows_start_indices

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, idx):
        if not self.sample_indices or idx >= len(self.sample_indices):
            raise IndexError("Índice fora do alcance.")

        start_idx = self.sample_indices[idx]
        input_end_idx = start_idx + self.in_seq_len
        output_end_idx = input_end_idx + self.out_seq_len

        in_df_window = self.df.iloc[start_idx:input_end_idx]
        out_df_window = self.df.iloc[input_end_idx:output_end_idx]

        # Normalização local baseada na janela de entrada
        X_numeric = in_df_window[self.numeric_cols].values.astype(np.float32)
        mean_X = X_numeric.mean(axis=0)
        std_X = X_numeric.std(axis=0) + 1e-6  # Epsilon para evitar divisão por zero
        X_norm = (X_numeric - mean_X) / std_X

        # One-hot encoding da estação
        station_idx_val = self.station2idx[self.df.iloc[start_idx]["Estacao"]]
        station_onehot = np.zeros((self.in_seq_len, self.num_stations), dtype=np.float32)
        station_onehot[:, station_idx_val] = 1.0

        # Input final para o modelo
        X_final = np.concatenate([X_norm, station_onehot], axis=1).astype(np.float32)

        # Target normalizado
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
    Dataset para modelos Encoder-Decoder (Básico, com Atenção, etc.).

    Cria três tensores principais:
    1. `encoder_input`: Features históricas para o encoder.
    2. `decoder_input`: Inputs para o decoder, contendo o target deslocado
       (para teacher forcing) e features exógenas futuras.
    3. `target_normalized`: A sequência real que o modelo deve prever.
    """

    def __init__(self, df, in_seq_len, out_seq_len, target_col, return_dates=False):
        super().__init__()
        # A lógica de inicialização é idêntica à do LSTMDataset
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
        self.series_indices = []
        grouped = self.df.groupby("Estacao")
        min_len_needed = self.in_seq_len + self.out_seq_len
        for estacao in self.unique_stations:
            if estacao in grouped.groups:
                indices = grouped.get_group(estacao).index.tolist()
                if len(indices) >= min_len_needed:
                    self.series_indices.append(indices)
        self.sample_indices = self._create_window_indices()
        if not self.sample_indices:
            print(f"Dataset Warning: Nenhum índice de amostra válido criado (in={in_seq_len}, out={out_seq_len}).")

    def _create_window_indices(self):
        windows_start_indices = []
        min_len_needed = self.in_seq_len + self.out_seq_len
        for indices_list in self.series_indices:
            num_possible_windows = len(indices_list) - min_len_needed + 1
            if num_possible_windows > 0:
                for i in range(num_possible_windows):
                    windows_start_indices.append(indices_list[i])
        return windows_start_indices

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, idx):
        if not self.sample_indices or idx >= len(self.sample_indices):
            raise IndexError("Índice fora do alcance.")

        start_idx = self.sample_indices[idx]
        encoder_end_idx = start_idx + self.in_seq_len
        decoder_end_idx = encoder_end_idx + self.out_seq_len

        encoder_df = self.df.iloc[start_idx:encoder_end_idx]
        decoder_df = self.df.iloc[encoder_end_idx:decoder_end_idx]

        # 1. Estatísticas de Normalização (da janela do encoder)
        X_encoder_numeric = encoder_df[self.numeric_cols].values.astype(np.float32)
        mean_X = X_encoder_numeric.mean(axis=0)
        std_X = X_encoder_numeric.std(axis=0) + 1e-6

        # 2. Preparar Encoder Input
        X_encoder_norm = (X_encoder_numeric - mean_X) / std_X
        station_idx = self.station2idx[encoder_df["Estacao"].iloc[0]]
        station_onehot_enc = np.zeros((self.in_seq_len, self.num_stations), dtype=np.float32)
        station_onehot_enc[:, station_idx] = 1.0
        encoder_input = np.concatenate([X_encoder_norm, station_onehot_enc], axis=1).astype(np.float32)

        # 3. Preparar Target (saída real do decoder)
        y_values = decoder_df[self.target_col].values.astype(np.float32)
        mean_target = mean_X[self.target_idx_in_numeric]
        std_target = std_X[self.target_idx_in_numeric]
        target_normalized = (y_values - mean_target) / std_target

        # 4. Preparar Decoder Input
        # Começa com as features exógenas futuras e o target deslocado

        # 4a. Features exógenas futuras (normalizadas com stats do encoder)
        decoder_covariates_numeric = decoder_df[self.numeric_cols].values.astype(np.float32)
        decoder_covariates_norm = (decoder_covariates_numeric - mean_X) / std_X
        station_onehot_dec = np.zeros((self.out_seq_len, self.num_stations), dtype=np.float32)
        station_onehot_dec[:, station_idx] = 1.0

        # Remove a coluna do target das covariáveis
        exog_features_norm = np.delete(decoder_covariates_norm, self.target_idx_in_numeric, axis=1)
        decoder_exog_input = np.concatenate([exog_features_norm, station_onehot_dec], axis=1)

        # 4b. Target deslocado para Teacher Forcing
        shifted_target_norm = np.zeros((self.out_seq_len, 1), dtype=np.float32)
        # O primeiro input do decoder é o último target conhecido do encoder (<SOS> token)
        shifted_target_norm[0, 0] = X_encoder_norm[-1, self.target_idx_in_numeric]
        # Os inputs seguintes são os targets reais da sequência de saída, deslocados
        shifted_target_norm[1:, 0] = target_normalized[:-1]

        # 4c. Input final do decoder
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


def test_collate_fn(batch):
    """
    Função collate para o DataLoader de teste.
    Preserva 'dates' e 'estacao' como listas no batch final.
    """
    # Remove 'dates' e 'estacao' para que o default_collate funcione
    dates_list = [item.pop("dates", np.array([], dtype='datetime64[ns]')) for item in batch]
    estacoes_list = [item.pop("estacao", "desconhecida") for item in batch]

    # Collate padrão para os tensores restantes
    collated_batch = default_collate(batch)

    # Adiciona as listas de volta ao batch
    collated_batch["dates"] = dates_list
    collated_batch["estacao"] = estacoes_list
    return collated_batch