## File: src/data/datasets.py

import torch
from torch.utils.data import Dataset, default_collate
import numpy as np
import pandas as pd
import warnings
from typing import Dict, Any, List

class LSTMDataset(Dataset):
    """
    Dataset PyTorch para modelos LSTM (direto e recursivo).
    Cria janelas de entrada e saída e aplica normalização por janela.
    """
    def __init__(self, df: pd.DataFrame, in_seq_len: int, out_seq_len: int, target_col: str,
                 return_dates: bool = False):
        super().__init__()
        self.in_seq_len = in_seq_len
        self.out_seq_len = out_seq_len
        self.target_col = target_col
        self.return_dates = return_dates

        # Garante que não há NaNs no dataset que será usado para criar as janelas
        self.df = df.dropna().reset_index(drop=True)
        if self.df.empty:
            raise ValueError("Dataset Error: DataFrame vazio após dropna inicial.")

        # Mapeamento de estações para one-hot encoding
        self.unique_stations = sorted(self.df["Estacao"].unique())
        if not self.unique_stations:
            raise ValueError("Dataset Error: Nenhuma estação encontrada.")
        self.station2idx = {st: i for i, st in enumerate(self.unique_stations)}
        self.num_stations = len(self.unique_stations)

        # Identifica colunas numéricas e a posição do alvo
        self.numeric_cols = [c for c in self.df.columns if
                             c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(self.df[c])]
        if not self.numeric_cols:
            raise ValueError("Dataset Error: Nenhuma coluna numérica encontrada.")
        if self.target_col not in self.numeric_cols:
            raise ValueError(f"Dataset Error: Target '{self.target_col}' não encontrado nas colunas numéricas.")
        self.target_idx_in_numeric = self.numeric_cols.index(self.target_col)

        # Cria os índices das janelas de amostragem, garantindo que não cruzem estações
        self.series_indices = self._group_indices_by_station()
        self.sample_indices = self._create_window_indices()
        if not self.sample_indices:
            warnings.warn(
                f"Nenhum índice de amostra válido criado (in={in_seq_len}, out={out_seq_len}). O DataFrame pode ser muito pequeno.")

    def _group_indices_by_station(self) -> List[List[int]]:
        """Agrupa os índices do DataFrame por estação para evitar que as janelas se misturem."""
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
        """Cria uma lista de todos os índices de início de janela válidos."""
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

        # Define os limites da janela de entrada e saída
        start_idx = self.sample_indices[idx]
        input_end_idx = start_idx + self.in_seq_len
        output_end_idx = input_end_idx + self.out_seq_len

        # Extrai os dados
        in_df_window = self.df.iloc[start_idx:input_end_idx]
        out_df_window = self.df.iloc[input_end_idx:output_end_idx]

        # Normalização por janela (calculada apenas na janela de entrada)
        X_numeric = in_df_window[self.numeric_cols].values.astype(np.float32)
        mean_X = X_numeric.mean(axis=0)
        std_X = X_numeric.std(axis=0) + 1e-6  # Evita divisão por zero
        X_norm = (X_numeric - mean_X) / std_X

        # One-hot encoding da estação
        station_idx_val = self.station2idx[self.df.iloc[start_idx]["Estacao"]]
        station_onehot = np.zeros((self.in_seq_len, self.num_stations), dtype=np.float32)
        station_onehot[:, station_idx_val] = 1.0

        # Concatena features numéricas normalizadas e one-hot encoding
        X_final = np.concatenate([X_norm, station_onehot], axis=1).astype(np.float32)

        # Prepara o alvo (normalizado com a média/std da janela de entrada)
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


class Seq2SeqDataset(LSTMDataset):
    """
    Dataset PyTorch para modelos Seq2Seq.
    Herda de LSTMDataset e adapta o __getitem__ para criar inputs de encoder e decoder.
    """
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if not self.sample_indices or idx >= len(self.sample_indices):
            raise IndexError("Índice fora do alcance.")

        # Define os limites das janelas do encoder e decoder
        start_idx = self.sample_indices[idx]
        encoder_end_idx = start_idx + self.in_seq_len
        decoder_end_idx = encoder_end_idx + self.out_seq_len

        encoder_df = self.df.iloc[start_idx:encoder_end_idx]
        decoder_df = self.df.iloc[encoder_end_idx:decoder_end_idx]

        # Normalização (calculada apenas na janela do encoder)
        X_encoder_numeric = encoder_df[self.numeric_cols].values.astype(np.float32)
        mean_X = X_encoder_numeric.mean(axis=0)
        std_X = X_encoder_numeric.std(axis=0) + 1e-6
        X_encoder_norm = (X_encoder_numeric - mean_X) / std_X

        # --- Preparação do Input do Encoder ---
        station_idx = self.station2idx[encoder_df["Estacao"].iloc[0]]
        station_onehot_enc = np.zeros((self.in_seq_len, self.num_stations), dtype=np.float32)
        station_onehot_enc[:, station_idx] = 1.0
        encoder_input = np.concatenate([X_encoder_norm, station_onehot_enc], axis=1).astype(np.float32)

        # --- Preparação do Alvo e Input do Decoder ---
        y_values = decoder_df[self.target_col].values.astype(np.float32)
        mean_target = mean_X[self.target_idx_in_numeric]
        std_target = std_X[self.target_idx_in_numeric]
        target_normalized = (y_values - mean_target) / std_target

        # Features exógenas para o decoder (normalizadas com a média/std do encoder)
        decoder_covariates_numeric = decoder_df[self.numeric_cols].values.astype(np.float32)
        decoder_covariates_norm = (decoder_covariates_numeric - mean_X) / std_X
        exog_features_norm = np.delete(decoder_covariates_norm, self.target_idx_in_numeric, axis=1)

        station_onehot_dec = np.zeros((self.out_seq_len, self.num_stations), dtype=np.float32)
        station_onehot_dec[:, station_idx] = 1.0
        decoder_exog_input = np.concatenate([exog_features_norm, station_onehot_dec], axis=1)

        # Cria o alvo deslocado (shifted target) para o input do decoder
        shifted_target_norm = np.zeros((self.out_seq_len, 1), dtype=np.float32)
        # O primeiro passo do decoder recebe o último valor conhecido do encoder
        shifted_target_norm[0, 0] = X_encoder_norm[-1, self.target_idx_in_numeric]
        # Os passos seguintes recebem o alvo real do passo anterior (teacher forcing)
        shifted_target_norm[1:, 0] = target_normalized[:-1]

        # Concatena o alvo deslocado com as features exógenas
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
    Função de 'collate' customizada para o DataLoader de teste.
    Ela lida com campos não-tensoriais (datas e estações) que não podem
    ser empilhados pelo `default_collate` do PyTorch.
    """
    # Separa os campos não-tensoriais
    dates_list = [item.pop("dates", np.array([], dtype='datetime64[ns]')) for item in batch]
    estacoes_list = [item.pop("estacao", "desconhecida") for item in batch]

    # Usa o collate padrão para todos os tensores restantes
    collated_batch = default_collate(batch)

    # Adiciona os campos não-tensoriais de volta como listas
    collated_batch["dates"] = dates_list
    collated_batch["estacao"] = estacoes_list

    return collated_batch