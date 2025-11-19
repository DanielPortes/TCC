import torch
from torch.utils.data import Dataset, default_collate
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple

EPSILON = 1e-6  # Evita divisão por zero na normalização


class LSTMDataset(Dataset):
    def __init__(
            self,
            df: pd.DataFrame,
            in_seq_len: int,
            out_seq_len: int,
            target_col: str,
            station_stats: Dict[str, Tuple[np.ndarray, np.ndarray]],
            return_dates: bool = False,
            freq: str = "h"
    ):
        super().__init__()
        self.in_seq_len = in_seq_len
        self.out_seq_len = out_seq_len
        self.target_col = target_col
        self.return_dates = return_dates
        self.station_stats = station_stats
        self.freq = freq
        self.df = df.reset_index(drop=True)

        if "Data e Hora" not in self.df.columns:
            raise ValueError("Dataset requer coluna 'Data e Hora' para validação temporal.")
        self.df["Data e Hora"] = pd.to_datetime(self.df["Data e Hora"])

        if self.df.empty:
            raise ValueError("Dataset Error: DataFrame vazio.")

        self.unique_stations = sorted(self.df["Estacao"].unique())
        self.station2idx = {st: i for i, st in enumerate(self.unique_stations)}
        self.num_stations = len(self.unique_stations)

        # Identifica colunas numéricas
        numeric_candidates = [
            c for c in self.df.columns
            if c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(self.df[c])
        ]
        self.numeric_cols = sorted(numeric_candidates)
        self.target_idx_in_numeric = self.numeric_cols.index(self.target_col)

        self.sample_indices = self._create_valid_window_indices()
        if len(self.sample_indices) == 0:
            print("⚠️ AVISO: Nenhuma janela válida encontrada no Dataset.")

    def _create_valid_window_indices(self) -> List[int]:
        valid_indices = []
        total_window_size = self.in_seq_len + self.out_seq_len
        expected_delta = pd.Timedelta(1, unit=self.freq)

        grouped = self.df.groupby("Estacao")
        for estacao, group in grouped:
            indices = group.index.values
            dates = group["Data e Hora"].values

            if len(indices) < total_window_size:
                continue

            # Otimização Vetorizada para checar continuidade temporal
            # Verifica se dates[i + total] - dates[i] == expected_delta * total
            # Para simplificar e ser robusto a gaps, mantemos o loop ou usamos rolling windows
            # Manteremos o loop otimizado:
            possible_starts = range(len(indices) - total_window_size + 1)
            for start_i in possible_starts:
                end_i = start_i + total_window_size - 1
                # Checa apenas as pontas da janela para performance, assumindo que a imputação lidou com o miolo
                # Se quiser rigor total, deve checar o diff de toda a janela
                time_diff = pd.Timestamp(dates[end_i]) - pd.Timestamp(dates[start_i])
                expected_diff = expected_delta * (total_window_size - 1)

                if time_diff == expected_diff:
                    valid_indices.append(indices[start_i])

        return valid_indices

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        start_idx = self.sample_indices[idx]
        input_end_idx = start_idx + self.in_seq_len
        output_end_idx = input_end_idx + self.out_seq_len

        # Slicing direto do dataframe é lento, mas aceitável para esse volume
        # Conversão para numpy deve ser feita com cuidado com tipos
        in_df_window = self.df.iloc[start_idx:input_end_idx]
        out_df_window = self.df.iloc[input_end_idx:output_end_idx]

        station = self.df.iloc[start_idx]["Estacao"]
        mean_X, std_X = self.station_stats[station]

        # Normalização Segura (adicionando EPSILON)
        X_numeric = in_df_window[self.numeric_cols].values.astype(np.float32)
        X_numeric = np.nan_to_num(X_numeric, nan=0.0)  # Segurança extra
        X_norm = (X_numeric - mean_X) / (std_X + EPSILON)

        # One-Hot Station
        station_idx_val = self.station2idx[station]
        station_onehot = np.zeros((self.in_seq_len, self.num_stations), dtype=np.float32)
        station_onehot[:, station_idx_val] = 1.0

        # Concatena
        X_final = np.concatenate([X_norm, station_onehot], axis=1)

        # Target
        y_values = out_df_window[self.target_col].values.astype(np.float32)
        mean_target = mean_X[self.target_idx_in_numeric]
        std_target = std_X[self.target_idx_in_numeric]

        # Preenche NaNs no target com a média (caso raro após imputação)
        y_values = np.nan_to_num(y_values, nan=mean_target)
        Y_norm = (y_values - mean_target) / (std_target + EPSILON)

        sample = {
            "input": torch.from_numpy(X_final),
            "target_normalized": torch.from_numpy(Y_norm),
            "mean_target": torch.tensor(mean_target, dtype=torch.float),
            "std_target": torch.tensor(std_target, dtype=torch.float),
            "estacao": station
        }

        if self.return_dates:
            sample["dates"] = out_df_window["Data e Hora"].values

        return sample


class Seq2SeqDataset(LSTMDataset):
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        start_idx = self.sample_indices[idx]
        encoder_end_idx = start_idx + self.in_seq_len
        decoder_end_idx = encoder_end_idx + self.out_seq_len

        encoder_df = self.df.iloc[start_idx:encoder_end_idx]
        decoder_df = self.df.iloc[encoder_end_idx:decoder_end_idx]
        station = self.df.iloc[start_idx]["Estacao"]
        mean_X, std_X = self.station_stats[station]

        # --- ENCODER ---
        X_enc_num = encoder_df[self.numeric_cols].values.astype(np.float32)
        X_enc_num = np.nan_to_num(X_enc_num, nan=0.0)
        X_enc_norm = (X_enc_num - mean_X) / (std_X + EPSILON)

        station_idx = self.station2idx[station]
        station_onehot_enc = np.zeros((self.in_seq_len, self.num_stations), dtype=np.float32)
        station_onehot_enc[:, station_idx] = 1.0
        encoder_input = np.concatenate([X_enc_norm, station_onehot_enc], axis=1)

        # --- DECODER (Target & Exog) ---
        y_values = decoder_df[self.target_col].values.astype(np.float32)
        mean_target = mean_X[self.target_idx_in_numeric]
        std_target = std_X[self.target_idx_in_numeric]
        y_values = np.nan_to_num(y_values, nan=mean_target)
        target_normalized = (y_values - mean_target) / (std_target + EPSILON)

        # Exogenous features no decoder (todas numéricas exceto target)
        dec_cov_num = decoder_df[self.numeric_cols].values.astype(np.float32)
        dec_cov_num = np.nan_to_num(dec_cov_num, nan=0.0)
        dec_cov_norm = (dec_cov_num - mean_X) / (std_X + EPSILON)

        # Remove a coluna do target das features exógenas
        exog_features_norm = np.delete(dec_cov_norm, self.target_idx_in_numeric, axis=1)

        station_onehot_dec = np.zeros((self.out_seq_len, self.num_stations), dtype=np.float32)
        station_onehot_dec[:, station_idx] = 1.0

        decoder_exog_input = np.concatenate([exog_features_norm, station_onehot_dec], axis=1)

        # --- Teacher Forcing / Previous Step Input ---
        # O input do decoder no passo t é: [y_{t-1}, exog_t]
        # Para t=0, usamos o último valor do encoder
        shifted_target_norm = np.zeros((self.out_seq_len, 1), dtype=np.float32)
        shifted_target_norm[0, 0] = X_enc_norm[-1, self.target_idx_in_numeric]
        if self.out_seq_len > 1:
            shifted_target_norm[1:, 0] = target_normalized[:-1]

        decoder_input = np.concatenate([shifted_target_norm, decoder_exog_input], axis=1)

        sample = {
            "encoder_input": torch.from_numpy(encoder_input),
            "decoder_input": torch.from_numpy(decoder_input),
            "target_normalized": torch.from_numpy(target_normalized),
            "mean_target": torch.tensor(mean_target, dtype=torch.float),
            "std_target": torch.tensor(std_target, dtype=torch.float),
            "estacao": station
        }

        if self.return_dates:
            sample["dates"] = decoder_df["Data e Hora"].values

        return sample


def test_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    # Extrai campos não-tensor para evitar erro do default_collate
    dates_list = [item.pop("dates", np.array([], dtype='datetime64[ns]')) for item in batch]
    estacoes_list = [item.pop("estacao", "desconhecida") for item in batch]

    collated_batch = default_collate(batch)

    # Reanexa as listas
    collated_batch["dates"] = dates_list
    collated_batch["estacao"] = estacoes_list

    return collated_batch