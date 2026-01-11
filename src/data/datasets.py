import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional

EPSILON = 1e-6

class FastTensorDataset(Dataset):
    """
    Dataset otimizado que mantém todos os dados em memória (GPU).
    Refatorado para suportar indexação vetorial (batch-at-once).
    """
    def __init__(
            self,
            df: pd.DataFrame,
            in_seq_len: int,
            out_seq_len: int,
            target_col: str,
            station_stats: Dict[str, Tuple[np.ndarray, np.ndarray]],
            return_dates: bool = False,
            freq: str = "h",
            model_type: str = "lstm",
            device: str = "auto",
            fast_indexing: bool = False,
            return_station: bool = True
    ):
        super().__init__()
        device = str(device).lower()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda"):
            try:
                torch.empty(1, device=device)
            except Exception:
                device = "cpu"
        self.in_seq_len = in_seq_len
        self.out_seq_len = out_seq_len
        self.return_dates = return_dates
        self.return_station = bool(return_station)
        self.model_type = model_type
        self.device = device
        self.total_window = in_seq_len + out_seq_len
        self.fast_indexing = bool(fast_indexing)
        
        # 1. Preparação de Metadados
        if "Data e Hora" not in df.columns:
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index().rename(columns={'index': 'Data e Hora'})
            else:
                raise ValueError("Dataset requer coluna 'Data e Hora'.")

        if not pd.api.types.is_datetime64_any_dtype(df["Data e Hora"]):
             df["Data e Hora"] = pd.to_datetime(df["Data e Hora"])

        self.unique_stations = sorted(df["Estacao"].unique())
        self.station2idx = {st: i for i, st in enumerate(self.unique_stations)}
        self.num_stations = len(self.unique_stations)
        
        numeric_cols = sorted([
            c for c in df.columns
            if c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(df[c])
        ])
        
        if target_col not in numeric_cols:
             raise ValueError(f"Target column '{target_col}' not found")
             
        self.target_idx = numeric_cols.index(target_col)
        self.feature_dim = None
        
        # 2. Pré-processamento TOTAL em Tensors
        self.data_blocks = []
        self.indices = []
        self.station_names = []
        
        # Pre-calcular stats (CPU para normalizacao, GPU para treino)
        stats_cpu = {}
        stats_tensor = {}
        for st, (mean, std) in station_stats.items():
            mean_np = np.asarray(mean, dtype=np.float32)
            std_np = np.asarray(std, dtype=np.float32)
            stats_cpu[st] = (mean_np, std_np)
            stats_tensor[st] = (
                torch.tensor(mean_np, dtype=torch.float32, device=self.device),
                torch.tensor(std_np, dtype=torch.float32, device=self.device)
            )

        block_offset = 0
        mean_targets = []
        std_targets = []
        
        for estacao, group in df.groupby("Estacao"):
            group = group.sort_values("Data e Hora")
            group_dates = group["Data e Hora"].values
            
            numeric_data = group[numeric_cols].values.astype(np.float32)
            numeric_data = np.nan_to_num(numeric_data, nan=0.0)
            
            mean_np, std_np = stats_cpu[estacao]
            norm_data = (numeric_data - mean_np) / (std_np + EPSILON)

            mean_t, std_t = stats_tensor[estacao]
            
            station_id = self.station2idx[estacao]
            station_vec = np.zeros((len(norm_data), self.num_stations), dtype=np.float32)
            station_vec[:, station_id] = 1.0
            
            full_block = np.concatenate([norm_data, station_vec], axis=1)
            if self.feature_dim is None:
                self.feature_dim = full_block.shape[1]
            
            self.data_blocks.append({
                "data": torch.from_numpy(full_block).to(self.device),
                "dates": group_dates,
                "station_name": estacao
            })
            self.station_names.append(estacao)
            mean_targets.append(mean_t[self.target_idx])
            std_targets.append(std_t[self.target_idx])
            
            n_samples = len(group)
            if n_samples < self.total_window:
                block_offset += 1
                continue
            
            dates_ns = group_dates.astype('datetime64[ns]').astype(np.int64)
            freq_ns = 3600 * 1_000_000_000 # 1h
            expected_delta = freq_ns * (self.total_window - 1)
            
            valid_starts = np.arange(n_samples - self.total_window + 1)
            mask = (dates_ns[valid_starts + self.total_window - 1] - dates_ns[valid_starts] == expected_delta)
            valid_starts = valid_starts[mask]
            
            if valid_starts.size > 0:
                indices_block = np.column_stack((
                    np.full(valid_starts.shape[0], block_offset, dtype=np.int64),
                    valid_starts.astype(np.int64)
                ))
                self.indices.append(indices_block)
            block_offset += 1

        self.indices = torch.tensor(np.concatenate(self.indices), dtype=torch.long) if self.indices else torch.empty((0, 2), dtype=torch.long)
        self.mean_targets = torch.stack(mean_targets).to(self.device) if mean_targets else torch.empty((0,), dtype=torch.float32, device=self.device)
        self.std_targets = torch.stack(std_targets).to(self.device) if std_targets else torch.empty((0,), dtype=torch.float32, device=self.device)
        if self.feature_dim is None:
            self.feature_dim = self.num_stations

        self._window_offsets = torch.arange(self.total_window, device=self.device)
        if self.feature_dim > 1:
            exog_indices = [i for i in range(self.feature_dim) if i != self.target_idx]
        else:
            exog_indices = []
        self._exog_indices = torch.tensor(exog_indices, dtype=torch.long, device=self.device)

    def __len__(self) -> int:
        return self.indices.shape[0]

    def _gather_windows(self, block_id: int, start_positions: torch.Tensor) -> torch.Tensor:
        data = self.data_blocks[block_id]["data"]
        if start_positions.device != data.device:
            start_positions = start_positions.to(data.device, non_blocking=True)
        idx = start_positions[:, None] + self._window_offsets
        flat = data.index_select(0, idx.reshape(-1))
        return flat.view(start_positions.shape[0], self.total_window, data.shape[1])

    def get_batch(self, batch_indices: torch.Tensor) -> Dict[str, Any]:
        """
        Otimização Core: Extrai um batch inteiro de uma vez usando indexação avançada.
        """
        if not isinstance(batch_indices, torch.Tensor):
            batch_indices = torch.tensor(batch_indices, dtype=torch.long)
        if batch_indices.device.type != "cpu":
            batch_indices = batch_indices.cpu()

        selected_indices = self.indices[batch_indices]
        block_ids = selected_indices[:, 0]
        start_positions = selected_indices[:, 1]

        batch_size = start_positions.shape[0]
        device = self.device
        dtype = self.data_blocks[0]["data"].dtype if self.data_blocks else torch.float32
        encoder_input = torch.empty((batch_size, self.in_seq_len, self.feature_dim), device=device, dtype=dtype)
        target = torch.empty((batch_size, self.out_seq_len), device=device, dtype=dtype)
        decoder_input = None
        if self.model_type == "seq2seq":
            decoder_input = torch.empty((batch_size, self.out_seq_len, self.feature_dim), device=device, dtype=dtype)

        unique_blocks = torch.unique(block_ids)
        unique_blocks_list = unique_blocks.tolist()
        for block_id in unique_blocks_list:
            block_mask = block_ids == block_id
            batch_positions = torch.nonzero(block_mask, as_tuple=False).squeeze(1)
            block_starts = start_positions[block_mask]
            windows = self._gather_windows(block_id, block_starts)

            enc = windows[:, :self.in_seq_len, :]
            tar = windows[:, self.in_seq_len:self.in_seq_len + self.out_seq_len, self.target_idx]
            encoder_input[batch_positions] = enc
            target[batch_positions] = tar

            if self.model_type == "seq2seq":
                future_block = windows[:, self.in_seq_len:self.in_seq_len + self.out_seq_len, :]
                if self._exog_indices.numel() > 0:
                    exog = future_block.index_select(2, self._exog_indices)
                else:
                    exog = future_block[:, :, :0]
                last_val_enc = enc[:, -1, self.target_idx]
                if self.out_seq_len > 1:
                    shifted = torch.cat([last_val_enc.unsqueeze(1), tar[:, :-1]], dim=1)
                else:
                    shifted = last_val_enc.unsqueeze(1)
                decoder_input[batch_positions] = torch.cat([shifted.unsqueeze(2), exog], dim=2)

        block_ids_device = block_ids.to(device, non_blocking=True)
        res = {
            "target_normalized": target,
            "mean_target": self.mean_targets.index_select(0, block_ids_device),
            "std_target": self.std_targets.index_select(0, block_ids_device)
        }
        
        if self.model_type == "lstm":
            res["input"] = encoder_input
        else:
            res["encoder_input"] = encoder_input
            res["decoder_input"] = decoder_input

        if self.return_dates:
            dates_out = np.empty((batch_size, self.out_seq_len), dtype="datetime64[ns]")
            estacao_out = np.empty((batch_size,), dtype=object)
            for block_id in unique_blocks_list:
                block_mask = block_ids == block_id
                batch_positions = torch.nonzero(block_mask, as_tuple=False).squeeze(1).cpu().numpy()
                block_starts = start_positions[block_mask].cpu().numpy()
                date_idx = block_starts[:, None] + np.arange(self.out_seq_len) + self.in_seq_len
                dates = self.data_blocks[block_id]["dates"]
                dates_out[batch_positions] = dates[date_idx]
                estacao_out[batch_positions] = self.data_blocks[block_id]["station_name"]
            res["dates"] = list(dates_out)
            res["estacao"] = list(estacao_out)
        elif self.return_station:
            estacao_out = [self.station_names[int(idx)] for idx in block_ids.cpu().tolist()]
            res["estacao"] = estacao_out

        return res

    def __getitem__(self, idx):
        # Se receber uma lista ou tensor, assume que é um batch (BatchSampler)
        if isinstance(idx, (list, torch.Tensor, np.ndarray)):
            if isinstance(idx, list):
                idx = torch.tensor(idx, dtype=torch.long)
            return self.get_batch(idx)

        if self.fast_indexing:
            return int(idx)

        # Se receber um inteiro, retorna um dicionário de tensores sem dimensão de batch
        # O DataLoader do Lightning irá adicionar a dimensão de batch.
        # Para evitar o erro "got 4D instead", retornamos o item 0 do get_batch.
        batch = self.get_batch(torch.tensor([idx]))
        squeezed = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                squeezed[k] = v.squeeze(0)
            elif isinstance(v, np.ndarray):
                squeezed[k] = v[0] if v.shape and v.shape[0] == 1 else v
            elif isinstance(v, list):
                squeezed[k] = v[0] if len(v) == 1 else v
            else:
                squeezed[k] = v
        return squeezed

    def __getitems__(self, indices):
        return self.get_batch(indices)

class LSTMDataset(FastTensorDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, model_type="lstm")

class Seq2SeqDataset(FastTensorDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, model_type="seq2seq")

def test_collate_fn(batch):
    # Simplificado para manter tudo no device
    return torch.utils.data.dataloader.default_collate(batch)

def fast_collate_fn(batch):
    if isinstance(batch, dict):
        return batch
    return torch.utils.data.dataloader.default_collate(batch)


def make_fast_collate_fn(dataset: FastTensorDataset):
    def _fast_collate(batch):
        if isinstance(batch, dict):
            return batch
        if not batch:
            return batch
        first = batch[0]
        if isinstance(first, (int, np.integer)):
            return dataset.get_batch(torch.tensor(batch, dtype=torch.long))
        if torch.is_tensor(first) and first.dim() == 0:
            return dataset.get_batch(torch.stack(batch).long())
        return torch.utils.data.dataloader.default_collate(batch)
    return _fast_collate
