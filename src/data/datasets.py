import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from collections import Counter

EPSILON = 1e-6
STRICT_KNOWN_FUTURE_PREFIXES = ("sin_", "cos_")
STRICT_KNOWN_FUTURE_SUFFIXES = ("_proxy_exante", "_trend_exante")

def _normalize_list(value: Optional[List[str]]) -> Optional[List[str]]:
    if value is None:
        return None
    return list(value)


def _matches_allowlist(col: str, allow_prefixes: List[str], allow_exact: List[str]) -> bool:
    if col in allow_exact:
        return True
    return any(col.startswith(prefix) for prefix in allow_prefixes)


def is_target_derived_feature(col: str, target_col: str) -> bool:
    return (
        col == target_col
        or col.startswith(f"{target_col}_")
        or col.startswith(f"{target_col}__")
    )


def is_strict_known_future_feature(col: str) -> bool:
    if col.endswith("__miss"):
        return False
    return col.startswith(STRICT_KNOWN_FUTURE_PREFIXES) or col.endswith(STRICT_KNOWN_FUTURE_SUFFIXES)


def resolve_known_future_feature_indices(
        numeric_cols: List[str],
        target_col: str,
        num_stations: int,
        known_future_mode: str = "strict_causal",
        known_future_allowlist_prefixes: Optional[List[str]] = None,
        known_future_allowlist_exact: Optional[List[str]] = None,
        known_future_exclude_prefixes: Optional[List[str]] = None,
) -> List[int]:
    mode = str(known_future_mode or "strict_causal").lower().strip()
    allow_prefixes = _normalize_list(known_future_allowlist_prefixes) or []
    allow_exact = _normalize_list(known_future_allowlist_exact) or []
    exclude_prefixes = _normalize_list(known_future_exclude_prefixes) or []

    known_future_indices = []
    for i, col in enumerate(numeric_cols):
        if is_target_derived_feature(col, target_col):
            continue
        if any(col.startswith(prefix) for prefix in exclude_prefixes):
            continue
        if mode in {"all_non_target", "oracle", "oracle_future"}:
            known_future_indices.append(i)
            continue
        if is_strict_known_future_feature(col) or _matches_allowlist(col, allow_prefixes, allow_exact):
            known_future_indices.append(i)

    station_start = len(numeric_cols)
    station_end = station_start + max(0, int(num_stations))
    known_future_indices.extend(range(station_start, station_end))
    return known_future_indices


def resolve_decoder_exog_indices(
        numeric_cols: List[str],
        target_col: str,
        num_stations: int,
        decoder_exog_allowlist_prefixes: Optional[List[str]] = None,
        decoder_exog_allowlist_exact: Optional[List[str]] = None,
        decoder_exog_exclude_prefixes: Optional[List[str]] = None,
        decoder_exog_mode: str = "default",
        known_future_mode: str = "strict_causal",
) -> List[int]:
    mode = str(decoder_exog_mode or "default").lower().strip()
    allow_prefixes = _normalize_list(decoder_exog_allowlist_prefixes)
    allow_exact = _normalize_list(decoder_exog_allowlist_exact)
    exclude_prefixes = _normalize_list(decoder_exog_exclude_prefixes) or []

    use_allowlist = (allow_prefixes is not None) or (allow_exact is not None)
    if allow_prefixes is None:
        allow_prefixes = []
    if allow_exact is None:
        allow_exact = []

    if target_col not in numeric_cols:
        raise ValueError(f"Target column '{target_col}' not found in numeric_cols")
    target_idx = numeric_cols.index(target_col)

    numeric_candidate_indices = list(range(len(numeric_cols)))
    if mode == "known_future":
        numeric_candidate_indices = [
            idx
            for idx in resolve_known_future_feature_indices(
                numeric_cols,
                target_col,
                0,
                known_future_mode=known_future_mode,
                known_future_allowlist_prefixes=allow_prefixes,
                known_future_allowlist_exact=allow_exact,
                known_future_exclude_prefixes=exclude_prefixes,
            )
            if idx < len(numeric_cols)
        ]

    exog_indices = []
    for i in numeric_candidate_indices:
        col = numeric_cols[i]
        if i == target_idx:
            continue
        if use_allowlist and not _matches_allowlist(col, allow_prefixes, allow_exact):
            continue
        if any(col.startswith(prefix) for prefix in exclude_prefixes):
            continue
        exog_indices.append(i)

    station_start = len(numeric_cols)
    station_end = station_start + num_stations
    exog_indices.extend(range(station_start, station_end))
    return exog_indices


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
            return_station: bool = True,
            decoder_exog_exclude_prefixes: Optional[List[str]] = None,
            decoder_exog_allowlist_prefixes: Optional[List[str]] = None,
            decoder_exog_allowlist_exact: Optional[List[str]] = None,
            decoder_exog_mode: str = "default",
            include_station_features: bool = True,
            return_full_target: bool = False,
            full_target_indices: Optional[List[int]] = None,
            return_time_features: bool = False,
            return_future_inputs: bool = False,
            known_future_mode: str = "strict_causal",
            known_future_allowlist_prefixes: Optional[List[str]] = None,
            known_future_allowlist_exact: Optional[List[str]] = None,
            known_future_exclude_prefixes: Optional[List[str]] = None,
            window_stride: int = 1,
            return_encoder_target_observed_mask: bool = False,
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
        self.include_station_features = bool(include_station_features)
        self.return_full_target = bool(return_full_target)
        self.return_time_features = bool(return_time_features)
        self.return_future_inputs = bool(return_future_inputs)
        self.return_encoder_target_observed_mask = bool(return_encoder_target_observed_mask)
        self.total_window = in_seq_len + out_seq_len
        self.fast_indexing = bool(fast_indexing)
        self.window_stride = max(1, int(window_stride))
        try:
            self.freq_ns = pd.tseries.frequencies.to_offset(freq).nanos
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid dataset freq={freq!r}") from exc
        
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
        self.numeric_cols = numeric_cols
        
        if target_col not in numeric_cols:
             raise ValueError(f"Target column '{target_col}' not found")
             
        self.target_idx = numeric_cols.index(target_col)
        self.target_missing_col = f"{target_col}__miss" if f"{target_col}__miss" in df.columns else None
        self.feature_dim = None
        self.num_numeric = len(numeric_cols)
        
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
        mean_features = []
        std_features = []
        
        for estacao, group in df.groupby("Estacao"):
            group = group.sort_values("Data e Hora")
            group_dates = group["Data e Hora"].values
            target_missing = (
                group[self.target_missing_col].values.astype(np.float32)
                if self.target_missing_col and self.target_missing_col in group.columns
                else np.zeros(len(group), dtype=np.float32)
            )
            
            numeric_data = group[numeric_cols].values.astype(np.float32)
            numeric_data = np.nan_to_num(numeric_data, nan=0.0)
            
            mean_np, std_np = stats_cpu[estacao]
            norm_data = (numeric_data - mean_np) / (std_np + EPSILON)

            mean_t, std_t = stats_tensor[estacao]
            
            if self.include_station_features:
                station_id = self.station2idx[estacao]
                station_vec = np.zeros((len(norm_data), self.num_stations), dtype=np.float32)
                station_vec[:, station_id] = 1.0
                full_block = np.concatenate([norm_data, station_vec], axis=1)
            else:
                full_block = norm_data
            if self.feature_dim is None:
                self.feature_dim = full_block.shape[1]
            
            block_data = {
                "data": torch.from_numpy(full_block).to(self.device),
                "dates": group_dates,
                "station_name": estacao,
                "target_missing": torch.from_numpy(target_missing).to(self.device),
            }
            if self.return_full_target:
                block_data["numeric_raw"] = torch.from_numpy(numeric_data).to(self.device)
            
            if self.return_time_features:
                dt_series = group["Data e Hora"].dt
                # Order: Month, Day, Weekday, Hour, Minute
                # Month: 1-12
                # Day: 1-31
                # Weekday: 0-6
                # Hour: 0-23
                # Minute: 0-59 (usually 0 for hourly)
                time_feats = np.column_stack([
                    dt_series.month.values,
                    dt_series.day.values,
                    dt_series.weekday.values,
                    dt_series.hour.values,
                    dt_series.minute.values
                ]).astype(np.int64)
                block_data["time_features"] = torch.from_numpy(time_feats).to(self.device)

            self.data_blocks.append(block_data)
            self.station_names.append(estacao)
            mean_targets.append(mean_t[self.target_idx])
            std_targets.append(std_t[self.target_idx])
            mean_features.append(mean_t)
            std_features.append(std_t)
            
            n_samples = len(group)
            if n_samples < self.total_window:
                block_offset += 1
                continue
            
            dates_ns = group_dates.astype('datetime64[ns]').astype(np.int64)
            expected_delta = self.freq_ns * (self.total_window - 1)
            
            valid_starts = np.arange(n_samples - self.total_window + 1)
            mask = (dates_ns[valid_starts + self.total_window - 1] - dates_ns[valid_starts] == expected_delta)
            valid_starts = valid_starts[mask]
            if self.window_stride > 1:
                valid_starts = valid_starts[::self.window_stride]
            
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
        self.mean_features = torch.stack(mean_features).to(self.device) if mean_features else torch.empty((0, self.num_numeric), dtype=torch.float32, device=self.device)
        self.std_features = torch.stack(std_features).to(self.device) if std_features else torch.empty((0, self.num_numeric), dtype=torch.float32, device=self.device)
        if self.feature_dim is None:
            self.feature_dim = self.num_stations

        self._window_offsets = torch.arange(self.total_window, device=self.device)
        exog_indices = resolve_decoder_exog_indices(
            self.numeric_cols,
            target_col,
            self.num_stations,
            decoder_exog_allowlist_prefixes=decoder_exog_allowlist_prefixes,
            decoder_exog_allowlist_exact=decoder_exog_allowlist_exact,
            decoder_exog_exclude_prefixes=decoder_exog_exclude_prefixes,
            decoder_exog_mode=decoder_exog_mode,
            known_future_mode=known_future_mode,
        )
        self._exog_indices = torch.tensor(exog_indices, dtype=torch.long, device=self.device)
        known_future_indices = resolve_known_future_feature_indices(
            self.numeric_cols,
            target_col,
            self.num_stations if self.include_station_features else 0,
            known_future_mode=known_future_mode,
            known_future_allowlist_prefixes=known_future_allowlist_prefixes,
            known_future_allowlist_exact=known_future_allowlist_exact,
            known_future_exclude_prefixes=known_future_exclude_prefixes,
        )
        self._known_future_indices = torch.tensor(known_future_indices, dtype=torch.long, device=self.device)
        self._known_future_mask = torch.zeros(self.feature_dim, dtype=torch.bool, device=self.device)
        if self._known_future_indices.numel() > 0:
            self._known_future_mask[self._known_future_indices] = True
        if full_target_indices is None:
            full_target_indices = list(range(self.num_numeric))
        full_target_indices = [int(idx) for idx in full_target_indices]
        self._full_target_indices = torch.tensor(full_target_indices, dtype=torch.long, device=self.device)
        full_target_missing_indices = []
        for idx in full_target_indices:
            col = self.numeric_cols[int(idx)]
            missing_col = f"{col}__miss"
            full_target_missing_indices.append(
                self.numeric_cols.index(missing_col) if missing_col in self.numeric_cols else -1
            )
        self._full_target_missing_indices = torch.tensor(
            full_target_missing_indices,
            dtype=torch.long,
            device=self.device,
        )

    def __len__(self) -> int:
        return self.indices.shape[0]

    def _gather_windows(self, block_id: int, start_positions: torch.Tensor, key: str = "data") -> torch.Tensor:
        data = self.data_blocks[block_id][key]
        if start_positions.device != data.device:
            start_positions = start_positions.to(data.device, non_blocking=True)
        idx = start_positions[:, None] + self._window_offsets
        flat = data.index_select(0, idx.reshape(-1))
        if data.dim() == 1:
            return flat.view(start_positions.shape[0], self.total_window)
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
        target_observed_mask = torch.ones((batch_size, self.out_seq_len), device=device, dtype=dtype)
        encoder_target_observed_mask = None
        if self.return_encoder_target_observed_mask:
            encoder_target_observed_mask = torch.ones((batch_size, self.in_seq_len), device=device, dtype=dtype)
        
        time_features_enc = None
        time_features_tar = None
        if self.return_time_features:
            # 5 features: Month, Day, Weekday, Hour, Minute
            time_features_enc = torch.empty((batch_size, self.in_seq_len, 5), device=device, dtype=torch.long)
            time_features_tar = torch.empty((batch_size, self.out_seq_len, 5), device=device, dtype=torch.long)

        decoder_input = None
        full_target = None
        full_target_observed_mask = None
        future_inputs = None
        future_known_mask = None
        if self.model_type == "seq2seq":
            decoder_input_dim = 1 + int(self._exog_indices.numel())
            decoder_input = torch.empty((batch_size, self.out_seq_len, decoder_input_dim), device=device, dtype=dtype)
        if self.return_full_target:
            full_target = torch.empty(
                (batch_size, self.out_seq_len, int(self._full_target_indices.numel())),
                device=device,
                dtype=dtype,
            )
            full_target_observed_mask = torch.ones_like(full_target)
        if self.return_future_inputs:
            future_inputs = torch.zeros(
                (batch_size, self.out_seq_len, self.feature_dim),
                device=device,
                dtype=dtype,
            )
            future_known_mask = self._known_future_mask.clone()

        unique_blocks = torch.unique(block_ids)
        unique_blocks_list = unique_blocks.tolist()
        for block_id in unique_blocks_list:
            block_mask = block_ids == block_id
            batch_positions = torch.nonzero(block_mask, as_tuple=False).squeeze(1)
            block_starts = start_positions[block_mask]
            
            windows = self._gather_windows(block_id, block_starts, key="data")

            enc = windows[:, :self.in_seq_len, :]
            tar = windows[:, self.in_seq_len:self.in_seq_len + self.out_seq_len, self.target_idx]
            encoder_input[batch_positions] = enc
            target[batch_positions] = tar
            target_missing = self._gather_windows(block_id, block_starts, key="target_missing")
            if encoder_target_observed_mask is not None:
                encoder_missing = target_missing[:, :self.in_seq_len]
                encoder_target_observed_mask[batch_positions] = (encoder_missing < 0.5).to(dtype)
            target_missing = target_missing[:, self.in_seq_len:self.in_seq_len + self.out_seq_len]
            target_observed_mask[batch_positions] = (target_missing < 0.5).to(dtype)
            
            if self.return_time_features:
                windows_time = self._gather_windows(block_id, block_starts, key="time_features")
                time_features_enc[batch_positions] = windows_time[:, :self.in_seq_len, :]
                time_features_tar[batch_positions] = windows_time[:, self.in_seq_len:self.in_seq_len + self.out_seq_len, :]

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

            if self.return_future_inputs:
                future_block = windows[:, self.in_seq_len:self.in_seq_len + self.out_seq_len, :]
                if self._known_future_indices.numel() > 0:
                    known_future = future_block.index_select(2, self._known_future_indices)
                    future_batch = torch.zeros(
                        (batch_positions.shape[0], self.out_seq_len, self.feature_dim),
                        device=device,
                        dtype=dtype,
                    )
                    future_batch[:, :, self._known_future_indices] = known_future
                    future_inputs[batch_positions] = future_batch

            if self.return_full_target:
                future_block = windows[:, self.in_seq_len:self.in_seq_len + self.out_seq_len, :]
                full_target_block = future_block.index_select(2, self._full_target_indices)
                full_target[batch_positions] = full_target_block
                if "numeric_raw" in self.data_blocks[block_id] and self._full_target_missing_indices.numel() > 0:
                    windows_raw = self._gather_windows(block_id, block_starts, key="numeric_raw")
                    future_raw = windows_raw[:, self.in_seq_len:self.in_seq_len + self.out_seq_len, :]
                    mask_block = torch.ones_like(full_target_block)
                    valid_missing = self._full_target_missing_indices >= 0
                    if torch.any(valid_missing):
                        missing_positions = torch.nonzero(valid_missing, as_tuple=False).squeeze(1)
                        missing_indices = self._full_target_missing_indices.index_select(0, missing_positions)
                        missing_values = future_raw.index_select(2, missing_indices)
                        mask_block[:, :, missing_positions] = (missing_values < 0.5).to(dtype)
                    full_target_observed_mask[batch_positions] = mask_block

        block_ids_device = block_ids.to(device, non_blocking=True)
        res = {
            "target_normalized": target,
            "target_observed_mask": target_observed_mask,
            "mean_target": self.mean_targets.index_select(0, block_ids_device),
            "std_target": self.std_targets.index_select(0, block_ids_device)
        }
        
        if self.return_time_features:
            res["time_features_enc"] = time_features_enc
            res["time_features_tar"] = time_features_tar
            
        if self.return_full_target:
            res["target_full"] = full_target
            res["target_full_observed_mask"] = full_target_observed_mask
            res["mean_features"] = self.mean_features.index_select(0, block_ids_device)
            res["std_features"] = self.std_features.index_select(0, block_ids_device)
        if self.return_future_inputs:
            res["future_inputs"] = future_inputs
            res["future_known_mask"] = future_known_mask
        if encoder_target_observed_mask is not None:
            res["encoder_target_observed_mask"] = encoder_target_observed_mask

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

    def compute_sample_weights(
        self,
        mode: str = "uniform",
        peak_threshold: float = 35.0,
        severity_thresholds: Optional[List[float]] = None,
    ) -> np.ndarray:
        mode = str(mode or "uniform").lower().strip()
        if mode in {"uniform", "none", "disabled"} or len(self) == 0:
            return np.ones(len(self), dtype=np.float32)
        if severity_thresholds is None:
            severity_thresholds = [12.0, 25.0, 35.0]
        severity_thresholds = sorted(float(v) for v in severity_thresholds)
        if mode not in {"station_balanced", "station_peak_balanced", "station_future_regime_balanced"}:
            raise ValueError(f"unsupported sampling mode: {mode}")

        block_ids = self.indices[:, 0].cpu().numpy()
        start_positions = self.indices[:, 1].cpu().numpy()
        station_names = np.array(
            [self.data_blocks[int(block_id)]["station_name"] for block_id in block_ids],
            dtype=object,
        )

        if mode == "station_balanced":
            counts = Counter(station_names.tolist())
            weights = np.array([1.0 / counts[str(st)] for st in station_names], dtype=np.float32)
            return weights / max(1e-6, weights.mean())

        peak_flags = np.zeros(len(self), dtype=np.int8)
        future_regime = np.zeros(len(self), dtype=np.int8)
        for block_id in np.unique(block_ids):
            sample_selector = block_ids == block_id
            sample_positions = np.nonzero(sample_selector)[0]
            starts_block = start_positions[sample_selector]

            block_data = self.data_blocks[int(block_id)]["data"][:, self.target_idx].detach().cpu().numpy()
            block_missing = self.data_blocks[int(block_id)]["target_missing"].detach().cpu().numpy()
            mean_target = float(self.mean_targets[int(block_id)].detach().cpu().item())
            std_target = float(self.std_targets[int(block_id)].detach().cpu().item())

            target_windows = np.lib.stride_tricks.sliding_window_view(block_data, self.out_seq_len)
            missing_windows = np.lib.stride_tricks.sliding_window_view(block_missing, self.out_seq_len)
            future_start_positions = starts_block + self.in_seq_len
            target_future = target_windows[future_start_positions]
            missing_future = missing_windows[future_start_positions] < 0.5
            target_future_denorm = target_future * std_target + mean_target
            observed_future = np.where(missing_future, target_future_denorm, -np.inf)
            future_max = observed_future.max(axis=1)
            invalid_max = ~np.isfinite(future_max)
            if np.any(invalid_max):
                future_max[invalid_max] = mean_target
            peak_flags[sample_positions] = np.any(
                missing_future & (target_future_denorm > float(peak_threshold)),
                axis=1,
            ).astype(np.int8)
            future_regime[sample_positions] = np.digitize(
                future_max,
                severity_thresholds,
                right=False,
            ).astype(np.int8)

        if mode == "station_peak_balanced":
            group_keys = list(zip(station_names.tolist(), peak_flags.tolist()))
        else:
            group_keys = list(zip(station_names.tolist(), future_regime.tolist()))
        counts = Counter(group_keys)
        weights = np.array([1.0 / counts[key] for key in group_keys], dtype=np.float32)
        return weights / max(1e-6, weights.mean())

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
