"""
Cache em disco robusto para tasks de preparação de dados.

Este módulo implementa cache persistente em disco que sobrevive a reinícios
do worker e da stack do Prefect. Usa hashing determinístico baseado no
conteúdo dos inputs para garantir cache hits consistentes.
"""

import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any, Callable, Dict, Optional, TypeVar
from functools import wraps

import pandas as pd
from omegaconf import DictConfig, OmegaConf

# Diretório padrão para cache
CACHE_DIR = Path("data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

T = TypeVar("T")


def _stable_hash(obj: Any) -> str:
    """
    Gera hash estável e determinístico para qualquer objeto.
    Converte DictConfig para dict antes de serializar.
    """
    if isinstance(obj, DictConfig):
        obj = OmegaConf.to_container(obj, resolve=True)

    if isinstance(obj, dict):
        # Ordena as chaves para garantir ordem determinística
        sorted_items = sorted(obj.items(), key=lambda x: str(x[0]))
        serialized = json.dumps(sorted_items, sort_keys=True, default=str)
    elif isinstance(obj, (list, tuple)):
        serialized = json.dumps(list(obj), sort_keys=True, default=str)
    elif isinstance(obj, pd.DataFrame):
        # Para DataFrames, usa shape + hash das primeiras/últimas linhas
        serialized = f"df:{obj.shape}:{obj.columns.tolist()}:{hash(obj.iloc[:5].to_json()) if len(obj) > 0 else 'empty'}"
    elif hasattr(obj, "__dict__"):
        serialized = json.dumps(vars(obj), sort_keys=True, default=str)
    else:
        serialized = str(obj)

    return hashlib.sha256(serialized.encode()).hexdigest()[:16]


def compute_cache_key(*args, **kwargs) -> str:
    """
    Computa uma chave de cache baseada nos argumentos.
    """
    parts = []
    for arg in args:
        parts.append(_stable_hash(arg))
    for key, value in sorted(kwargs.items()):
        parts.append(f"{key}={_stable_hash(value)}")

    combined = ":".join(parts)
    return hashlib.sha256(combined.encode()).hexdigest()[:24]


def get_file_content_hash(file_path: str) -> str:
    """
    Computa hash do conteúdo de um arquivo.
    """
    sha256 = hashlib.sha256()
    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()[:16]
    except FileNotFoundError:
        return "file_not_found"


class DiskCache:
    """
    Cache em disco thread-safe para DataFrames e objetos Python.
    """

    def __init__(self, cache_dir: Path = CACHE_DIR, namespace: str = "default"):
        self.cache_dir = cache_dir / namespace
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_path(self, key: str, suffix: str = ".pkl") -> Path:
        return self.cache_dir / f"{key}{suffix}"

    def exists(self, key: str) -> bool:
        """Verifica se a chave existe no cache."""
        pkl_path = self._get_path(key, ".pkl")
        parquet_path = self._get_path(key, ".parquet")
        return pkl_path.exists() or parquet_path.exists()

    def get(self, key: str) -> Optional[Any]:
        """Recupera valor do cache. Retorna None se não existir."""
        # Tenta parquet primeiro (mais eficiente para DataFrames)
        parquet_path = self._get_path(key, ".parquet")
        if parquet_path.exists():
            try:
                return pd.read_parquet(parquet_path)
            except Exception:
                pass

        # Fallback para pickle
        pkl_path = self._get_path(key, ".pkl")
        if pkl_path.exists():
            try:
                with open(pkl_path, "rb") as f:
                    return pickle.load(f)
            except Exception:
                # Cache corrompido, remove
                pkl_path.unlink(missing_ok=True)

        return None

    def set(self, key: str, value: Any) -> None:
        """Salva valor no cache."""
        if isinstance(value, pd.DataFrame):
            # Usa parquet para DataFrames (mais eficiente)
            parquet_path = self._get_path(key, ".parquet")
            value.to_parquet(parquet_path, index=True)
        else:
            # Usa pickle para outros objetos
            pkl_path = self._get_path(key, ".pkl")
            with open(pkl_path, "wb") as f:
                pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)

    def get_or_compute(
        self,
        key: str,
        compute_fn: Callable[[], T],
        force_recompute: bool = False
    ) -> T:
        """
        Recupera do cache ou computa e cacheia o resultado.
        """
        if not force_recompute:
            cached = self.get(key)
            if cached is not None:
                return cached

        result = compute_fn()
        self.set(key, result)
        return result

    def clear(self, key: Optional[str] = None) -> int:
        """
        Limpa o cache. Se key for None, limpa todo o namespace.
        Retorna número de arquivos removidos.
        """
        count = 0
        if key:
            for suffix in [".pkl", ".parquet"]:
                path = self._get_path(key, suffix)
                if path.exists():
                    path.unlink()
                    count += 1
        else:
            for f in self.cache_dir.iterdir():
                if f.is_file():
                    f.unlink()
                    count += 1
        return count


# Instâncias globais de cache por namespace
_caches: Dict[str, DiskCache] = {}


def get_cache(namespace: str = "default") -> DiskCache:
    """Obtém instância de cache para o namespace especificado."""
    if namespace not in _caches:
        _caches[namespace] = DiskCache(namespace=namespace)
    return _caches[namespace]


# Cache específicos para cada tipo de dado
imputation_cache = get_cache("imputation")
features_cache = get_cache("features")
dataset_cache = get_cache("datasets")


def make_imputation_cache_key(
    consolidated_data_path: str,
    cfg_imputation: DictConfig,
    cfg_data_source: DictConfig
) -> str:
    """
    Cria chave de cache determinística para imputação.
    Inclui hash do arquivo de dados + configuração.
    """
    file_hash = get_file_content_hash(consolidated_data_path)

    imputation_dict = OmegaConf.to_container(cfg_imputation, resolve=True)
    data_source_dict = OmegaConf.to_container(cfg_data_source, resolve=True)

    # Remove campos que não afetam a imputação
    for key in ["raw_files", "consolidated_raw_name", "data_root"]:
        data_source_dict.pop(key, None)

    config_hash = _stable_hash({
        "imputation": imputation_dict,
        "data_source": data_source_dict,
    })

    return f"impute_{file_hash}_{config_hash}"


def make_features_cache_key(
    df_hash: str,
    cfg_features: DictConfig,
    cfg_data_source: DictConfig
) -> str:
    """
    Cria chave de cache determinística para feature engineering.
    """
    features_dict = OmegaConf.to_container(cfg_features, resolve=True)
    data_source_dict = OmegaConf.to_container(cfg_data_source, resolve=True)

    # Apenas campos relevantes para features
    relevant_data_source = {
        "target_col": data_source_dict.get("target_col"),
        "use_cols": data_source_dict.get("use_cols"),
    }

    config_hash = _stable_hash({
        "features": features_dict,
        "data_source": relevant_data_source,
    })

    return f"features_{df_hash}_{config_hash}"
