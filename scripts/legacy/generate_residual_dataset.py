import sys
import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from omegaconf import OmegaConf
import hydra

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.seq2seq_attention import Seq2SeqAttnScheduledLightningModule
from src.data.datasets import Seq2SeqDataset, fast_collate_fn, make_fast_collate_fn
from src.data import processing
from torch.utils.data import DataLoader

CHECKPOINT_PATH = "mlruns/184708110254514485/58c1b74b3ac5461d972bb848bf744d1c/checkpoints/best_model.ckpt"
CONFIG_NAME = "experiment_deep_moe_physics"
OUTPUT_CSV = "data/processed/residual_boosting_dataset.csv"

def extract_predictions(model, dataloader, split_name, device):
    model.eval()
    predictions = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Extracting {split_name}"):
            # Move to device
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)
            
            # Predict (Normalized Log-Space)
            means_norm = model(batch) # Forward returns means_norm
            
            # Get Targets and Stats for Denormalization
            y_norm = batch["target_normalized"]
            mean_target = batch["mean_target"]
            std_target = batch["std_target"]
            
            # Denormalize (Log-Space -> Linear-Space if log_target was used)
            # The model was trained with log_target=True
            
            # 1. Z-Score inverse
            means_denorm_log = means_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)
            y_denorm_log = y_norm * std_target.unsqueeze(1) + mean_target.unsqueeze(1)
            
            # 2. Expm1 (Log -> Real)
            means_real = torch.expm1(means_denorm_log)
            y_real = torch.expm1(y_denorm_log)
            
            # Extract Features (We want to feed raw physics to XGBoost)
            # encoder_input has shape [batch, seq, features]
            # We want the features corresponding to the PREDICTION steps?
            # Or the context?
            # XGBoost predicts the error at t+1 based on state at t.
            # Let's extract the last step of encoder input as "current state"
            # And the decoder inputs (exogenous futures)
            
            # Simplification: We will just save y_real and y_pred and simple metadata
            # We can re-merge with original dataframe by index if needed, OR
            # extract features from the batch if possible.
            # Encoder input is normalized. Not ideal for XGBoost interpretability but works.
            
            # Let's flatten to (batch * horizon) rows
            batch_size, horizon = means_real.shape
            
            preds_flat = means_real.cpu().numpy().flatten()
            targets_flat = y_real.cpu().numpy().flatten()
            
            # Residual (True - Pred)
            residuals = targets_flat - preds_flat
            
            # Metadata
            # dates might be in batch if return_dates=True
            dates = batch.get("dates") # list of arrays?
            stations = batch.get("estacao")
            
            # Extract Exogenous Features
            # decoder_input: [batch, out_seq_len, decoder_input_dim]
            # First dim is target (shifted), rest are exogs
            decoder_input = batch["decoder_input"]
            exogs = decoder_input[:, :, 1:] # Skip target
            
            # Flatten exogs: [batch * horizon, num_exogs]
            exogs_flat = exogs.reshape(-1, exogs.shape[-1]).cpu().numpy()
            
            # Create DataFrame chunk
            # Repeat metadata for horizon
            
            chunk_data = {
                "y_pred": preds_flat,
                "y_true": targets_flat,
                "residual": residuals,
                "split": [split_name] * len(preds_flat),
                "horizon_step": np.tile(np.arange(1, horizon + 1), batch_size)
            }
            
            # Add exogs columns
            for i in range(exogs_flat.shape[1]):
                chunk_data[f"exog_{i}"] = exogs_flat[:, i]
            
            # Try to recover station
            if stations is not None:
                # stations is list of strings [batch]
                # repeat for horizon
                st_flat = np.repeat(stations, horizon)
                chunk_data["station"] = st_flat
                
            predictions.append(pd.DataFrame(chunk_data))
            
    return pd.concat(predictions, ignore_index=True)

@hydra.main(version_base=None, config_path="../configs", config_name=CONFIG_NAME)
def main(cfg):
    print(f"Loading checkpoint: {CHECKPOINT_PATH}")
    model = Seq2SeqAttnScheduledLightningModule.load_from_checkpoint(CHECKPOINT_PATH, weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    print("Preparing DataModule...")
    # Re-create dataset logic from trainer.py/run_quick_experiment
    # We need to replicate the exact data splits to avoid leakage
    
    dataset_path = "data/processed/dataset_1663128ff4d1.parquet" # From last run log
    if not os.path.exists(dataset_path):
        print("Cached dataset not found, regenerating...")
        # (This part relies on the fact we just ran it, hope it exists)
        # If not, we'd need to run prepare_dataset_simple again
        # Let's assume it exists for now.
        pass

    # Load Full Data
    df_full = processing.load_dataset(dataset_path, parse_dates=["Data e Hora"])
    
    numeric_cols = sorted([c for c in df_full.columns if
                           c not in ["Data e Hora", "Estacao"] and pd.api.types.is_numeric_dtype(df_full[c])])
    
    unique_dates = sorted(df_full["Data e Hora"].unique())
    
    # Split logic (Match run_final_model_training)
    test_ratio = 0.15
    val_ratio = 0.15
    n_test = int(len(unique_dates) * test_ratio)
    n_val = int(len(unique_dates) * val_ratio)

    test_dates = unique_dates[-n_test:]
    val_dates = unique_dates[-(n_test + n_val):-n_test]
    train_dates = unique_dates[:-(n_test + n_val)]
    
    # Filter
    df_train = df_full[df_full["Data e Hora"].isin(train_dates)]
    df_val = df_full[df_full["Data e Hora"].isin(val_dates)]
    df_test = df_full[df_full["Data e Hora"].isin(test_dates)]
    
    # Stats
    station_stats = processing.compute_station_stats(df_train, numeric_cols)
    
    # Datasets
    # Note: We need return_dates=True and return_station=True
    # And we need to ensure the columns match what model expects
    
    ds_train = Seq2SeqDataset(df_train, cfg.experiment.in_seq_len, cfg.experiment.out_seq_len,
                             cfg.data_source.target_col, station_stats,
                             return_dates=True, return_station=True)
    ds_val = Seq2SeqDataset(df_val, cfg.experiment.in_seq_len, cfg.experiment.out_seq_len,
                           cfg.data_source.target_col, station_stats,
                           return_dates=True, return_station=True)
    ds_test = Seq2SeqDataset(df_test, cfg.experiment.in_seq_len, cfg.experiment.out_seq_len,
                            cfg.data_source.target_col, station_stats,
                            return_dates=True, return_station=True)
                            
    # Dataloaders
    dl_train = DataLoader(ds_train, batch_size=2048, shuffle=False, num_workers=0, collate_fn=make_fast_collate_fn(ds_train))
    dl_val = DataLoader(ds_val, batch_size=2048, shuffle=False, num_workers=0, collate_fn=make_fast_collate_fn(ds_val))
    dl_test = DataLoader(ds_test, batch_size=2048, shuffle=False, num_workers=0, collate_fn=make_fast_collate_fn(ds_test))
    
    # Extract
    res_train = extract_predictions(model, dl_train, "train", device)
    res_val = extract_predictions(model, dl_val, "val", device)
    res_test = extract_predictions(model, dl_test, "test", device)
    
    # Combine
    full_residuals = pd.concat([res_train, res_val, res_test], ignore_index=True)
    
    # We also need the FEATURES (Exogenous) to train XGBoost.
    # The current extraction only gets Y and Y_pred.
    # We need to JOIN this with the original dataframe to get the physical features.
    # But full_residuals has flattened horizon.
    # How to map back?
    # We have 'station' and implicit timestamp logic.
    # Actually, `dates` in batch gives the *first* timestamp of the window (or target?).
    # `Seq2SeqDataset` returns dates for the *target* window?
    # Let's check `src/data/datasets.py`.
    
    print(f"Saving residuals to {OUTPUT_CSV}...")
    full_residuals.to_csv(OUTPUT_CSV, index=False)
    print("Done.")

if __name__ == "__main__":
    main()