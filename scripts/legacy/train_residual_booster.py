import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

DATA_PATH = "data/processed/residual_boosting_dataset.csv"
MODEL_PATH = "models/residual_booster.json"

def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    
    # Features: Exogs + LSTM Prediction (y_pred)
    # The LSTM prediction itself contains info about the bias (e.g. if high, maybe overestimate?)
    feature_cols = [c for c in df.columns if c.startswith("exog_")] + ["y_pred", "horizon_step"]
    target_col = "residual"
    
    print(f"Features: {len(feature_cols)}")
    
    # Split
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    
    X_val = val_df[feature_cols]
    y_val = val_df[target_col]
    
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]
    
    # XGBoost
    print("Training XGBoost...")
    model = xgb.XGBRegressor(
        objective='reg:absoluteerror', # Optimize MAE directly
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50
    )
    
    # Evaluate
    print("\nEvaluating on Test Set...")
    residual_pred = model.predict(X_test)
    
    # Reconstruct Final Prediction
    # Final = LSTM_Pred + Predicted_Residual
    # (Since Residual = True - LSTM_Pred, then True = LSTM_Pred + Residual)
    # So we want Predicted_Residual to approximate (True - LSTM_Pred).
    lstm_pred = test_df["y_pred"].values
    y_true = test_df["y_true"].values
    
    final_pred = lstm_pred + residual_pred
    
    # Metrics
    mae_lstm = mean_absolute_error(y_true, lstm_pred)
    mae_hybrid = mean_absolute_error(y_true, final_pred)
    
    rmse_lstm = np.sqrt(mean_squared_error(y_true, lstm_pred))
    rmse_hybrid = np.sqrt(mean_squared_error(y_true, final_pred))
    
    r2_lstm = r2_score(y_true, lstm_pred)
    r2_hybrid = r2_score(y_true, final_pred)
    
    print("-" * 40)
    print(f"LSTM Only MAE: {mae_lstm:.4f}")
    print(f"Hybrid    MAE: {mae_hybrid:.4f} (Improvement: {mae_lstm - mae_hybrid:.4f})")
    print("-" * 40)
    print(f"LSTM Only RMSE: {rmse_lstm:.4f}")
    print(f"Hybrid    RMSE: {rmse_hybrid:.4f}")
    print("-" * 40)
    print(f"LSTM Only R2: {r2_lstm:.4f}")
    print(f"Hybrid    R2: {r2_hybrid:.4f}")
    print("-" * 40)
    
    # Save model
    os.makedirs("models", exist_ok=True)
    model.save_model(MODEL_PATH)
    print(f"Booster saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
