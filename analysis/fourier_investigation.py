import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq, irfft

def analyze_fourier_reconstruction(filepath, station_name="Cascata"):
    print(f"Loading {filepath}...")
    df = pd.read_parquet(filepath)
    
    # Filter station and sort
    df = df[df['Estacao'] == station_name].sort_values('Data e Hora').copy()
    
    # Fill tiny gaps for FFT
    signal = df['PM2.5'].interpolate(method='linear').fillna(method='bfill').fillna(method='ffill').values
    n = len(signal)
    
    # FFT
    yf = rfft(signal)
    xf = rfftfreq(n, d=1.0) # 1 hour sampling
    
    magnitudes = np.abs(yf)
    total_energy = np.sum(magnitudes)
    
    # Sort by magnitude (strength of cycle)
    indices = np.argsort(magnitudes)[::-1]
    sorted_magnitudes = magnitudes[indices]
    sorted_indices = indices[indices]
    
    # Cumulative energy
    cumulative_energy = np.cumsum(sorted_magnitudes) / total_energy
    
    print("\n--- Fourier Analysis Results ---")
    print(f"Total components available: {len(xf)}")
    
    thresholds = [0.50, 0.80, 0.90, 0.95, 0.99]
    for t in thresholds:
        num_components = np.searchsorted(cumulative_energy, t) + 1
        print(f"Components needed for {t*100}% signal energy: {num_components}")
        
    # Check specific meaningful cycles
    print("\n--- Meaningful Physical Cycles ---")
    
    # Find indices close to known periods
    periods = [24*365, 24*7, 24, 12, 8, 6] # Year, Week, Day, 12h, 8h, 6h
    labels = ["Yearly", "Weekly", "Daily (24h)", "Traffic (12h)", "Shift (8h)", "Quarter (6h)"]
    
    for p, label in zip(periods, labels):
        target_freq = 1.0/p
        # Find closest index in xf
        idx = (np.abs(xf - target_freq)).argmin()
        magnitude = magnitudes[idx]
        rank = np.where(indices == idx)[0][0]
        print(f"{label:15s} | Period: {1/xf[idx]:.1f}h | Rank: #{rank} | Magnitude: {magnitude:.2f}")

    return

if __name__ == "__main__":
    file_path = "data/processed/dataset_65023f92f684.parquet"
    import os
    if os.path.exists(file_path):
        analyze_fourier_reconstruction(file_path)
    else:
        print(f"File not found: {file_path}")