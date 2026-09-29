import pandas as pd
import numpy as np
import os

def calculate_ipatinga_timestamps():
    base_dir = 'data/new_data/organized'
    stations = {
        'Cariru': 'Ipatinga_Cariru',
        'Cidade_Nobre': 'Ipatinga_Cidade_Nobre',
        'Veneza': 'Ipatinga_Veneza'
    }
    
    # Critical columns for a GNN: Target (PM2.5) + Physics (Wind Speed & Direction)
    critical_cols = ['PM2.5', 'Velocidade do Vento', 'Direcao do Vento']
    
    # Define the time range
    start_date = pd.Timestamp('2021-01-01 00:00:00')
    end_date = pd.Timestamp('2024-12-31 23:30:00')
    
    # Create master range (hourly, aligned to :30)
    master_range = pd.date_range(start=start_date + pd.Timedelta(minutes=30), 
                                 end=end_date + pd.Timedelta(minutes=30), 
                                 freq='h')
    master_df = pd.DataFrame(index=master_range)
    
    print(f"Analyzing range: {start_date.date()} to {end_date.date()}")
    print(f"Total expected timestamps (hours): {len(master_range)}")
    
    for label, folder in stations.items():
        csv_path = os.path.join(base_dir, folder, f"{folder}_consolidated.csv")
        if not os.path.exists(csv_path):
            print(f"Error: {folder} data not found.")
            return
            
        # Load data
        df = pd.read_csv(csv_path, usecols=['Data e Hora'] + critical_cols, parse_dates=['Data e Hora'])
        df.set_index('Data e Hora', inplace=True)
        
        # Filter for the requested period
        df = df.loc[start_date:end_date]
        
        # Mark timestamps where ALL critical variables are present for THIS station
        # Align with master_df index and fill missing with False
        station_valid = df[critical_cols].notnull().all(axis=1)
        master_df[label] = station_valid.reindex(master_df.index, fill_value=False)
        
    # Intersection: Where ALL stations are valid at the same time
    master_df['valid_all'] = master_df[['Cariru', 'Cidade_Nobre', 'Veneza']].all(axis=1)
    
    total_valid = master_df['valid_all'].sum()
    total_hours = len(master_range)
    percentage = (total_valid / total_hours) * 100
    
    print("\n" + "="*40)
    print("FINAL RESULTS: IPATINGA TRIO (2021-2024)")
    print("="*40)
    print(f"Total Timestamps (Valid Intersection): {total_valid}")
    print(f"Total Period Hours: {total_hours}")
    print(f"Global Availability: {percentage:.2f}%")
    
    # Yearly breakdown
    master_df['year'] = master_df.index.year
    yearly = master_df.groupby('year')['valid_all'].sum()
    print("\nValid Timestamps per Year:")
    print(yearly)

if __name__ == "__main__":
    calculate_ipatinga_timestamps()
