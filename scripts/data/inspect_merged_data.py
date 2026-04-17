import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

DATA_PATH = "data/raw/dataset_experiment_A.csv"

def inspect():
    if not os.path.exists(DATA_PATH):
        print(f"File not found: {DATA_PATH}")
        return

    print(f"Loading {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH, parse_dates=["Data e Hora"])
    df = df.set_index("Data e Hora")
    
    # Identify PM2.5 columns
    pm25_cols = [c for c in df.columns if "PM2.5" in c]
    print(f"PM2.5 Columns: {pm25_cols}")
    
    # 1. Availability per Year
    print("\n--- Availability (Non-Null Count) per Year ---")
    years = df.index.year.unique().sort_values()
    availability = []
    for y in years:
        row = {"Year": y}
        yearly_data = df[df.index.year == y]
        for col in pm25_cols:
            count = yearly_data[col].notna().sum()
            total = len(yearly_data)
            pct = (count / total) * 100 if total > 0 else 0
            row[col] = f"{count}/{total} ({pct:.1f}%)"
        availability.append(row)
    
    avail_df = pd.DataFrame(availability)
    print(avail_df.to_string(index=False))
    
    # 2. Correlation Matrix
    print("\n--- Correlation Matrix (PM2.5) ---")
    corr = df[pm25_cols].corr()
    print(corr)
    
    # 3. Find Intersection (All 3 present)
    # Boolean mask where ALL PM2.5 cols are not NaN
    mask_all = df[pm25_cols].notna().all(axis=1)
    df["valid_all"] = mask_all
    
    print(f"\nTotal rows with ALL stations present: {mask_all.sum()} ({mask_all.mean()*100:.1f}%)")
    
    # Identify longest streak
    df["group"] = (df["valid_all"] != df["valid_all"].shift()).cumsum()
    streaks = df.groupby(["group", "valid_all"]).size()
    # Filter for valid_all=True
    valid_streaks = streaks[streaks.index.get_level_values("valid_all") == True]
    
    if not valid_streaks.empty:
        longest_group = valid_streaks.idxmax()[0]
        longest_size = valid_streaks.max()
        subset = df[df["group"] == longest_group]
        start = subset.index.min()
        end = subset.index.max()
        print(f"Longest intersection streak: {longest_size} hours")
        print(f"Start: {start}")
        print(f"End:   {end}")
    else:
        print("No intersection found.")

    # 4. Check 2022-2023 specifically (New Data portion)
    print("\n--- 2022-2023 Check ---")
    subset_new = df[df.index.year >= 2022]
    print(subset_new[pm25_cols].describe())

if __name__ == "__main__":
    inspect()
