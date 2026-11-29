import pandas as pd, os
sheets = pd.read_excel("FSR_May2026_all_tables.xlsx", sheet_name=None)  # None = every tab
os.makedirs("csv_out", exist_ok=True)
for name, df in sheets.items():
    df.to_csv(f"csv_out/{name}.csv", index=False)