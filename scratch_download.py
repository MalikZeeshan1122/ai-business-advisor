import kagglehub
import pandas as pd
import os

# Download dataset
path = kagglehub.dataset_download("nanditapore/credit-risk-analysis")
print("Path to dataset files:", path)

# Find any CSVs in the downloaded folder and print info
for file in os.listdir(path):
    if file.endswith('.csv'):
        csv_path = os.path.join(path, file)
        print(f"\nFound CSV: {file}")
        df = pd.read_csv(csv_path)
        print("Columns:")
        print(df.columns.tolist())
        print("\nHead:")
        print(df.head(2))
        print(f"\nTotal rows: {len(df)}")
