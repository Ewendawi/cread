
import pandas as pd
import os

file_path = "data/OneStop/onestop-full/ia_Paragraph.csv"
if os.path.exists(file_path):
    df = pd.read_csv(file_path, nrows=5)
    print("Columns:", list(df.columns))
    print("\nFirst row:", df.iloc[0].to_dict())
else:
    print(f"File not found: {file_path}")
