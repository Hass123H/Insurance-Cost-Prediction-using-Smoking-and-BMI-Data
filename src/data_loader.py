# src/data_loader.py
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # project root
DATA_PATH = ROOT / "data" / "insurance.csv"

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

if __name__ == "__main__":
    df = load_data()
    print("Shape:", df.shape)
    print(df.info())
    print(df.head(20))
