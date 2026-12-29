
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw")
OUTPUT_PATH = Path("data/processed")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

datasets = ["FD001", "FD002", "FD003", "FD004"]

for name in datasets:

    print(f"\nProcessing {name}...")

    # Load training dataset
    df = pd.read_csv(
        DATA_PATH / f"train_{name}.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )

    # Find the final operating cycle of each engine
    max_cycles = df.groupby("engine_id")["cycle"].transform("max")

    # Calculate original RUL
    df["RUL"] = max_cycles - df["cycle"]

    # Create an additional capped RUL column
    df["RUL_capped"] = df["RUL"].clip(upper=125)

    # Save processed dataset
    output_file = OUTPUT_PATH / f"train_{name}_rul.csv"
    df.to_csv(output_file, index=False)

    print("Training engines:", df["engine_id"].nunique())
    print("Total rows:", len(df))
    print("Maximum RUL:", df["RUL"].max())
    print("Saved:", output_file)

    # Display first few rows
    print(df[["engine_id", "cycle", "RUL", "RUL_capped"]].head())

print("\nAll four datasets processed successfully!")
