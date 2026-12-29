
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/processed")
OUTPUT_PATH = Path("data/processed")

datasets = ["FD001", "FD002", "FD003", "FD004"]

for name in datasets:

    print(f"\nProcessing {name}...")

    # Load RUL-labeled dataset
    df = pd.read_csv(DATA_PATH / f"train_{name}_rul.csv")

    # Get unique engine IDs
    engine_ids = df["engine_id"].unique()

    # Split engine IDs into training and validation groups
    train_ids, val_ids = train_test_split(
        engine_ids,
        test_size=0.20,
        random_state=42
    )

    # Select rows belonging to each group
    train_df = df[df["engine_id"].isin(train_ids)].copy()
    val_df = df[df["engine_id"].isin(val_ids)].copy()

    # Save both datasets
    train_df.to_csv(
        OUTPUT_PATH / f"train_{name}_split.csv",
        index=False
    )

    val_df.to_csv(
        OUTPUT_PATH / f"val_{name}_split.csv",
        index=False
    )

    print("Training engines:", len(train_ids))
    print("Validation engines:", len(val_ids))
    print("Training rows:", len(train_df))
    print("Validation rows:", len(val_df))

    # Verify no engine overlap
    overlap = set(train_ids) & set(val_ids)

    print("Engine overlap:", len(overlap))

print("\nAll datasets split successfully!")