
import pandas as pd
import numpy as np

from pathlib import Path

DATA_PATH = Path("data/processed")
OUTPUT_PATH = Path("data/processed/sequences")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

datasets = ["FD001", "FD002", "FD003", "FD004"]

WINDOW_SIZE = 30

feature_columns = (
    [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def create_sequences(df, window_size):

    X = []
    y = []

    # Process one engine at a time
    for engine_id in df["engine_id"].unique():

        engine_data = df[
            df["engine_id"] == engine_id
        ].sort_values("cycle")

        features = engine_data[
            feature_columns
        ].values

        rul = engine_data[
            "RUL_capped"
        ].values

        # Create sliding windows
        for i in range(len(engine_data) - window_size + 1):

            X.append(
                features[i:i + window_size]
            )

            # Target is RUL at the final cycle
            y.append(
                rul[i + window_size - 1]
            )

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


for name in datasets:

    print(f"\nProcessing {name}...")

    # Load scaled datasets
    train_df = pd.read_csv(
        DATA_PATH / f"train_{name}_scaled.csv"
    )

    val_df = pd.read_csv(
        DATA_PATH / f"val_{name}_scaled.csv"
    )

    # Create sequences
    X_train, y_train = create_sequences(
        train_df, WINDOW_SIZE
    )

    X_val, y_val = create_sequences(
        val_df, WINDOW_SIZE
    )

    # Save sequence arrays
    np.save(OUTPUT_PATH / f"X_train_{name}.npy", X_train)
    np.save(OUTPUT_PATH / f"y_train_{name}.npy", y_train)

    np.save(OUTPUT_PATH / f"X_val_{name}.npy", X_val)
    np.save(OUTPUT_PATH / f"y_val_{name}.npy", y_val)

    print("Training X shape:", X_train.shape)
    print("Training y shape:", y_train.shape)

    print("Validation X shape:", X_val.shape)
    print("Validation y shape:", y_val.shape)

print("\nAll sliding windows created successfully!")
