
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/processed")
MODEL_PATH = Path("models/scalers")

MODEL_PATH.mkdir(parents=True, exist_ok=True)

datasets = ["FD001", "FD002", "FD003", "FD004"]

sensor_columns = [
    f"sensor_{i}" for i in range(1, 22)
]

setting_columns = [
    f"setting_{i}" for i in range(1, 4)
]

feature_columns = setting_columns + sensor_columns

for name in datasets:

    print(f"\nProcessing {name}...")

    # Load training and validation datasets
    train_df = pd.read_csv(
        DATA_PATH / f"train_{name}_split.csv"
    )

    val_df = pd.read_csv(
        DATA_PATH / f"val_{name}_split.csv"
    )

    # Create scaler
    scaler = StandardScaler()

    # Fit scaler ONLY on training data
    scaler.fit(train_df[feature_columns])

    # Transform training and validation data
    train_df[feature_columns] = scaler.transform(
        train_df[feature_columns]
    )

    val_df[feature_columns] = scaler.transform(
        val_df[feature_columns]
    )

    # Save normalized datasets
    train_df.to_csv(
        DATA_PATH / f"train_{name}_scaled.csv",
        index=False
    )

    val_df.to_csv(
        DATA_PATH / f"val_{name}_scaled.csv",
        index=False
    )

    # Save scaler for future use
    joblib.dump(
        scaler,
        MODEL_PATH / f"scaler_{name}.pkl"
    )

    print("Training shape:", train_df.shape)
    print("Validation shape:", val_df.shape)

    print("\nNormalized training sensor statistics:")
    print(
        train_df[sensor_columns]
        .describe()
        .loc[["mean", "std"]]
        .round(3)
    )

print("\nFeature scaling completed successfully!")
