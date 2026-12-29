
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
SCALER_DIR = MODEL_DIR / "scalers"

RESULTS_DIR = PROCESSED_DIR / "test_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["FD001", "FD002", "FD003", "FD004"]

WINDOW_SIZE = 30
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)


# ============================================================
# 2. FEATURE COLUMNS
# ============================================================

feature_columns = (
    ["setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)


# ============================================================
# 3. LSTM MODEL
# ============================================================

class LSTMModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=24,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.fc = nn.Linear(64, 1)

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        last_output = output[:, -1, :]

        prediction = self.fc(last_output)

        return prediction.squeeze(1)


# ============================================================
# 4. NASA SCORING FUNCTION
# ============================================================

def nasa_score(actual, predicted):

    error = predicted - actual

    scores = np.where(
        error < 0,
        np.exp(np.clip(-error / 13, 0, 50)) - 1,
        np.exp(np.clip(error / 10, 0, 50)) - 1
    )

    return np.sum(scores)


# ============================================================
# 5. EVALUATE EACH DATASET
# ============================================================

all_results = []

for dataset in DATASETS:

    print("\n" + "=" * 45)
    print(f"TEST EVALUATION: {dataset}")
    print("=" * 45)

    # --------------------------------------------------------
    # A. Load test data
    # --------------------------------------------------------

    test_file = RAW_DIR / f"test_{dataset}.txt"
    rul_file = RAW_DIR / f"RUL_{dataset}.txt"

    test_df = pd.read_csv(
        test_file,
        sep=r"\s+",
        header=None
    )

    rul_df = pd.read_csv(
        rul_file,
        sep=r"\s+",
        header=None
    )

    # Assign column names
    columns = (
        ["engine_id", "cycle"]
        + ["setting_1", "setting_2", "setting_3"]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    test_df.columns = columns

    actual_rul = rul_df.iloc[:, 0].values

    # --------------------------------------------------------
    # B. Load the saved scaler
    # --------------------------------------------------------

    scaler_path = SCALER_DIR / f"scaler_{dataset}.pkl"

    scaler = joblib.load(scaler_path)

    # Scale test features using training scaler
    test_df[feature_columns] = scaler.transform(
        test_df[feature_columns]
    )

    # --------------------------------------------------------
    # C. Create test sequences
    # --------------------------------------------------------

    test_sequences = []
    engine_ids = []

    for engine_id, engine_data in test_df.groupby("engine_id"):

        engine_data = engine_data.sort_values("cycle")

        features = engine_data[feature_columns].values

        # Case 1: Engine has 30 or more cycles
        if len(features) >= WINDOW_SIZE:

            sequence = features[-WINDOW_SIZE:]

        # Case 2: Engine has fewer than 30 cycles
        else:

            padding_size = WINDOW_SIZE - len(features)

            # Repeat the earliest observation
            padding = np.repeat(
                features[0:1],
                padding_size,
                axis=0
            )

            sequence = np.concatenate(
                [padding, features],
                axis=0
            )

        test_sequences.append(sequence)
        engine_ids.append(engine_id)

    X_test = np.array(test_sequences, dtype=np.float32)

    print("Test sequence shape:", X_test.shape)
    print("Actual RUL values:", len(actual_rul))
    print("Test engines:", len(engine_ids))

    # --------------------------------------------------------
    # D. Check engine and RUL counts
    # --------------------------------------------------------

    if len(engine_ids) != len(actual_rul):

        raise ValueError(
            f"{dataset}: Number of test engines "
            f"({len(engine_ids)}) does not match "
            f"number of actual RUL values ({len(actual_rul)})."
        )

    # --------------------------------------------------------
    # E. Load trained LSTM model
    # --------------------------------------------------------

    model = LSTMModel().to(DEVICE)

    model_path = MODEL_DIR / f"lstm_{dataset}.pth"

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    # --------------------------------------------------------
    # F. Make predictions
    # --------------------------------------------------------

    X_tensor = torch.tensor(
        X_test,
        dtype=torch.float32
    ).to(DEVICE)

    with torch.no_grad():

        predictions = model(X_tensor).cpu().numpy()

    # Model was trained on RUL capped at 125
    predictions = np.clip(predictions, 0, 125)

    # --------------------------------------------------------
    # G. Calculate evaluation metrics
    # --------------------------------------------------------

    # Original NASA RUL values
    mae = mean_absolute_error(
        actual_rul,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_rul,
            predictions
        )
    )

    # Capped NASA RUL values
    actual_rul_capped = np.clip(
        actual_rul,
        0,
        125
    )

    mae_capped = mean_absolute_error(
        actual_rul_capped,
        predictions
    )

    rmse_capped = np.sqrt(
        mean_squared_error(
            actual_rul_capped,
            predictions
        )
    )

    # NASA asymmetric scoring function
    score = nasa_score(
        actual_rul,
        predictions
    )

    # --------------------------------------------------------
    # H. Display results
    # --------------------------------------------------------

    print("\nTest Results:")

    print(f"MAE (uncapped actual RUL): {mae:.4f}")
    print(f"RMSE (uncapped actual RUL): {rmse:.4f}")

    print(f"MAE (capped actual RUL): {mae_capped:.4f}")
    print(f"RMSE (capped actual RUL): {rmse_capped:.4f}")

    print(f"NASA Score: {score:.2f}")

    # --------------------------------------------------------
    # I. Save individual predictions
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({

        "engine_id": engine_ids,

        "actual_RUL": actual_rul,

        "predicted_RUL": predictions,

        "actual_RUL_capped": actual_rul_capped,

        "prediction_error": predictions - actual_rul

    })

    prediction_file = (
        RESULTS_DIR / f"predictions_{dataset}.csv"
    )

    prediction_df.to_csv(
        prediction_file,
        index=False
    )

    print("\nPredictions saved:", prediction_file)

    # --------------------------------------------------------
    # J. Store summary results
    # --------------------------------------------------------

    all_results.append({

        "Dataset": dataset,

        "Test_Engines": len(engine_ids),

        "MAE": mae,

        "RMSE": rmse,

        "MAE_Capped": mae_capped,

        "RMSE_Capped": rmse_capped,

        "NASA_Score": score

    })


# ============================================================
# 6. FINAL EVALUATION SUMMARY
# ============================================================

results_df = pd.DataFrame(all_results)

print("\n")
print("=" * 65)
print("FINAL TEST EVALUATION SUMMARY")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# Save final summary
summary_file = RESULTS_DIR / "test_evaluation_results.csv"

results_df.to_csv(
    summary_file,
    index=False
)

print("\nFinal summary saved to:")
print(summary_file)

print("\nAll four datasets evaluated successfully!")
