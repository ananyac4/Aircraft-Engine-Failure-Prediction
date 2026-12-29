
import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn

from pathlib import Path
from functools import lru_cache


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"

MODEL_DIR = BASE_DIR / "models"

SCALER_DIR = MODEL_DIR / "scalers"

CONDITION_MODEL_DIR = MODEL_DIR / "condition_models"

IMPROVED_MODEL_DIR = MODEL_DIR / "improved_models"

DATASETS = ["FD001", "FD002", "FD003", "FD004"]

IMPROVED_DATASETS = ["FD002", "FD004"]

WINDOW_SIZE = 30

RUL_CAP = 125

DEVICE = torch.device("cpu")


# ============================================================
# 2. FEATURE COLUMNS
# ============================================================

SETTING_COLUMNS = [
    "setting_1",
    "setting_2",
    "setting_3"
]

SENSOR_COLUMNS = [
    f"sensor_{i}" for i in range(1, 22)
]

FEATURE_COLUMNS = SETTING_COLUMNS + SENSOR_COLUMNS

COLUMN_NAMES = [
    "engine_id",
    "cycle"
] + FEATURE_COLUMNS


# ============================================================
# 3. LSTM MODEL ARCHITECTURE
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
# 4. LOAD TRAINED MODEL
# ============================================================

@lru_cache(maxsize=4)
def load_model(dataset):

    if dataset not in DATASETS:

        raise ValueError(
            f"Unsupported dataset: {dataset}"
        )

    if dataset in IMPROVED_DATASETS:

        model_path = (
            IMPROVED_MODEL_DIR /
            f"lstm_improved_{dataset}.pth"
        )

    else:

        model_path = (
            MODEL_DIR /
            f"lstm_{dataset}.pth"
        )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = LSTMModel().to(DEVICE)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    return model


# ============================================================
# 5. LOAD PREPROCESSING MODELS
# ============================================================

@lru_cache(maxsize=4)
def load_preprocessors(dataset):

    if dataset not in DATASETS:

        raise ValueError(
            f"Unsupported dataset: {dataset}"
        )

    if dataset in IMPROVED_DATASETS:

        settings_scaler = joblib.load(
            CONDITION_MODEL_DIR /
            f"settings_scaler_{dataset}.pkl"
        )

        kmeans = joblib.load(
            CONDITION_MODEL_DIR /
            f"kmeans_{dataset}.pkl"
        )

        sensor_scalers = joblib.load(
            CONDITION_MODEL_DIR /
            f"sensor_scalers_{dataset}.pkl"
        )

        return {
            "settings_scaler": settings_scaler,
            "kmeans": kmeans,
            "sensor_scalers": sensor_scalers
        }

    else:

        scaler = joblib.load(
            SCALER_DIR /
            f"scaler_{dataset}.pkl"
        )

        return {
            "scaler": scaler
        }


# ============================================================
# 6. LOAD NASA TEST DATA
# ============================================================

@lru_cache(maxsize=4)
def load_test_data(dataset):

    if dataset not in DATASETS:

        raise ValueError(
            f"Unsupported dataset: {dataset}"
        )

    test_df = pd.read_csv(
        RAW_DIR / f"test_{dataset}.txt",
        sep=r"\s+",
        header=None
    )

    test_df.columns = COLUMN_NAMES

    actual_rul = pd.read_csv(
        RAW_DIR / f"RUL_{dataset}.txt",
        sep=r"\s+",
        header=None
    ).to_numpy().flatten()

    return test_df, actual_rul


# ============================================================
# 7. VALIDATE ENGINE INPUT
# ============================================================

def validate_input(engine_df):

    if engine_df.empty:

        raise ValueError(
            "Engine data is empty."
        )

    required_columns = [
        "cycle"
    ] + FEATURE_COLUMNS

    missing_columns = [
        col for col in required_columns
        if col not in engine_df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if "engine_id" in engine_df.columns:

        if engine_df["engine_id"].nunique() != 1:

            raise ValueError(
                "Provide data for exactly one engine."
            )

    values = engine_df[
        required_columns
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():

        raise ValueError(
            "Input contains missing or infinite values."
        )

    cycles = np.sort(
        engine_df["cycle"].to_numpy(dtype=np.float64)
    )

    if np.any(cycles < 1) or np.any(cycles % 1 != 0):

        raise ValueError(
            "Cycles must be positive integers."
        )

    if not np.all(np.diff(cycles) == 1):

        raise ValueError(
            "Engine cycles must be consecutive."
        )


# ============================================================
# 8. NORMALIZE ENGINE DATA
# ============================================================

def normalize_engine_data(engine_df, dataset):

    validate_input(engine_df)

    preprocessors = load_preprocessors(dataset)

    engine_df = engine_df.sort_values(
        "cycle"
    ).reset_index(drop=True)

    normalized_df = engine_df.copy()

    normalized_df = normalized_df.astype({
        col: "float64"
        for col in FEATURE_COLUMNS
    })

    # --------------------------------------------------------
    # A. Improved normalization for FD002 and FD004
    # --------------------------------------------------------

    if dataset in IMPROVED_DATASETS:

        settings_scaler = preprocessors[
            "settings_scaler"
        ]

        kmeans = preprocessors["kmeans"]

        sensor_scalers = preprocessors[
            "sensor_scalers"
        ]

        scaled_settings = settings_scaler.transform(
            engine_df[SETTING_COLUMNS]
        )

        conditions = kmeans.predict(
            scaled_settings
        )

        normalized_df["operating_condition"] = (
            conditions
        )

        normalized_df[SETTING_COLUMNS] = (
            scaled_settings
        )

        for condition in range(6):

            mask = (
                normalized_df["operating_condition"]
                == condition
            )

            if not mask.any():

                continue

            original_sensors = engine_df.loc[
                mask,
                SENSOR_COLUMNS
            ]

            scaled_sensors = sensor_scalers[
                condition
            ].transform(original_sensors)

            normalized_df.loc[
                mask,
                SENSOR_COLUMNS
            ] = scaled_sensors

    # --------------------------------------------------------
    # B. Global normalization for FD001 and FD003
    # --------------------------------------------------------

    else:

        scaler = preprocessors["scaler"]

        normalized_df[FEATURE_COLUMNS] = (
            scaler.transform(
                engine_df[FEATURE_COLUMNS]
            )
        )

    if not np.isfinite(
        normalized_df[FEATURE_COLUMNS].to_numpy()
    ).all():

        raise ValueError(
            "Normalization produced invalid values."
        )

    return normalized_df


# ============================================================
# 9. CREATE INPUT SEQUENCE
# ============================================================

def create_input_sequence(normalized_df):

    features = normalized_df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float32)

    if len(features) >= WINDOW_SIZE:

        sequence = features[-WINDOW_SIZE:]

    else:

        padding_size = (
            WINDOW_SIZE - len(features)
        )

        padding = np.repeat(
            features[0:1],
            padding_size,
            axis=0
        )

        sequence = np.concatenate(
            [padding, features],
            axis=0
        )

    sequence = np.expand_dims(
        sequence,
        axis=0
    )

    return torch.from_numpy(
        sequence
    ).float().to(DEVICE)


# ============================================================
# 10. PREDICT REMAINING USEFUL LIFE
# ============================================================

def predict_rul(engine_df, dataset):

    normalized_df = normalize_engine_data(
        engine_df,
        dataset
    )

    sequence = create_input_sequence(
        normalized_df
    )

    model = load_model(dataset)

    with torch.no_grad():

        prediction = model(
            sequence
        ).item()

    if not np.isfinite(prediction):

        raise ValueError(
            "Model produced an invalid prediction."
        )

    prediction = float(
        np.clip(prediction, 0, RUL_CAP)
    )

    return prediction


# ============================================================
# 11. PREDICT A NASA TEST ENGINE
# ============================================================

def predict_test_engine(dataset, engine_id):

    test_df, actual_rul = load_test_data(
        dataset
    )

    engine_df = test_df.loc[
        test_df["engine_id"] == engine_id
    ].copy()

    if engine_df.empty:

        raise ValueError(
            f"Engine {engine_id} not found."
        )

    predicted_rul = predict_rul(
        engine_df,
        dataset
    )

    actual = float(
        actual_rul[int(engine_id) - 1]
    )

    absolute_error = abs(
        predicted_rul - actual
    )

    return {

        "dataset": dataset,

        "engine_id": int(engine_id),

        "observed_cycles": len(engine_df),

        "last_cycle": int(
            engine_df["cycle"].max()
        ),

        "predicted_rul": predicted_rul,

        "actual_rul": actual,

        "absolute_error": absolute_error,

        "padded": len(engine_df) < WINDOW_SIZE,

        "model_type": (
            "Improved LSTM"
            if dataset in IMPROVED_DATASETS
            else "Baseline LSTM"
        )

    }


# ============================================================
# 12. GENERATE HISTORICAL RUL TREND
# ============================================================

def predict_rul_trend(engine_df, dataset):

    normalized_df = normalize_engine_data(
        engine_df,
        dataset
    )

    features = normalized_df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float32)

    cycles = normalized_df[
        "cycle"
    ].to_numpy()

    sequences = []

    for end in range(1, len(features) + 1):

        start = max(
            0,
            end - WINDOW_SIZE
        )

        window = features[start:end]

        if len(window) < WINDOW_SIZE:

            padding = np.repeat(
                window[0:1],
                WINDOW_SIZE - len(window),
                axis=0
            )

            window = np.concatenate(
                [padding, window],
                axis=0
            )

        sequences.append(window)

    X = np.asarray(
        sequences,
        dtype=np.float32
    )

    model = load_model(dataset)

    predictions = []

    with torch.no_grad():

        for start in range(0, len(X), 128):

            batch = torch.from_numpy(
                X[start:start + 128]
            ).float().to(DEVICE)

            output = model(batch).cpu().numpy()

            predictions.extend(output)

    predictions = np.asarray(predictions)

    if not np.isfinite(predictions).all():

        raise ValueError(
            "Invalid trend predictions."
        )

    predictions = np.clip(
        predictions,
        0,
        RUL_CAP
    )

    return pd.DataFrame({

        "cycle": cycles,

        "predicted_RUL": predictions,

        "padded": np.arange(
            1, len(cycles) + 1
        ) < WINDOW_SIZE

    })


# ============================================================
# 13. TEST INFERENCE ENGINE
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("AIRCRAFT ENGINE RUL INFERENCE TEST")
    print("=" * 65)

    for dataset in DATASETS:

        print("\n" + "-" * 65)

        result = predict_test_engine(
            dataset,
            engine_id=1
        )

        print("Dataset:", result["dataset"])

        print("Model:", result["model_type"])

        print("Engine ID:", result["engine_id"])

        print(
            "Observed cycles:",
            result["observed_cycles"]
        )

        print(
            f"Predicted RUL: "
            f"{result['predicted_rul']:.2f} cycles"
        )

        print(
            f"Actual RUL: "
            f"{result['actual_rul']:.2f} cycles"
        )

        print(
            f"Absolute error: "
            f"{result['absolute_error']:.2f} cycles"
        )

        print("Padding used:", result["padded"])

        test_df, _ = load_test_data(dataset)

        engine_df = test_df.loc[
            test_df["engine_id"] == 1
        ].copy()

        trend = predict_rul_trend(
            engine_df,
            dataset
        )

        assert np.isclose(
            trend["predicted_RUL"].iloc[-1],
            result["predicted_rul"],
            atol=0.001
        )

        print("Trend predictions:", len(trend))

        print("Trend consistency check: PASSED")

    print("\n" + "=" * 65)

    print("ALL FOUR INFERENCE MODELS WORKING SUCCESSFULLY!")

    print("=" * 65)
