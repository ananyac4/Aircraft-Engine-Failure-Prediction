
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"

PROCESSED_DIR = BASE_DIR / "data" / "processed"

CONDITION_MODEL_DIR = (
    BASE_DIR / "models" / "condition_models"
)

IMPROVED_MODEL_DIR = (
    BASE_DIR / "models" / "improved_models"
)

BASELINE_RESULTS_DIR = (
    PROCESSED_DIR / "test_results"
)

RESULTS_DIR = (
    PROCESSED_DIR / "improved_test_results"
)

PLOTS_DIR = RESULTS_DIR / "plots"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["FD002", "FD004"]

WINDOW_SIZE = 30
RUL_CAP = 125

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

setting_columns = [
    "setting_1",
    "setting_2",
    "setting_3"
]

sensor_columns = [
    f"sensor_{i}" for i in range(1, 22)
]

feature_columns = setting_columns + sensor_columns

column_names = [
    "engine_id",
    "cycle"
] + feature_columns

all_results = []


# ============================================================
# 2. DEFINE LSTM ARCHITECTURE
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
# 3. NASA SCORING FUNCTION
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
# 4. CONDITION-SPECIFIC TEST NORMALIZATION
# ============================================================

def normalize_test_data(test_df, dataset):

    # Load previously trained preprocessing models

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

    # Convert input features to float64
    # This avoids Pandas dtype assignment errors

    normalized_df = test_df.copy()

    normalized_df = normalized_df.astype({
        col: "float64"
        for col in feature_columns
    })

    # Scale the three operational settings

    scaled_settings = settings_scaler.transform(
        test_df[setting_columns]
    )

    # Predict operating conditions using saved K-Means

    conditions = kmeans.predict(
        scaled_settings
    )

    normalized_df["operating_condition"] = conditions

    normalized_df[setting_columns] = scaled_settings

    print("\nTest operating condition distribution:")

    print(
        normalized_df["operating_condition"]
        .value_counts()
        .sort_index()
    )

    # Apply the appropriate sensor scaler
    # to each operating condition

    for condition in range(6):

        mask = (
            normalized_df["operating_condition"]
            == condition
        )

        count = int(mask.sum())

        print(
            f"Condition {condition}: "
            f"{count} observations"
        )

        if count == 0:
            continue

        original_sensors = test_df.loc[
            mask,
            sensor_columns
        ]

        scaled_sensors = sensor_scalers[
            condition
        ].transform(original_sensors)

        normalized_df.loc[
            mask,
            sensor_columns
        ] = scaled_sensors

    # Verify that all normalized values are valid

    if not np.isfinite(
        normalized_df[feature_columns].to_numpy()
    ).all():

        raise ValueError(
            f"Invalid normalized values in {dataset}"
        )

    assert normalized_df["engine_id"].equals(
        test_df["engine_id"]
    )

    assert normalized_df["cycle"].equals(
        test_df["cycle"]
    )

    print("\nTest normalization completed!")

    return normalized_df


# ============================================================
# 5. CREATE FINAL TEST SEQUENCES
# ============================================================

def create_test_sequences(test_df):

    sequences = []

    engine_ids = []

    last_cycles = []

    padded_engines = 0

    for engine_id, engine_df in test_df.groupby(
        "engine_id"
    ):

        engine_df = engine_df.sort_values("cycle")

        features = engine_df[
            feature_columns
        ].to_numpy(dtype=np.float32)

        # Select the final 30 operating cycles

        if len(features) >= WINDOW_SIZE:

            sequence = features[-WINDOW_SIZE:]

        else:

            # Repeat the first observation
            # when fewer than 30 cycles are available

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

            padded_engines += 1

        sequences.append(sequence)

        engine_ids.append(engine_id)

        last_cycles.append(
            engine_df["cycle"].iloc[-1]
        )

    X_test = np.asarray(
        sequences,
        dtype=np.float32
    )

    return (
        X_test,
        np.asarray(engine_ids),
        np.asarray(last_cycles),
        padded_engines
    )


# ============================================================
# 6. EVALUATE EACH IMPROVED MODEL
# ============================================================

for dataset in DATASETS:

    print("\n" + "=" * 70)
    print(f"IMPROVED TEST EVALUATION: {dataset}")
    print("=" * 70)

    # --------------------------------------------------------
    # A. Load raw NASA test data
    # --------------------------------------------------------

    test_df = pd.read_csv(
        RAW_DIR / f"test_{dataset}.txt",
        sep=r"\s+",
        header=None
    )

    test_df.columns = column_names

    actual_rul = pd.read_csv(
        RAW_DIR / f"RUL_{dataset}.txt",
        sep=r"\s+",
        header=None
    ).to_numpy().flatten()

    print("Raw test shape:", test_df.shape)

    print(
        "Test engines:",
        test_df["engine_id"].nunique()
    )

    print("Actual RUL values:", len(actual_rul))

    # --------------------------------------------------------
    # B. Apply saved preprocessing models
    # --------------------------------------------------------

    normalized_test = normalize_test_data(
        test_df,
        dataset
    )

    normalized_test.to_csv(
        RESULTS_DIR /
        f"normalized_test_{dataset}.csv",
        index=False
    )

    # --------------------------------------------------------
    # C. Generate test sequences
    # --------------------------------------------------------

    (
        X_test,
        engine_ids,
        last_cycles,
        padded_engines
    ) = create_test_sequences(
        normalized_test
    )

    print("\nTest sequence shape:", X_test.shape)

    print("Padded engines:", padded_engines)

    assert len(X_test) == len(actual_rul)

    assert X_test.shape[1:] == (30, 24)

    assert np.array_equal(
        engine_ids,
        np.arange(1, len(actual_rul) + 1)
    )

    # --------------------------------------------------------
    # D. Load trained improved LSTM
    # --------------------------------------------------------

    model = LSTMModel().to(DEVICE)

    model_path = (
        IMPROVED_MODEL_DIR /
        f"lstm_improved_{dataset}.pth"
    )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    print("Improved model loaded successfully!")

    # --------------------------------------------------------
    # E. Generate RUL predictions
    # --------------------------------------------------------

    X_tensor = torch.from_numpy(
        X_test
    ).float().to(DEVICE)

    with torch.no_grad():

        predictions = model(
            X_tensor
        ).cpu().numpy()

    if not np.isfinite(predictions).all():

        raise ValueError(
            "Invalid model predictions"
        )

    predictions = np.clip(
        predictions,
        0,
        RUL_CAP
    )

    actual_rul_capped = np.clip(
        actual_rul,
        0,
        RUL_CAP
    )

    # --------------------------------------------------------
    # F. Calculate uncapped evaluation metrics
    # --------------------------------------------------------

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

    score = nasa_score(
        actual_rul,
        predictions
    )

    # --------------------------------------------------------
    # G. Calculate capped evaluation metrics
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # H. Detailed error analysis
    # --------------------------------------------------------

    errors = predictions - actual_rul

    absolute_errors = np.abs(errors)

    within_10 = np.mean(
        absolute_errors <= 10
    ) * 100

    within_20 = np.mean(
        absolute_errors <= 20
    ) * 100

    print("\nFINAL IMPROVED TEST RESULTS")

    print(f"MAE (uncapped): {mae:.4f}")

    print(f"RMSE (uncapped): {rmse:.4f}")

    print(f"MAE (capped): {mae_capped:.4f}")

    print(f"RMSE (capped): {rmse_capped:.4f}")

    print(f"NASA Score: {score:.4f}")

    print(
        f"Predictions within 10 cycles: "
        f"{within_10:.2f}%"
    )

    print(
        f"Predictions within 20 cycles: "
        f"{within_20:.2f}%"
    )

    # --------------------------------------------------------
    # I. Save individual engine predictions
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({

        "engine_id": engine_ids,

        "last_observed_cycle": last_cycles,

        "actual_RUL": actual_rul,

        "predicted_RUL": predictions,

        "actual_RUL_capped": actual_rul_capped,

        "prediction_error": errors,

        "absolute_error": absolute_errors

    })

    prediction_df.to_csv(
        RESULTS_DIR /
        f"predictions_improved_{dataset}.csv",
        index=False
    )

    # --------------------------------------------------------
    # J. Actual vs predicted RUL plot
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.scatter(
        actual_rul,
        predictions,
        alpha=0.65,
        color="steelblue"
    )

    max_rul = max(
        actual_rul.max(),
        predictions.max()
    )

    ax.plot(
        [0, max_rul],
        [0, max_rul],
        "r--",
        label="Perfect prediction"
    )

    ax.axhline(
        RUL_CAP,
        color="orange",
        linestyle=":",
        label="Prediction cap"
    )

    ax.set_xlabel("Actual RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")

    ax.set_title(
        f"{dataset}: Improved LSTM Predictions"
    )

    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR /
        f"actual_vs_predicted_{dataset}.png",
        dpi=300
    )

    plt.close(fig)

    # --------------------------------------------------------
    # K. Store evaluation summary
    # --------------------------------------------------------

    all_results.append({

        "Dataset": dataset,

        "Test_Engines": len(actual_rul),

        "Padded_Engines": padded_engines,

        "MAE": mae,

        "RMSE": rmse,

        "MAE_Capped": mae_capped,

        "RMSE_Capped": rmse_capped,

        "NASA_Score": score,

        "NASA_Score_Per_Engine":
            score / len(actual_rul),

        "Within_10_Cycles_Percent": within_10,

        "Within_20_Cycles_Percent": within_20

    })

    print(f"\n{dataset} test evaluation completed!")


# ============================================================
# 7. SAVE IMPROVED TEST SUMMARY
# ============================================================

improved_results = pd.DataFrame(
    all_results
)

improved_results.to_csv(
    RESULTS_DIR /
    "improved_test_evaluation_results.csv",
    index=False
)

print("\n" + "=" * 75)

print("IMPROVED TEST EVALUATION SUMMARY")

print("=" * 75)

print(
    improved_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 8. BASELINE VS IMPROVED TEST COMPARISON
# ============================================================

baseline_results = pd.read_csv(
    BASELINE_RESULTS_DIR /
    "test_evaluation_results.csv"
)

metrics = [
    "MAE",
    "RMSE",
    "MAE_Capped",
    "RMSE_Capped",
    "NASA_Score"
]

comparison_rows = []

for dataset in DATASETS:

    baseline = baseline_results.loc[
        baseline_results["Dataset"] == dataset
    ].iloc[0]

    improved = improved_results.loc[
        improved_results["Dataset"] == dataset
    ].iloc[0]

    assert (
        baseline["Test_Engines"]
        == improved["Test_Engines"]
    )

    for metric in metrics:

        old_value = float(baseline[metric])

        new_value = float(improved[metric])

        reduction = (
            (old_value - new_value)
            / old_value * 100
            if old_value != 0
            else np.nan
        )

        comparison_rows.append({

            "Dataset": dataset,

            "Metric": metric,

            "Baseline": old_value,

            "Improved": new_value,

            "Error_Reduction_Percent": reduction

        })

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    RESULTS_DIR /
    "baseline_vs_improved_comparison.csv",
    index=False
)

print("\n" + "=" * 75)

print("BASELINE VS IMPROVED TEST COMPARISON")

print("=" * 75)

print(
    comparison_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 9. COMPARISON VISUALIZATIONS
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13, 10)
)

plot_metrics = [
    "MAE",
    "RMSE",
    "MAE_Capped",
    "RMSE_Capped"
]

x = np.arange(len(DATASETS))

width = 0.35

for ax, metric in zip(
    axes.flatten(),
    plot_metrics
):

    metric_df = comparison_df.loc[
        comparison_df["Metric"] == metric
    ].set_index("Dataset").loc[DATASETS]

    baseline_bars = ax.bar(
        x - width / 2,
        metric_df["Baseline"],
        width,
        label="Baseline",
        color="steelblue"
    )

    improved_bars = ax.bar(
        x + width / 2,
        metric_df["Improved"],
        width,
        label="Improved",
        color="seagreen"
    )

    ax.bar_label(
        baseline_bars,
        fmt="%.2f",
        padding=3
    )

    ax.bar_label(
        improved_bars,
        fmt="%.2f",
        padding=3
    )

    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS)

    ax.set_title(metric)
    ax.set_ylabel("Error (cycles)")

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax.margins(y=0.15)

fig.suptitle(
    "Baseline vs Improved LSTM Test Performance",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR /
    "baseline_vs_improved_metrics.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 10. NASA SCORE COMPARISON
# ============================================================

score_df = comparison_df.loc[
    comparison_df["Metric"] == "NASA_Score"
].set_index("Dataset").loc[DATASETS]

fig, ax = plt.subplots(figsize=(9, 6))

ax.bar(
    x - width / 2,
    score_df["Baseline"],
    width,
    label="Baseline",
    color="steelblue"
)

ax.bar(
    x + width / 2,
    score_df["Improved"],
    width,
    label="Improved",
    color="seagreen"
)

if (
    score_df[["Baseline", "Improved"]] > 0
).all().all():

    ax.set_yscale("log")

    ax.set_ylabel("NASA Score (log scale)")

else:

    ax.set_ylabel("NASA Score")

ax.set_xticks(x)
ax.set_xticklabels(DATASETS)

ax.set_title("NASA Score Comparison")

ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR /
    "nasa_score_comparison.png",
    dpi=300
)

plt.close(fig)

print("\nImproved test evaluation completed successfully!")

print("\nResults saved in:")

print(RESULTS_DIR)

print("\nPlots saved in:")

print(PLOTS_DIR)
