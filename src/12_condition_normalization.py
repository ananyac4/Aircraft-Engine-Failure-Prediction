
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

CONDITIONS_DIR = PROCESSED_DIR / "operating_conditions"

NORMALIZED_DIR = PROCESSED_DIR / "condition_normalized"

MODEL_DIR = BASE_DIR / "models" / "condition_models"

PLOTS_DIR = NORMALIZED_DIR / "plots"

NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["FD002", "FD004"]

N_CONDITIONS = 6

setting_columns = [
    "setting_1",
    "setting_2",
    "setting_3"
]

sensor_columns = [
    f"sensor_{i}" for i in range(1, 22)
]

feature_columns = setting_columns + sensor_columns

sns.set_theme(style="whitegrid")

all_results = []


# ============================================================
# 2. PROCESS EACH DATASET
# ============================================================

for dataset in DATASETS:

    print("\n" + "=" * 65)
    print(f"CONDITION-SPECIFIC NORMALIZATION: {dataset}")
    print("=" * 65)

    # --------------------------------------------------------
    # A. Load clustered training and validation data
    # --------------------------------------------------------

    train_df = pd.read_csv(
        CONDITIONS_DIR / f"train_{dataset}_conditions.csv"
    )

    val_df = pd.read_csv(
        CONDITIONS_DIR / f"val_{dataset}_conditions.csv"
    )

    print("Original training shape:", train_df.shape)
    print("Original validation shape:", val_df.shape)

    # --------------------------------------------------------
    # B. Create copies and convert features to float64
    # --------------------------------------------------------

    train_normalized = train_df.copy()
    val_normalized = val_df.copy()

    train_normalized = train_normalized.astype({
        col: "float64" for col in feature_columns
    })

    val_normalized = val_normalized.astype({
        col: "float64" for col in feature_columns
    })

    print("Feature columns converted to float64 successfully.")

    # --------------------------------------------------------
    # C. Load operational settings scaler
    # --------------------------------------------------------

    settings_scaler = joblib.load(
        MODEL_DIR / f"settings_scaler_{dataset}.pkl"
    )

    train_normalized[setting_columns] = (
        settings_scaler.transform(
            train_df[setting_columns]
        )
    )

    val_normalized[setting_columns] = (
        settings_scaler.transform(
            val_df[setting_columns]
        )
    )

    # --------------------------------------------------------
    # D. Create condition-specific sensor scalers
    # --------------------------------------------------------

    condition_scalers = {}

    condition_statistics = []

    for condition in range(N_CONDITIONS):

        print(f"\nProcessing operating condition {condition}")

        train_mask = (
            train_df["operating_condition"] == condition
        )

        val_mask = (
            val_df["operating_condition"] == condition
        )

        train_count = int(train_mask.sum())
        val_count = int(val_mask.sum())

        print("Training rows:", train_count)
        print("Validation rows:", val_count)

        if train_count == 0:

            raise ValueError(
                f"No training data for condition "
                f"{condition} in {dataset}"
            )

        # Extract original sensor readings
        train_sensors = train_df.loc[
            train_mask,
            sensor_columns
        ]

        val_sensors = val_df.loc[
            val_mask,
            sensor_columns
        ]

        # ----------------------------------------------------
        # E. Fit scaler only on training data
        # ----------------------------------------------------

        scaler = StandardScaler()

        scaled_train_sensors = (
            scaler.fit_transform(train_sensors)
        )

        # Assign normalized training sensor values
        train_normalized.loc[
            train_mask,
            sensor_columns
        ] = scaled_train_sensors

        # Normalize validation data using the same scaler
        if val_count > 0:

            scaled_val_sensors = (
                scaler.transform(val_sensors)
            )

            val_normalized.loc[
                val_mask,
                sensor_columns
            ] = scaled_val_sensors

        # Save scaler in dictionary
        condition_scalers[condition] = scaler

        # ----------------------------------------------------
        # F. Verify normalization
        # ----------------------------------------------------

        normalized_means = np.mean(
            scaled_train_sensors,
            axis=0
        )

        normalized_stds = np.std(
            scaled_train_sensors,
            axis=0
        )

        variable_sensor_mask = (
            scaler.var_ > 1e-12
        )

        constant_sensors = [
            sensor_columns[i]
            for i in range(len(sensor_columns))
            if not variable_sensor_mask[i]
        ]

        mean_error = np.max(
            np.abs(normalized_means)
        )

        if variable_sensor_mask.any():

            std_error = np.max(
                np.abs(
                    normalized_stds[
                        variable_sensor_mask
                    ] - 1
                )
            )

        else:

            std_error = 0.0

        print(
            f"Maximum absolute normalized mean: "
            f"{mean_error:.8f}"
        )

        print(
            f"Maximum std deviation from 1: "
            f"{std_error:.8f}"
        )

        print(
            "Constant or near-constant sensors:",
            constant_sensors
        )

        condition_statistics.append({

            "Dataset": dataset,

            "Operating_Condition": condition,

            "Training_Rows": train_count,

            "Validation_Rows": val_count,

            "Max_Absolute_Mean": mean_error,

            "Max_Std_Error": std_error,

            "Constant_Sensor_Count":
                len(constant_sensors),

            "Constant_Sensors":
                ", ".join(constant_sensors)

        })

    # --------------------------------------------------------
    # G. Data quality checks
    # --------------------------------------------------------

    train_missing = int(
        train_normalized.isna().sum().sum()
    )

    val_missing = int(
        val_normalized.isna().sum().sum()
    )

    train_infinite = int(
        np.isinf(
            train_normalized[
                feature_columns
            ].to_numpy()
        ).sum()
    )

    val_infinite = int(
        np.isinf(
            val_normalized[
                feature_columns
            ].to_numpy()
        ).sum()
    )

    print("\nData quality checks:")

    print("Training missing values:", train_missing)
    print("Validation missing values:", val_missing)

    print("Training infinite values:", train_infinite)
    print("Validation infinite values:", val_infinite)

    if any([
        train_missing,
        val_missing,
        train_infinite,
        val_infinite
    ]):

        raise ValueError(
            f"Invalid normalized data detected in {dataset}"
        )

    # Verify that metadata and RUL targets remain unchanged
    unchanged_columns = [
        "engine_id",
        "cycle",
        "operating_condition",
        "RUL",
        "RUL_capped"
    ]

    for column in unchanged_columns:

        assert train_df[column].equals(
            train_normalized[column]
        ), f"Training column changed: {column}"

        assert val_df[column].equals(
            val_normalized[column]
        ), f"Validation column changed: {column}"

    print("Engine IDs and cycles unchanged: Yes")
    print("Operating conditions unchanged: Yes")
    print("RUL targets unchanged: Yes")

    # --------------------------------------------------------
    # H. Save condition-specific sensor scalers
    # --------------------------------------------------------

    scaler_path = (
        MODEL_DIR /
        f"sensor_scalers_{dataset}.pkl"
    )

    joblib.dump(
        condition_scalers,
        scaler_path
    )

    print("\nSensor scalers saved:", scaler_path)

    # --------------------------------------------------------
    # I. Save normalized training and validation data
    # --------------------------------------------------------

    train_path = (
        NORMALIZED_DIR /
        f"train_{dataset}_condition_normalized.csv"
    )

    val_path = (
        NORMALIZED_DIR /
        f"val_{dataset}_condition_normalized.csv"
    )

    train_normalized.to_csv(
        train_path,
        index=False
    )

    val_normalized.to_csv(
        val_path,
        index=False
    )

    print(
        "Normalized training shape:",
        train_normalized.shape
    )

    print(
        "Normalized validation shape:",
        val_normalized.shape
    )

    print("Training data saved:", train_path)
    print("Validation data saved:", val_path)

    # --------------------------------------------------------
    # J. Save normalization statistics
    # --------------------------------------------------------

    statistics_df = pd.DataFrame(
        condition_statistics
    )

    statistics_df.to_csv(
        NORMALIZED_DIR /
        f"normalization_statistics_{dataset}.csv",
        index=False
    )

    # --------------------------------------------------------
    # K. Visualize before and after normalization
    # --------------------------------------------------------

    selected_sensors = [
        "sensor_2",
        "sensor_3",
        "sensor_4",
        "sensor_7",
        "sensor_11",
        "sensor_12"
    ]

    fig, axes = plt.subplots(
        len(selected_sensors),
        2,
        figsize=(15, 20)
    )

    for i, sensor in enumerate(selected_sensors):

        # Before normalization
        sns.boxplot(
            data=train_df,
            x="operating_condition",
            y=sensor,
            ax=axes[i, 0],
            showfliers=False,
            color="steelblue"
        )

        axes[i, 0].set_title(
            f"{sensor}: Before Normalization"
        )

        axes[i, 0].set_xlabel(
            "Operating Condition"
        )

        axes[i, 0].set_ylabel(
            "Original Sensor Reading"
        )

        # After normalization
        sns.boxplot(
            data=train_normalized,
            x="operating_condition",
            y=sensor,
            ax=axes[i, 1],
            showfliers=False,
            color="seagreen"
        )

        axes[i, 1].set_title(
            f"{sensor}: After Normalization"
        )

        axes[i, 1].set_xlabel(
            "Operating Condition"
        )

        axes[i, 1].set_ylabel(
            "Normalized Sensor Reading"
        )

    fig.suptitle(
        f"{dataset}: Condition-Specific Sensor Normalization",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.97]
    )

    plot_path = (
        PLOTS_DIR /
        f"normalization_comparison_{dataset}.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Comparison plot saved:", plot_path)

    # --------------------------------------------------------
    # L. Store summary
    # --------------------------------------------------------

    all_results.append({

        "Dataset": dataset,

        "Training_Rows": len(train_normalized),

        "Validation_Rows": len(val_normalized),

        "Input_Features": len(feature_columns),

        "Sensor_Scalers": len(condition_scalers),

        "Training_Missing": train_missing,

        "Validation_Missing": val_missing,

        "Training_Infinite": train_infinite,

        "Validation_Infinite": val_infinite

    })

    print(f"\n{dataset} normalization completed!")


# ============================================================
# 3. FINAL SUMMARY
# ============================================================

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    NORMALIZED_DIR / "normalization_summary.csv",
    index=False
)

print("\n" + "=" * 75)
print("CONDITION-SPECIFIC NORMALIZATION SUMMARY")
print("=" * 75)

print(
    results_df.to_string(index=False)
)

print("\nCondition-specific normalization completed successfully!")

print("\nNormalized data saved in:")
print(NORMALIZED_DIR)

print("\nScalers saved in:")
print(MODEL_DIR)

print("\nPlots saved in:")
print(PLOTS_DIR)
