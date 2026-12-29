
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = (
    BASE_DIR / "data" / "processed" / "test_results"
)

PLOTS_DIR = RESULTS_DIR / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["FD001", "FD002", "FD003", "FD004"]

sns.set_theme(style="whitegrid")

print("Starting prediction visualization...")


# ============================================================
# 2. ACTUAL VS PREDICTED RUL
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 11))

axes = axes.flatten()

for i, dataset in enumerate(DATASETS):

    df = pd.read_csv(
        RESULTS_DIR / f"predictions_{dataset}.csv"
    )

    actual = df["actual_RUL"]
    predicted = df["predicted_RUL"]

    ax = axes[i]

    ax.scatter(
        actual,
        predicted,
        alpha=0.65,
        color="steelblue",
        edgecolors="none"
    )

    max_value = max(actual.max(), predicted.max())

    # Perfect prediction reference line
    ax.plot(
        [0, max_value],
        [0, max_value],
        color="red",
        linestyle="--",
        label="Perfect Prediction"
    )

    ax.set_title(f"{dataset}: Actual vs Predicted RUL")
    ax.set_xlabel("Actual RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_xlim(0, max_value + 5)
    ax.set_ylim(0, max_value + 5)
    ax.set_aspect("equal", adjustable="box")
    ax.legend()

fig.suptitle(
    "Actual vs Predicted Remaining Useful Life",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved: actual_vs_predicted.png")


# ============================================================
# 3. ENGINE-WISE RUL COMPARISON
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(18, 10))

axes = axes.flatten()

for i, dataset in enumerate(DATASETS):

    df = pd.read_csv(
        RESULTS_DIR / f"predictions_{dataset}.csv"
    )

    df = df.sort_values("engine_id")

    ax = axes[i]

    ax.plot(
        df["engine_id"],
        df["actual_RUL"],
        label="Actual RUL",
        color="steelblue",
        linewidth=1.5
    )

    ax.plot(
        df["engine_id"],
        df["predicted_RUL"],
        label="Predicted RUL",
        color="darkorange",
        linewidth=1.5
    )

    ax.set_title(f"{dataset}: Engine-wise RUL")
    ax.set_xlabel("Engine ID")
    ax.set_ylabel("RUL (cycles)")
    ax.legend()

fig.suptitle(
    "Engine-wise Actual and Predicted RUL",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "engine_wise_predictions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved: engine_wise_predictions.png")


# ============================================================
# 4. PREDICTION ERROR DISTRIBUTION
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes = axes.flatten()

for i, dataset in enumerate(DATASETS):

    df = pd.read_csv(
        RESULTS_DIR / f"predictions_{dataset}.csv"
    )

    errors = (
        df["predicted_RUL"] - df["actual_RUL"]
    )

    ax = axes[i]

    sns.histplot(
        errors,
        bins=25,
        kde=True,
        color="steelblue",
        ax=ax
    )

    ax.axvline(
        0,
        color="red",
        linestyle="--",
        label="Zero Error"
    )

    ax.axvline(
        errors.mean(),
        color="green",
        linestyle="--",
        label=f"Mean Error: {errors.mean():.2f}"
    )

    ax.set_title(f"{dataset}: Error Distribution")
    ax.set_xlabel("Prediction Error (cycles)")
    ax.set_ylabel("Number of Engines")
    ax.legend()

fig.suptitle(
    "Distribution of RUL Prediction Errors",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "error_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved: error_distribution.png")


# ============================================================
# 5. MAE AND RMSE COMPARISON
# ============================================================

results = pd.read_csv(
    RESULTS_DIR / "test_evaluation_results.csv"
)

x = np.arange(len(results))

width = 0.35

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Uncapped metrics
bars1 = axes[0].bar(
    x - width / 2,
    results["MAE"],
    width,
    label="MAE",
    color="steelblue"
)

bars2 = axes[0].bar(
    x + width / 2,
    results["RMSE"],
    width,
    label="RMSE",
    color="darkorange"
)

axes[0].set_xticks(x)
axes[0].set_xticklabels(results["Dataset"])
axes[0].set_ylabel("Error (cycles)")
axes[0].set_title("Uncapped RUL Metrics")
axes[0].bar_label(bars1, fmt="%.2f", padding=3)
axes[0].bar_label(bars2, fmt="%.2f", padding=3)
axes[0].set_ylim(0, results["RMSE"].max() * 1.2)
axes[0].legend()

# Capped metrics
bars3 = axes[1].bar(
    x - width / 2,
    results["MAE_Capped"],
    width,
    label="Capped MAE",
    color="steelblue"
)

bars4 = axes[1].bar(
    x + width / 2,
    results["RMSE_Capped"],
    width,
    label="Capped RMSE",
    color="darkorange"
)

axes[1].set_xticks(x)
axes[1].set_xticklabels(results["Dataset"])
axes[1].set_ylabel("Error (cycles)")
axes[1].set_title("Capped RUL Metrics")
axes[1].bar_label(bars3, fmt="%.2f", padding=3)
axes[1].bar_label(bars4, fmt="%.2f", padding=3)
axes[1].set_ylim(
    0, results["RMSE_Capped"].max() * 1.2
)
axes[1].legend()

fig.suptitle(
    "LSTM Performance Across NASA C-MAPSS Datasets",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "model_performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved: model_performance_comparison.png")


# ============================================================
# 6. NASA SCORE COMPARISON
# ============================================================

results["NASA_Score_Per_Engine"] = (
    results["NASA_Score"] / results["Test_Engines"]
)

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    results["Dataset"],
    results["NASA_Score_Per_Engine"],
    color="steelblue"
)

ax.set_yscale("log")

ax.bar_label(
    bars,
    fmt="%.2f",
    padding=4
)

ax.set_title("Average NASA Score per Test Engine")
ax.set_xlabel("Dataset")
ax.set_ylabel("NASA Score per Engine (log scale)")

ax.set_ylim(
    results["NASA_Score_Per_Engine"].min() / 2,
    results["NASA_Score_Per_Engine"].max() * 2
)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "nasa_score_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved: nasa_score_comparison.png")


# ============================================================
# 7. DETAILED ERROR ANALYSIS
# ============================================================

error_summary = []

for dataset in DATASETS:

    df = pd.read_csv(
        RESULTS_DIR / f"predictions_{dataset}.csv"
    )

    errors = (
        df["predicted_RUL"] - df["actual_RUL"]
    )

    absolute_errors = errors.abs()

    error_summary.append({

        "Dataset": dataset,

        "Mean_Error": errors.mean(),

        "Median_Absolute_Error": absolute_errors.median(),

        "Maximum_Absolute_Error": absolute_errors.max(),

        "Underpredictions": int((errors < 0).sum()),

        "Overpredictions": int((errors > 0).sum()),

        "Exact_Predictions": int((errors == 0).sum()),

        "Within_10_Cycles_Percent":
            (absolute_errors <= 10).mean() * 100,

        "Within_20_Cycles_Percent":
            (absolute_errors <= 20).mean() * 100

    })

error_df = pd.DataFrame(error_summary)

error_df.to_csv(
    RESULTS_DIR / "detailed_error_analysis.csv",
    index=False
)

print("\n" + "=" * 70)
print("DETAILED ERROR ANALYSIS")
print("=" * 70)

print(
    error_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\nVisualization completed successfully!")

print("\nAll plots saved in:")
print(PLOTS_DIR)
