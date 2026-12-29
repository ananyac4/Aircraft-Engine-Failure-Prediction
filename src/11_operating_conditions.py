
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

CONDITIONS_DIR = PROCESSED_DIR / "operating_conditions"

MODEL_DIR = BASE_DIR / "models" / "condition_models"

PLOTS_DIR = CONDITIONS_DIR / "plots"

CONDITIONS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["FD002", "FD004"]

N_CLUSTERS = 6

RANDOM_STATE = 42

setting_columns = [
    "setting_1",
    "setting_2",
    "setting_3"
]

all_results = []


# ============================================================
# 2. PROCESS FD002 AND FD004
# ============================================================

for dataset in DATASETS:

    print("\n" + "=" * 60)
    print(f"OPERATING CONDITION CLUSTERING: {dataset}")
    print("=" * 60)

    # --------------------------------------------------------
    # A. Load original train and validation splits
    # --------------------------------------------------------

    train_df = pd.read_csv(
        PROCESSED_DIR / f"train_{dataset}_split.csv"
    )

    val_df = pd.read_csv(
        PROCESSED_DIR / f"val_{dataset}_split.csv"
    )

    print("Training shape:", train_df.shape)
    print("Validation shape:", val_df.shape)

    # --------------------------------------------------------
    # B. Select operational settings
    # --------------------------------------------------------

    train_settings = train_df[setting_columns]

    val_settings = val_df[setting_columns]

    # --------------------------------------------------------
    # C. Scale operational settings
    # --------------------------------------------------------

    settings_scaler = StandardScaler()

    train_settings_scaled = (
        settings_scaler.fit_transform(train_settings)
    )

    val_settings_scaled = (
        settings_scaler.transform(val_settings)
    )

    # --------------------------------------------------------
    # D. Train K-Means clustering model
    # --------------------------------------------------------

    kmeans = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=20
    )

    train_conditions = kmeans.fit_predict(
        train_settings_scaled
    )

    val_conditions = kmeans.predict(
        val_settings_scaled
    )

    # --------------------------------------------------------
    # E. Add operating condition column
    # --------------------------------------------------------

    train_df["operating_condition"] = train_conditions

    val_df["operating_condition"] = val_conditions

    # --------------------------------------------------------
    # F. Display cluster distribution
    # --------------------------------------------------------

    train_counts = (
        train_df["operating_condition"]
        .value_counts()
        .sort_index()
        .reindex(range(N_CLUSTERS), fill_value=0)
    )

    val_counts = (
        val_df["operating_condition"]
        .value_counts()
        .sort_index()
        .reindex(range(N_CLUSTERS), fill_value=0)
    )

    distribution = pd.DataFrame({
        "Training_Rows": train_counts,
        "Validation_Rows": val_counts
    })

    print("\nOperating condition distribution:")

    print(distribution)

    # --------------------------------------------------------
    # G. Display original cluster centers
    # --------------------------------------------------------

    original_centers = (
        settings_scaler.inverse_transform(
            kmeans.cluster_centers_
        )
    )

    centers_df = pd.DataFrame(
        original_centers,
        columns=setting_columns
    )

    centers_df.index.name = "operating_condition"

    print("\nCluster centers:")

    print(centers_df.round(4))

    # --------------------------------------------------------
    # H. Evaluate clustering quality
    # --------------------------------------------------------

    score = silhouette_score(
        train_settings_scaled,
        train_conditions,
        sample_size=min(5000, len(train_df)),
        random_state=RANDOM_STATE
    )

    print(f"\nSilhouette Score: {score:.4f}")

    print(f"K-Means Inertia: {kmeans.inertia_:.4f}")

    # --------------------------------------------------------
    # I. Save clustering models
    # --------------------------------------------------------

    joblib.dump(
        settings_scaler,
        MODEL_DIR / f"settings_scaler_{dataset}.pkl"
    )

    joblib.dump(
        kmeans,
        MODEL_DIR / f"kmeans_{dataset}.pkl"
    )

    # --------------------------------------------------------
    # J. Save processed data
    # --------------------------------------------------------

    train_df.to_csv(
        CONDITIONS_DIR / f"train_{dataset}_conditions.csv",
        index=False
    )

    val_df.to_csv(
        CONDITIONS_DIR / f"val_{dataset}_conditions.csv",
        index=False
    )

    centers_df.to_csv(
        CONDITIONS_DIR / f"cluster_centers_{dataset}.csv"
    )

    distribution.to_csv(
        CONDITIONS_DIR / f"cluster_distribution_{dataset}.csv"
    )

    # --------------------------------------------------------
    # K. Visualize operating conditions
    # --------------------------------------------------------

    fig = plt.figure(figsize=(11, 8))

    ax = fig.add_subplot(111, projection="3d")

    scatter = ax.scatter(
        train_df["setting_1"],
        train_df["setting_2"],
        train_df["setting_3"],
        c=train_df["operating_condition"],
        cmap="tab10",
        s=8,
        alpha=0.4,
        vmin=-0.5,
        vmax=N_CLUSTERS - 0.5
    )

    ax.scatter(
        original_centers[:, 0],
        original_centers[:, 1],
        original_centers[:, 2],
        color="black",
        marker="X",
        s=150,
        label="Cluster Centers"
    )

    ax.set_xlabel("Operational Setting 1")
    ax.set_ylabel("Operational Setting 2")
    ax.set_zlabel("Operational Setting 3")

    ax.set_title(
        f"{dataset}: Six Operating Conditions"
    )

    colorbar = fig.colorbar(
        scatter,
        ax=ax,
        ticks=range(N_CLUSTERS),
        shrink=0.7,
        pad=0.1
    )

    colorbar.set_label("Operating Condition")

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"operating_conditions_{dataset}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # L. Plot cluster distribution
    # --------------------------------------------------------

    ax = distribution.plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.set_title(
        f"{dataset}: Operating Condition Distribution"
    )

    ax.set_xlabel("Operating Condition")
    ax.set_ylabel("Number of Observations")

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"condition_distribution_{dataset}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # M. Store summary results
    # --------------------------------------------------------

    all_results.append({
        "Dataset": dataset,
        "Training_Rows": len(train_df),
        "Validation_Rows": len(val_df),
        "Training_Clusters": len(np.unique(train_conditions)),
        "Validation_Clusters": len(np.unique(val_conditions)),
        "Silhouette_Score": score,
        "Inertia": kmeans.inertia_
    })

    print(f"\n{dataset} clustering completed!")


# ============================================================
# 3. SAVE FINAL SUMMARY
# ============================================================

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    CONDITIONS_DIR / "clustering_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("OPERATING CONDITION CLUSTERING SUMMARY")
print("=" * 70)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nOperating condition clustering completed successfully!")

print("\nProcessed data saved in:")
print(CONDITIONS_DIR)

print("\nClustering models saved in:")
print(MODEL_DIR)

print("\nPlots saved in:")
print(PLOTS_DIR)
