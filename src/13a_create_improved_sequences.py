
import numpy as np
import pandas as pd

from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

NORMALIZED_DIR = (
    PROCESSED_DIR / "condition_normalized"
)

SEQUENCES_DIR = (
    PROCESSED_DIR / "improved_sequences"
)

SEQUENCES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATASETS = ["FD002", "FD004"]

WINDOW_SIZE = 30

TARGET_COLUMN = "RUL_capped"

setting_columns = [
    "setting_1",
    "setting_2",
    "setting_3"
]

sensor_columns = [
    f"sensor_{i}" for i in range(1, 22)
]

feature_columns = setting_columns + sensor_columns

all_results = []


# ============================================================
# 2. FUNCTION TO CREATE SLIDING WINDOWS
# ============================================================

def create_sequences(df):

    sequences = []

    targets = []

    engine_ids = []

    end_cycles = []

    skipped_engines = 0

    # Process each engine separately
    for engine_id, engine_df in df.groupby("engine_id"):

        # Arrange observations in chronological order
        engine_df = engine_df.sort_values("cycle")

        cycles = engine_df["cycle"].to_numpy()

        # Verify consecutive operating cycles
        if len(cycles) > 1:

            if not np.all(np.diff(cycles) == 1):

                raise ValueError(
                    f"Non-consecutive cycles in engine "
                    f"{engine_id}"
                )

        # Extract 24 input features
        features = engine_df[
            feature_columns
        ].to_numpy(dtype=np.float32)

        # Extract capped RUL targets
        rul_values = engine_df[
            TARGET_COLUMN
        ].to_numpy(dtype=np.float32)

        # Skip engines shorter than window size
        if len(engine_df) < WINDOW_SIZE:

            skipped_engines += 1

            continue

        # Generate sliding windows
        for start in range(
            len(engine_df) - WINDOW_SIZE + 1
        ):

            end = start + WINDOW_SIZE

            sequence = features[start:end]

            target = rul_values[end - 1]

            sequences.append(sequence)

            targets.append(target)

            engine_ids.append(engine_id)

            end_cycles.append(cycles[end - 1])

    # Convert lists to NumPy arrays
    X = np.asarray(
        sequences,
        dtype=np.float32
    ).reshape(
        -1,
        WINDOW_SIZE,
        len(feature_columns)
    )

    y = np.asarray(
        targets,
        dtype=np.float32
    )

    engine_ids = np.asarray(
        engine_ids,
        dtype=np.int32
    )

    end_cycles = np.asarray(
        end_cycles,
        dtype=np.int32
    )

    return (
        X,
        y,
        engine_ids,
        end_cycles,
        skipped_engines
    )


# ============================================================
# 3. PROCESS EACH DATASET
# ============================================================

for dataset in DATASETS:

    print("\n" + "=" * 65)
    print(f"IMPROVED SEQUENCE CREATION: {dataset}")
    print("=" * 65)

    # --------------------------------------------------------
    # A. Load condition-normalized data
    # --------------------------------------------------------

    train_df = pd.read_csv(
        NORMALIZED_DIR /
        f"train_{dataset}_condition_normalized.csv"
    )

    val_df = pd.read_csv(
        NORMALIZED_DIR /
        f"val_{dataset}_condition_normalized.csv"
    )

    print("Training data shape:", train_df.shape)
    print("Validation data shape:", val_df.shape)

    # --------------------------------------------------------
    # B. Verify no engine overlap
    # --------------------------------------------------------

    train_engines = set(train_df["engine_id"])

    val_engines = set(val_df["engine_id"])

    overlap = train_engines.intersection(
        val_engines
    )

    print("Training engines:", len(train_engines))
    print("Validation engines:", len(val_engines))
    print("Overlapping engines:", len(overlap))

    if len(overlap) > 0:

        raise ValueError(
            f"Engine data leakage detected in {dataset}"
        )

    # --------------------------------------------------------
    # C. Create training sequences
    # --------------------------------------------------------

    print("\nCreating training sequences...")

    (
        X_train,
        y_train,
        train_engine_ids,
        train_end_cycles,
        train_skipped
    ) = create_sequences(train_df)

    # --------------------------------------------------------
    # D. Create validation sequences
    # --------------------------------------------------------

    print("Creating validation sequences...")

    (
        X_val,
        y_val,
        val_engine_ids,
        val_end_cycles,
        val_skipped
    ) = create_sequences(val_df)

    # --------------------------------------------------------
    # E. Display generated shapes
    # --------------------------------------------------------

    print("\nGenerated sequence shapes:")

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    print("\nSkipped engines:")

    print("Training:", train_skipped)
    print("Validation:", val_skipped)

    # --------------------------------------------------------
    # F. Validate generated sequences
    # --------------------------------------------------------

    assert len(X_train) == len(y_train)

    assert len(X_val) == len(y_val)

    assert X_train.shape[1:] == (
        WINDOW_SIZE,
        len(feature_columns)
    )

    assert X_val.shape[1:] == (
        WINDOW_SIZE,
        len(feature_columns)
    )

    if len(X_train) == 0 or len(X_val) == 0:

        raise ValueError(
            f"No sequences generated for {dataset}"
        )

    if not np.isfinite(X_train).all():

        raise ValueError(
            "Invalid training feature values"
        )

    if not np.isfinite(X_val).all():

        raise ValueError(
            "Invalid validation feature values"
        )

    if not np.isfinite(y_train).all():

        raise ValueError(
            "Invalid training targets"
        )

    if not np.isfinite(y_val).all():

        raise ValueError(
            "Invalid validation targets"
        )

    assert y_train.min() >= 0
    assert y_train.max() <= 125

    assert y_val.min() >= 0
    assert y_val.max() <= 125

    print("\nData quality checks passed!")

    print(
        "Training RUL range:",
        y_train.min(),
        "to",
        y_train.max()
    )

    print(
        "Validation RUL range:",
        y_val.min(),
        "to",
        y_val.max()
    )

    # --------------------------------------------------------
    # G. Save training sequences
    # --------------------------------------------------------

    np.save(
        SEQUENCES_DIR / f"X_train_{dataset}.npy",
        X_train
    )

    np.save(
        SEQUENCES_DIR / f"y_train_{dataset}.npy",
        y_train
    )

    # --------------------------------------------------------
    # H. Save validation sequences
    # --------------------------------------------------------

    np.save(
        SEQUENCES_DIR / f"X_val_{dataset}.npy",
        X_val
    )

    np.save(
        SEQUENCES_DIR / f"y_val_{dataset}.npy",
        y_val
    )

    # --------------------------------------------------------
    # I. Save sequence metadata
    # --------------------------------------------------------

    train_metadata = pd.DataFrame({

        "engine_id": train_engine_ids,

        "end_cycle": train_end_cycles,

        "RUL_capped": y_train

    })

    val_metadata = pd.DataFrame({

        "engine_id": val_engine_ids,

        "end_cycle": val_end_cycles,

        "RUL_capped": y_val

    })

    train_metadata.to_csv(
        SEQUENCES_DIR /
        f"train_metadata_{dataset}.csv",
        index=False
    )

    val_metadata.to_csv(
        SEQUENCES_DIR /
        f"val_metadata_{dataset}.csv",
        index=False
    )

    # --------------------------------------------------------
    # J. Calculate memory usage
    # --------------------------------------------------------

    train_memory = (
        X_train.nbytes + y_train.nbytes
    ) / (1024 ** 2)

    val_memory = (
        X_val.nbytes + y_val.nbytes
    ) / (1024 ** 2)

    print(
        f"\nTraining array memory: "
        f"{train_memory:.2f} MB"
    )

    print(
        f"Validation array memory: "
        f"{val_memory:.2f} MB"
    )

    # --------------------------------------------------------
    # K. Store summary
    # --------------------------------------------------------

    all_results.append({

        "Dataset": dataset,

        "Training_Sequences": len(X_train),

        "Validation_Sequences": len(X_val),

        "Window_Size": WINDOW_SIZE,

        "Input_Features": len(feature_columns),

        "Training_Skipped_Engines": train_skipped,

        "Validation_Skipped_Engines": val_skipped,

        "Training_Memory_MB": train_memory,

        "Validation_Memory_MB": val_memory

    })

    print(f"\n{dataset} sequence creation completed!")


# ============================================================
# 4. SAVE FINAL SUMMARY
# ============================================================

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    SEQUENCES_DIR / "improved_sequence_summary.csv",
    index=False
)

print("\n" + "=" * 75)
print("IMPROVED SEQUENCE CREATION SUMMARY")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\nImproved sequence creation completed successfully!")

print("\nAll sequences saved in:")

print(SEQUENCES_DIR)
