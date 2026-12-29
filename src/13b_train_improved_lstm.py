
import time
import random
import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from pathlib import Path

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

SEQUENCES_DIR = (
    BASE_DIR /
    "data" /
    "processed" /
    "improved_sequences"
)

MODEL_DIR = (
    BASE_DIR /
    "models" /
    "improved_models"
)

RESULTS_DIR = (
    BASE_DIR /
    "data" /
    "processed" /
    "improved_training_results"
)

PLOTS_DIR = RESULTS_DIR / "plots"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["FD002", "FD004"]


# ============================================================
# 2. TRAINING HYPERPARAMETERS
# ============================================================

INPUT_SIZE = 24

HIDDEN_SIZE = 64

NUM_LAYERS = 2

DROPOUT = 0.2

BATCH_SIZE = 128

LEARNING_RATE = 0.001

EPOCHS = 20

PATIENCE = 5

RANDOM_STATE = 42

RUL_CAP = 125

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("IMPROVED LSTM TRAINING")
print("=" * 65)

print("PyTorch version:", torch.__version__)
print("Training device:", DEVICE)


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ============================================================
# 4. DEFINE LSTM MODEL
# ============================================================

class LSTMModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(

            input_size=INPUT_SIZE,

            hidden_size=HIDDEN_SIZE,

            num_layers=NUM_LAYERS,

            batch_first=True,

            dropout=DROPOUT

        )

        self.fc = nn.Linear(
            HIDDEN_SIZE,
            1
        )

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        last_output = output[:, -1, :]

        prediction = self.fc(last_output)

        return prediction.squeeze(1)


# ============================================================
# 5. TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0

    total_samples = 0

    for X_batch, y_batch in dataloader:

        X_batch = X_batch.to(DEVICE)

        y_batch = y_batch.to(DEVICE)

        # Reset previous gradients
        optimizer.zero_grad()

        # Forward pass
        predictions = model(X_batch)

        # Calculate loss
        loss = criterion(
            predictions,
            y_batch
        )

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        batch_size = X_batch.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    return total_loss / total_samples


# ============================================================
# 6. VALIDATION FUNCTION
# ============================================================

def validate(
    model,
    dataloader,
    criterion
):

    model.eval()

    total_loss = 0.0

    total_samples = 0

    all_predictions = []

    all_targets = []

    with torch.no_grad():

        for X_batch, y_batch in dataloader:

            X_batch = X_batch.to(DEVICE)

            y_batch = y_batch.to(DEVICE)

            predictions = model(X_batch)

            loss = criterion(
                predictions,
                y_batch
            )

            batch_size = X_batch.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            total_samples += batch_size

            all_predictions.append(
                predictions.cpu().numpy()
            )

            all_targets.append(
                y_batch.cpu().numpy()
            )

    predictions = np.concatenate(
        all_predictions
    )

    targets = np.concatenate(
        all_targets
    )

    # Clip predictions for capped RUL metrics
    predictions = np.clip(
        predictions,
        0,
        RUL_CAP
    )

    mae = mean_absolute_error(
        targets,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            targets,
            predictions
        )
    )

    average_loss = (
        total_loss / total_samples
    )

    return (
        average_loss,
        mae,
        rmse,
        predictions,
        targets
    )


# ============================================================
# 7. TRAIN EACH DATASET
# ============================================================

all_results = []

for dataset in DATASETS:

    set_seed(RANDOM_STATE)

    dataset_start_time = time.time()

    print("\n" + "=" * 65)
    print(f"TRAINING IMPROVED LSTM: {dataset}")
    print("=" * 65)

    # --------------------------------------------------------
    # A. Load improved sequences
    # --------------------------------------------------------

    X_train = np.load(
        SEQUENCES_DIR /
        f"X_train_{dataset}.npy"
    )

    y_train = np.load(
        SEQUENCES_DIR /
        f"y_train_{dataset}.npy"
    )

    X_val = np.load(
        SEQUENCES_DIR /
        f"X_val_{dataset}.npy"
    )

    y_val = np.load(
        SEQUENCES_DIR /
        f"y_val_{dataset}.npy"
    )

    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)

    print("X_val shape:", X_val.shape)
    print("y_val shape:", y_val.shape)

    # Verify input dimensions
    assert X_train.shape[1:] == (30, INPUT_SIZE)
    assert X_val.shape[1:] == (30, INPUT_SIZE)

    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)

    # --------------------------------------------------------
    # B. Convert NumPy arrays into PyTorch tensors
    # --------------------------------------------------------

    X_train_tensor = torch.from_numpy(
        X_train
    ).float()

    y_train_tensor = torch.from_numpy(
        y_train
    ).float()

    X_val_tensor = torch.from_numpy(
        X_val
    ).float()

    y_val_tensor = torch.from_numpy(
        y_val
    ).float()

    # --------------------------------------------------------
    # C. Create TensorDatasets
    # --------------------------------------------------------

    train_dataset = TensorDataset(

        X_train_tensor,

        y_train_tensor

    )

    val_dataset = TensorDataset(

        X_val_tensor,

        y_val_tensor

    )

    # --------------------------------------------------------
    # D. Create DataLoaders
    # --------------------------------------------------------

    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=0

    )

    val_loader = DataLoader(

        val_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=0

    )

    print("\nTraining batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # --------------------------------------------------------
    # E. Initialize model
    # --------------------------------------------------------

    model = LSTMModel().to(DEVICE)

    total_parameters = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad

    )

    print("Trainable parameters:", total_parameters)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=LEARNING_RATE

    )

    # --------------------------------------------------------
    # F. Initialize early stopping
    # --------------------------------------------------------

    best_val_loss = float("inf")

    best_model_state = None

    best_epoch = 0

    patience_counter = 0

    history = []

    # --------------------------------------------------------
    # G. Training loop
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        epoch_start_time = time.time()

        train_loss = train_one_epoch(

            model,

            train_loader,

            criterion,

            optimizer

        )

        (
            val_loss,
            val_mae,
            val_rmse,
            _,
            _
        ) = validate(

            model,

            val_loader,

            criterion

        )

        if not np.isfinite(train_loss):

            raise ValueError(
                "Non-finite training loss detected"
            )

        if not np.isfinite(val_loss):

            raise ValueError(
                "Non-finite validation loss detected"
            )

        epoch_time = (
            time.time() - epoch_start_time
        )

        print(

            f"Epoch {epoch:02d}/{EPOCHS} | "

            f"Train Loss: {train_loss:.4f} | "

            f"Val Loss: {val_loss:.4f} | "

            f"Val MAE: {val_mae:.4f} | "

            f"Val RMSE: {val_rmse:.4f} | "

            f"Time: {epoch_time:.2f}s",

            flush=True

        )

        history.append({

            "Epoch": epoch,

            "Train_Loss": train_loss,

            "Val_Loss": val_loss,

            "Val_MAE": val_mae,

            "Val_RMSE": val_rmse,

            "Epoch_Time_Seconds": epoch_time

        })

        # ----------------------------------------------------
        # H. Save best model state
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_epoch = epoch

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

            print("  Best model updated!")

        else:

            patience_counter += 1

            print(

                f"  Early stopping counter: "

                f"{patience_counter}/{PATIENCE}"

            )

        # Stop if validation loss stops improving
        if patience_counter >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch}"
            )

            break

    # --------------------------------------------------------
    # I. Restore best model weights
    # --------------------------------------------------------

    if best_model_state is None:

        raise RuntimeError(
            "No valid model state was saved"
        )

    model.load_state_dict(
        best_model_state
    )

    print(
        f"\nRestored best model from epoch {best_epoch}"
    )

    # --------------------------------------------------------
    # J. Final validation evaluation
    # --------------------------------------------------------

    (
        final_val_loss,
        final_val_mae,
        final_val_rmse,
        final_predictions,
        final_targets
    ) = validate(

        model,

        val_loader,

        criterion

    )

    print("\nFINAL VALIDATION RESULTS")

    print(f"Best epoch: {best_epoch}")

    print(
        f"Validation Loss: {final_val_loss:.4f}"
    )

    print(
        f"Validation MAE: {final_val_mae:.4f}"
    )

    print(
        f"Validation RMSE: {final_val_rmse:.4f}"
    )

    # --------------------------------------------------------
    # K. Save improved model
    # --------------------------------------------------------

    model_path = (

        MODEL_DIR /

        f"lstm_improved_{dataset}.pth"

    )

    torch.save(

        model.state_dict(),

        model_path

    )

    print("\nImproved model saved:", model_path)

    # --------------------------------------------------------
    # L. Save training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)

    history_df.to_csv(

        RESULTS_DIR /

        f"training_history_{dataset}.csv",

        index=False

    )

    # --------------------------------------------------------
    # M. Save validation predictions with metadata
    # --------------------------------------------------------

    metadata = pd.read_csv(

        SEQUENCES_DIR /

        f"val_metadata_{dataset}.csv"

    )

    assert len(metadata) == len(final_predictions)

    assert np.allclose(
        metadata["RUL_capped"].to_numpy(),
        final_targets
    )

    prediction_df = metadata.copy()

    prediction_df["actual_RUL_capped"] = (
        final_targets
    )

    prediction_df["predicted_RUL"] = (
        final_predictions
    )

    prediction_df["prediction_error"] = (

        final_predictions -

        final_targets

    )

    prediction_df["absolute_error"] = np.abs(

        prediction_df["prediction_error"]

    )

    prediction_df.to_csv(

        RESULTS_DIR /

        f"validation_predictions_{dataset}.csv",

        index=False

    )

    # --------------------------------------------------------
    # N. Generate training curves
    # --------------------------------------------------------

    fig, axes = plt.subplots(

        1,

        3,

        figsize=(18, 5)

    )

    # Training and validation loss
    axes[0].plot(

        history_df["Epoch"],

        history_df["Train_Loss"],

        label="Training Loss",

        marker="o"

    )

    axes[0].plot(

        history_df["Epoch"],

        history_df["Val_Loss"],

        label="Validation Loss",

        marker="o"

    )

    axes[0].axvline(

        best_epoch,

        color="red",

        linestyle="--",

        label="Best Epoch"

    )

    axes[0].set_title("Training vs Validation Loss")

    axes[0].set_xlabel("Epoch")

    axes[0].set_ylabel("MSE Loss")

    axes[0].legend()

    axes[0].grid(alpha=0.3)

    # Validation MAE
    axes[1].plot(

        history_df["Epoch"],

        history_df["Val_MAE"],

        marker="o",

        color="seagreen"

    )

    axes[1].axvline(

        best_epoch,

        color="red",

        linestyle="--"

    )

    axes[1].set_title("Validation MAE")

    axes[1].set_xlabel("Epoch")

    axes[1].set_ylabel("MAE (cycles)")

    axes[1].grid(alpha=0.3)

    # Validation RMSE
    axes[2].plot(

        history_df["Epoch"],

        history_df["Val_RMSE"],

        marker="o",

        color="darkorange"

    )

    axes[2].axvline(

        best_epoch,

        color="red",

        linestyle="--"

    )

    axes[2].set_title("Validation RMSE")

    axes[2].set_xlabel("Epoch")

    axes[2].set_ylabel("RMSE (cycles)")

    axes[2].grid(alpha=0.3)

    fig.suptitle(

        f"{dataset}: Improved LSTM Training",

        fontsize=16,

        fontweight="bold"

    )

    plt.tight_layout()

    plt.savefig(

        PLOTS_DIR /

        f"training_curves_{dataset}.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close(fig)

    # --------------------------------------------------------
    # O. Calculate total training time
    # --------------------------------------------------------

    total_time = (

        time.time() -

        dataset_start_time

    )

    # --------------------------------------------------------
    # P. Store final results
    # --------------------------------------------------------

    all_results.append({

        "Dataset": dataset,

        "Training_Sequences": len(X_train),

        "Validation_Sequences": len(X_val),

        "Epochs_Trained": len(history_df),

        "Best_Epoch": best_epoch,

        "Best_Validation_Loss": final_val_loss,

        "Validation_MAE": final_val_mae,

        "Validation_RMSE": final_val_rmse,

        "Training_Time_Minutes": total_time / 60

    })

    print(

        f"\nTotal time: "

        f"{total_time / 60:.2f} minutes"

    )

    print(f"{dataset} improved training completed!")

    # Save partial summary after each completed dataset
    pd.DataFrame(all_results).to_csv(

        RESULTS_DIR /

        "improved_validation_results.csv",

        index=False

    )


# ============================================================
# 8. FINAL TRAINING SUMMARY
# ============================================================

results_df = pd.DataFrame(all_results)

print("\n" + "=" * 75)

print("IMPROVED LSTM TRAINING SUMMARY")

print("=" * 75)

print(

    results_df.to_string(

        index=False,

        float_format=lambda x: f"{x:.4f}"

    )

)

print("\nImproved LSTM training completed successfully!")

print("\nImproved models saved in:")

print(MODEL_DIR)

print("\nTraining results saved in:")

print(RESULTS_DIR)

print("\nTraining plots saved in:")

print(PLOTS_DIR)
