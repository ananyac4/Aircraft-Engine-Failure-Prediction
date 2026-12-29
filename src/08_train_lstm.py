
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
import copy

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Project paths
DATA_PATH = Path("data/processed/sequences")
MODEL_PATH = Path("models")

MODEL_PATH.mkdir(parents=True, exist_ok=True)

datasets = ["FD001", "FD002", "FD003", "FD004"]

# Hyperparameters
INPUT_SIZE = 24
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2

BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 0.001
PATIENCE = 5

DEVICE = torch.device("cpu")


# Define LSTM model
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

        self.fc = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):

        # Pass input through LSTM
        output, (hidden, cell) = self.lstm(x)

        # Get output of final time step
        last_output = output[:, -1, :]

        # Predict RUL
        prediction = self.fc(last_output)

        return prediction.squeeze(1)


# Store evaluation results
results = []


for name in datasets:

    print("\n" + "=" * 45)
    print(f"TRAINING LSTM FOR {name}")
    print("=" * 45)

    # Load NumPy sequence files
    X_train = np.load(DATA_PATH / f"X_train_{name}.npy")
    y_train = np.load(DATA_PATH / f"y_train_{name}.npy")

    X_val = np.load(DATA_PATH / f"X_val_{name}.npy")
    y_val = np.load(DATA_PATH / f"y_val_{name}.npy")

    print("Training data:", X_train.shape)
    print("Validation data:", X_val.shape)

    # Convert NumPy arrays to PyTorch tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)

    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32)

    # Create DataLoaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Initialize model
    model = LSTMModel().to(DEVICE)

    # Loss function and optimizer
    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    best_model_state = None
    patience_counter = 0

    # Training loop
    for epoch in range(EPOCHS):

        model.train()
        train_loss = 0.0

        for inputs, targets in train_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(inputs)

            loss = criterion(predictions, targets)

            loss.backward()

            optimizer.step()

            train_loss += loss.item() * inputs.size(0)

        train_loss /= len(train_dataset)

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for inputs, targets in val_loader:

                inputs = inputs.to(DEVICE)
                targets = targets.to(DEVICE)

                predictions = model(inputs)

                loss = criterion(predictions, targets)

                val_loss += loss.item() * inputs.size(0)

        val_loss /= len(val_dataset)

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f}"
        )

        # Save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0

        else:

            patience_counter += 1

        # Early stopping
        if patience_counter >= PATIENCE:

            print("Early stopping triggered!")
            break

    # Restore best model
    model.load_state_dict(best_model_state)

    # Save model weights
    torch.save(
        model.state_dict(),
        MODEL_PATH / f"lstm_{name}.pth"
    )

    # Calculate validation predictions
    model.eval()

    predictions_list = []

    with torch.no_grad():

        for inputs, targets in val_loader:

            predictions = model(inputs.to(DEVICE))

            predictions_list.extend(
                predictions.cpu().numpy()
            )

    predictions = np.array(predictions_list)

    # Keep predictions within the target range
    predictions = np.clip(predictions, 0, 125)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_val.numpy(), predictions)

    rmse = np.sqrt(
        mean_squared_error(y_val.numpy(), predictions)
    )

    print("\nValidation Results:")
    print("Best Validation Loss:", round(best_val_loss, 4))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))

    results.append({
        "Dataset": name,
        "MAE": mae,
        "RMSE": rmse,
        "Best_Validation_Loss": best_val_loss
    })


# Save final evaluation results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "lstm_validation_results.csv",
    index=False
)

print("\n" + "=" * 45)
print("FINAL LSTM RESULTS")
print("=" * 45)

print(results_df.round(4))

print("\nAll four LSTM models trained successfully!")
