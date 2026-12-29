
import pandas as pd
from pathlib import Path


DATA_PATH = Path("data/raw")


columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

print("Total columns:", len(columns))



train_datasets = {}
test_datasets = {}
rul_datasets = {}



for dataset in ["FD001", "FD002", "FD003", "FD004"]:

    print(f"\nLoading {dataset}...")

    # Load training data
    train = pd.read_csv(
        DATA_PATH / f"train_{dataset}.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )

    # Load testing data
    test = pd.read_csv(
        DATA_PATH / f"test_{dataset}.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )

    # Load actual RUL values
    rul = pd.read_csv(
        DATA_PATH / f"RUL_{dataset}.txt",
        sep=r"\s+",
        header=None,
        names=["actual_RUL"]
    )

    # Store datasets
    train_datasets[dataset] = train
    test_datasets[dataset] = test
    rul_datasets[dataset] = rul

print("\n========== DATASET SUMMARY ==========")

for dataset in train_datasets:

    train = train_datasets[dataset]
    test = test_datasets[dataset]
    rul = rul_datasets[dataset]

    print(f"\n{dataset}")

    print("Training shape:", train.shape)
    print("Testing shape:", test.shape)
    print("RUL shape:", rul.shape)

    print(
        "Training engines:",
        train["engine_id"].nunique()
    )

    print(
        "Testing engines:",
        test["engine_id"].nunique()
    )

    print(
        "Missing values:",
        train.isnull().sum().sum()
    )

    print(
        "RUL values available:",
        len(rul)
    )


print("\n========== FD001 SAMPLE DATA ==========")

print(train_datasets["FD001"].head())

print("\n========== SENSOR STATISTICS ==========")

print(
    train_datasets["FD001"]
    .iloc[:, 5:]
    .describe()
)
