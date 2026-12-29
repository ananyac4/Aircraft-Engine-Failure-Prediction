
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA_PATH = Path("data/processed")

datasets = ["FD001", "FD002", "FD003", "FD004"]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

for ax, name in zip(axes.flatten(), datasets):

    df = pd.read_csv(DATA_PATH / f"train_{name}_rul.csv")

    sns.histplot(
        data=df,
        x="RUL_capped",
        bins=30,
        kde=True,
        ax=ax
    )

    ax.set_title(f"RUL Distribution - {name}")
    ax.set_xlabel("Remaining Useful Life")
    ax.set_ylabel("Number of Observations")

plt.tight_layout()
plt.savefig("rul_distribution.png", dpi=150)
plt.show()

print("RUL analysis completed!")

# Compare original and capped RUL
for name in datasets:

    df = pd.read_csv(DATA_PATH / f"train_{name}_rul.csv")

    print(f"\n{name}")
    print("Original RUL mean:", round(df["RUL"].mean(), 2))
    print("Capped RUL mean:", round(df["RUL_capped"].mean(), 2))
    print("Observations capped at 125:", (df["RUL"] > 125).sum())
