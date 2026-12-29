
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


DATA_PATH = Path("data/raw")

columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

datasets = ["FD001", "FD002", "FD003", "FD004"]


train_data = {}

for name in datasets:

    train_data[name] = pd.read_csv(
        DATA_PATH / f"train_{name}.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )

print("All datasets loaded successfully!")


sensor_columns = [f"sensor_{i}" for i in range(1, 22)]

sensor_std = {}

for name, df in train_data.items():

    sensor_std[name] = df[sensor_columns].std()

sensor_std_df = pd.DataFrame(sensor_std)

print("\nSENSOR STANDARD DEVIATION:")
print(sensor_std_df.round(4))


print("\nCONSTANT SENSORS:")

for name in datasets:

    constant_sensors = sensor_std_df.index[
        sensor_std_df[name] < 1e-8
    ].tolist()

    print(name, ":", constant_sensors)



plt.figure(figsize=(15, 8))

sns.heatmap(
    sensor_std_df,
    annot=True,
    fmt=".2f",
    cmap="viridis"
)

plt.title("Sensor Variation Across NASA Datasets")
plt.xlabel("Dataset")
plt.ylabel("Sensors")

plt.tight_layout()
plt.savefig("sensor_variation.png", dpi=150)
plt.show()


fd001 = train_data["FD001"]

engine = fd001[fd001["engine_id"] == 1]

selected_sensors = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_11",
    "sensor_12",
    "sensor_20",
    "sensor_21"
]

fig, axes = plt.subplots(
    4, 2,
    figsize=(14, 14)
)

for ax, sensor in zip(axes.flatten(), selected_sensors):

    ax.plot(
        engine["cycle"],
        engine[sensor]
    )

    ax.set_title(sensor)
    ax.set_xlabel("Operating Cycle")
    ax.set_ylabel("Sensor Reading")
    ax.grid(True)

plt.suptitle(
    "Sensor Behaviour of Engine 1 - FD001",
    fontsize=16
)

plt.tight_layout()
plt.savefig("engine_sensor_analysis.png", dpi=150)
plt.show()

print("\nEDA completed successfully!")
