
# AERO HEALTH — Aircraft Engine Failure Prediction

An end-to-end deep learning and predictive maintenance system for estimating the Remaining Useful Life (RUL) of aircraft turbofan engines using NASA's C-MAPSS dataset.

## Project Overview

Unexpected aircraft engine failures can result in operational disruptions, increased maintenance costs, and safety concerns.

AERO HEALTH explores predictive maintenance using Long Short-Term Memory (LSTM) neural networks to analyze multivariate engine sensor data and estimate the remaining operating cycles before failure.

The project includes data preprocessing, exploratory data analysis, deep learning, operating-condition normalization, model evaluation, and an interactive Streamlit dashboard.

## Key Features

- Support for all four NASA C-MAPSS datasets: FD001, FD002, FD003, and FD004.
- Multivariate time-series analysis.
- Remaining Useful Life prediction using LSTM networks.
- Engine-wise training and validation splitting.
- K-Means-based operating-condition normalization.
- Baseline and improved LSTM models.
- Real-time model inference on uploaded sensor histories.
- Interactive engine monitoring dashboard.
- Predicted engine health categories.
- Model performance comparison.
- Custom CSV upload and downloadable prediction reports.

## Technology Stack

| Category             | Technologies                |
| -------------------- | --------------------------- |
| Programming Language | Python                      |
| Deep Learning        | PyTorch, LSTM               |
| Machine Learning     | Scikit-learn, K-Means       |
| Data Processing      | Pandas, NumPy               |
| Visualization        | Matplotlib, Seaborn, Plotly |
| Dashboard            | Streamlit                   |
| Dataset              | NASA C-MAPSS                |

## Dataset Description

The Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset contains simulated run-to-failure turbofan engine degradation trajectories.

| Dataset | Training Engines | Test Engines | Operating Conditions | Fault Modes |
| ------- | ---------------: | -----------: | -------------------: | ----------: |
| FD001   |              100 |          100 |                    1 |           1 |
| FD002   |              260 |          259 |                    6 |           1 |
| FD003   |              100 |          100 |                    1 |           2 |
| FD004   |              249 |          248 |                    6 |           2 |
| Total   |              709 |          707 |                    - |           - |

Each observation contains:

- Engine ID
- Operating cycle
- 3 operational settings
- 21 sensor measurements

## System Architecture

```mermaid
flowchart TD
    A[NASA C-MAPSS Dataset] --> B[Data Loading]
    B --> C[Exploratory Data Analysis]
    C --> D[RUL Calculation]
    D --> E[RUL Capping at 125 Cycles]
    E --> F[Engine-wise Data Splitting]
    F --> G{Dataset Type}
    G -->|FD001 and FD003| H[Global Normalization]
    G -->|FD002 and FD004| I[K-Means Condition Normalization]
    H --> J[Time-Series Sequence Generation]
    I --> J
    J --> K[LSTM Model Training]
    K --> L[Model Evaluation]
    L --> M[Saved Models and Results]
    M --> N[Streamlit Dashboard]
    O[Custom Sensor CSV] --> N
    N --> P[RUL Prediction]
    N --> Q[Engine Monitoring]
    N --> R[Performance Analytics]
```

## Methodology

### 1. Data Preprocessing

- Load all four C-MAPSS datasets.
- Assign meaningful column names.
- Validate missing values and data consistency.
- Analyze operational settings and sensor measurements.

### 2. Remaining Useful Life Calculation

Remaining Useful Life represents the number of operating cycles before an engine reaches failure.

RUL = Maximum Engine Cycle - Current Cycle

A piecewise RUL target capped at 125 cycles is used during training.

### 3. Engine-wise Data Splitting

The training datasets are divided into training and validation sets using engine identifiers.

This prevents observations from the same engine appearing in both sets and reduces data leakage.

### 4. Operating-Condition Normalization

FD001 and FD003 contain a single operating condition and use global normalization.

FD002 and FD004 contain multiple operating conditions. K-Means clustering and condition-specific normalization are used to reduce the effect of operating-condition variability.

### 5. Sequence Generation

The sensor observations are converted into sequential input windows.

| Parameter       | Value         |
| --------------- | ------------- |
| Sequence Length | 30 cycles     |
| Input Features  | 24            |
| RUL Cap         | 125 cycles    |
| Output          | Predicted RUL |

### 6. LSTM Model

LSTM networks learn temporal dependencies and degradation patterns from historical engine observations.

The trained models estimate remaining useful life using sequential sensor and operational-setting measurements.

### 7. Model Evaluation

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Capped MAE
- Capped RMSE
- NASA asymmetric scoring function
- Prediction error distribution

The NASA scoring function penalizes RUL overestimation more heavily than underestimation.

## Final Model Selection

| Dataset | Selected Model | Normalization                |
| ------- | -------------- | ---------------------------- |
| FD001   | Baseline LSTM  | Global                       |
| FD002   | Improved LSTM  | Operating-condition specific |
| FD003   | Baseline LSTM  | Global                       |
| FD004   | Improved LSTM  | Operating-condition specific |

Detailed evaluation metrics are available in the project results and interactive dashboard.

## Exploratory Data Analysis

### Engine Sensor Analysis

![Engine Sensor Analysis](results/figures/engine_sensor_analysis.png)

### Remaining Useful Life Distribution

![RUL Distribution](results/figures/rul_distribution.png)

### Sensor Variation

![Sensor Variation](results/figures/sensor_variation.png)

## Interactive Dashboard

AERO HEALTH provides five interactive dashboard modules.

### Project Overview

- Overall model performance
- Dataset information
- Model comparison
- Processing pipeline

### Engine Monitoring

- Individual engine selection
- Historical sensor measurements
- Operational settings
- Operating-condition analysis
- Predicted engine health categories

### RUL Prediction

- Predicted remaining useful life
- Actual remaining useful life for test engines
- Prediction error
- Interactive RUL gauge
- Historical degradation trends

### Model Performance

- MAE and RMSE comparison
- NASA scoring metrics
- Actual versus predicted RUL
- Error distribution
- Fleet-level prediction categories

### Custom Data Prediction

- Downloadable CSV template
- Sample engine data
- Custom CSV upload
- Input validation
- LSTM inference
- Downloadable prediction history

## Project Structure

```text
Aircraft-Engine-Failure-Prediction/
│
├── .streamlit/
├── dashboard/
│   ├── app.py
│   ├── inference.py
│   └── utils.py
│
├── data/
├── models/
├── notebooks/
├── src/
│
├── results/
│   ├── figures/
│   └── metrics/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### Clone the Repository

```bash
git clone https://github.com/ananyac4/Aircraft-Engine-Failure-Prediction.git

cd Aircraft-Engine-Failure-Prediction
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Virtual Environment

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Dashboard

Ensure that the required datasets, trained model weights,
normalization parameters, and evaluation results are available.

```bash
streamlit run dashboard/app.py
```

Open the application at:

http://localhost:8501

## Custom CSV Input Format

The uploaded CSV must contain raw C-MAPSS-compatible observations for one engine.

Required columns:

- engine_id
- cycle
- setting_1, setting_2, setting_3
- sensor_1 through sensor_21

A minimum of 30 observations is recommended.

The dashboard supports shorter sequences through repeated-observation padding, although these predictions may be less reliable.

## Applications

- Predictive maintenance research
- Aircraft engine degradation analysis
- Remaining Useful Life estimation
- Industrial equipment health monitoring
- Multivariate time-series forecasting
- Maintenance decision-support research

## Limitations

- The models are trained on simulated NASA C-MAPSS data.
- Performance may vary across operating conditions and fault modes.
- RUL predictions are point estimates without calibrated uncertainty intervals.
- Engine health thresholds are illustrative.
- The system has not been validated for operational aircraft maintenance.

## Future Enhancements

- Attention-based LSTM architectures
- Transformer-based time-series prediction
- Prediction uncertainty estimation
- Real-time sensor streaming
- Explainable AI for sensor importance
- Automated model retraining
- Cloud deployment
- Fleet-level maintenance analytics

## Dataset Source

NASA Prognostics Center of Excellence — C-MAPSS Turbofan Engine Degradation Simulation Dataset.

https://data.nasa.gov/

## Author

**Ananya Chaudhari**

B.Tech — Computer Science and Engineering

Sardar Vallabhbhai National Institute of Technology, Surat

## Disclaimer

This project is developed for educational and research purposes. It is not a certified aviation maintenance system and must not be used for operational aircraft safety decisions.
