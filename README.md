<!-- <p align="center">
  <img src="assets/banner.png" alt="Traffic Light Timing Optimizer" width="100%"/>
</p> -->

<h1 align="center">🚦 Traffic Light Timing Optimizer</h1>

<p align="center">
  <strong>An XGBoost-powered machine learning model that dynamically optimizes traffic signal durations based on real-time vehicle density.</strong>
</p>

<p align="center">
  <a href="#features"><img src="https://img.shields.io/badge/Model-XGBoost-blue?style=for-the-badge&logo=python" alt="XGBoost"></a>
  <a href="#results"><img src="https://img.shields.io/badge/R²-0.988-brightgreen?style=for-the-badge" alt="R² Score"></a>
  <a href="#results"><img src="https://img.shields.io/badge/MAE-0.80s-orange?style=for-the-badge" alt="MAE"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="License"></a>
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Results](#results)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Overview

Conventional traffic lights operate on fixed timing cycles, regardless of actual traffic conditions. During off-peak hours, vehicles wait at empty intersections; during rush hour, short green phases create bottlenecks.

This project tackles the problem by training an **XGBoost regression model** on synthetic intersection data to **predict the optimal green-light duration** for each lane of a 4-way intersection, given the current vehicle counts. The model is wrapped in a **scikit-learn Pipeline** (MinMaxScaler → XGBRegressor) for reproducible, production-ready inference.

---

## Features

| Feature | Description |
|---|---|
| **Adaptive Timing** | Predicts per-lane green durations from vehicle counts |
| **Multi-Vehicle Awareness** | Distinguishes between cars and heavy vehicles (trucks, buses) |
| **4-Lane Simulation** | End-to-end traffic cycle for a 4-way intersection |
| **Pipeline Architecture** | Single `.predict()` call handles scaling + inference |
| **High Accuracy** | R² = 0.988, MAE < 1 second on held-out test data |

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                   Input Features                     │
│  ┌──────────┐  ┌───────────────────┐  ┌──────────┐  │
│  │ No. Cars │  │ No. Heavy Vehicles│  │   Lane   │  │
│  └────┬─────┘  └────────┬──────────┘  └────┬─────┘  │
│       └────────────┬────┘                  │        │
│                    ▼                       │        │
│          ┌─────────────────┐               │        │
│          │  MinMaxScaler   │◄──────────────┘        │
│          └────────┬────────┘                        │
│                   ▼                                 │
│          ┌─────────────────┐                        │
│          │  XGBRegressor   │                        │
│          │  (100 trees)    │                        │
│          └────────┬────────┘                        │
│                   ▼                                 │
│          ┌─────────────────┐                        │
│          │ Optimized Green  │                        │
│          │ Duration (sec)   │                        │
│          └─────────────────┘                        │
└──────────────────────────────────────────────────────┘
```

---

## Dataset

The model is trained on **20,000 synthetic intersection records** (`data/syn_data.csv`):

| Column | Type | Range | Description |
|---|---|---|---|
| `no_of_cars` | int | 0–25 | Number of passenger vehicles in the lane |
| `no_of_heavy_vehicles` | int | 0–5 | Number of trucks / buses |
| `lane` | int | 1–4 | Lane identifier at the intersection |
| `optimized_time` | int | 0–30 | Target green-light duration in seconds |

> **Data generation:** The synthetic data is included in `data/syn_data.csv`. To regenerate it with a different distribution or size, run `python src/generate_data.py`.

---

## Results

| Metric | Value |
|---|---|
| **R² Score** | 0.9878 |
| **Mean Absolute Error** | 0.797 s |
| **Train / Test Split** | 70% / 30% |

The model generalises well — a sub-second MAE means predictions are, on average, within **1 second** of the optimal timing.

---

## Getting Started

### Prerequisites

- Python 3.9+

### Installation

```bash
# Clone the repository
git clone https://github.com/<Kairvin>/traffic-light-timing-optimizer.git
cd traffic-light-timing-optimizer

# Create & activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### 1. Run the Full Notebook

```bash
jupyter notebook notebooks/model_training.ipynb
```

The notebook walks through every step: EDA → feature engineering → model training → evaluation → traffic simulation.

### 2. Quick Inference (Python)

```python
import pickle
import pandas as pd

# Load the saved pipeline
with open("models/optimized_time_pipeline.pkl", "rb") as f:
    pipeline = pickle.load(f)

# Predict for a single lane
sample = pd.DataFrame([{
    "no_of_cars": 18,
    "no_of_heavy_vehicles": 3,
    "lane": 2
}])

green_duration = pipeline.predict(sample)
print(f"Recommended green time: {green_duration[0]:.1f}s")
```

### 3. Simulate a Full 4-Way Intersection

The notebook includes a `simulate_traffic_cycle()` function that demonstrates a complete red → yellow → green cycle for all 4 lanes.

---

## Project Structure

```
traffic-light-timing-optimizer/
│
├── assets/                     # Images and visual assets
│   └── banner.png              # README banner image
│
├── data/                       # Datasets
│   └── syn_data.csv            # 20k synthetic training records
│
├── models/                     # Trained model artifacts
│   └── .gitkeep                # Models are regenerated from notebook
│
├── notebooks/                  # Jupyter notebooks
│   └── model_training.ipynb    # Full training & evaluation pipeline
│
├── src/                        # Source code
│   └── generate_data.py        # Synthetic data generation script
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Future Improvements

- [ ] Integrate real-world traffic data from CCTV / IoT sensors
- [ ] Add time-of-day and day-of-week features for temporal awareness
- [ ] Implement multi-intersection coordination for corridor optimization
- [ ] Deploy as a REST API with FastAPI for real-time inference
- [ ] Add a Streamlit dashboard for live visualisation
- [ ] Experiment with deep learning approaches (LSTM for time-series traffic patterns)

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  Built with ❤️ for smarter cities
</p>
