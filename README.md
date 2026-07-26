# Proactive Gas Charging Safety Monitor

A two-part prototype for predicting and managing thermal risk during a high-pressure gas cylinder charging (fast-fill) process — the kind of scenario seen in CNG refueling stations or industrial gas cylinder charging, where rapid compression causes the cylinder to heat up and must be monitored against a safety limit.

## What's in here

1. **A synthetic data generator + LSTM prediction model** (the notebook) — simulates charging sessions, then trains a small neural network to predict how many seconds remain before the cylinder hits its temperature limit.
2. **`app.py`** — an interactive Streamlit dashboard that simulates a live charging session in real time, with pressure/temperature gauges and automatic safety cutoffs.

## How it works

### 1. Synthetic data generation

Since no real sensor logs were available, the notebook simulates 8 charging sessions. Each starts at 10 bar / 28°C, and on every step:

- `delta_p` (inlet valve pressure − bottle pressure) drives how fast pressure and temperature rise
- Small random noise is added to the inlet pressure to mimic real valve fluctuation
- A session ends once the bottle exceeds 56°C, hits 210 bar, or runs past 150 seconds

Each row is also labeled with `TTL_sec` — **time to limit**: how many seconds remain, at the current rate, before the temperature hits the 55°C safety threshold. This label is what the model later learns to predict. The result is a 608-row dataset with six columns — `Session, Time_sec, Inlet_Valve_Pressure, Bottle_Pressure, Bottle_Temperature, TTL_sec` — saved as both `.csv` and `.xlsx`.

### 2. The LSTM model

The three sensor features (inlet pressure, bottle pressure, bottle temperature) are scaled to 0–1 with `MinMaxScaler`, then windowed into sequences of 5 consecutive readings. A small LSTM (8 units) reads each 5-step window and predicts `TTL_sec` for what comes next. It trains for 5 epochs and finishes by printing a status report: current temperature, predicted seconds remaining, and a plain-language recommendation (safe, or initiate cut-down).

### 3. The live dashboard (`app.py`)

A Streamlit app that simulates an actual charging run in real time, rather than replaying historical data. It tracks bottle pressure, ΔP, and temperature as live gauges, driven by a rule-based safety state machine:

- `ΔP ≥ 50 bar` or `temp ≥ 55°C` → critical cut-down: inlet closes and the system cools
- Cools until `ΔP ≤ 30 bar` and `temp ≤ 50°C`, then resumes charging
- `ΔP ≥ 40 bar` → user alert, manual proceed decision required
- Otherwise → normal charging

It stops automatically once the user's target quantity (sidebar slider, 10–100 bar) is reached.

## Requirements

```
pandas
numpy
tensorflow
scikit-learn
streamlit
```

## Running it

**Train the model and generate the dataset:**
Run the notebook top to bottom. This prints a data preview, saves `synthetic_gas_charging_dataset.csv` / `.xlsx`, trains the LSTM, and prints a sample prediction.

**Launch the live dashboard:**
The notebook writes `app.py` to disk and can launch it directly, or run manually:

```bash
streamlit run app.py
```

Then open `http://localhost:8501`, set a target quantity, and click **Initiate Charging Process**.
