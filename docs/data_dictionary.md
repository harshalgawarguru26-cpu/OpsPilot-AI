# OpsPilot AI — Telemetry Data Dictionary

## 1. Dataset Overview

**Dataset name:** Payment Telemetry Dataset

**File:** `data/synthetic/payment_telemetry_100.csv`

**Number of records:** 100

**Number of columns:** 6

**Purpose:** This synthetic dataset represents application performance metrics and contains normal observations and an artificially injected anomalous observation. It will be used for exploratory data analysis and future anomaly detection experiments.

## 2. Column Descriptions

| Column | Description | Data Type | Role |
|---|---|---|---|
| CPU | CPU utilisation metric | Float | Feature |
| Memory | Memory utilisation metric | Float | Feature |
| Latency | API response time metric | Float | Feature |
| Error_Rate | Application error rate metric | Float | Feature |
| Timestamp | Time when the observation was recorded | String in CSV | Metadata |
| Is_Anomaly | Indicates whether a record is normal (0) or anomalous (1) | Integer | Target Label |

## 3. Target Label Meaning

- `0` — Normal observation
- `1` — Anomalous observation

## 4. Current Dataset Distribution

- Normal records: 99
- Anomalous records: 1

**Note:** The anomalous observation was artificially injected for initial experimentation. This dataset is a learning dataset, not yet sufficient for training a reliable production anomaly detection model.

## 5. Usage in OpsPilot AI

The four performance metrics — CPU, Memory, Latency and Error_Rate — will serve as input features for future anomaly detection experiments.

The `Is_Anomaly` column will serve as the target label for supervised learning experiments.

The `Timestamp` column provides temporal context for each observation.