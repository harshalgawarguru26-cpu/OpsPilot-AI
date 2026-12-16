import numpy as np
import pandas as pd

# Ensure reproducible dataset generation
np.random.seed(42)

# Generate normal application telemetry
normal_data = pd.DataFrame({
    "CPU": np.random.normal(45, 8, 100),
    "Memory": np.random.normal(55, 10, 100),
    "Latency": np.random.normal(150, 30, 100),
    "Error_Rate": np.random.normal(1, 0.5, 100),
    "Incident_Type": 0
})

# Generate CPU pressure telemetry
cpu_pressure_data = pd.DataFrame({
    "CPU": np.random.normal(85, 7, 100),
    "Memory": np.random.normal(60, 10, 100),
    "Latency": np.random.normal(250, 60, 100),
    "Error_Rate": np.random.normal(3, 1, 100),
    "Incident_Type": 1
})

# Generate memory pressure telemetry
memory_pressure_data = pd.DataFrame({
    "CPU": np.random.normal(55, 12, 100),
    "Memory": np.random.normal(88, 6, 100),
    "Latency": np.random.normal(300, 70, 100),
    "Error_Rate": np.random.normal(3, 1.5, 100),
    "Incident_Type": 2
})
# Generate API latency telemetry
api_latency_data = pd.DataFrame({
    "CPU": np.random.normal(60, 15, 100),
    "Memory": np.random.normal(65, 12, 100),
    "Latency": np.random.normal(1200, 250, 100),
    "Error_Rate": np.random.normal(8, 3, 100),
    "Incident_Type": 3
})

# Generate payment error telemetry
payment_error_data = pd.DataFrame({
    "CPU": np.random.normal(55, 15, 100),
    "Memory": np.random.normal(60, 12, 100),
    "Latency": np.random.normal(500, 150, 100),
    "Error_Rate": np.random.normal(25, 5, 100),
    "Incident_Type": 4
})



# Combine all incident categories
classification_data = pd.concat(
    [
        normal_data,
        cpu_pressure_data,
        memory_pressure_data,
        api_latency_data,
        payment_error_data
    ],
    ignore_index=True
)

# Prevent physically impossible negative error rates
# Keep telemetry values within realistic limits
classification_data["CPU"] = (
    classification_data["CPU"].clip(lower=0, upper=100)
)

classification_data["Memory"] = (
    classification_data["Memory"].clip(lower=0, upper=100)
)

classification_data["Error_Rate"] = (
    classification_data["Error_Rate"].clip(lower=0)
)

# Shuffle records to avoid category ordering
classification_data = classification_data.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Save the labelled dataset
classification_data.to_csv(
    "data/synthetic/labelled_telemetry.csv",
    index=False
)

print("Dataset generated successfully!")
print("Dataset shape:", classification_data.shape)
print("\nClass distribution:")
print(classification_data["Incident_Type"].value_counts().sort_index())
