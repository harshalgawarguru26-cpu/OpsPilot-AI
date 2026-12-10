import numpy as np
import pandas as pd


# Application telemetry measurements
cpu_usage = [35,38,40,95]
memory_usage = [50, 52, 54, 90]
api_latency = [120, 130, 140, 12000]
error_rate = [1, 1, 2, 35]

print("CPU Usage:", cpu_usage)
print("Memory Usage:", memory_usage)
print("API Latency:", api_latency)
print("Error Rate:", error_rate)

cpu_array = np.array(cpu_usage)

print(cpu_array)
print("Average CPU:", np.mean(cpu_array))
print("Maximum CPU:", np.max(cpu_array))
print("Minimum CPU:", np.min(cpu_array))

print("Average Memory:", np.mean(memory_usage))
print("Average Latency:", np.mean(api_latency))
print("Average Error Rate:", np.mean(error_rate))


# Create a telemetry DataFrame

data = {
    "Timestamp": ["10:00", "10:01", "10:02", "10:03"],
    "CPU": cpu_usage,
    "Memory": memory_usage,
    "Latency": api_latency,
    "Error_Rate": error_rate,
    
}

df = pd.DataFrame(data)

print("\nApplication Telemetry:")
print(df)

# Find records where CPU usage exceeds 80%

high_cpu = df[df["CPU"] > 80]

print("\nHigh CPU Records:")
print(high_cpu)

suspicious_records = df[
    (df["CPU"] > 80) |
    (df["Latency"] > 1000)
]

print("\nSuspicious Records:")
print(suspicious_records)

print("\nTelemetry Averages:")

print("Average CPU:", df["CPU"].mean())
print("Average Memory:", df["Memory"].mean())
print("Average Latency:", df["Latency"].mean())
print("Average Error Rate:", df["Error_Rate"].mean())



# Save telemetry data as a CSV file

df.to_csv("data/synthetic/payment_telemetry.csv", index=False)

print("\nTelemetry dataset saved successfully!")

# Read the saved CSV file

loaded_df = pd.read_csv("data/synthetic/payment_telemetry.csv")

print("\nData loaded from CSV:")
print(loaded_df)




normal_cpu = np.random.normal(45,5,100)
print("\nGenerated CPU Measurements:")
print(normal_cpu)

print("\nTotal CPU Records:", len(normal_cpu))
print("Average CPU:", np.mean(normal_cpu))

# Generate 100 normal memory measurements

normal_memory = np.random.normal(60, 8, 100)

print("\nGenerated Memory Measurements:")
print(normal_memory)

print("Total Memory Records:", len(normal_memory))
print("Average Memory:", np.mean(normal_memory))


# Generate 100 normal API latency measurements

normal_latency = np.random.normal(150, 25, 100)

print("\nGenerated API Latency:")
print(normal_latency)

print("Total Latency Records:", len(normal_latency))
print("Average Latency:", np.mean(normal_latency))


# Generate 100 normal error-rate measurements

normal_error_rate = np.random.normal(2, 0.8, 100)

print("\nGenerated Error Rates:")
print(normal_error_rate)

print("Total Error Records:", len(normal_error_rate))
print("Average Error Rate:", np.mean(normal_error_rate))


# Combine all telemetry measurements

telemetry_data = {
    "CPU": normal_cpu,
    "Memory": normal_memory,
    "Latency": normal_latency,
    "Error_Rate": normal_error_rate
}

telemetry_df = pd.DataFrame(telemetry_data)

telemetry_df["Timestamp"] = pd.date_range(
    start="2026-12-10 10:00:00",
    periods=100,
    freq="min"
)

# Inject an artificial incident
telemetry_df.loc[95, "CPU"] = 95
telemetry_df.loc[95, "Memory"] = 90
telemetry_df.loc[95, "Latency"] = 12000
telemetry_df.loc[95, "Error_Rate"] = 35

print("\nComplete Telemetry Dataset:")
print(telemetry_df)

print("\nDataset Shape:", telemetry_df.shape)
print("\nInjected Anomaly:")
print(telemetry_df.loc[95])

# Label normal and abnormal observations
telemetry_df["Is_Anomaly"] = 0

telemetry_df.loc[95, "Is_Anomaly"] = 1

print("\nAnomaly Labels:")
print(telemetry_df["Is_Anomaly"].value_counts())


# Save the complete synthetic dataset
telemetry_df.to_csv(
    "data/synthetic/payment_telemetry_100.csv",
    index=False
)

print("\nFinal dataset saved successfully!")