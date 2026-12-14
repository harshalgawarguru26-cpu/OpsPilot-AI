
import numpy as np


def detect_anomalies(cpu_values, threshold=3):
    """
    Detect unusual CPU readings using Z-score.
    """
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise TypeError("Threshold must be a numeric value.")

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Threshold must be finite and greater than zero.")

    readings = np.asarray(cpu_values)

    if readings.size == 0:
        raise ValueError("CPU readings cannot be empty.")

    if readings.size < 2:
      raise ValueError("At least two CPU readings are required.")

    # Validate dimensions
    if readings.ndim != 1:
        raise ValueError("CPU readings must be a 1-D sequence.")

    # Validate numeric data
    if not np.issubdtype(readings.dtype, np.number):
        raise TypeError("CPU readings must contain numeric values.")

    readings = readings.astype(float)

    if not np.all(np.isfinite(readings)):
        raise ValueError("CPU readings must not contain NaN or infinity.")

    mean = np.mean(readings)
    std = np.std(readings, ddof=1)

    if std == 0:
        return np.zeros(len(readings), dtype=bool)

    z_scores = (readings - mean) / std

    anomalies = np.abs(z_scores) > threshold

    return anomalies
