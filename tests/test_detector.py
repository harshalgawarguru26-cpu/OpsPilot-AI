import unittest
import numpy as np

from ml.anomaly_detection.detector import detect_anomalies


class TestAnomalyDetector(unittest.TestCase):

    def test_normal_readings(self):
        result = detect_anomalies([40, 42, 41, 43, 42])

        expected = np.array([False, False, False, False, False])

        np.testing.assert_array_equal(result, expected)

    def test_abnormal_reading(self):
        result = detect_anomalies(
            [40, 42, 41, 43, 95],
            threshold=1.5
        )

        expected = np.array([False, False, False, False, True])

        np.testing.assert_array_equal(result, expected)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            detect_anomalies([])

    def test_single_reading(self):
        with self.assertRaises(ValueError):
            detect_anomalies([45])

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):
            detect_anomalies([[40, 50], [60, 70]])

    def test_non_numeric_input(self):
        with self.assertRaises(TypeError):
            detect_anomalies([40, 50, "hello"])

    def test_nan_input(self):
        with self.assertRaises(ValueError):
            detect_anomalies([40, float("nan"), 60])

    def test_infinite_input(self):
        with self.assertRaises(ValueError):
            detect_anomalies([40, float("inf"), 60])

    def test_zero_threshold(self):
        with self.assertRaises(ValueError):
            detect_anomalies([40, 42, 41], threshold=0)

    def test_negative_threshold(self):
        with self.assertRaises(ValueError):
            detect_anomalies([40, 42, 41], threshold=-2)

    def test_invalid_threshold_type(self):
        for threshold in ["hello", True]:
            with self.subTest(threshold=threshold):
                with self.assertRaises(TypeError):
                    detect_anomalies([40, 42, 41], threshold=threshold)

    def test_constant_readings(self):
        result = detect_anomalies([50, 50, 50])

        expected = np.array([False, False, False])

        np.testing.assert_array_equal(result, expected)     
        
                 
if __name__ == "__main__":
    unittest.main()