import pytest
import numpy as np
from src.kalman_filter import TrafficKalmanFilter

def test_kalman_filter_dimensions():
    kf = TrafficKalmanFilter()
    panel_data = np.random.normal(100, 10, 100)
    anchor_data = np.random.normal(100, 2, 100)
    
    means, covs = kf.fit(panel_data, anchor_data)
    
    assert means.shape == (100, 2)
    assert covs.shape == (100, 2, 2)

def test_kalman_filter_bias_correction():
    # Create a scenario with constant bias
    true_val = 100
    bias = 20
    n = 50
    
    panel_data = np.full(n, true_val + bias)
    anchor_data = np.full(n, true_val)
    
    kf = TrafficKalmanFilter(R_panel=1.0, R_anchor=1.0, Q_traffic=0.01, Q_bias=0.01)
    means, _ = kf.fit(panel_data, anchor_data)
    
    # The estimated traffic (means[:, 0]) should be close to true_val (100)
    # The estimated bias (means[:, 1]) should be close to bias (20)
    
    final_traffic = means[-1, 0]
    final_bias = means[-1, 1]
    
    assert np.abs(final_traffic - true_val) < 5.0
    assert np.abs(final_bias - bias) < 5.0
