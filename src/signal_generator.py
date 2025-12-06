import numpy as np
import pandas as pd

class SignalGenerator:
    def __init__(self, seed: int = 42):
        np.random.seed(seed)

    def generate_true_traffic(self, start_date: str = '2020-01-01', end_date: str = '2022-12-31') -> pd.DataFrame:
        """
        Generates a latent true foot traffic signal (Z_t) for NYC (2020-2022).
        Z_t = seasonal sine + trend + noise
        """
        dates = pd.date_range(start=start_date, end=end_date)
        n_days = len(dates)
        t = np.arange(n_days)
        
        # Trend (Recovery from 2020)
        # Let's simulate a dip then recovery
        trend = 0.1 * t
        
        # Seasonality (weekly + annual)
        weekly_seasonality = 10 * np.sin(2 * np.pi * t / 7)
        annual_seasonality = 20 * np.sin(2 * np.pi * t / 365)
        
        # Random Walk component (Process Noise)
        random_walk = np.cumsum(np.random.normal(0, 0.5, n_days))
        
        # True Traffic Z_t
        # Base level 100
        true_traffic = 100 + trend + weekly_seasonality + annual_seasonality + random_walk
        
        # Ensure non-negative
        true_traffic = np.maximum(true_traffic, 0)
        
        return pd.DataFrame({'date': dates, 'true_traffic': true_traffic})

    def generate_noisy_signals(self, true_traffic_df: pd.DataFrame, 
                               panel_noise_std: float = 20.0, 
                               panel_bias: float = 30.0,
                               anchor_noise_std: float = 2.0) -> pd.DataFrame:
        """
        Generates noisy panel data (Y_t) and anchor data (X_t).
        
        Y_t = Z_t + Bias + Noise_Y (High Variance)
        X_t = Z_t + Noise_X (Low Variance)
        """
        df = true_traffic_df.copy()
        n = len(df)
        
        # Generate Panel Data (Y_t)
        # High variance noise + Bias
        # Bias can be constant or drifting. Spec says "high_var_panel_bias".
        # We'll add a drifting bias to make the Kalman Filter's job interesting.
        bias_drift = np.cumsum(np.random.normal(0, 0.05, n))
        total_bias = panel_bias + bias_drift
        
        df['panel_traffic'] = df['true_traffic'] + total_bias + np.random.normal(0, panel_noise_std, n)
        
        # Generate Anchor Data (X_t)
        # Low variance noise
        df['anchor_data'] = df['true_traffic'] + np.random.normal(0, anchor_noise_std, n)
        
        return df
