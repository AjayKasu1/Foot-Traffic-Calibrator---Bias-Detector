import numpy as np
from filterpy.kalman import KalmanFilter

class TrafficKalmanFilter:
    def __init__(self, R_panel: float = 100.0, R_anchor: float = 4.0, Q_traffic: float = 1.0, Q_bias: float = 0.01):
        """
        Initialize the Kalman Filter.
        
        State x = [True Traffic (Z), Bias (b)]^T
        Measurements z = [Panel Data (Y), Anchor Data (X)]^T
        
        Model:
        Z_{t+1} = Z_t + w_z
        b_{t+1} = b_t + w_b
        
        Y_t = Z_t + b_t + v_y
        X_t = Z_t + v_x
        """
        self.kf = KalmanFilter(dim_x=2, dim_z=2)
        
        # State Transition Matrix (F)
        # Both states are random walks
        self.kf.F = np.array([[1., 0.],
                              [0., 1.]])
        
        # Measurement Function (H)
        # Panel (Y) observes Traffic + Bias
        # Anchor (X) observes Traffic only
        self.kf.H = np.array([[1., 1.],
                              [1., 0.]])
        
        # Measurement Noise Covariance (R)
        self.kf.R = np.array([[R_panel, 0.],
                              [0., R_anchor]])
        
        # Process Noise Covariance (Q)
        self.kf.Q = np.array([[Q_traffic, 0.],
                              [0., Q_bias]])
        
        # Initial State Covariance (P)
        self.kf.P *= 1000.
        
        # Initial State (x)
        self.kf.x = np.array([0., 0.])

    def fit(self, panel_data: np.ndarray, anchor_data: np.ndarray):
        """
        Run the Kalman Filter on the data.
        """
        n = len(panel_data)
        
        # Store results
        means = np.zeros((n, 2))
        covariances = np.zeros((n, 2, 2))
        
        # Initialize state with first anchor data point
        self.kf.x[0] = anchor_data[0]
        self.kf.x[1] = panel_data[0] - anchor_data[0] # Initial bias guess
        
        for t in range(n):
            self.kf.predict()
            
            # Measurement vector
            z = np.array([panel_data[t], anchor_data[t]])
            
            # Handle missing anchor data if necessary (not implemented here, assuming aligned)
            self.kf.update(z)
            
            means[t] = self.kf.x
            covariances[t] = self.kf.P
            
        return means, covariances

    def get_panel_quality_score(self, panel_data: np.ndarray, estimated_traffic: np.ndarray, estimated_bias: np.ndarray) -> float:
        """
        Calculate Panel Quality Score.
        Score = 1 / Variance(Residuals)
        Residuals = Panel_Data - (Estimated_Traffic + Estimated_Bias)
        """
        residuals = panel_data - (estimated_traffic + estimated_bias)
        variance = np.var(residuals)
        if variance == 0:
            return 100.0 # Max score
        return 1.0 / variance
