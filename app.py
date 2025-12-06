import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from src.signal_generator import SignalGenerator
from src.kalman_filter import TrafficKalmanFilter
from src.research_report import generate_report

st.set_page_config(page_title="Advan Calibrator", layout="wide")

st.title("Advan Calibrator: Foot Traffic Bias Correction")

from src.data_loader import load_data

# Sidebar Controls
st.sidebar.header("Configuration")
data_mode = st.sidebar.radio("Data Mode:", ["Real NYC Mobility", "Synthetic Validation"])

if data_mode == "Real NYC Mobility":
    location = st.sidebar.selectbox("Select Location", ["NYC - 5th Ave", "NYC - SoHo", "NYC - Times Square"])
    st.subheader(f"Analysis for: {location} (Real Data)")
    df = load_data(mode='real')
else:
    st.subheader("Synthetic Validation Mode")
    df = load_data(mode='synthetic')

# 2. Run Model
# Adjust R matrices based on mode if needed, or keep generic
kf = TrafficKalmanFilter(R_panel=100.0, R_anchor=9.0) 
means, covs = kf.fit(df['panel_traffic_Yt'].values, df['anchor_transactions_Xt'].values)

df['calibrated_traffic'] = means[:, 0]
df['estimated_bias'] = means[:, 1]
df['forecast_traffic'] = df['calibrated_traffic'].shift(-1)

# 3. Metrics
quality_score = kf.get_panel_quality_score(df['panel_traffic_Yt'].values, df['calibrated_traffic'].values, df['estimated_bias'].values)
trading_signal = df['calibrated_traffic'].iloc[-1] - df['forecast_traffic'].iloc[-2]

col1, col2, col3 = st.columns(3)
col1.metric("Panel Quality Score", f"{quality_score:.4f}")
col2.metric("Current Calibrated Traffic", f"{df['calibrated_traffic'].iloc[-1]:.2f}")

if data_mode == 'Synthetic Validation':
    # Calculate correlation with ground truth
    correlation = np.corrcoef(df['calibrated_traffic'], df['true_traffic_Zt'])[0, 1]
    col3.metric("Kalman Accuracy (vs Truth)", f"{correlation:.2%}")
else:
    col3.metric("Trading Signal", f"{trading_signal:.2f}")

# 4. Visualizations
st.markdown("### Traffic Calibration")
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(df['date'], df['panel_traffic_Yt'], label='Raw Panel Data (Noisy)', color='gray', alpha=0.5)
ax.plot(df['date'], df['anchor_transactions_Xt'], label='Anchor Data', linestyle='--', color='green', alpha=0.6)
ax.plot(df['date'], df['calibrated_traffic'], label='Calibrated Traffic (KF Output)', color='blue', linewidth=2)

if data_mode == 'Synthetic Validation':
    ax.plot(df['date'], df['true_traffic_Zt'], label='True Traffic (Ground Truth)', color='black', linestyle=':', linewidth=2)

ax.legend()
ax.set_title(f"Raw vs Calibrated Traffic ({data_mode})")
ax.set_xlabel("Date")
ax.set_ylabel("Traffic Index")
st.pyplot(fig)

st.markdown("### Bias Estimation")
fig2, ax2 = plt.subplots(figsize=(12, 4))
ax2.plot(df['date'], df['estimated_bias'], label='Estimated Bias', color='red')
ax2.set_title("Estimated Panel Bias Over Time")
ax2.legend()
st.pyplot(fig2)

# 5. Report Generation
if st.button("Generate Research Report"):
    report_path = generate_report(df, quality_score)
    with open(report_path, "rb") as file:
        st.download_button(
            label="Download PDF Report",
            data=file,
            file_name="advan_calibrator_report.pdf",
            mime="application/pdf"
        )
    st.success("Report generated successfully!")

st.markdown("---")
st.markdown("**Methodology**: The model uses a 2-state Kalman Filter to separate the latent true traffic from the time-varying panel bias.")
