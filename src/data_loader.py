import pandas as pd
import numpy as np
import os

def create_demo_csv(filepath):
    """Creates a small demo dataset if the file is missing."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    data = """date,sub_region_1,sub_region_2,retail_and_recreation_percent_change_from_baseline
2020-01-01,New York,New York County,-20
2020-01-02,New York,New York County,-18
2020-01-03,New York,New York County,-15
2020-01-04,New York,New York County,-10
2020-01-05,New York,New York County,-12
2020-01-06,New York,New York County,-15
2020-01-07,New York,New York County,-18
2020-01-08,New York,New York County,-19
2020-01-09,New York,New York County,-17
2020-01-10,New York,New York County,-14
2020-01-11,New York,New York County,-10
2020-01-12,New York,New York County,-11
2020-01-13,New York,New York County,-15
2020-01-14,New York,New York County,-18
2020-01-15,New York,New York County,-20
2020-01-16,New York,New York County,-22
2020-01-17,New York,New York County,-25
2020-01-18,New York,New York County,-30
2020-01-19,New York,New York County,-35
2020-01-20,New York,New York County,-40
2020-01-21,New York,New York County,-45
2020-01-22,New York,New York County,-50
2020-01-23,New York,New York County,-55
2020-01-24,New York,New York County,-60
2020-01-25,New York,New York County,-65
2020-01-26,New York,New York County,-70
2020-01-27,New York,New York County,-75
2020-01-28,New York,New York County,-80
2020-01-29,New York,New York County,-82
2020-01-30,New York,New York County,-85
2020-01-31,New York,New York County,-80
"""
    with open(filepath, "w") as f:
        f.write(data)

def load_data(mode='real'):
    if mode == 'real':
        # Load Google Mobility NYC (job demo)
        filepath = 'data/google_mobility.csv'
        
        if not os.path.exists(filepath):
             # Auto-create demo data for Streamlit Cloud / First run
             create_demo_csv(filepath)
             
        df = pd.read_csv(filepath)
        # Filter for NYC if the columns exist, otherwise assume it's the mock which is already NYC
        if 'sub_region_1' in df.columns:
            nyc_df = df[(df['sub_region_1']=='New York') & 
                        (df['date'] >= '2020-01-01')].copy()
        else:
            nyc_df = df.copy() # Assume mock is already filtered
            
        nyc_df['date'] = pd.to_datetime(nyc_df['date'])
        nyc_df = nyc_df.sort_values('date')
        
        nyc_df['panel_traffic_Yt'] = nyc_df['retail_and_recreation_percent_change_from_baseline']
        # Synthetic Anchor for Real Data (since we don't have real credit card data)
        nyc_df['anchor_transactions_Xt'] = nyc_df['panel_traffic_Yt'] * 1.2 + np.random.normal(0, 5, len(nyc_df))
        nyc_df['true_traffic_Zt'] = np.nan # Unknown in real mode
        
        return nyc_df.reset_index(drop=True)
        
    else: # synthetic
        # Generate known truth for validation
        dates = pd.date_range('2020-01-01', '2022-12-31', freq='D')
        
        # True Traffic Z_t
        true_traffic = 100 + 20*np.sin(np.arange(len(dates))*2*np.pi/365) + np.cumsum(np.random.normal(0,0.5,len(dates)))
        
        # Noisy Panel Y_t (High noise)
        panel_yt = true_traffic + np.random.normal(0,15,len(dates)) 
        
        # Anchor X_t (Low noise)
        anchor_xt = true_traffic + np.random.normal(0,3,len(dates)) 
        
        df = pd.DataFrame({
            'date': dates, 
            'true_traffic_Zt': true_traffic,
            'panel_traffic_Yt': panel_yt, 
            'anchor_transactions_Xt': anchor_xt
        })
        
        return df
